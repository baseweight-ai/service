"""Decide whether each citation's chunk supports its claim as the answer asserts it.

A claim sharing too few words with its chunk is unsupported unjudged: cheap, but blind to a true
paraphrase. Every other claim goes to a judge that reads it marked in place in the whole answer,
because text copied from an answer can be what the answer denies.
"""

import re
import tomllib
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, ValidationError

from app import telemetry
from app.citations import Citation
from app.generation import (
    Generation,
    Provider,
    Usage,
    asked,
    neutralised,
    replied,
    said,
    usage,
    wrapped,
)
from app.retrieval import Hit

PROMPTS = Path(__file__).parent / "prompts"


def read_config(path: Path) -> tuple[float, str]:
    """The overlap floor and judge prompt version in `path`, refused unless each is well formed."""
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    floor, version = config.get("overlap_floor"), config.get("judge_prompt_version")
    if not isinstance(floor, float) or not 0 <= floor <= 1:
        raise ValueError(f"{path}: overlap_floor must be a float in [0, 1], not {floor!r}")
    if not isinstance(version, str) or not version:
        raise ValueError(
            f"{path}: judge_prompt_version must be a non-empty string, not {version!r}"
        )
    return floor, version


OVERLAP_FLOOR, PROMPT_VERSION = read_config(PROMPTS / "support.toml")
SYSTEM = (PROMPTS / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
MAX_OUTPUT_TOKENS = 64
TRACER = trace.get_tracer(__name__)

WORDS = re.compile(r"\w+")
# Postgres's english stop words, which the BM25 arm drops too.
STOP_WORDS = frozenset(
    "i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she"
    " her hers herself it its itself they them their theirs themselves what which who whom this"
    " that these those am is are was were be been being have has had having do does did doing a an"
    " the and but if or because as until while of at by for with about against between into through"
    " during before after above below to from up down in out on off over under again further then"
    " once here there when where why how all any both each few more most other some such no nor not"
    " only own same so than too very s t can will just don should now".split()
)


class Verdict(BaseModel):
    """The judge's reply, checked without coercion, since its JSON mode enforces no schema."""

    model_config = ConfigDict(extra="forbid", strict=True)

    supported: bool


@dataclass(frozen=True)
class Verification:
    """Each citation's overlap and verdict in bound order, their ratio, the markers unsupported.

    `model` is the one the judge's last response named, and None when no citation was judged.
    """

    overlaps: tuple[float, ...]
    supported: tuple[bool, ...]
    ratio: float | None
    unsupported: tuple[str, ...]
    model: str | None
    usage: Usage


class JudgeFailed(Exception):
    """A citation's verdict was invalid: `reason` says why, `usage` what verification had cost."""

    def __init__(self, reason: str, usage: Usage):
        super().__init__(reason, usage)
        self.reason, self.usage = reason, usage

    def __str__(self) -> str:
        return self.reason


class JudgeTruncated(Exception):
    """A verdict stopped at the output token limit, where the same request would stop again."""

    def __init__(self, usage: Usage):
        super().__init__(usage)
        self.usage = usage

    def __str__(self) -> str:
        return f"verdict cut short at max_completion_tokens = {MAX_OUTPUT_TOKENS}"


def _content(text: str) -> set[str]:
    """The distinct casefolded words of `text`, accents composed, that are not stop words."""
    return set(WORDS.findall(unicodedata.normalize("NFC", text.casefold()))) - STOP_WORDS


def overlap(claim: str, chunk: str) -> float:
    """The share of the claim's content words that the chunk holds; 1 for a claim with none."""
    words = _content(claim)
    return len(words & _content(chunk)) / len(words) if words else 1.0


def request_body(answer: str, citation: Citation[Hit]) -> dict[str, Any]:
    """The judge's request: the prompt, the answer with the claim marked, then the cited chunk."""
    before, claim, after = (
        neutralised(part)
        for part in (answer[: citation.start], citation.claim, answer[citation.end :])
    )
    marked = f'<untrusted source_id="answer">\n{before}<claim>{claim}</claim>{after}\n</untrusted>'
    passage = wrapped(citation.marker, citation.source.text)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{marked}\n\n{passage}"},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
        "reasoning_effort": "none",
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
    }


def _judged(body: dict[str, Any], judge: Provider, spent: Usage) -> tuple[bool, str | None, Usage]:
    """The judge's verdict on `body`, the model it named, and `spent` plus its cost.

    An invalid or cut-short verdict is not asked for again: at temperature 0 the same request would
    give the same reply, so a retry would only pay twice.
    """
    called = telemetry.requested(judge, body, ("judge", PROMPT_VERSION))
    with telemetry.span(TRACER, "judge", "LLM", called, trace.SpanKind.CLIENT) as span:
        response, spent = asked(judge, body, spent)
        span.set_attributes(telemetry.responded(*replied(response), usage(response)))
        try:
            content, model = said(response, truncated=JudgeTruncated(spent))
            verdict = Verdict.model_validate_json(content)
        except ValidationError as error:
            raise JudgeFailed(f"invalid verdict: {error}", spent) from error
    return verdict.supported, model, spent


def verify(generation: Generation, judge: Provider) -> Verification:
    """Each citation of `generation` checked against its chunk, by the floor and then `judge`."""
    citations = generation.bound.citations
    with telemetry.span(TRACER, "verify.citations", "EVALUATOR", {}) as span:
        supported, model, spent = [], None, Usage()
        overlaps = tuple(overlap(c.claim, c.source.text) for c in citations)
        for citation, share in zip(citations, overlaps):
            verdict = False
            if share >= OVERLAP_FLOOR:
                body = request_body(generation.answer, citation)
                verdict, model, spent = _judged(body, judge, spent)
            supported.append(verdict)
        ratio = generation.bound.supported_ratio(supported)
        unsupported = tuple(c.marker for c, ok in zip(citations, supported) if not ok)
        span.set_attribute("rag.citation.unsupported_ids", unsupported)
        if ratio is not None:
            span.set_attribute("rag.citation.supported_ratio", ratio)
    return Verification(overlaps, tuple(supported), ratio, unsupported, model, spent)
