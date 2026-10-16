"""Decide whether each citation's chunk supports its claim as the answer asserts it.

A claim sharing too few words with its chunk is unsupported unjudged: cheap, but blind to a true
paraphrase. Every other claim goes to a judge that reads it marked in place in the whole answer,
because text copied from an answer can be what the answer denies.
"""

import os
import re
import tomllib
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, ValidationError

from app.citations import Citation
from app.generation import (
    Billed,
    Completion,
    Generation,
    OpenAICompatible,
    Price,
    Provider,
    Usage,
    neutralised,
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

# As Groq's model list gave them on 2026-10-16, the day qwen/qwen3.8-27b resolved there.
PRICES = {"qwen/qwen3.8-27b": Price(input=0.80e-6, cached_input=0.40e-6, output=4.00e-6)}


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


def priced(response: Any) -> Usage:
    """One response's usage, priced at the judge's listed prices when it names a listed judge."""
    counted = usage(response)
    if counted.input_tokens is None or counted.output_tokens is None:
        return counted
    price = PRICES.get(Billed.model_validate(response).model)
    if price is None:
        return counted
    cached = counted.cached_input_tokens
    cost = (counted.input_tokens - cached) * price.input + cached * price.cached_input
    return replace(counted, cost_usd=cost + counted.output_tokens * price.output)


def _judged(body: dict[str, Any], judge: Provider, spent: Usage) -> tuple[bool, str | None, Usage]:
    """The judge's verdict on `body`, the model it named, and `spent` plus its cost.

    An invalid or cut-short verdict is not asked for again: at temperature 0 the same request would
    give the same reply, so a retry would only pay twice.
    """
    try:
        response = judge(body)
    except Exception as error:
        error.usage = spent
        raise
    spent += priced(response)
    try:
        completion = Completion.model_validate(response)
        choice = completion.choices[0]
        if choice.finish_reason == "length":
            raise JudgeTruncated(spent)
        verdict = Verdict.model_validate_json(choice.message.content)
    except ValidationError as error:
        raise JudgeFailed(f"invalid verdict: {error}", spent) from error
    return verdict.supported, completion.model, spent


def verify(generation: Generation, judge: Provider) -> Verification:
    """Each citation of `generation` checked against its chunk, by the floor and then `judge`."""
    citations = generation.bound.citations
    with TRACER.start_as_current_span("verify.citations") as span:
        supported, model, spent = [], None, Usage()
        try:
            overlaps = tuple(overlap(c.claim, c.source.text) for c in citations)
            for citation, share in zip(citations, overlaps):
                verdict = False
                if share >= OVERLAP_FLOOR:
                    body = request_body(generation.answer, citation)
                    verdict, model, spent = _judged(body, judge, spent)
                supported.append(verdict)
        except Exception as error:
            span.set_attribute("error.type", type(error).__qualname__)
            raise
        ratio = generation.bound.supported_ratio(supported)
        unsupported = tuple(c.marker for c, ok in zip(citations, supported) if not ok)
        span.set_attribute("rag.citation.unsupported_ids", unsupported)
        if ratio is not None:
            span.set_attribute("rag.citation.supported_ratio", ratio)
    return Verification(overlaps, tuple(supported), ratio, unsupported, model, spent)


def judge_from_env() -> OpenAICompatible:
    """The judge: JUDGE_MODEL at the endpoint and key named in LLM_BASE_URL and LLM_API_KEY."""
    names = ("LLM_BASE_URL", "LLM_API_KEY", "JUDGE_MODEL")
    if missing := [name for name in names if not os.environ.get(name)]:
        raise RuntimeError(f"{', '.join(missing)} not set; see .env.example")
    return OpenAICompatible(*(os.environ[name] for name in names))
