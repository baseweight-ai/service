"""Answer a question from retrieved chunks, with each claim of the answer bound to its chunk.

The static prompt and schema come first, the same for every query, so a provider can cache them as
a prefix; the untrusted question and chunks come last. A reply that fails to validate or bind is
retried once and then fails, so an answer never sheds its citations in order to pass.
"""

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.citations import WORD, Bound, bind, labelled
from app.retrieval import Hit

PROMPT = Path(__file__).parent / "prompts" / "generate.txt"
ATTEMPTS = 2
MAX_OUTPUT_TOKENS = 4096
TIMEOUT_S = 60.0
# The opening angle bracket, and the fullwidth and small forms that Unicode compatibility folds
# to it. No tag can form without one, so the closing bracket is left as written.
ESCAPES = str.maketrans(dict.fromkeys("<\uff1c\ufe64", "&lt;"))


@dataclass(frozen=True)
class Price:
    """USD per token of uncached input, cached input and output."""

    input: float
    cached_input: float
    output: float


# As Groq's model list gave them on 2026-10-16, the day openai/gpt-oss-120b resolved there.
PRICES = {"openai/gpt-oss-120b": Price(input=0.15e-6, cached_input=0.075e-6, output=0.60e-6)}


def _undescribed(schema: dict[str, Any], model: type) -> None:
    """Drop the description pydantic takes from a model's docstring, which is not prompt text."""
    schema.pop("description", None)


class Claim(BaseModel):
    """A sentence copied exactly from the answer, and the source_id of the chunk supporting it."""

    model_config = ConfigDict(extra="forbid", strict=True, json_schema_extra=_undescribed)

    text: str
    source_id: str


class Answer(BaseModel):
    """The reply the model must give: its schema is sent to the provider and checks what returns."""

    model_config = ConfigDict(extra="forbid", strict=True, json_schema_extra=_undescribed)

    answer: str
    claims: list[Claim]

    @field_validator("answer")
    @classmethod
    def _holds_a_word(cls, answer: str) -> str:
        """An answer with no word says nothing, not even that the passages do not answer."""
        if not WORD.search(answer):
            raise ValueError("the answer holds no word")
        return answer


SCHEMA = Answer.model_json_schema()
SYSTEM = PROMPT.read_text(encoding="utf-8") + json.dumps(SCHEMA)
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA},
}


class Message(BaseModel):
    """A choice's message, of which only the content is read."""

    content: str | None = None


class Choice(BaseModel):
    """A choice of a chat completion: what the model said, and why it stopped."""

    message: Message
    finish_reason: str | None = None


class Completion(BaseModel):
    """A chat completion's model and choices; a body without a choice in this shape is malformed."""

    model: str | None = None
    choices: list[Choice] = Field(min_length=1)


class Cached(BaseModel):
    """The details of a prompt's tokens, of which only the cached count is read."""

    cached_tokens: int | None = None


class Counts(BaseModel):
    """A chat completion's token counts as the provider reports them."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_tokens_details: Cached | None = None


class Billed(BaseModel):
    """The model that served a chat completion, and its token counts."""

    model: str | None = None
    usage: Counts | None = None


@dataclass(frozen=True)
class Usage:
    """The provider's token counts and the USD they cost; a count it did not report is None.

    Cached input tokens are counted within the input tokens, and are 0 when a response reports
    none. Cost is None for a model with no listed price or a count that went unreported.
    """

    input_tokens: int | None = 0
    cached_input_tokens: int | None = 0
    output_tokens: int | None = 0
    cost_usd: float | None = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            *(
                None if mine is None or theirs is None else mine + theirs
                for mine, theirs in zip(astuple(self), astuple(other), strict=True)
            )
        )


@dataclass(frozen=True)
class Generation:
    """An answer, its claims bound to the chunks they cite, the model that wrote it and its cost."""

    answer: str
    bound: Bound[Hit]
    model: str | None
    usage: Usage


class GenerationFailed(Exception):
    """Every attempt's reply was invalid: `reasons` says why, `usage` what the attempts cost."""

    def __init__(self, reasons: Sequence[str], usage: Usage):
        # The arguments themselves, so that unpickling rebuilds the error as it was raised.
        super().__init__(tuple(reasons), usage)
        self.reasons, self.usage = tuple(reasons), usage

    def __str__(self) -> str:
        return "; ".join(self.reasons)


class GenerationTruncated(Exception):
    """A reply stopped at the output token limit, where the same request would stop again."""

    def __init__(self, usage: Usage):
        super().__init__(usage)
        self.usage = usage

    def __str__(self) -> str:
        return f"reply cut short at max_completion_tokens = {MAX_OUTPUT_TOKENS}"


Provider = Callable[[dict[str, Any]], Any]


def neutralised(text: str) -> str:
    """`text` with every opening angle bracket written as `&lt;`, so that no tag can form in it."""
    return text.translate(ESCAPES)


def wrapped(source_id: str, text: str) -> str:
    """`text` as untrusted data under `source_id`."""
    return f'<untrusted source_id="{source_id}">\n{neutralised(text)}\n</untrusted>'


def request_body(question: str, sources: Mapping[str, Hit]) -> dict[str, Any]:
    """The chat request: the static prompt and schema, the question, then each chunk by label."""
    passages = "\n\n".join(wrapped(label, hit.text) for label, hit in sources.items())
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Question: {neutralised(question)}\n\n{passages}"},
        ],
        "response_format": RESPONSE_FORMAT,
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
    }


def usage(response: Any) -> Usage:
    """One response's token counts as the provider reported them, priced by the model it names.

    A response that reports no cached tokens is priced as if none were cached, which can only
    overstate the cost. One whose counts cannot be read at all reports none of them.
    """
    try:
        billed = Billed.model_validate(response)
    except ValidationError:
        return Usage(None, None, None, None)
    counts = billed.usage or Counts()
    tokens_in, tokens_out = counts.prompt_tokens, counts.completion_tokens
    cached = (counts.prompt_tokens_details or Cached()).cached_tokens or 0
    price = PRICES.get(billed.model)
    if tokens_in is None or tokens_out is None or price is None:
        return Usage(tokens_in, cached, tokens_out, None)
    uncached = tokens_in - cached
    cost = uncached * price.input + cached * price.cached_input + tokens_out * price.output
    return Usage(tokens_in, cached, tokens_out, cost)


def generate(question: str, chunks: Sequence[Hit], provider: Provider) -> Generation:
    """`question` answered from `chunks` by `provider`, retried once on invalid output."""
    sources = labelled(chunks)
    body = request_body(question, sources)
    total, reasons = Usage(), []
    for _ in range(ATTEMPTS):
        try:
            response = provider(body)
        except Exception as error:
            # Whatever the provider raised, the attempts before it were paid for.
            error.usage = total
            raise
        total += usage(response)
        try:
            completion = Completion.model_validate(response)
        except ValidationError as error:
            reasons.append(f"malformed response: {error}")
            continue
        choice = completion.choices[0]
        if choice.finish_reason == "length":
            raise GenerationTruncated(total)
        try:
            reply = Answer.model_validate_json(choice.message.content)
        except ValidationError as error:
            reasons.append(f"invalid reply: {error}")
            continue
        bound = bind(reply.answer, [(c.text, c.source_id) for c in reply.claims], sources)
        if bound.unmatched or bound.unknown:
            reasons.append(f"unmatched claims {bound.unmatched}, unknown ids {bound.unknown}")
            continue
        return Generation(reply.answer, bound, completion.model, total)
    raise GenerationFailed(reasons, total)


class Unredirected(urllib.request.HTTPRedirectHandler):
    """Follows no redirect, so the request and its key go only to the configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(Unredirected)


class OpenAICompatible:
    """A provider calling a chat completions endpoint in OpenAI's wire format, such as Groq's."""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.model = base_url.rstrip("/"), model
        self._api_key = api_key

    @classmethod
    def from_env(cls) -> "OpenAICompatible":
        """The endpoint, key and model named in LLM_BASE_URL, LLM_API_KEY and LLM_MODEL."""
        names = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
        if missing := [name for name in names if not os.environ.get(name)]:
            raise RuntimeError(f"{', '.join(missing)} not set; see .env.example")
        return cls(*(os.environ[name] for name in names))

    def __call__(self, body: Mapping[str, Any]) -> Any:
        """The chat completion for `body`, asked of this endpoint's model."""
        sent = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps({"model": self.model, **body}).encode(),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                # Groq's edge refuses urllib's default User-Agent with a 403.
                "User-Agent": "baseweight-service",
            },
        )
        try:
            with OPENER.open(sent, timeout=TIMEOUT_S) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read(2000).decode(errors="replace")
            raise RuntimeError(f"{self.base_url} answered {error.code}: {detail}") from error
