"""Answer a question from retrieved chunks, with each claim of the answer bound to its chunk.

The static prompt and schema come first, the same for every query, so a provider can cache them as
a prefix; the untrusted question and chunks come last. A reply that fails to validate or bind is
retried once and then fails, so an answer never sheds its citations in order to pass.
"""

import email.message
import hashlib
import http.client
import json
import math
import os
import re
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Any

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app import telemetry
from app.citations import WORD, Bound, bind, labelled
from app.retrieval import Hit
from ingest.embed import Unredirected, secured, send

PROMPTS = Path(__file__).parent / "prompts"
ATTEMPTS = 2
MAX_OUTPUT_TOKENS = 4096
TIMEOUT_S = 60.0
# The opening angle bracket, and the fullwidth and small forms that Unicode compatibility folds
# to it. No tag can form without one, so the closing bracket is left as written.
ESCAPES = str.maketrans(dict.fromkeys("<\uff1c\ufe64", "&lt;"))
# The marker the response puts after each claim, which an answer must not already hold.
MARKER = re.compile(r"\[c[0-9]+\]")
# The most claims a reply may make. Each becomes a citation, carried with its chunk's whole text and
# judged on its own, so the count bounds a response's size and a turn's judge calls.
MAX_CLAIMS = 16
# The code Groq's error object names in the 400 it answers every key of an organisation with once
# its spend limit is reached.
SPEND_LIMIT = "blocked_api_access"
# How much of an error response's body is read: an error object whole, however long the message
# before its code. An error's text keeps the first DETAIL_BYTES.
ERROR_BYTES = 65_536
DETAIL_BYTES = 2_000
SECONDS = re.compile(r"[0-9]{1,9}(\.[0-9]+)?")
# The most bytes one output token can put in a reply: 128 at the longest in either model's
# vocabulary, and 192 once escaped into JSON, as Qwen3.8-27B's dearest token is.
TOKEN_BYTES = 192
# An allowance for the rest of a completion's body, its ids, model and usage, which no count of
# tokens bounds; it is a judgement, not a measurement.
REPLY_ALLOWANCE = 65_536
TRACER = trace.get_tracer(__name__)


@dataclass(frozen=True)
class Price:
    """USD per token of uncached input, cached input and output."""

    input: float
    cached_input: float
    output: float


# As Groq's model list gave them on 2026-10-16, the day the generator and the judge resolved there.
PRICES = {
    "openai/gpt-oss-120b": Price(input=0.15e-6, cached_input=0.075e-6, output=0.60e-6),
    "qwen/qwen3.8-27b": Price(input=0.80e-6, cached_input=0.40e-6, output=4.00e-6),
}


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

    @field_validator("answer")
    @classmethod
    def _holds_no_marker(cls, answer: str) -> str:
        """An answer holding marker syntax, once Unicode folds it, would read as a citation."""
        if MARKER.search(unicodedata.normalize("NFKC", answer)):
            raise ValueError("the answer holds citation marker syntax")
        return answer

    @field_validator("claims")
    @classmethod
    def _within_the_cap(cls, claims: list[Claim]) -> list[Claim]:
        """At most MAX_CLAIMS claims, counted as the reply lists them."""
        if len(claims) > MAX_CLAIMS:
            raise ValueError(f"{len(claims)} claims, more than {MAX_CLAIMS}")
        return claims


SCHEMA = Answer.model_json_schema()
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA},
}


@dataclass(frozen=True)
class Prompt:
    """A system message, and the name and version its span records: a digest of the message."""

    name: str
    system: str

    @property
    def version(self) -> str:
        return hashlib.sha256(self.system.encode()).hexdigest()


def prompted(name: str) -> Prompt:
    """The prompt file `name` followed by the answer's schema, the same for every question."""
    return Prompt(name, (PROMPTS / f"{name}.txt").read_text(encoding="utf-8") + json.dumps(SCHEMA))


# Answering from the passages retrieved, as the served pipeline and every rung that searches do.
SERVED = prompted("generate")
# Answering from what the model knows, with no passage: the closed_book rung's.
CLOSED_BOOK = prompted("closed_book")
SYSTEM = SERVED.system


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

    cached_tokens: int | None = Field(default=None, ge=0)


class Counts(BaseModel):
    """A chat completion's token counts as the provider reports them, refused if none could be.

    A count below zero, or more tokens cached than read, would price below zero, which a cap
    would take as money returned.
    """

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    prompt_tokens_details: Cached | None = None

    @model_validator(mode="after")
    def _cached_within_read(self) -> "Counts":
        cached = (self.prompt_tokens_details or Cached()).cached_tokens
        if None not in (cached, self.prompt_tokens) and cached > self.prompt_tokens:
            raise ValueError("more prompt tokens cached than read")
        return self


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


class ProviderError(RuntimeError):
    """The provider gave no chat completion; `status` is that of a whole error response, if any.

    Such a response also gives `code`, the one its error object names, and `retry_after`, the whole
    seconds it asked to wait, each None when it gave none. `usage` is what the attempts before this
    one cost, None until the stage making them sets it.
    """

    def __init__(
        self,
        message: str,
        status: int | None = None,
        code: str | None = None,
        retry_after: int | None = None,
    ):
        super().__init__(message)
        self.status, self.code, self.retry_after, self.usage = status, code, retry_after, None


def delay(headers: email.message.Message) -> int | None:
    """The whole seconds an error response's Retry-After asks to wait, None if not in seconds."""
    value = (headers.get("Retry-After") or "").strip()
    return math.ceil(float(value)) if SECONDS.fullmatch(value) else None


def refused(base_url: str, error: urllib.error.HTTPError) -> ProviderError:
    """The ProviderError for a whole error response: its status, code, delay and opening text.

    Up to ERROR_BYTES of the body are read, so a long message cannot push the code out of reach;
    a body that breaks off sooner raises instead, since only a whole response lends its status.
    """
    body = error.read(ERROR_BYTES)
    wanted = min(ERROR_BYTES, int(error.headers.get("Content-Length", len(body))))
    if len(body) < wanted:
        raise http.client.IncompleteRead(body, wanted - len(body)) from error
    try:
        code = json.loads(body)["error"]["code"]
    except (ValueError, LookupError, TypeError):
        code = None
    return ProviderError(
        f"{base_url} answered {error.code}: {body[:DETAIL_BYTES].decode(errors='replace')}",
        error.code,
        code if isinstance(code, str) else None,
        delay(error.headers),
    )


def longest(body: Mapping[str, Any]) -> int:
    """The most bytes a reply to `body` can take: each token its output limit allows, at most.

    A body naming no limit leaves its reply unbounded, so it is refused.
    """
    limit = body.get("max_completion_tokens")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("a request must name its max_completion_tokens, which bounds its reply")
    return limit * TOKEN_BYTES + REPLY_ALLOWANCE


def within(base_url: str, response: http.client.HTTPResponse, most: int) -> bytes:
    """`response`'s whole body, refused as soon as it shows itself longer than `most` bytes.

    A longer length declared is refused unread, and a body with none is read only one byte past
    the bound; a body that breaks off before its declared length raises IncompleteRead.
    """
    if response.length is not None and response.length > most:
        raise ProviderError(f"{base_url} answered more than {most:,} bytes")
    raw = response.read(most + 1)
    if len(raw) > most:
        raise ProviderError(f"{base_url} answered more than {most:,} bytes")
    if response.length:
        raise http.client.IncompleteRead(raw, response.length)
    return raw


Provider = Callable[[dict[str, Any]], Any]


def neutralised(text: str) -> str:
    """`text` with every opening angle bracket written as `&lt;`, so that no tag can form in it."""
    return text.translate(ESCAPES)


def wrapped(source_id: str, text: str) -> str:
    """`text` as untrusted data under `source_id`."""
    return f'<untrusted source_id="{source_id}">\n{neutralised(text)}\n</untrusted>'


def request_body(question: str, sources: Mapping[str, Hit], system: str = SYSTEM) -> dict[str, Any]:
    """The chat request: the static prompt and schema, the question, then each chunk by label."""
    passages = "\n\n".join(wrapped(label, hit.text) for label, hit in sources.items())
    return {
        "messages": [
            {"role": "system", "content": system},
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


def asked(provider: Provider, body: dict[str, Any], spent: Usage) -> tuple[Any, Usage]:
    """`provider`'s response to `body`, and `spent` with that response's usage added.

    Whatever the provider raises arrives as a ProviderError carrying `spent`, the cost of the
    attempts before it, with anything else it raised as its cause.
    """
    try:
        response = provider(body)
    except ProviderError as error:
        error.usage = spent
        raise
    except Exception as error:
        failure = ProviderError(f"the provider raised {type(error).__name__}: {error}")
        failure.usage = spent
        raise failure from error
    return response, spent + usage(response)


def replied(response: Any) -> tuple[str | None, tuple[str, ...]]:
    """The model `response` names and why each of its choices stopped, as far as it says."""
    try:
        completion = Completion.model_validate(response)
    except ValidationError:
        return None, ()
    return completion.model, tuple(c.finish_reason for c in completion.choices if c.finish_reason)


def said(response: Any, truncated: Exception) -> tuple[str | None, str | None]:
    """The content of `response`'s first choice, and the model the response names.

    A response that is not a chat completion raises ValidationError. A reply that stopped at the
    output token limit raises `truncated`, because the same request would stop there again.
    """
    completion = Completion.model_validate(response)
    choice = completion.choices[0]
    if choice.finish_reason == "length":
        raise truncated
    return choice.message.content, completion.model


def generate(
    question: str, chunks: Sequence[Hit], provider: Provider, prompt: Prompt = SERVED
) -> Generation:
    """`question` answered from `chunks` by `provider` under `prompt`, retried once if invalid."""
    sources = labelled(chunks)
    body = request_body(question, sources, prompt.system)
    total, reasons, response = Usage(), [], None
    called = telemetry.requested(provider, body, (prompt.name, prompt.version))
    with telemetry.span(TRACER, "generate", "LLM", called, trace.SpanKind.CLIENT) as span:
        try:
            for _ in range(ATTEMPTS):
                response, total = asked(provider, body, total)
                try:
                    content, model = said(response, truncated=GenerationTruncated(total))
                except ValidationError as error:
                    reasons.append(f"malformed response: {error}")
                    continue
                try:
                    reply = Answer.model_validate_json(content)
                except ValidationError as error:
                    reasons.append(f"invalid reply: {error}")
                    continue
                claims = [(c.text, c.source_id) for c in reply.claims]
                bound = bind(reply.answer, claims, sources)
                if bound.unmatched or bound.unknown:
                    reasons.append(
                        f"unmatched claims {bound.unmatched}, unknown ids {bound.unknown}"
                    )
                    continue
                cited = [str(c.source.chunk_id) for c in bound.citations]
                span.set_attribute("rag.citations", cited)
                return Generation(reply.answer, bound, model, total)
            raise GenerationFailed(reasons, total)
        finally:
            if response is not None:
                span.set_attributes(telemetry.responded(*replied(response), total))


OPENER = urllib.request.build_opener(Unredirected)


class OpenAICompatible:
    """A provider calling a chat completions endpoint in OpenAI's wire format, such as Groq's."""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.model = base_url.rstrip("/"), model
        self._api_key = api_key

    @classmethod
    def from_env(cls, model_variable: str = "LLM_MODEL") -> "OpenAICompatible":
        """The endpoint, key and model named in LLM_BASE_URL, LLM_API_KEY and `model_variable`.

        Each is read without the whitespace around it, which inside the key's header would have
        every request refused.
        """
        names = ("LLM_BASE_URL", "LLM_API_KEY", model_variable)
        values = {name: os.environ.get(name, "").strip() for name in names}
        if missing := [name for name, value in values.items() if not value]:
            verb = "is" if len(missing) == 1 else "are"
            raise RuntimeError(f"{' and '.join(missing)} {verb} empty or not set; see .env.example")
        secured("LLM_BASE_URL", values["LLM_BASE_URL"])
        return cls(*values.values())

    def __call__(self, body: Mapping[str, Any], timeout_s: float | None = None) -> Any:
        """The chat completion for `body` as parsed JSON, or the body's text if it is not JSON.

        Each socket operation waits `timeout_s`, or TIMEOUT_S unless a caller sets one. Any failure
        raises ProviderError. Only a whole error response gives it a status, code and delay, and
        that response is its cause.
        """
        try:
            raw = self._answered(body, TIMEOUT_S if timeout_s is None else timeout_s)
        except ProviderError:
            raise
        except Exception as error:
            # The failure's text, not its repr. A header HTTP refused arrives here from `send`,
            # which has already left its value out.
            failure = f"{self.base_url} failed: {type(error).__name__}: {error}"
            raise ProviderError(failure) from error
        try:
            return json.loads(raw)
        except ValueError:
            # No chat completion, which the stage reading it handles as a malformed response.
            return raw.decode(errors="replace")

    def _answered(self, body: Mapping[str, Any], timeout_s: float) -> bytes:
        """The body of this endpoint's answer to `body`; an error status raises ProviderError.

        The answer is read no further than `body`'s output limit lets a model write, so an endpoint
        that is broken or hostile cannot have it read without end.
        """
        most = longest(body)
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
            with send(OPENER, sent, timeout_s) as response:
                return within(self.base_url, response, most)
        except urllib.error.HTTPError as error:
            raise refused(self.base_url, error) from error
