"""Decompose a question into the searches its separate facts need, and never expand it."""

import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from app import telemetry
from app.generation import (
    PROMPTS,
    SPEND_LIMIT,
    UNKNOWN,
    ProviderError,
    Usage,
    _undescribed,
    asked,
    prompted,
    replied,
    said,
    wrapped,
)

TRACER = trace.get_tracer(__name__)
PROMPT = PROMPTS / "rewrite.txt"
MAX_SUB_QUERIES = 3
SUB_QUERY_CHARACTERS = 200
MAX_OUTPUT_TOKENS = 1024
REASONING_EFFORT = "low"
# Below the call's measured p95, since firing costs only the sub-queries. Provisional until the
# eval measures what falling back costs retrieval.
TIMEOUT_S = 1.0


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _folded(text: str) -> str:
    return "".join(text.casefold().split())


class Decomposed(BaseModel):
    """The caps are checked here rather than declared in the schema.

    Groq's structured-outputs page, read on 2026-10-19, names no strict-mode keyword for them.
    """

    model_config = ConfigDict(extra="forbid", strict=True, json_schema_extra=_undescribed)

    sub_queries: list[str]

    @field_validator("sub_queries")
    @classmethod
    def _within_the_caps(cls, sub_queries: list[str]) -> list[str]:
        if len(sub_queries) > MAX_SUB_QUERIES:
            raise ValueError(f"{len(sub_queries)} sub-queries, more than {MAX_SUB_QUERIES}")
        searched = [_collapsed(sub_query) for sub_query in sub_queries]
        if not all(1 <= len(sub_query) <= SUB_QUERY_CHARACTERS for sub_query in searched):
            raise ValueError(f"a sub-query is not 1 to {SUB_QUERY_CHARACTERS} characters collapsed")
        return searched


SCHEMA = Decomposed.model_json_schema()
REWRITE = prompted(PROMPT.stem, SCHEMA)
SYSTEM = REWRITE.system
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "sub_queries", "strict": True, "schema": SCHEMA},
}
PROMPT_ID = (REWRITE.name, REWRITE.version)


def request_body(query: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": wrapped("query", query)},
        ],
        "response_format": RESPONSE_FORMAT,
        "reasoning_effort": REASONING_EFFORT,
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
    }


def kept(query: str, reply: Decomposed) -> tuple[str, ...]:
    """A sub-query holding a NUL is dropped, since Postgres text cannot store it."""
    seen, chosen = {_folded(query)}, []
    for sub_query in reply.sub_queries:
        if "\x00" in sub_query:
            telemetry.flag()
        elif (folded := _folded(sub_query)) not in seen:
            seen.add(folded)
            chosen.append(sub_query)
    return tuple(chosen)


@dataclass(frozen=True)
class Rewrite:
    sub_queries: tuple[str, ...]
    fallback: bool
    usage: Usage


class RewriteTruncated(Exception):
    """A reply that stopped at the output token limit, where the same request would stop again."""


def _limited(error: ProviderError) -> bool:
    return error.status == 429 or error.code == SPEND_LIMIT


def _timed_out(error: ProviderError) -> bool:
    """Whether `error` is TIMEOUT_S running out: bare from a read, in a URLError from a connect."""
    cause = error.__cause__
    if isinstance(cause, urllib.error.URLError):
        cause = cause.reason
    return isinstance(cause, TimeoutError)


def _called(query: str, provider: Callable[..., Any], body: dict[str, Any], span: Span) -> Rewrite:
    timed = partial(provider, timeout_s=TIMEOUT_S)
    try:
        response, spent = asked(timed, body, Usage())
    except ProviderError as error:
        if _limited(error):
            raise
        # The timeout cuts the slowest calls by design, so its firing is no fault.
        if not _timed_out(error):
            telemetry.failed(span, error, client=True)
        # A whole error response bills nothing; a call that never answered may have been billed.
        unbilled = error.status is not None
        return Rewrite((), True, Usage() if unbilled else UNKNOWN)
    span.set_attributes(telemetry.responded(*replied(response), spent))
    try:
        content, _ = said(response, truncated=RewriteTruncated())
        return Rewrite(kept(query, Decomposed.model_validate_json(content)), False, spent)
    except (ValidationError, RewriteTruncated) as error:
        telemetry.failed(span, error, client=True)
        return Rewrite((), True, spent)


def rewrite(query: str, provider: Callable[..., Any]) -> Rewrite:
    body = request_body(query)
    called = {**telemetry.requested(provider, body, PROMPT_ID), "rag.query.strategy": "decompose"}
    with telemetry.span(TRACER, "query.rewrite", "LLM", called, trace.SpanKind.CLIENT) as span:
        rewritten = _called(query, provider, body, span)
        span.set_attribute("rag.query.count", len(rewritten.sub_queries))
        span.set_attribute("rag.query.fallback", rewritten.fallback)
        if rewritten.sub_queries and telemetry.capturing():
            span.set_attribute("rag.query.rewritten", "\n".join(rewritten.sub_queries))
    return rewritten
