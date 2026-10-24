"""Decompose a question into the searches for the separate facts it needs, to add to its own.

The rewrite reads the question alone, as data, and asks for at most three self-contained search
queries, none for a question of one fact; it decomposes and never expands. A reply is checked
against both caps as it arrives, and a reply that passes loses the sub-queries that repeat.
"""

import hashlib
import json
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from app import telemetry
from app.generation import (
    SPEND_LIMIT,
    ProviderError,
    Usage,
    _undescribed,
    asked,
    replied,
    said,
    wrapped,
)

TRACER = trace.get_tracer(__name__)
PROMPT = Path(__file__).parent / "prompts" / "rewrite.txt"
MAX_SUB_QUERIES = 3
SUB_QUERY_CHARACTERS = 200
MAX_OUTPUT_TOKENS = 1024
REASONING_EFFORT = "low"
# Firing it costs the turn its sub-queries rather than its answer, so it sits below the call's
# measured p95, where a stage with no fallback would sit above it. Provisional: the final value
# waits on the eval measuring what falling back costs retrieval.
TIMEOUT_S = 1.0


def _collapsed(text: str) -> str:
    """`text` with each run of whitespace made one space and none left at either end."""
    return " ".join(text.split())


def _folded(text: str) -> str:
    """`text` casefolded with every whitespace character removed, the form repeats compare in."""
    return "".join(text.casefold().split())


class Decomposed(BaseModel):
    """The reply the model must give: its schema is sent to the provider and checks what returns.

    The caps are checked here, on the reply as it arrives, rather than declared in the schema,
    since Groq's page on structured outputs names no keyword for them in strict mode.
    """

    model_config = ConfigDict(extra="forbid", strict=True, json_schema_extra=_undescribed)

    sub_queries: list[str]

    @field_validator("sub_queries")
    @classmethod
    def _within_the_caps(cls, sub_queries: list[str]) -> list[str]:
        """At most three sub-queries, each of 1 to 200 characters once collapsed, as collapsed."""
        if len(sub_queries) > MAX_SUB_QUERIES:
            raise ValueError(f"{len(sub_queries)} sub-queries, more than {MAX_SUB_QUERIES}")
        searched = [_collapsed(sub_query) for sub_query in sub_queries]
        if not all(1 <= len(sub_query) <= SUB_QUERY_CHARACTERS for sub_query in searched):
            raise ValueError(f"a sub-query is not 1 to {SUB_QUERY_CHARACTERS} characters collapsed")
        return searched


SCHEMA = Decomposed.model_json_schema()
SYSTEM = PROMPT.read_text(encoding="utf-8") + json.dumps(SCHEMA)
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "sub_queries", "strict": True, "schema": SCHEMA},
}
PROMPT_ID = ("rewrite", hashlib.sha256(SYSTEM.encode()).hexdigest())


def request_body(query: str) -> dict[str, Any]:
    """The rewrite's request: the static prompt and schema, then the query alone, as data."""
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
    """`reply`'s sub-queries less each that repeats `query` or an earlier one, which is kept.

    One holding a NUL is dropped too: Postgres text cannot store it, so its search would fail.
    """
    seen, chosen = {_folded(query)}, []
    for sub_query in reply.sub_queries:
        if "\x00" not in sub_query and (folded := _folded(sub_query)) not in seen:
            seen.add(folded)
            chosen.append(sub_query)
    return tuple(chosen)


@dataclass(frozen=True)
class Rewrite:
    """The sub-queries kept, whether the turn fell back to the query alone, and the call's cost."""

    sub_queries: tuple[str, ...]
    fallback: bool
    usage: Usage


class RewriteTruncated(Exception):
    """A reply that stopped at the output token limit, where the same request would stop again."""


def _limited(error: ProviderError) -> bool:
    """Whether the provider refused for a rate limit or for its spend limit, as generation would."""
    return error.status == 429 or error.code == SPEND_LIMIT


def _timed_out(error: ProviderError) -> bool:
    """Whether `error` is TIMEOUT_S running out: bare from a read, in a URLError from a connect."""
    cause = error.__cause__
    if isinstance(cause, urllib.error.URLError):
        cause = cause.reason
    return isinstance(cause, TimeoutError)


def _called(query: str, provider: Callable[..., Any], body: dict[str, Any], span: Span) -> Rewrite:
    """The one call's kept sub-queries, or none on a fallback, failing `span` unless timed out."""
    timed = partial(provider, timeout_s=TIMEOUT_S)
    try:
        response, spent = asked(timed, body, Usage())
    except ProviderError as error:
        if _limited(error):
            raise
        # The timeout is set to cut the slowest calls, so its firing is designed rather than a
        # fault and leaves the span's status unset; every other cause is unexpected.
        if not _timed_out(error):
            telemetry.failed(span, error, client=True)
        # A whole error response bills nothing; a call that never answered may have been billed.
        unbilled = error.status is not None
        return Rewrite((), True, Usage() if unbilled else Usage(None, None, None, None))
    span.set_attributes(telemetry.responded(*replied(response), spent))
    try:
        content, _ = said(response, truncated=RewriteTruncated())
        return Rewrite(kept(query, Decomposed.model_validate_json(content)), False, spent)
    except (ValidationError, RewriteTruncated) as error:
        telemetry.failed(span, error, client=True)
        return Rewrite((), True, spent)


def rewrite(query: str, provider: Callable[..., Any]) -> Rewrite:
    """`query`'s sub-queries from one call to `provider`, waiting TIMEOUT_S, or none on a fallback.

    A rate limit or the spend limit raises, as it would at generation. Any other provider error, a
    reply outside the schema or the caps, or one cut short falls back, marking the span failed
    unless it was the timeout, which cuts the slowest calls by design; anything else raises.
    """
    body = request_body(query)
    called = {**telemetry.requested(provider, body, PROMPT_ID), "rag.query.strategy": "decompose"}
    with telemetry.span(TRACER, "query.rewrite", "LLM", called, trace.SpanKind.CLIENT) as span:
        rewritten = _called(query, provider, body, span)
        span.set_attribute("rag.query.count", len(rewritten.sub_queries))
        span.set_attribute("rag.query.fallback", rewritten.fallback)
        if rewritten.sub_queries and telemetry.capturing():
            span.set_attribute("rag.query.rewritten", "\n".join(rewritten.sub_queries))
    return rewritten
