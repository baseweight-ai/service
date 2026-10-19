"""Tracing: one provider exporting every span over OTLP, and spans whose failures carry no text.

A provider's reply and the model's output pass through exception messages and can quote the user's
question, so a span records an exception's type and frames, as the API's log does, and a client span
an error response's status. A question or answer is recorded only on opt-in, on the turn alone.
"""

import json
import os
import traceback
from collections.abc import Mapping, Sequence
from http.client import HTTP_PORT, HTTPS_PORT
from types import TracebackType
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer

if TYPE_CHECKING:
    from app.generation import Usage

SCHEMA_REF = "semantic-conventions-genai@f3c6d0c9bb66ebd474668a3a0be25c61226f02c2"
SERVICE = "baseweight-service"
CAPTURE = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
PROVIDERS = {"api.groq.com": "groq"}
PARAMETERS = ("max_completion_tokens", "temperature", "reasoning_effort")
EXPORT_TIMEOUT_S = 10.0


def located(error: BaseException) -> str:
    """Where `error` and each exception it was raised from broke: types and frames, no text."""
    lines, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if lines:
            lines.append(f"from {type(error).__qualname__}")
        for frame, line in traceback.walk_tb(error.__traceback__):
            code = frame.f_code
            lines.append(f'  File "{code.co_filename}", line {line}, in {code.co_name}')
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return "\n".join(lines)


def failed(span: Span, error: BaseException, client: bool = False) -> None:
    """Mark `span` failed by `error`: its status, its type and an event holding its frames.

    A `client` span also records the status of the error response that failed it, where the error
    carries one, so that a retry can be judged by what the provider answered.
    """
    kind, module = type(error).__qualname__, type(error).__module__
    qualified = f"{module}.{kind}" if module and module != "builtins" else kind
    span.set_attribute("error.type", kind)
    if client and isinstance(status := getattr(error, "status", None), int):
        span.set_attribute("http.response.status_code", status)
    span.set_status(Status(StatusCode.ERROR))
    span.add_event(
        "exception", {"exception.type": qualified, "exception.stacktrace": located(error)}
    )


class _Spanned:
    """A span current for a `with` block; an exception leaving the block marks it failed.

    The SDK's own recording would write the exception's message into the span's status and event,
    so it is off, and the failure is recorded from the frames the exception passed through.
    """

    def __init__(
        self,
        tracer: Tracer,
        name: str,
        kind: str,
        attributes: Mapping[str, Any],
        span_kind: SpanKind,
    ):
        self._client = span_kind is SpanKind.CLIENT
        self._opened = tracer.start_as_current_span(
            name,
            kind=span_kind,
            attributes={"openinference.span.kind": kind, **attributes},
            record_exception=False,
            set_status_on_exception=False,
        )

    def __enter__(self) -> Span:
        self._span = self._opened.__enter__()
        return self._span

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        frames: TracebackType | None,
    ) -> bool | None:
        try:
            if isinstance(error, Exception):
                failed(self._span, error, self._client)
        finally:
            suppress = self._opened.__exit__(kind, error, frames)
        return suppress


def span(
    tracer: Tracer,
    name: str,
    kind: str,
    attributes: Mapping[str, Any],
    span_kind: SpanKind = SpanKind.INTERNAL,
) -> _Spanned:
    """A span named `name` of OpenInference kind `kind`, current for the `with` block it opens."""
    return _Spanned(tracer, name, kind, attributes, span_kind)


def capturing() -> bool:
    """Whether questions and answers are recorded, under the switch the GenAI conventions name."""
    return os.environ.get(CAPTURE, "").strip().lower() == "true"


def provider_named(host: str | None) -> str | None:
    """The provider the conventions name for `host`, or `host` itself where they name none."""
    return PROVIDERS.get(host, host)


def requested(provider: Any, body: Mapping[str, Any], prompt: tuple[str, str]) -> dict[str, Any]:
    """An LLM call's attributes known before it is made, under both conventions.

    The provider is named by the host it calls, and a host the conventions name no provider for is
    named by itself, since nothing else in the request says who serves it. A URL that does not parse
    names none, so that the call fails as the provider's, as it would untraced.
    """
    name, version = prompt
    parameters = {key: body[key] for key in PARAMETERS if key in body}
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.max_tokens": body["max_completion_tokens"],
        "llm.invocation_parameters": json.dumps(parameters),
        **dict.fromkeys(("gen_ai.prompt.name", "app.prompt.name"), name),
        **dict.fromkeys(
            ("gen_ai.prompt.version", "app.prompt.version", "llm.prompt_template.version"), version
        ),
    }
    if "response_format" in body:
        attributes["gen_ai.output.type"] = "json"
    if "temperature" in body:
        attributes["gen_ai.request.temperature"] = float(body["temperature"])
    if "reasoning_effort" in body:
        attributes["gen_ai.request.reasoning.level"] = body["reasoning_effort"]
    if model := getattr(provider, "model", None):
        attributes |= dict.fromkeys(("gen_ai.request.model", "llm.model_name"), model)
    if base_url := getattr(provider, "base_url", None):
        try:
            url = urlsplit(base_url)
            port = url.port or (HTTPS_PORT if url.scheme == "https" else HTTP_PORT)
        except ValueError:
            return attributes
        called = provider_named(url.hostname)
        attributes |= dict.fromkeys(("gen_ai.provider.name", "llm.provider"), called)
        attributes["server.address"] = url.hostname
        attributes["server.port"] = port
    return attributes


def responded(model: str | None, stopped: Sequence[str], usage: "Usage") -> dict[str, Any]:
    """An LLM call's attributes once answered: the model, why it stopped, its tokens and its cost.

    A count or cost that is None is left out, never recorded as 0.
    """
    attributes: dict[str, Any] = {}
    if model:
        attributes |= dict.fromkeys(("gen_ai.response.model", "llm.model_name"), model)
    if stopped:
        attributes["gen_ai.response.finish_reasons"] = list(stopped)
    counts = {
        ("gen_ai.usage.input_tokens", "llm.token_count.prompt"): usage.input_tokens,
        ("gen_ai.usage.cache_read.input_tokens", "llm.token_count.prompt_details.cache_read"): (
            usage.cached_input_tokens
        ),
        ("gen_ai.usage.output_tokens", "llm.token_count.completion"): usage.output_tokens,
    }
    for names, count in counts.items():
        if count is not None:
            attributes |= dict.fromkeys(names, count)
    if usage.input_tokens is not None and usage.output_tokens is not None:
        attributes["llm.token_count.total"] = usage.input_tokens + usage.output_tokens
    if usage.cost_usd is not None:
        attributes["app.cost_usd"] = usage.cost_usd
    return attributes


def provider(git_sha: str, processor: SpanProcessor) -> TracerProvider:
    """A provider sending every span to `processor`, on a resource naming the commit and schema.

    Every span is kept whatever OTEL_TRACES_SAMPLER says: which traces to keep is the Collector's
    decision, made once a trace has ended and whether it failed is known.
    """
    resource = Resource.create(
        {
            "service.name": SERVICE,
            "service.version": git_sha,
            "telemetry.genai_schema_ref": SCHEMA_REF,
        }
    )
    tracing = TracerProvider(sampler=ALWAYS_ON, resource=resource)
    tracing.add_span_processor(processor)
    return tracing


def install(git_sha: str) -> None:
    """Make this process's provider one that exports in batches over OTLP/HTTP.

    The endpoint and headers come from OTEL_EXPORTER_OTLP_*, and default to the local Collector. The
    timeout does not: the exporter's retries within it cover a Collector briefly out of reach, and a
    longer one would only hold up shutdown.
    """
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    tracing = provider(git_sha, BatchSpanProcessor(OTLPSpanExporter(timeout=EXPORT_TIMEOUT_S)))
    trace.set_tracer_provider(tracing)
    if trace.get_tracer_provider() is not tracing:
        tracing.shutdown()
        raise RuntimeError(
            "a tracer provider was set before this one, so no span would be exported;"
            " OTEL_PYTHON_TRACER_PROVIDER sets one when a tracer is first asked for"
        )
