"""The HTTP API: health, meta and cited chat over the served hybrid pipeline.

Every response that is not a 2xx is one error envelope, and no failure is ever served as an answer.
A provider's rate limit and spend limit keep their meaning; any other failure of the generator, the
judge or their provider is an upstream error.
"""

import logging
import math
import re
import time
import traceback
import unicodedata
import urllib.error
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import psycopg
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from opentelemetry import trace
from psycopg.rows import tuple_row
from starlette.exceptions import HTTPException

from app import schemas
from app.citations import Citation
from app.generation import (
    MAX_OUTPUT_TOKENS,
    Generation,
    GenerationFailed,
    GenerationTruncated,
    ProviderError,
)
from app.retrieval import Hit, Ranking, prompt_chunks
from app.verification import JudgeFailed, JudgeTruncated, Verification
from ingest.build_index import PROMPT_CHUNKS

PIPELINE = "hybrid"
# A turn generates once and nothing calls the model again on what it said: one step.
MAX_STEPS = 1
# As the Hugging Face Hub gave them on 2026-10-16, keyed by the id each model is served under.
LICENSES = {
    "openai/gpt-oss-120b": "Apache-2.0",
    "qwen/qwen3.8-27b": "Apache-2.0",
    "Qwen/Qwen3-Embedding-0.6B": "Apache-2.0",
}
MARKER = re.compile(r"\[c[0-9]+\]")
SPEND_LIMIT = re.compile(r'"code"\s*:\s*"blocked_api_access"')
# A delay in seconds, at most nine digits of them, so that no length of digits overflows a float.
SECONDS = re.compile(r"[0-9]{1,9}(\.[0-9]+)?")
# FastAPI's own spans sit outside the service's span tree, and its logs record request input,
# which is captured only by choice; all of it stays off until telemetry is set up.
NO_TELEMETRY = {"tracing": False, "metrics": False, "logs": False}
WAIT = {
    "description": "Seconds to wait, when the provider gave them",
    "schema": {"type": "integer"},
}
DOCUMENTED = {
    400: {"description": "invalid_request: the body is not one the request schema allows"},
    429: {
        "description": "rate_limited: the model provider is rate limiting the service",
        "headers": {"Retry-After": WAIT},
    },
    500: {"description": "internal: the service failed"},
    502: {"description": "upstream_error: the generator, the judge or their provider failed"},
    503: {
        "description": "budget_exhausted: the model spend limit is reached, which is not an outage"
    },
}
TRACER = trace.get_tracer(__name__)
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """What the service reports about itself and its corpus, and the origins that may call it."""

    git_sha: str
    corpus: str
    attribution: str
    page_url: Callable[[str, str], str]
    generator: str
    judge: str
    embedding: str
    origins: Sequence[str]


@dataclass(frozen=True)
class Index:
    """The served index's version, None unless every chunk carries the same one, and its size."""

    version: str | None
    documents: int
    chunks: int


@dataclass(frozen=True)
class Stages:
    """The pipeline's stages, each replaceable; the database's take the request's connection."""

    connect: Callable[[], psycopg.Connection]
    retrieve: Callable[[psycopg.Connection, str], Ranking]
    titles: Callable[[psycopg.Connection, Collection[str]], Mapping[str, str]]
    index: Callable[[psycopg.Connection], Index]
    generate: Callable[[str, Sequence[Hit]], Generation]
    verify: Callable[[Generation], Verification]
    clock: Callable[[], float] = time.perf_counter


class Unservable(Exception):
    """The request cannot be served from what the database holds, or how it was reached."""


class MarkedAnswer(Exception):
    """The generator's answer already holds marker syntax, which would read as a citation."""


UPSTREAM = {
    GenerationFailed: "the generator gave no valid answer",
    GenerationTruncated: "the generator's answer was cut short at its token limit",
    JudgeFailed: "the citation judge gave no valid verdict",
    JudgeTruncated: "the citation judge's verdict was cut short at its token limit",
    MarkedAnswer: "the generator's answer held citation marker syntax",
}


@contextmanager
def opened(connect: Callable[[], psycopg.Connection]) -> Iterator[psycopg.Connection]:
    """A connection for one request, closed after it, refused unless autocommit with tuple rows.

    On any other connection a read outside retrieval's own transaction would begin one that nothing
    ends, holding its lock on chunks for as long as the connection lived.
    """
    conn = connect()
    try:
        if not conn.autocommit or conn.row_factory is not tuple_row:
            raise Unservable("the connection is not in autocommit mode with tuple rows")
        yield conn
    finally:
        conn.close()


def served(versions: Collection[str | None]) -> str:
    """The one index version in `versions`, refused if they hold none, several or a missing one."""
    if len(versions) != 1 or None in versions:
        raise Unservable(f"the index is not built under one version: {sorted(map(str, versions))}")
    return next(iter(versions))


def retry_after(error: ProviderError) -> int | None:
    """The whole seconds the provider asked to wait, or None if it gave no delay in seconds."""
    cause = error.__cause__
    headers = cause.headers if isinstance(cause, urllib.error.HTTPError) else {}
    value = (headers.get("Retry-After") or "").strip()
    return math.ceil(float(value)) if SECONDS.fullmatch(value) else None


def invalid(error: RequestValidationError) -> str:
    """Each problem with the request once, named by the schema's field and never by what was sent.

    A key the schema does not name is "unknown field", so the message is bounded by the schema.
    """
    problems = {}
    for problem in error.errors():
        field = next((part for part in problem["loc"][1:] if isinstance(part, str)), "body")
        named = field if field == "body" or field in schemas.ChatRequest.model_fields else None
        problems.setdefault(named or "unknown field", problem["msg"])
    return "; ".join(f"{field}: {message}" for field, message in problems.items())


def answered(error: Exception) -> tuple[int, schemas.Code, str, Mapping[str, str] | None]:
    """The status, code, message and headers that a request raising `error` is answered with.

    The message is the service's own, never the error's text, which can hold a provider's reply.
    """
    if isinstance(error, RequestValidationError):
        return 400, "invalid_request", invalid(error), {}
    if isinstance(error, HTTPException):
        # The framework's own refusal, such as a body it could not read: its status stands.
        code = "invalid_request" if error.status_code < 500 else "internal"
        return error.status_code, code, str(error.detail), error.headers
    if isinstance(error, ProviderError):
        if error.status == 429:
            wait = retry_after(error)
            headers = {} if wait is None else {"Retry-After": str(wait)}
            return 429, "rate_limited", "the model provider is rate limiting the service", headers
        if error.status == 400 and SPEND_LIMIT.search(str(error)):
            return 503, "budget_exhausted", "the model provider's spend limit is reached", {}
        return 502, "upstream_error", "the model provider failed", {}
    for kind, message in UPSTREAM.items():
        if isinstance(error, kind):
            return 502, "upstream_error", message, {}
    return 500, "internal", "the service failed", {}


def enveloped(
    status: int,
    code: schemas.Code,
    message: str,
    headers: Mapping[str, str] | None,
    request_id: str,
) -> JSONResponse:
    """The envelope for a failed request."""
    error = schemas.Error(code=code, message=message, request_id=request_id)
    return JSONResponse(schemas.Envelope(error=error).model_dump(), status, headers)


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


def failed(error: Exception) -> JSONResponse:
    """The envelope for `error`; a failure not the client's is logged by type, code and frames.

    The frames name each file, line and function, but no message or argument is logged, since a
    provider's reply or the model's output can quote the query, and content is captured by choice.
    """
    status, code, message, headers = answered(error)
    request_id = uuid.uuid4().hex
    if code != "invalid_request":
        failure = type(error).__qualname__
        LOG.error(
            "request %s answered %s %s %s\n%s", request_id, status, code, failure, located(error)
        )
    return enveloped(status, code, message, headers, request_id)


class Enveloped(APIRoute):
    """A route that answers every exception escaping it, invalid input included, as an envelope."""

    def get_route_handler(self) -> Callable[[Request], Any]:
        handle = super().get_route_handler()

        async def answer(request: Request) -> Response:
            try:
                return await handle(request)
            except Exception as error:
                return failed(error)

        return answer


def unrouted(request: Request, error: HTTPException) -> JSONResponse:
    """The envelope for a path or method that no route serves."""
    return failed(error)


def documented(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """The schema's entries for the envelope at each of `statuses`."""
    return {status: {"model": schemas.Envelope, **DOCUMENTED[status]} for status in statuses}


def contract(app: FastAPI) -> dict[str, Any]:
    """The app's generated OpenAPI schema less FastAPI's 422 body, which no response uses."""
    if app.openapi_schema is None:
        schema = FastAPI.openapi(app)
        for operation in (op for path in schema["paths"].values() for op in path.values()):
            operation["responses"].pop("422", None)
        for unused in ("HTTPValidationError", "ValidationError"):
            schema["components"]["schemas"].pop(unused, None)
    return app.openapi_schema


def licensed(model_id: str) -> schemas.Model:
    """`model_id` with the licence on record for it, None when there is none."""
    return schemas.Model(id=model_id, license=LICENSES.get(model_id))


def marked(answer: str, ends: Sequence[int]) -> str:
    """`answer` with a marker after each of `ends`, in ascending order, numbered from c1."""
    parts, at = [], 0
    for n, end in enumerate(ends, 1):
        parts += [answer[at:end], f"[c{n}]"]
        at = end
    return "".join(parts) + answer[at:]


def cited(
    marker: str,
    citation: Citation[Hit],
    supported: bool,
    titles: Mapping[str, str],
    settings: Settings,
) -> schemas.Citation:
    """`citation` as the response gives it, under `marker`."""
    hit = citation.source
    title = titles[hit.source_doc_id]
    return schemas.Citation(
        marker=marker,
        chunk_id=str(hit.chunk_id),
        source_doc_id=hit.source_doc_id,
        page_title=title,
        url=settings.page_url(hit.source_doc_id, title),
        snippet=hit.text,
        score=hit.score,
        supported=supported,
    )


def turn(request: schemas.ChatRequest, settings: Settings, stages: Stages) -> schemas.ChatResponse:
    """One cited answer: retrieve, cut to the prompt, generate, refuse forged markers, verify."""
    started = stages.clock()
    kind = {"openinference.span.kind": "CHAIN"}
    with TRACER.start_as_current_span("chat.turn", attributes=kind) as span:
        with opened(stages.connect) as conn:
            fused = stages.retrieve(conn, request.query)
            index_version = served({hit.index_version for hit in fused})
            chunks = prompt_chunks(fused, request.top_k or PROMPT_CHUNKS)
            titles = stages.titles(conn, {hit.source_doc_id for hit in chunks})
        if untitled := {hit.source_doc_id for hit in chunks} - titles.keys():
            raise Unservable(f"no title for the pages {sorted(untitled)}")
        generation = stages.generate(request.query, chunks)
        if MARKER.search(unicodedata.normalize("NFKC", generation.answer)):
            raise MarkedAnswer("the answer holds citation marker syntax")
        verification = stages.verify(generation)
        # A span that is not recording, as a sampled-out one is, names a trace no backend holds.
        trace_id = format(span.get_span_context().trace_id, "032x") if span.is_recording() else None
    # Markers are numbered as the answer is read, which is in the order the claims end.
    ordered = sorted(
        zip(generation.bound.citations, verification.supported, strict=True),
        key=lambda judged: (judged[0].end, judged[0].start),
    )
    spent = generation.usage + verification.usage
    return schemas.ChatResponse(
        answer=marked(generation.answer, [citation.end for citation, _ in ordered]),
        citations=[
            cited(f"c{n}", citation, supported, titles, settings)
            for n, (citation, supported) in enumerate(ordered, 1)
        ],
        citation_supported_ratio=verification.ratio,
        trace_id=trace_id,
        model=generation.model,
        index_version=index_version,
        usage=schemas.Usage.model_validate(spent, from_attributes=True),
        latency_ms=round((stages.clock() - started) * 1000),
    )


def create_app(settings: Settings, stages: Stages) -> FastAPI:
    """The API over `stages`, reporting `settings`; it refuses a wildcard origin, or none."""
    if not settings.origins or "*" in settings.origins:
        raise ValueError("CORS needs every origin that may call the API listed, and no wildcard")
    # A redirect to the slashless path would be a non-2xx without the envelope.
    app = FastAPI(
        title="service",
        version="1",
        docs_url=None,
        redoc_url=None,
        redirect_slashes=False,
        telemetry=NO_TELEMETRY,
    )
    app.router.route_class = Enveloped
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After"],
    )
    app.add_exception_handler(HTTPException, unrouted)

    @app.get("/v1/health", responses=documented(500))
    def health() -> schemas.Health:
        with opened(stages.connect) as conn:
            index = stages.index(conn)
        return schemas.Health(
            status="ok",
            git_sha=settings.git_sha,
            index_version=served({index.version}),
            generator_model=settings.generator,
            embedding_model=settings.embedding,
            reranker_model=None,
            corpus=settings.corpus,
            doc_count=index.documents,
            chunk_count=index.chunks,
        )

    # Nothing meta reports changes while the app runs, so it is built once.
    about = schemas.Meta(
        models=schemas.Models(
            generator=licensed(settings.generator),
            judge=licensed(settings.judge),
            embedding=licensed(settings.embedding),
        ),
        corpus=settings.corpus,
        attribution=settings.attribution,
        pipeline=PIPELINE,
        # No rate limiter exists, so no hourly limit is claimed.
        limits=schemas.Limits(
            max_turns_per_hour=None, max_output_tokens=MAX_OUTPUT_TOKENS, max_steps=MAX_STEPS
        ),
        public_mode="read_only",
    )

    @app.get("/v1/meta", responses=documented(500))
    async def meta() -> schemas.Meta:
        return about

    @app.post("/v1/chat", responses=documented(400, 429, 500, 502, 503))
    def chat(request: schemas.ChatRequest) -> schemas.ChatResponse:
        return turn(request, settings, stages)

    app.openapi = partial(contract, app)
    return app
