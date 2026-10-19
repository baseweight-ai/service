"""The HTTP API: health, meta and cited chat over the served hybrid pipeline.

Every response that is not a 2xx is one error envelope, and no failure is ever served as an answer.
A provider's rate limit and spend limit keep their meaning; any other failure of the generator, the
judge or their provider is an upstream error.
"""

import json
import logging
import math
import os
import re
import subprocess
import threading
import time
import tomllib
import unicodedata
import urllib.error
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import psycopg
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from opentelemetry import trace
from psycopg.rows import tuple_row
from starlette.exceptions import HTTPException

from app import db, schemas, telemetry
from app.citations import Citation
from app.db import Index
from app.generation import (
    MAX_OUTPUT_TOKENS,
    Generation,
    GenerationFailed,
    GenerationTruncated,
    OpenAICompatible,
    Provider,
    ProviderError,
    generate,
)
from app.retrieval import Corpus, CorpusCache, Hit, Ranking, hybrid, prompt_chunks
from app.verification import JudgeFailed, JudgeTruncated, Verification, verify
from ingest.build_index import PROMPT_CHUNKS, versions

PIPELINE = "hybrid"
ROUTE = "/v1/chat"
MAX_STEPS = 1
LICENSES = {
    "openai/gpt-oss-120b": "Apache-2.0",
    "qwen/qwen3.8-27b": "Apache-2.0",
    "Qwen/Qwen3-Embedding-0.6B": "Apache-2.0",
}
MARKER = re.compile(r"\[c[0-9]+\]")
ORIGIN = re.compile(r"(?P<scheme>https?)://[a-z0-9-]+(\.[a-z0-9-]+)*(:(?P<port>[0-9]{1,5}))?")
DEFAULT_PORTS = {"http": "80", "https": "443"}
SPEND_LIMIT = re.compile(r'"code"\s*:\s*"blocked_api_access"')
SECONDS = re.compile(r"[0-9]{1,9}(\.[0-9]+)?")
PROBE = "SELECT text, embedding::text FROM chunks ORDER BY id LIMIT 1"
FLOORS = Path(__file__).parent / "probe.toml"
# Seconds to wait before each further attempt at the probe's call: five attempts across 30 s of
# waiting, longer than the one burst of failed calls measured, in which every call failed for
# about 21 s, while a lone failure is retried after 2 s.
PROBE_WAITS_S = (2.0, 4.0, 8.0, 16.0)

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
    """The commit the service runs, what it says of its corpus, and the origins that may call it."""

    git_sha: str
    corpus: str
    attribution: str
    page_url: Callable[[str, str], str]
    origins: Sequence[str]

    def __post_init__(self) -> None:
        if not self.origins or "*" in self.origins:
            raise ValueError(
                "CORS needs every origin that may call the API listed, and no wildcard"
            )
        if malformed := [origin for origin in self.origins if not sent(origin)]:
            raise ValueError(
                f"each CORS origin must be scheme://host with no default port and no path, in"
                f" lowercase as a browser sends it: {malformed}"
            )


def sent(origin: str) -> bool:
    """Whether `origin` is written as a browser sends one, the only form CORS can match."""
    match = ORIGIN.fullmatch(origin)
    return match is not None and match["port"] != DEFAULT_PORTS[match["scheme"]]


class Named(Protocol):
    """Whatever runs a model, named by the id of the model it runs."""

    model: str


class Embeds(Named, Protocol):
    """A hosted embedder, which retrieval embeds the query with and whose names imply a version."""

    provider: str
    dimensions: int

    def query(self, text: str) -> np.ndarray: ...

    def documents(self, texts: Sequence[str]) -> Iterator[tuple[list[int], np.ndarray]]: ...


class Serves(Named, Protocol):
    """A provider of one model, which generation and judging call with a request body."""

    def __call__(self, body: dict[str, Any]) -> Any: ...


@dataclass(frozen=True)
class Stages:
    """The pipeline's stages, each replaceable, and the objects that run its models.

    A turn hands each model's stage its object, and health and meta name each model by that same
    object, so what they report is what runs. The database's stages take the request's connection.
    `index_version` is the one the embedder implies, the only one a turn's ranking may carry.
    """

    connect: Callable[[], psycopg.Connection]
    retrieve: Callable[[psycopg.Connection, str, Embeds], Ranking]
    titles: Callable[[psycopg.Connection, Collection[str]], Mapping[str, str]]
    index: Callable[[psycopg.Connection], Index]
    generate: Callable[[str, Sequence[Hit], Provider], Generation]
    verify: Callable[[Generation, Provider], Verification]
    embedder: Embeds
    generator: Serves
    judge: Serves
    index_version: str
    clock: Callable[[], float] = time.perf_counter


class Unverified(RuntimeError):
    """The probe's call never completed, so the embedder is unchecked rather than found wrong."""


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


def revision(root: Path = Path(__file__).parent) -> str:
    """The commit checked out in the repository holding `root`, `-dirty` if its work tree differs.

    Any file in the whole work tree counts, untracked ones too, since the process may be running
    it. Without git, or with a repository git refuses, the service does not start, and says why.
    """

    def git(*args: str) -> str:
        run = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"git {' '.join(args)} failed: {run.stderr.strip()}")
        return run.stdout

    sha = git("rev-parse", "HEAD").strip()
    return f"{sha}-dirty" if git("status", "--porcelain", "--untracked-files=normal") else sha


def configured(
    corpus: str, attribution: str, page_url: Callable[[str, str], str], git_sha: str
) -> Settings:
    """Settings naming the commit `git_sha` and the origins listed in CORS_ORIGINS."""
    listed = os.environ.get("CORS_ORIGINS", "").split(",")
    origins = [origin for origin in map(str.strip, listed) if origin]
    return Settings(git_sha, corpus, attribution, page_url, origins)


def live(load: Callable[[], Embeds]) -> Stages:
    """The real stages over DATABASE_URL, with the generator and judge LLM_* and JUDGE_MODEL name.

    `load` builds the embedder last, so a missing variable fails before the embedder is built.
    """
    generator, judge = OpenAICompatible.from_env(), OpenAICompatible.from_env("JUDGE_MODEL")
    db.url()
    cache, lock = CorpusCache(), threading.Lock()

    def statistics(conn: psycopg.Connection) -> Corpus:
        with lock:
            return cache(conn)

    hosted = load()
    return Stages(
        connect=db.connect,
        retrieve=lambda conn, query, embedder: hybrid(
            query, conn=conn, embedder=embedder, statistics=statistics
        ),
        titles=db.titles,
        index=db.IndexCache(),
        generate=generate,
        verify=verify,
        embedder=hosted,
        generator=generator,
        judge=judge,
        index_version=versions(hosted)[1],
    )


def served(carried: Collection[str | None]) -> str:
    """The one index version in `carried`, refused if they hold none, several or a missing one."""
    if len(carried) != 1 or None in carried:
        raise Unservable(f"the index is not built under one version: {sorted(map(str, carried))}")
    return next(iter(carried))


def matched(carried: Collection[str | None], implied: str) -> str:
    """The one index version in `carried`, refused unless it is the one the embedder `implied`.

    A query embedded by one implementation and searched against vectors from another fails
    without an error, so only the versions can tell them apart, and a refusal names both sides.
    """
    if len(carried) != 1 or None in carried or next(iter(carried)) != implied:
        raise Unservable(
            f"the index carries versions {sorted(map(str, carried))}, but the embedder implies"
            f" {implied}"
        )
    return implied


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


def failed(error: Exception) -> JSONResponse:
    """The envelope for `error`; a failure not the client's is logged by type, code and frames.

    The frames name each file, line and function, but no message or argument is logged, since a
    provider's reply or the model's output can quote the query; the turn's span records the same.
    """
    status, code, message, headers = answered(error)
    request_id = uuid.uuid4().hex
    if code != "invalid_request":
        failure = type(error).__qualname__
        LOG.error(
            "request %s answered %s %s %s\n%s",
            request_id,
            status,
            code,
            failure,
            telemetry.located(error),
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


def workflow(request: schemas.ChatRequest, captured: bool) -> dict[str, str]:
    """The turn's attributes as it opens: pipeline, route, any session, and any captured query."""
    attributes = {
        "gen_ai.operation.name": "invoke_workflow",
        "gen_ai.workflow.name": PIPELINE,
        "app.route": ROUTE,
    }
    if request.session_id is not None:
        attributes |= dict.fromkeys(("session.id", "gen_ai.conversation.id"), request.session_id)
    if captured:
        attributes["input.value"] = request.query
    return attributes


def turn(request: schemas.ChatRequest, settings: Settings, stages: Stages) -> schemas.ChatResponse:
    """One cited answer: retrieve, cut to the prompt, generate, refuse forged markers, verify."""
    started = stages.clock()
    captured = telemetry.capturing()
    with telemetry.span(TRACER, "chat.turn", "CHAIN", workflow(request, captured)) as span:
        with opened(stages.connect) as conn:
            fused = stages.retrieve(conn, request.query, stages.embedder)
            carried = {hit.index_version for hit in fused}
            try:
                index_version = matched(carried, stages.index_version)
            except Unservable:
                # A span holds no message, so the versions an operator needs go on it themselves.
                span.set_attributes(
                    {
                        "rag.index.carried_versions": sorted(map(str, carried)),
                        "rag.index.implied_version": stages.index_version,
                    }
                )
                raise
            chunks = prompt_chunks(fused, request.top_k or PROMPT_CHUNKS)
            titles = stages.titles(conn, {hit.source_doc_id for hit in chunks})
        if untitled := {hit.source_doc_id for hit in chunks} - titles.keys():
            raise Unservable(f"no title for the pages {sorted(untitled)}")
        generation = stages.generate(request.query, chunks, stages.generator)
        if MARKER.search(unicodedata.normalize("NFKC", generation.answer)):
            raise MarkedAnswer("the answer holds citation marker syntax")
        verification = stages.verify(generation, stages.judge)
        ordered = sorted(
            zip(generation.bound.citations, verification.supported, strict=True),
            key=lambda judged: (judged[0].end, judged[0].start),
        )
        answer = marked(generation.answer, [citation.end for citation, _ in ordered])
        if captured:
            span.set_attribute("output.value", answer)
        trace_id = format(span.get_span_context().trace_id, "032x") if span.is_recording() else None
    spent = generation.usage + verification.usage
    return schemas.ChatResponse(
        answer=answer,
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
    """The API over `stages`, reporting `settings`."""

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
            generator_model=stages.generator.model,
            embedding_model=stages.embedder.model,
            reranker_model=None,
            corpus=settings.corpus,
            doc_count=index.documents,
            chunk_count=index.chunks,
        )

    about = schemas.Meta(
        models=schemas.Models(
            generator=licensed(stages.generator.model),
            judge=licensed(stages.judge.model),
            embedding=licensed(stages.embedder.model),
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

    @app.post(ROUTE, responses=documented(400, 429, 500, 502, 503))
    def chat(request: schemas.ChatRequest) -> schemas.ChatResponse:
        return turn(request, settings, stages)

    app.openapi = partial(contract, app)
    return app


def floor(provider: str, model: str, floors: Path = FLOORS) -> float:
    """The probe's floor for `model` at `provider`, refused unless `floors` holds one in [0, 1]."""
    least = tomllib.loads(floors.read_text(encoding="utf-8")).get(provider, {}).get(model)
    if not isinstance(least, float) or not 0 <= least <= 1:
        raise RuntimeError(f"{floors} holds no probe floor in [0, 1] for {model} at {provider}")
    return least


def lowest(conn: psycopg.Connection) -> tuple[str, str | None]:
    """The lowest-id chunk's text, and its stored vector as pgvector writes it, if it has one."""
    return conn.execute(PROBE).fetchone() or ("", None)


def cause(error: BaseException) -> str:
    """`error`'s type, with the status or refusal it carries, and none of its text."""
    carried = {name: getattr(error, name, None) for name in ("status", "refusal")}
    named = [f"{name} {value}" for name, value in carried.items() if value is not None]
    return ", ".join([type(error).__qualname__, *named])


def probed(
    embedder: Embeds, text: str, stored: str, least: float, pause: Callable[[float], None]
) -> float:
    """The cosine of `text` embedded now with its `stored` vector, refused below `least`.

    A cosine below the floor is the finding the probe exists for, and refuses at once. A failed
    call finds nothing, so it is made again after each of PROBE_WAITS_S, and only one that never
    completes refuses the start, as unverified.
    """
    for wait in (*PROBE_WAITS_S, None):
        try:
            [(_, vectors)] = embedder.documents([text])
            break
        except Exception as error:
            if wait is None:
                raise Unverified(
                    f"the embedder could not be probed in {len(PROBE_WAITS_S) + 1} attempts, so it"
                    f" is unverified, not found wrong; the last failed with {cause(error)}"
                ) from error
        pause(wait)
    fresh, kept = vectors[0].astype(np.float64), np.array(json.loads(stored), np.float64)
    cosine = float(fresh @ kept / (np.linalg.norm(fresh) * np.linalg.norm(kept)))
    # NaN compares false either way, so only "at or above the floor" refuses it.
    if not cosine >= least:
        raise RuntimeError(
            f"the embedder gives the lowest-id chunk a cosine of {cosine:.6f} with its stored"
            f" vector, below the probe's floor of {least}"
        )
    return cosine


def ready(
    stages: Stages, floors: Path = FLOORS, pause: Callable[[float], None] = time.sleep
) -> float:
    """The probe's cosine, once the index carries the version the embedder implies and it passes.

    Started over a version mismatch, every turn would fail while health answered ok; started over
    a changed implementation behind the same model id, which changes no version, every turn would
    be ranked against another's vectors. The connection closes before the probe's calls begin.
    """
    least = floor(stages.embedder.provider, stages.embedder.model, floors)
    with opened(stages.connect) as conn:
        matched({stages.index(conn).version}, stages.index_version)
        text, stored = lowest(conn)
    if stored is None:
        raise RuntimeError("the lowest-id chunk has no stored vector to probe the embedder with")
    return probed(stages.embedder, text, stored, least, pause)


def launched(
    corpus: str, attribution: str, page_url: Callable[[str, str], str], load: Callable[[], Embeds]
) -> FastAPI:
    """The API a running process serves: its commit read, its spans exported, its stages checked."""
    git_sha = revision()
    telemetry.install(git_sha)
    settings = configured(corpus, attribution, page_url, git_sha)
    stages = live(load)
    ready(stages)
    return create_app(settings, stages)
