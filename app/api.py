"""The HTTP API: health, meta and cited chat over the served pipeline, `full`.

Every response that is not a 2xx is one error envelope, and no failure is ever served as an answer.
A provider's rate limit and spend limit keep their meaning; any other failure of generation, the
judge or their provider is an upstream error, while the rewrite's falls back to the query alone.
"""

import json
import logging
import math
import os
import re
import subprocess
import threading
import time
import unicodedata
import urllib.error
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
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
from starlette.exceptions import HTTPException

from app import db, schemas, telemetry
from app.citations import Citation
from app.db import Index
from app.generation import (
    MAX_OUTPUT_TOKENS,
    SPEND_LIMIT,
    Generation,
    GenerationFailed,
    GenerationTruncated,
    OpenAICompatible,
    Provider,
    ProviderError,
    Usage,
    generate,
)
from app.retrieval import (
    Corpus,
    CorpusCache,
    Hit,
    Reranker,
    Retrieval,
    Scorer,
    Unservable,
    opened,
    prompt_chunks,
    retrieve,
)
from app.rewrite import Rewrite, rewrite
from app.verification import JudgeFailed, JudgeTruncated, Verdict, Verification, verify
from ingest.build_index import PROMPT_CHUNKS, versions
from ingest.embed import floor

PIPELINE = "full"
ROUTE = "/v1/chat"
MAX_STEPS = 1
LICENSES = {
    "openai/gpt-oss-120b": "Apache-2.0",
    "qwen/qwen3.8-27b": "Apache-2.0",
    "Qwen/Qwen3-Embedding-0.6B": "Apache-2.0",
    "Qwen/Qwen3-Reranker-0.6B": "Apache-2.0",
}
MARKER = re.compile(r"\[c[0-9]+\]")
ORIGIN = re.compile(r"(?P<scheme>https?)://[a-z0-9-]+(\.[a-z0-9-]+)*(:(?P<port>[0-9]{1,5}))?")
DEFAULT_PORTS = {"http": "80", "https": "443"}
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
    """A hosted embedder, which retrieval embeds queries with and whose names imply a version."""

    provider: str
    dimensions: int

    def queries(self, texts: Sequence[str]) -> tuple[np.ndarray, int | None]: ...

    def document(self, text: str) -> tuple[np.ndarray, int | None]: ...


class Serves(Named, Protocol):
    """A provider of one model, which generation and judging call with a request body."""

    def __call__(self, body: dict[str, Any]) -> Any: ...


@dataclass(frozen=True)
class Stages:
    """The pipeline's stages, each replaceable, and the objects that run its models.

    A turn hands each model's stage its object, and health and meta name each model by that same
    object, so what they report is what runs. Retrieval opens its own connection, the others use
    `connect`. `index_version` is the one the embedder implies, the only one a ranking may carry.
    """

    connect: Callable[[], psycopg.Connection]
    rewrite: Callable[[str, Serves], Rewrite]
    retrieve: Callable[[str, Sequence[str], Embeds, Scorer], Retrieval]
    index: Callable[[psycopg.Connection], Index]
    generate: Callable[[str, Sequence[Hit], Provider], Generation]
    verify: Callable[[Generation, Provider], Verification]
    embedder: Embeds
    scorer: Scorer
    generator: Serves
    judge: Serves
    index_version: str
    clock: Callable[[], float] = time.perf_counter


class Unverified(RuntimeError):
    """The probe's call never completed, so the embedder is unchecked rather than found wrong."""


class MarkedAnswer(Exception):
    """The generator's answer already holds marker syntax, which would read as a citation."""


UPSTREAM = {
    GenerationFailed: "the generator gave no valid answer",
    GenerationTruncated: "the generator's answer was cut short at its token limit",
    JudgeFailed: "the citation judge gave no valid verdict",
    JudgeTruncated: "the citation judge's verdict was cut short at its token limit",
    MarkedAnswer: "the generator's answer held citation marker syntax",
}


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
    """The real stages over DATABASE_URL, with the models LLM_*, JUDGE_MODEL and RERANKER_* name.

    `load` builds the embedder last, so a missing variable fails before the embedder is built.
    """
    generator, judge = OpenAICompatible.from_env(), OpenAICompatible.from_env("JUDGE_MODEL")
    scorer = Reranker.from_env()
    db.url()
    cache, lock = CorpusCache(), threading.Lock()

    def statistics(conn: psycopg.Connection) -> Corpus:
        with lock:
            return cache(conn)

    hosted = load()
    return Stages(
        connect=db.connect,
        rewrite=rewrite,
        retrieve=lambda query, sub_queries, embedder, scorer: retrieve(
            query,
            sub_queries=sub_queries,
            connect=db.connect,
            embedder=embedder,
            scorer=scorer,
            statistics=statistics,
        ),
        index=db.IndexCache(),
        generate=generate,
        verify=verify,
        embedder=hosted,
        scorer=scorer,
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
    verdict: Verdict,
    settings: Settings,
) -> schemas.Citation:
    """`citation` as the response gives it, under `marker`."""
    hit = citation.source
    return schemas.Citation(
        marker=marker,
        chunk_id=str(hit.chunk_id),
        source_doc_id=hit.source_doc_id,
        page_title=hit.title,
        url=settings.page_url(hit.source_doc_id, hit.title),
        snippet=hit.text,
        score=hit.score,
        supported=verdict.supported,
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
    """One cited answer: rewrite, retrieve, cut to the prompt, generate, refuse markers, verify."""
    started = stages.clock()
    captured = telemetry.capturing()
    with telemetry.span(TRACER, "chat.turn", "CHAIN", workflow(request, captured)) as span:
        rewritten = stages.rewrite(request.query, stages.generator)
        retrieved = stages.retrieve(
            request.query, rewritten.sub_queries, stages.embedder, stages.scorer
        )
        ranking = retrieved.ranking
        carried = {hit.index_version for hit in ranking}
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
        chunks = prompt_chunks(ranking, request.top_k or PROMPT_CHUNKS)
        if untitled := {hit.source_doc_id for hit in chunks if hit.title is None}:
            raise Unservable(f"no title for the pages {sorted(untitled)}")
        generation = stages.generate(request.query, chunks, stages.generator)
        if MARKER.search(unicodedata.normalize("NFKC", generation.answer)):
            raise MarkedAnswer("the answer holds citation marker syntax")
        verification = stages.verify(generation, stages.judge)
        ordered = sorted(
            zip(generation.bound.citations, verification.verdicts, strict=True),
            key=lambda judged: (judged[0].end, judged[0].start),
        )
        answer = marked(generation.answer, [citation.end for citation, _ in ordered])
        if captured:
            span.set_attribute("output.value", answer)
        trace_id = format(span.get_span_context().trace_id, "032x") if span.is_recording() else None
    # Tokens count the language-model calls alone, the rewrite among them, and the cost adds
    # retrieval's calls to theirs.
    spent = (
        rewritten.usage + Usage(cost_usd=retrieved.cost_usd) + generation.usage + verification.usage
    )
    return schemas.ChatResponse(
        answer=answer,
        citations=[
            cited(f"c{n}", citation, verdict, settings)
            for n, (citation, verdict) in enumerate(ordered, 1)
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
            reranker_model=stages.scorer.model,
            corpus=settings.corpus,
            doc_count=index.documents,
            chunk_count=index.chunks,
        )

    about = schemas.Meta(
        models=schemas.Models(
            generator=licensed(stages.generator.model),
            judge=licensed(stages.judge.model),
            embedding=licensed(stages.embedder.model),
            reranker=licensed(stages.scorer.model),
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
    completes refuses the start, as unverified. A reply with no token count is no failed call.
    """
    for wait in (*PROBE_WAITS_S, None):
        try:
            vector, tokens = embedder.document(text)
            break
        except Exception as error:
            if wait is None:
                raise Unverified(
                    f"the embedder could not be probed in {len(PROBE_WAITS_S) + 1} attempts, so it"
                    f" is unverified, not found wrong; the last failed with {cause(error)}"
                ) from error
        pause(wait)
    fresh, kept = vector.astype(np.float64), np.array(json.loads(stored), np.float64)
    cosine = float(fresh @ kept / (np.linalg.norm(fresh) * np.linalg.norm(kept)))
    # NaN compares false either way, so only "at or above the floor" refuses it.
    if not cosine >= least:
        raise RuntimeError(
            f"the embedder gives the lowest-id chunk a cosine of {cosine:.6f} with its stored"
            f" vector, below the probe's floor of {least}"
        )
    if tokens is None:
        # The vector passed, so only the cost is unknown, which a turn already reports as null:
        # the start goes on, and the log says why turns may report no cost.
        LOG.warning(
            "the embedder gave the startup probe no token count; its cosine of %.6f is at or above"
            " the floor of %s, so the service starts, but a turn whose embedding goes uncounted"
            " reports cost_usd as null",
            cosine,
            least,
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
