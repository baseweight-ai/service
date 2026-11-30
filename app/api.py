import ipaddress
import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol, get_args

import numpy as np
import psycopg
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from opentelemetry import trace
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from app import budget, db, schemas, telemetry
from app.citations import Citation
from app.db import Index
from app.generation import (
    CLOSED_BOOK,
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
from app.middleware.guards import CLOSE, BoundedBody, ListedOrigins
from app.retrieval import (
    MAX_TERMS,
    Corpus,
    CorpusCache,
    Hit,
    Ranking,
    Reranker,
    Retrieval,
    Scorer,
    TooManyTerms,
    Unservable,
    hosted_call,
    hybrid,
    lexical,
    opened,
    prewarmed,
    prompt_chunks,
    retrieve,
)
from app.rewrite import Rewrite, rewrite
from app.verification import JudgeFailed, JudgeTruncated, Verdict, Verification, verify
from ingest.build_index import PROMPT_CHUNKS, versions
from ingest.embed import floor

PIPELINE = "full"
ROUTE = "/v1/chat"
COMPARE = "/v1/compare"
HEALTH = "/v1/health"
CLIENT_HEADER = "X-Real-IP"
CLIENT_PREFIX = 64
MAX_STEPS = 1
# The longest request either route accepts, compact with every character escaped, is 25,574
# bytes; 32 KiB leaves room for whitespace.
BODY_BYTES = 32_768
LICENSES = {
    "openai/gpt-oss-120b": "Apache-2.0",
    "qwen/qwen3.8-27b": "Apache-2.0",
    "Qwen/Qwen3-Embedding-0.6B": "Apache-2.0",
    "Qwen/Qwen3-Reranker-0.6B": "Apache-2.0",
}
ORIGIN = re.compile(
    r"(?P<scheme>https?)://(?P<host>[a-z0-9-]+(\.[a-z0-9-]+)*)(:(?P<port>[0-9]{1,5}))?"
)
COMMIT = re.compile(r"[0-9a-f]{40}(-dirty)?")
DEFAULT_PORTS = {"http": "80", "https": "443"}
PROBE = "SELECT text, embedding::text FROM chunks ORDER BY id LIMIT 1"
FLOORS = Path(__file__).parent / "probe.toml"
# Five attempts across 30 s, longer than the one burst of failed calls measured, about 21 s.
PROBE_WAITS_S = (2.0, 4.0, 8.0, 16.0)
# Neon scales its compute to zero after five idle minutes, and a compute that wakes holds none of
# the corpus in its cache; the time it started tells one compute from the next.
IDLE_S = 300.0
STARTED = "SELECT pg_postmaster_start_time()"

NO_TELEMETRY = {"tracing": False, "metrics": False, "logs": False}
WAIT = {
    "description": "Seconds to wait: always for this client's own limit, for the provider's when"
    " it gave them",
    "schema": {"type": "integer"},
}
DOCUMENTED = {
    400: {"description": "invalid_request: the body is not one the request schema allows"},
    429: {
        "description": "rate_limited: this client's hourly limit is reached, or the model provider"
        " is rate limiting the service",
        "headers": {"Retry-After": WAIT},
    },
    500: {"description": "internal: the service failed"},
    502: {
        "description": "upstream_error: the generator, the judge, the embedder, the reranker or"
        " their provider failed"
    },
    503: {
        "description": "budget_exhausted: the service's daily spend cap or the model provider's"
        " spend limit is reached, which is not an outage"
    },
}
TRACER = trace.get_tracer(__name__)
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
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
        if untrusted := [origin for origin in self.origins if not trustworthy(origin)]:
            raise ValueError(
                "a plain http CORS origin must be a loopback address written as an IP, since"
                f" whoever answers a name, or is on the path to another, can serve it: {untrusted}"
            )


def sent(origin: str) -> bool:
    """Whether `origin` is written as a browser sends one, the only form CORS can match."""
    match = ORIGIN.fullmatch(origin)
    return match is not None and match["port"] != DEFAULT_PORTS[match["scheme"]]


def trustworthy(origin: str) -> bool:
    """Whether only the holder of its certificate, or the browser's own machine, serves `origin`.

    Whoever answers a name, or sits on the path to any other address, can serve plain http there.
    """
    match = ORIGIN.fullmatch(origin)
    if match is None:
        return False
    if match["scheme"] == "https":
        return True
    try:
        return ipaddress.ip_address(match["host"]).is_loopback
    except ValueError:
        return False


class Named(Protocol):
    model: str


class Embeds(Named, Protocol):
    provider: str
    dimensions: int
    query_prompt: str

    def queries(self, texts: Sequence[str]) -> tuple[np.ndarray, int | None]: ...

    def document(self, text: str) -> tuple[np.ndarray, int | None]: ...


class Serves(Named, Protocol):
    def __call__(self, body: dict[str, Any]) -> Any: ...


@dataclass(frozen=True)
class Stages:
    """The pipeline's stages and the objects that run its models.

    Health and meta name each model by the object a turn runs, so what they report is what runs.
    """

    connect: Callable[[], psycopg.Connection]
    rewrite: Callable[[str, Serves], Rewrite]
    # Hands its last argument the candidates before it reranks them.
    retrieve: Callable[
        [str, Sequence[str], Embeds, Scorer, Callable[[Sequence[Hit]], None]], Retrieval
    ]
    lexical: Callable[[str], Retrieval]
    fused: Callable[[str, Embeds], Retrieval]
    index: Callable[[psycopg.Connection], Index]
    # The cache the searches read BM25's corpus statistics from.
    statistics: Callable[[psycopg.Connection], Corpus]
    # Reads every relation a search reads into the database's cache.
    prewarm: Callable[[psycopg.Connection], Any]
    # Hears of each request the proxy forwards, any of which may be the first after a wake.
    woken: Callable[[], None]
    generate: Callable[[str, Sequence[Hit], Provider], Generation]
    closed_book: Callable[[str, Provider], Generation]
    verify: Callable[[Generation, Provider], Verification]
    embedder: Embeds
    scorer: Scorer
    generator: Serves
    judge: Serves
    index_version: str
    clock: Callable[[], float] = time.perf_counter


class Unverified(RuntimeError):
    """The probe's call never completed, so the embedder is unchecked rather than found wrong."""


UPSTREAM = {
    GenerationFailed: "the generator gave no valid answer",
    GenerationTruncated: "the generator's answer was cut short at its token limit",
    JudgeFailed: "the citation judge gave no valid verdict",
    JudgeTruncated: "the citation judge's verdict was cut short at its token limit",
}


def revision(root: Path = Path(__file__).parent) -> str:
    """The commit git reads, or where it reads no checkout, as in the image, GIT_SHA.

    Untracked files make it `-dirty` too, since the process may be running one; the image's
    build reads GIT_SHA from git the same way.
    """

    def git(*args: str) -> str:
        try:
            run = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        except OSError as error:
            raise RuntimeError(f"git could not run: {error}") from None
        if run.returncode:
            raise RuntimeError(f"git {' '.join(args)} failed: {run.stderr.strip()}")
        return run.stdout

    try:
        sha = git("rev-parse", "HEAD").strip()
    except RuntimeError as unread:
        if not (baked := os.environ.get("GIT_SHA", "").strip()):
            raise RuntimeError(f"{unread}, and GIT_SHA is not set") from None
        if not COMMIT.fullmatch(baked):
            raise RuntimeError("GIT_SHA is not a commit id, with -dirty if its tree differed")
        return baked
    return f"{sha}-dirty" if git("status", "--porcelain", "--untracked-files=normal") else sha


def configured(
    corpus: str, attribution: str, page_url: Callable[[str, str], str], git_sha: str
) -> Settings:
    listed = os.environ.get("CORS_ORIGINS", "").split(",")
    origins = [origin for origin in map(str.strip, listed) if origin]
    return Settings(git_sha, corpus, attribution, page_url, origins)


def background(run: Callable[[], None]) -> None:
    threading.Thread(target=run, daemon=True).start()


class Warmer:
    """Reads the corpus into the database's cache again when a wake may have emptied it.

    A resumed process reruns nothing and a running one hears nothing when Neon scales its compute
    to zero, so a request through the proxy after IDLE_S without the database starts a warm-up
    beside it, by the wall clock, which reads the cache again only on a compute that restarted.
    """

    def __init__(
        self,
        connect: Callable[[], psycopg.Connection],
        prewarm: Callable[[psycopg.Connection], int],
        clock: Callable[[], float] = time.time,
        start: Callable[[Callable[[], None]], None] | None = None,
    ):
        self._connect, self._prewarm, self._clock = connect, prewarm, clock
        self._start = start or background
        self._used, self._compute = clock(), None
        self._guard, self._warming = threading.Lock(), False

    def connect(self) -> psycopg.Connection:
        """`connect`, noting when, since every use of the database keeps its compute awake."""
        self._used = self._clock()
        return self._connect()

    def warm(self, conn: psycopg.Connection) -> None:
        """Read the cache on `conn` unless the compute it reaches is the one last read."""
        compute = conn.execute(STARTED).fetchone()[0]
        if compute != self._compute:
            self._prewarm(conn)
            self._compute = compute

    def woken(self) -> None:
        with self._guard:
            if self._warming or self._clock() - self._used < IDLE_S:
                return
            self._warming = True
        self._start(self._rewarm)

    def _rewarm(self) -> None:
        try:
            with opened(self.connect) as conn:
                self.warm(conn)
        except Exception as error:
            failure = type(error).__qualname__
            LOG.error("a warm-up after a wake failed: %s\n%s", failure, telemetry.located(error))
        finally:
            with self._guard:
                self._warming = False


class Proxied:
    """Tells `woken` of each request the proxy forwards, which alone carries X-Real-IP."""

    def __init__(self, app: ASGIApp, woken: Callable[[], None]):
        self.app, self.woken = app, woken
        self._header = CLIENT_HEADER.lower().encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and any(name == self._header for name, _ in scope["headers"]):
            self.woken()
        await self.app(scope, receive, send)


class AnsweredProbes(logging.Filter):
    """Drops the access line of each health request that succeeded, so probes do not fill the log.

    The proxy asks health every 2 s. A failed probe and every other request keep their lines. The
    arguments are uvicorn's for each access line: client, method, path and query, version, status.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and len(record.args) == 5:
            path, status = record.args[2], record.args[4]
            if isinstance(path, str) and isinstance(status, int):
                return not (path.partition("?")[0] == HEALTH and 200 <= status < 300)
        return True


def live(load: Callable[[], Embeds]) -> Stages:
    """`load` runs last, so a missing variable fails before the embedder is built."""
    generator, judge = OpenAICompatible.from_env(), OpenAICompatible.from_env("JUDGE_MODEL")
    scorer = Reranker.from_env()
    db.url()
    statistics = CorpusCache()
    warmer = Warmer(lambda: db.connect(), prewarmed)
    hosted = load()
    return Stages(
        connect=warmer.connect,
        rewrite=rewrite,
        retrieve=lambda query, sub_queries, embedder, scorer, reranking: retrieve(
            query,
            sub_queries=sub_queries,
            connect=warmer.connect,
            embedder=embedder,
            scorer=scorer,
            statistics=statistics,
            reranking=reranking,
        ),
        lexical=lambda query: lexical(query, connect=warmer.connect, statistics=statistics),
        fused=lambda query, embedder: hybrid(
            query, connect=warmer.connect, embedder=embedder, statistics=statistics
        ),
        index=db.IndexCache(),
        statistics=statistics,
        prewarm=warmer.warm,
        woken=warmer.woken,
        generate=generate,
        closed_book=lambda question, provider: generate(question, [], provider, CLOSED_BOOK),
        verify=verify,
        embedder=hosted,
        scorer=scorer,
        generator=generator,
        judge=judge,
        index_version=versions(hosted)[1],
    )


def matched(carried: Collection[str | None], implied: str) -> str:
    """The one index version in `carried`, refused unless it is the one the embedder `implied`.

    Vectors from another implementation rank a query without error, so only the versions tell
    them apart. A ranking that found nothing carries none, so it passes on, to be declined.
    """
    if carried and set(carried) != {implied}:
        raise Unservable(
            f"the index carries versions {sorted(map(str, carried))}, but the embedder implies"
            f" {implied}"
        )
    return implied


def waits(seconds: int | None) -> dict[str, str]:
    return {} if seconds is None else {"Retry-After": str(seconds)}


def provider_failure(
    provider: str, status: int | None, wait: int | None
) -> tuple[int, schemas.Code, str, Mapping[str, str]]:
    if status == 429:
        return 429, "rate_limited", f"{provider} is rate limiting the service", waits(wait)
    return 502, "upstream_error", f"{provider} failed", {}


def invalid(error: RequestValidationError) -> str:
    """Each problem with the request once, named by the schema's field and never by what was sent.

    An unknown key is named "unknown field", so the message is bounded by the schema.
    """
    problems = {}
    for problem in error.errors():
        field = next((part for part in problem["loc"][1:] if isinstance(part, str)), "body")
        named = "unknown field" if problem["type"] == "extra_forbidden" else field
        problems.setdefault(named, problem["msg"])
    return "; ".join(f"{field}: {message}" for field, message in problems.items())


def answered(error: Exception) -> tuple[int, schemas.Code, str, Mapping[str, str] | None]:
    """`error`'s answer, in the service's or framework's words, never a provider's."""
    if isinstance(error, RequestValidationError):
        return 400, "invalid_request", invalid(error), {}
    if isinstance(error, HTTPException):
        # The framework's own refusal, such as a body it could not read: its status stands.
        code = "invalid_request" if error.status_code < 500 else "internal"
        return error.status_code, code, str(error.detail), error.headers
    if isinstance(error, ProviderError):
        # The error object's code names the spend limit, whatever its status or message.
        if error.code == SPEND_LIMIT:
            return 503, "budget_exhausted", "the model provider's spend limit is reached", {}
        return provider_failure("the model provider", error.status, error.retry_after)
    if isinstance(error, TooManyTerms):
        return 400, "invalid_request", f"query: holds more than {MAX_TERMS} search terms", {}
    if (call := hosted_call(error)) is not None:
        status, wait = getattr(error, "status", None), getattr(error, "retry_after", None)
        return provider_failure(f"the {call} provider", status, wait)
    if isinstance(error, budget.Exhausted):
        return 503, "budget_exhausted", "the service's daily spend cap is reached", {}
    if isinstance(error, budget.Limited):
        wait = waits(error.retry_after)
        return 429, "rate_limited", "this client's hourly limit is reached", wait
    for kind, message in UPSTREAM.items():
        if isinstance(error, kind):
            return 502, "upstream_error", message, {}
    return 500, "internal", "the service failed", {}


def logged(error: Exception, request_id: str, status: int, code: schemas.Code) -> None:
    """Log by type, code and frames only: a message or argument can quote the query."""
    if code != "invalid_request" and not isinstance(error, budget.Limited):
        failure = type(error).__qualname__
        LOG.error(
            "request %s answered %s %s %s\n%s",
            request_id,
            status,
            code,
            failure,
            telemetry.located(error),
        )


def recorded(error: Exception) -> tuple[int, schemas.Error, Mapping[str, str] | None]:
    status, code, message, headers = answered(error)
    request_id = uuid.uuid4().hex
    logged(error, request_id, status, code)
    return status, schemas.Error(code=code, message=message, request_id=request_id), headers


def failed(error: Exception) -> JSONResponse:
    status, body, headers = recorded(error)
    return JSONResponse(schemas.Envelope(error=body).model_dump(), status, headers)


class Enveloped(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Any]:
        handle = super().get_route_handler()

        async def answer(request: Request) -> Response:
            try:
                return await handle(request)
            except Exception as error:
                return failed(error)

        return answer


async def unrouted(request: Request, error: HTTPException) -> JSONResponse:
    return failed(error)


def documented(*statuses: int) -> dict[int | str, dict[str, Any]]:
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
    return schemas.Model(id=model_id, license=LICENSES.get(model_id))


def marked(answer: str, ends: Sequence[int]) -> str:
    """`answer` with a marker after each of `ends`, which must ascend."""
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


def invoked(name: str) -> dict[str, str]:
    return {"gen_ai.operation.name": "invoke_workflow", "gen_ai.workflow.name": name}


def workflow(
    request: schemas.Question,
    captured: bool,
    name: str = PIPELINE,
    route: str = ROUTE,
) -> dict[str, str]:
    attributes = {**invoked(name), "app.route": route}
    if request.session_id is not None:
        attributes |= dict.fromkeys(("session.id", "gen_ai.conversation.id"), request.session_id)
    if captured:
        attributes["input.value"] = request.query
    return attributes


def traced(span: trace.Span) -> str | None:
    return trace.format_trace_id(span.get_span_context().trace_id) if span.is_recording() else None


def elapsed(stages: Stages, started: float) -> int:
    return round((stages.clock() - started) * 1000)


def client(request: Request) -> str:
    """Who a request came from, by the address the proxy names in X-Real-IP, else the peer's.

    The proxy replaces any X-Real-IP a client sends, so no client chooses its own key. An IPv6
    address keys by its /64, since a host can take any address inside it; an IPv4-mapped address
    keys by its IPv4 address, as every mapped address shares one /64.
    """
    peer = request.client.host if request.client else ""
    address = request.headers.get(CLIENT_HEADER) or peer
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return address
    if isinstance(parsed, ipaddress.IPv6Address):
        if parsed.ipv4_mapped is None:
            return str(ipaddress.ip_network((parsed, CLIENT_PREFIX), strict=False))
        parsed = parsed.ipv4_mapped
    return str(parsed)


def ceilings(stages: Stages) -> budget.Ceilings:
    return budget.Ceilings(
        generator=stages.generator.model,
        judge=stages.judge.model,
        embedding=stages.embedder.model,
        reranker=stages.scorer.model,
        query_prompt=stages.embedder.query_prompt,
    )


@dataclass(frozen=True)
class Answered:
    answer: str
    citations: list[schemas.Citation]
    ratio: float | None
    model: str | None
    index_version: str | None
    titles: list[str]
    usage: Usage


def searched_full(
    question: str, stages: Stages, tab: budget.Tab, most: budget.Ceilings
) -> tuple[Ranking, Usage]:
    with tab.stage(most.rewrite(question)) as paid:
        rewritten = stages.rewrite(question, stages.generator)
        paid(rewritten.usage.cost_usd)
    queries = [question, *rewritten.sub_queries]
    # Until retrieval names the candidates it will rerank, the embedding alone bounds the stage.
    with tab.stage(most.retrieval(queries)) as paid:

        def reranking(candidates: Sequence[Hit]) -> None:
            paid.ceiling = most.retrieval(queries, candidates)

        retrieved = stages.retrieve(
            question, rewritten.sub_queries, stages.embedder, stages.scorer, reranking
        )
        paid(retrieved.cost_usd)
    # Tokens count the language-model calls alone; the cost adds retrieval's calls.
    return retrieved.ranking, rewritten.usage + Usage(cost_usd=retrieved.cost_usd)


def searched_hybrid(
    question: str, stages: Stages, tab: budget.Tab, most: budget.Ceilings
) -> tuple[Ranking, Usage]:
    with tab.stage(most.retrieval([question])) as paid:
        retrieved = stages.fused(question, stages.embedder)
        paid(retrieved.cost_usd)
    return retrieved.ranking, Usage(cost_usd=retrieved.cost_usd)


def searched_bm25(
    question: str, stages: Stages, tab: budget.Tab, most: budget.Ceilings
) -> tuple[Ranking, Usage]:
    """BM25 calls no paid service, so its stage's ceiling is zero."""
    with tab.stage(0.0) as paid:
        retrieved = stages.lexical(question)
        paid(retrieved.cost_usd)
    return retrieved.ranking, Usage(cost_usd=retrieved.cost_usd)


def cited_answer(
    question: str,
    ranking: Ranking,
    top_k: int,
    settings: Settings,
    stages: Stages,
    tab: budget.Tab,
    most: budget.Ceilings,
    span: trace.Span,
) -> Answered:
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
    chunks = prompt_chunks(ranking, top_k)
    if untitled := {hit.source_doc_id for hit in chunks if hit.title is None}:
        raise Unservable(f"no title for the pages {sorted(untitled)}")
    with tab.stage(most.generation(question, chunks)) as paid:
        generation = stages.generate(question, chunks, stages.generator)
        paid(generation.usage.cost_usd)
    # A judge call for each citation at most, since the overlap floor judges some unasked.
    judging = most.verification(generation.answer, generation.bound.citations)
    with tab.stage(judging) as paid:
        verification = stages.verify(generation, stages.judge)
        paid(verification.usage.cost_usd)
    ordered = sorted(
        zip(generation.bound.citations, verification.verdicts, strict=True),
        key=lambda judged: (judged[0].end, judged[0].start),
    )
    return Answered(
        answer=marked(generation.answer, [citation.end for citation, _ in ordered]),
        citations=[
            cited(f"c{n}", citation, verdict, settings)
            for n, (citation, verdict) in enumerate(ordered, 1)
        ],
        ratio=verification.ratio,
        model=generation.model,
        index_version=index_version,
        titles=[hit.title for hit in chunks],
        usage=generation.usage + verification.usage,
    )


def turn(
    request: schemas.ChatRequest,
    settings: Settings,
    stages: Stages,
    tab: budget.Tab,
    most: budget.Ceilings,
) -> schemas.ChatResponse:
    started = stages.clock()
    captured = telemetry.capturing()
    with telemetry.span(TRACER, "chat.turn", "CHAIN", workflow(request, captured)) as span:
        ranking, searching = searched_full(request.query, stages, tab, most)
        top_k = request.top_k or PROMPT_CHUNKS
        done = cited_answer(request.query, ranking, top_k, settings, stages, tab, most, span)
        if captured:
            span.set_attribute("output.value", done.answer)
        trace_id = traced(span)
    return schemas.ChatResponse(
        answer=done.answer,
        citations=done.citations,
        citation_supported_ratio=done.ratio,
        trace_id=trace_id,
        model=done.model,
        index_version=done.index_version,
        usage=schemas.Usage.model_validate(searching + done.usage, from_attributes=True),
        latency_ms=elapsed(stages, started),
        charged_usd=tab.usd,
    )


def recalled(question: str, stages: Stages, tab: budget.Tab, most: budget.Ceilings) -> Answered:
    with tab.stage(most.generation(question, [], CLOSED_BOOK)) as paid:
        generation = stages.closed_book(question, stages.generator)
        paid(generation.usage.cost_usd)
    return Answered(
        answer=generation.answer,
        citations=[],
        ratio=None,
        model=generation.model,
        index_version=None,
        titles=[],
        usage=generation.usage,
    )


STAGES = get_args(schemas.StageName)
# In ladder order, the order a comparison answers in: each rung's label, search and the stages it
# runs, which every response states whether the rung answers or fails.
RUNGS = {
    "closed_book": (
        "No search: the model answers from what it learned in training, and cites nothing.",
        None,
        frozenset({"generate"}),
    ),
    "bm25": (
        "Keyword search: the passages sharing most of the question's words, ranked by BM25.",
        searched_bm25,
        frozenset({"bm25", "generate", "verify"}),
    ),
    "hybrid": (
        "Keyword and meaning search: BM25 and embedding similarity fused, with no rewrite or"
        " rerank.",
        searched_hybrid,
        frozenset({"embed", "dense", "bm25", "fuse", "generate", "verify"}),
    ),
    "full": (
        "The served pipeline: the question split into searches, keyword and meaning search fused,"
        " then reranked.",
        searched_full,
        frozenset(STAGES),
    ),
}
UNKNOWN = schemas.Usage(input_tokens=None, output_tokens=None, cost_usd=None)


def rung(
    name: str,
    question: str,
    settings: Settings,
    stages: Stages,
    tab: budget.Tab,
    most: budget.Ceilings,
    captured: bool,
) -> schemas.Rung:
    label, search, runs = RUNGS[name]
    pipeline = [schemas.Stage(name=stage, runs=stage in runs) for stage in STAGES]
    started = stages.clock()
    attributes = {**invoked(name), "app.rung": name}
    try:
        with telemetry.span(TRACER, "compare.rung", "CHAIN", attributes) as span:
            if search is None:
                done = recalled(question, stages, tab, most)
                spent = done.usage
            else:
                ranking, searching = search(question, stages, tab, most)
                done = cited_answer(
                    question, ranking, PROMPT_CHUNKS, settings, stages, tab, most, span
                )
                spent = searching + done.usage
            if spent.cost_usd is not None:
                span.set_attribute("app.cost_usd", spent.cost_usd)
            if captured:
                span.set_attribute("output.value", done.answer)
    except Exception as error:
        _, failure, _ = recorded(error)
        return schemas.Rung(
            name=name,
            label=label,
            answer=None,
            citations=[],
            passage_titles=[],
            stages=pipeline,
            latency_ms=elapsed(stages, started),
            usage=UNKNOWN,
            error=failure,
            charged_usd=tab.usd,
        )
    return schemas.Rung(
        name=name,
        label=label,
        answer=done.answer,
        citations=done.citations,
        passage_titles=done.titles,
        stages=pipeline,
        latency_ms=elapsed(stages, started),
        usage=schemas.Usage.model_validate(spent, from_attributes=True),
        error=None,
        charged_usd=tab.usd,
    )


def comparison(
    request: schemas.CompareRequest,
    settings: Settings,
    stages: Stages,
    most: budget.Ceilings,
    cap: budget.DailyCap,
) -> schemas.CompareResponse:
    started = stages.clock()
    captured = telemetry.capturing()
    opening = workflow(request, captured, "compare", COMPARE)
    with telemetry.span(TRACER, "compare.turn", "CHAIN", opening) as span:

        @telemetry.handed
        def run(name: str) -> schemas.Rung:
            return rung(name, request.query, settings, stages, budget.Tab(cap), most, captured)

        with ThreadPoolExecutor(len(RUNGS)) as pool:
            answers = list(pool.map(run, RUNGS))
        trace_id = traced(span)
    return schemas.CompareResponse(
        rungs=answers, trace_id=trace_id, latency_ms=elapsed(stages, started)
    )


def create_app(settings: Settings, stages: Stages, limits: budget.Limits | None = None) -> FastAPI:
    limits = limits or budget.Limits(ceilings(stages))
    app = FastAPI(
        title="service",
        version="1",
        docs_url=None,
        redoc_url=None,
        redirect_slashes=False,
        telemetry=NO_TELEMETRY,
    )
    app.router.route_class = Enveloped
    # Each middleware added wraps those before it: an unlisted origin is refused before anything
    # runs, a request the proxy forwards is then heard as a possible wake, the body's bound sees
    # every answer, CORS's preflights included, and CORS headers reach every answer to a listed
    # origin, a body's refusal included.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After"],
    )
    app.add_middleware(BoundedBody, limit=BODY_BYTES)
    app.add_middleware(Proxied, woken=stages.woken)
    app.add_middleware(
        ListedOrigins,
        origins=settings.origins,
        refused=lambda: failed(HTTPException(403, "this origin may not call the API", CLOSE)),
    )
    app.add_exception_handler(HTTPException, unrouted)
    # uvicorn writes every request's access line through this logger, which outlives any one app.
    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(kept, AnsweredProbes) for kept in access.filters):
        access.addFilter(AnsweredProbes())

    # The index is read once, here, so that a probe opens no connection and waits for nothing:
    # whoever sends one cannot drive the database, keep it from suspending or delay another probe.
    with opened(stages.connect) as conn:
        index = stages.index(conn)
        if index.version is None:
            raise Unservable("the index is not built under one version")
        # BM25's corpus statistics, as the index build stored them: read here, before the service
        # listens, a corpus with none stored refuses the start, and the first search finds them.
        stages.statistics(conn)
        # The dense arm's index, which a database that has just resumed reads from storage.
        stages.prewarm(conn)
    reported = schemas.Health(
        status="ok",
        git_sha=settings.git_sha,
        index_version=index.version,
        generator_model=stages.generator.model,
        embedding_model=stages.embedder.model,
        reranker_model=stages.scorer.model,
        corpus=settings.corpus,
        doc_count=index.documents,
        chunk_count=index.chunks,
    )

    @app.get(HEALTH, responses=documented(500))
    async def health() -> schemas.Health:
        return reported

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
        limits=schemas.Limits(
            max_turns_per_hour=limits.chats.limit,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            max_steps=MAX_STEPS,
        ),
        public_mode="read_only",
    )

    @app.get("/v1/meta", responses=documented(500))
    async def meta() -> schemas.Meta:
        return about

    @app.post(ROUTE, responses=documented(400, 429, 500, 502, 503))
    def chat(request: schemas.ChatRequest, http: Request) -> schemas.ChatResponse:
        # The day first, so a chat the spent day refuses uses none of its client's hour.
        limits.cap.admit()
        limits.chats.admit(client(http))
        return turn(request, settings, stages, budget.Tab(limits.cap), limits.ceilings)

    @app.post(COMPARE, responses=documented(400, 429, 500, 503))
    def compare(request: schemas.CompareRequest, http: Request) -> schemas.CompareResponse:
        # A rung's failure is its own answer, so the request fails only at the cap or the limit.
        limits.cap.admit()
        limits.comparisons.admit(client(http))
        return comparison(request, settings, stages, limits.ceilings, limits.cap)

    app.openapi = partial(contract, app)
    return app


def lowest(conn: psycopg.Connection) -> tuple[str, str | None]:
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

    A low cosine refuses at once. A failed call finds nothing, so it is retried, and only one that
    never completes refuses the start, as unverified.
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

    A version mismatch would fail every turn while health answered ok; a changed implementation
    behind the same model id changes no version, and only the probe finds it.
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
    """A model whose spend the cap cannot bound refuses the start before the probe's paid call."""
    git_sha = revision()
    telemetry.install(git_sha)
    settings = configured(corpus, attribution, page_url, git_sha)
    stages = live(load)
    limits = budget.Limits(ceilings(stages).bounded())
    ready(stages)
    return create_app(settings, stages, limits)
