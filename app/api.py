"""The HTTP API: health, meta, cited chat over the served pipeline, `full`, and rung comparisons.

Every response that is not a 2xx is one error envelope, and no failure is ever served as an answer.
A provider's rate limit and spend limit keep their meaning; any other failure of a hosted model's
call or its provider is an upstream error, while the rewrite's falls back to the query alone.
"""

import ipaddress
import json
import logging
import os
import re
import subprocess
import threading
import time
import urllib.error
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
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
from opentelemetry import context, trace
from starlette.exceptions import HTTPException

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
    delay,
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
# Where Fly's proxy puts the address of the client it took a request from.
CLIENT_HEADER = "Fly-Client-IP"
# The prefix an IPv6 client is keyed by: a host can take any address inside its /64.
CLIENT_PREFIX = 64
MAX_STEPS = 1
# The most of a request's body that is read. The longest request either route accepts, written
# compactly with every character escaped, is 25,574 bytes, and 32 KiB leaves room for whitespace.
BODY_BYTES = 32_768
LICENSES = {
    "openai/gpt-oss-120b": "Apache-2.0",
    "qwen/qwen3.8-27b": "Apache-2.0",
    "Qwen/Qwen3-Embedding-0.6B": "Apache-2.0",
    "Qwen/Qwen3-Reranker-0.6B": "Apache-2.0",
}
ORIGIN = re.compile(r"(?P<scheme>https?)://[a-z0-9-]+(\.[a-z0-9-]+)*(:(?P<port>[0-9]{1,5}))?")
DEFAULT_PORTS = {"http": "80", "https": "443"}
PROBE = "SELECT text, embedding::text FROM chunks ORDER BY id LIMIT 1"
FLOORS = Path(__file__).parent / "probe.toml"
# Seconds to wait before each further attempt at the probe's call: five attempts across 30 s of
# waiting, longer than the one burst of failed calls measured, in which every call failed for
# about 21 s, while a lone failure is retried after 2 s.
PROBE_WAITS_S = (2.0, 4.0, 8.0, 16.0)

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
    query_prompt: str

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
    `connect`, and hands its last argument the candidates before it reranks them. `lexical` and
    `fused` are the lower rungs' searches, and `closed_book` answers with no passage at all.
    `index_version` is the one the embedder implies.
    """

    connect: Callable[[], psycopg.Connection]
    rewrite: Callable[[str, Serves], Rewrite]
    retrieve: Callable[
        [str, Sequence[str], Embeds, Scorer, Callable[[Sequence[Hit]], None]], Retrieval
    ]
    lexical: Callable[[str], Retrieval]
    fused: Callable[[str, Embeds], Retrieval]
    index: Callable[[psycopg.Connection], Index]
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
        retrieve=lambda query, sub_queries, embedder, scorer, reranking: retrieve(
            query,
            sub_queries=sub_queries,
            connect=db.connect,
            embedder=embedder,
            scorer=scorer,
            statistics=statistics,
            reranking=reranking,
        ),
        lexical=lambda query: lexical(query, connect=db.connect, statistics=statistics),
        fused=lambda query, embedder: hybrid(
            query, connect=db.connect, embedder=embedder, statistics=statistics
        ),
        index=db.IndexCache(),
        generate=generate,
        closed_book=lambda question, provider: generate(question, [], provider, CLOSED_BOOK),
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


def waited(error: BaseException) -> dict[str, str]:
    """The Retry-After for a hosted call's 429: the delay its error response gave in seconds."""
    cause = error.__cause__
    wait = delay(cause.headers) if isinstance(cause, urllib.error.HTTPError) else None
    return {} if wait is None else {"Retry-After": str(wait)}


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
        # The spend limit is named by the code in the provider's error object, which no status
        # or wording of its message changes.
        if error.code == SPEND_LIMIT:
            return 503, "budget_exhausted", "the model provider's spend limit is reached", {}
        if error.status == 429:
            wait = {} if error.retry_after is None else {"Retry-After": str(error.retry_after)}
            return 429, "rate_limited", "the model provider is rate limiting the service", wait
        return 502, "upstream_error", "the model provider failed", {}
    if isinstance(error, TooManyTerms):
        return 400, "invalid_request", f"query: holds more than {MAX_TERMS} search terms", {}
    if (call := hosted_call(error)) is not None:
        # The embedding or rerank call failed, by an error status, a refused reply, a timeout or a
        # dropped connection, so its provider failed, as generation's provider can.
        provider = f"the {call} provider"
        if getattr(error, "status", None) == 429:
            return 429, "rate_limited", f"{provider} is rate limiting the service", waited(error)
        return 502, "upstream_error", f"{provider} failed", {}
    if isinstance(error, budget.Exhausted):
        return 503, "budget_exhausted", "the service's daily spend cap is reached", {}
    if isinstance(error, budget.Limited):
        wait = {"Retry-After": str(error.retry_after)}
        return 429, "rate_limited", "this client's hourly limit is reached", wait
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


def logged(error: Exception, request_id: str, status: int, code: schemas.Code) -> None:
    """Log a failure that is not the client's by its type, code and frames.

    The frames name each file, line and function, but no message or argument is logged, since a
    provider's reply or the model's output can quote the query; the turn's span records the same.
    """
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


def failed(error: Exception) -> JSONResponse:
    """The envelope for `error`, logged under the request id the envelope names."""
    status, code, message, headers = answered(error)
    request_id = uuid.uuid4().hex
    logged(error, request_id, status, code)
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


def workflow(
    request: schemas.ChatRequest | schemas.CompareRequest,
    captured: bool,
    name: str = PIPELINE,
    route: str = ROUTE,
) -> dict[str, str]:
    """A request's attributes as it opens: workflow, route, any session, and any captured query."""
    attributes = {
        "gen_ai.operation.name": "invoke_workflow",
        "gen_ai.workflow.name": name,
        "app.route": route,
    }
    if request.session_id is not None:
        attributes |= dict.fromkeys(("session.id", "gen_ai.conversation.id"), request.session_id)
    if captured:
        attributes["input.value"] = request.query
    return attributes


def client(request: Request) -> str:
    """Who a request came from, by the address Fly's proxy names in Fly-Client-IP, else the peer's.

    An IPv6 address is keyed by the /64 it lies in, since a host can take any address inside its
    own; an IPv4 address keys on itself, written plainly or mapped into IPv6, as every mapped
    address shares one /64. A value that is no address keys on itself as written.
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
    """The most each stage of a chat can bill, on the models `stages` run."""
    models = (stages.generator, stages.judge, stages.embedder, stages.scorer)
    return budget.Ceilings(*(runs.model for runs in models), stages.embedder.query_prompt)


@dataclass(frozen=True)
class Answered:
    """An answer, its citations, the titles of its passages, and what writing it cost.

    `index_version` is None for an answer that read no index.
    """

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
    """The served search: `question` rewritten, then retrieved and reranked, and its cost."""
    with tab.stage(most.rewrite(question)) as paid:
        rewritten = stages.rewrite(question, stages.generator)
        paid(rewritten.usage.cost_usd)
    queries = [question, *rewritten.sub_queries]
    # No rerank call is made until retrieval hands over the candidates it will send, so until
    # then the embedding alone bounds the stage, and from then on their text bounds the rerank.
    with tab.stage(most.retrieval(queries)) as paid:

        def reranking(candidates: Sequence[Hit]) -> None:
            paid.ceiling = most.retrieval(queries, candidates)

        retrieved = stages.retrieve(
            question, rewritten.sub_queries, stages.embedder, stages.scorer, reranking
        )
        paid(retrieved.cost_usd)
    # Tokens count the language-model calls alone, the rewrite among them, and the cost adds
    # retrieval's calls to theirs.
    return retrieved.ranking, rewritten.usage + Usage(cost_usd=retrieved.cost_usd)


def searched_hybrid(
    question: str, stages: Stages, tab: budget.Tab, most: budget.Ceilings
) -> tuple[Ranking, Usage]:
    """`question` searched by dense and BM25 fused, with no rewrite and no rerank, and its cost."""
    with tab.stage(most.retrieval([question])) as paid:
        retrieved = stages.fused(question, stages.embedder)
        paid(retrieved.cost_usd)
    return retrieved.ranking, Usage(cost_usd=retrieved.cost_usd)


def searched_bm25(
    question: str, stages: Stages, tab: budget.Tab, most: budget.Ceilings
) -> tuple[Ranking, Usage]:
    """`question` searched by BM25 alone, which calls no other service, so costs nothing."""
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
    """`question` answered from `ranking`'s first `top_k`: generated, then verified.

    Each stage is charged to `tab` as it ends, by its cost or else the most its requests could bill.
    """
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
    """One cited answer: rewrite, retrieve, cut to the prompt, generate, verify."""
    started = stages.clock()
    captured = telemetry.capturing()
    with telemetry.span(TRACER, "chat.turn", "CHAIN", workflow(request, captured)) as span:
        ranking, searching = searched_full(request.query, stages, tab, most)
        top_k = request.top_k or PROMPT_CHUNKS
        done = cited_answer(request.query, ranking, top_k, settings, stages, tab, most, span)
        if captured:
            span.set_attribute("output.value", done.answer)
        trace_id = format(span.get_span_context().trace_id, "032x") if span.is_recording() else None
    return schemas.ChatResponse(
        answer=done.answer,
        citations=done.citations,
        citation_supported_ratio=done.ratio,
        trace_id=trace_id,
        model=done.model,
        index_version=done.index_version,
        usage=schemas.Usage.model_validate(searching + done.usage, from_attributes=True),
        latency_ms=round((stages.clock() - started) * 1000),
        charged_usd=tab.charged(),
    )


def recalled(question: str, stages: Stages, tab: budget.Tab, most: budget.Ceilings) -> Answered:
    """`question` answered from what the model knows, with no passage to cite or judge."""
    with tab.stage(most.generation(question, [], CLOSED_BOOK)) as paid:
        generation = stages.closed_book(question, stages.generator)
        paid(generation.usage.cost_usd)
    return Answered(generation.answer, [], None, generation.model, None, [], generation.usage)


# Each rung served, in ladder order: the plain words it is labelled with, and how it searches;
# closed_book does not.
RUNGS = {
    "closed_book": (
        "No search: the model answers from what it learned in training, and cites nothing.",
        None,
    ),
    "bm25": (
        "Keyword search: the passages sharing most of the question's words, ranked by BM25.",
        searched_bm25,
    ),
    "hybrid": (
        "Keyword and meaning search: BM25 and embedding similarity fused, with no rewrite or"
        " rerank.",
        searched_hybrid,
    ),
    "full": (
        "The served pipeline: the question split into searches, keyword and meaning search fused,"
        " then reranked.",
        searched_full,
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
    """One rung's answer to `question`, or its failure named and logged as a failed request's is."""
    label, search = RUNGS[name]
    started = stages.clock()
    attributes = {"gen_ai.operation.name": "invoke_workflow", "gen_ai.workflow.name": name}
    try:
        with telemetry.span(
            TRACER, "compare.rung", "CHAIN", {**attributes, "app.rung": name}
        ) as span:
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
        status, code, message, _ = answered(error)
        request_id = uuid.uuid4().hex
        logged(error, request_id, status, code)
        return schemas.Rung(
            name=name,
            label=label,
            answer=None,
            citations=[],
            passage_titles=[],
            latency_ms=round((stages.clock() - started) * 1000),
            usage=UNKNOWN,
            error=schemas.Error(code=code, message=message, request_id=request_id),
            charged_usd=tab.charged(),
        )
    return schemas.Rung(
        name=name,
        label=label,
        answer=done.answer,
        citations=done.citations,
        passage_titles=done.titles,
        latency_ms=round((stages.clock() - started) * 1000),
        usage=schemas.Usage.model_validate(spent, from_attributes=True),
        error=None,
        charged_usd=tab.charged(),
    )


def comparison(
    request: schemas.CompareRequest,
    settings: Settings,
    stages: Stages,
    most: budget.Ceilings,
    tabs: list[budget.Tab],
) -> schemas.CompareResponse:
    """Each rung's answer to `request`, the rungs run at once, each charged to its own of `tabs`.

    Each rung runs in a thread handed this comparison's span, which a thread does not inherit, so
    every rung's spans fall in the comparison's one trace.
    """
    started = stages.clock()
    captured = telemetry.capturing()
    opening = workflow(request, captured, "compare", COMPARE)
    with telemetry.span(TRACER, "compare.turn", "CHAIN", opening) as span:
        current = context.get_current()

        def run(name: str, tab: budget.Tab) -> schemas.Rung:
            token = context.attach(current)
            try:
                return rung(name, request.query, settings, stages, tab, most, captured)
            finally:
                context.detach(token)

        with ThreadPoolExecutor(len(RUNGS)) as pool:
            answers = list(pool.map(run, RUNGS, tabs))
        trace_id = format(span.get_span_context().trace_id, "032x") if span.is_recording() else None
    return schemas.CompareResponse(
        rungs=answers, trace_id=trace_id, latency_ms=round((stages.clock() - started) * 1000)
    )


def create_app(settings: Settings, stages: Stages, limits: budget.Limits | None = None) -> FastAPI:
    """The API over `stages`, reporting `settings`, enforcing `limits` or else the service's own."""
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
    # Each middleware added wraps those before it: an unlisted origin is refused before CORS sees
    # it, and CORS headers reach every answer to a listed one, a body's refusal included.
    app.add_middleware(BoundedBody, limit=BODY_BYTES)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After"],
    )
    app.add_middleware(
        ListedOrigins,
        origins=settings.origins,
        refused=lambda: failed(HTTPException(403, "this origin may not call the API", CLOSE)),
    )
    app.add_exception_handler(HTTPException, unrouted)

    # The index is read once, here, so that a probe opens no connection and waits for nothing:
    # whoever sends one cannot drive the database, keep it from suspending or delay another probe.
    with opened(stages.connect) as conn:
        index = stages.index(conn)
    reported = schemas.Health(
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

    @app.get("/v1/health", responses=documented(500))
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
        # Taken from the limiter the chat route admits by, so the limit reported is the one held.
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
        tabs = [budget.Tab(limits.cap) for _ in RUNGS]
        return comparison(request, settings, stages, limits.ceilings, tabs)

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
    """The API a running process serves: its commit read, its spans exported, its stages checked.

    A model whose spend the daily cap cannot bound refuses the start before the probe's paid call.
    """
    git_sha = revision()
    telemetry.install(git_sha)
    settings = configured(corpus, attribution, page_url, git_sha)
    stages = live(load)
    limits = budget.Limits(ceilings(stages).bounded())
    ready(stages)
    return create_app(settings, stages, limits)
