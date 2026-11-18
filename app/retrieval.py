"""Rankings are returned whole, not cut to the prompt, since retrieval is measured over all."""

import json
import os
import threading
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Protocol
from urllib.parse import urlsplit

import numpy as np
import psycopg
from opentelemetry import trace
from psycopg import sql
from psycopg.rows import tuple_row

from app import telemetry
from ingest.build_index import (
    CORPUS,
    CORPUS_KEY,
    HNSW_EF_SEARCH,
    LENGTH,
    PROMPT_CHUNKS,
    RERANK_CANDIDATES,
    RRF_K,
)
from ingest.embed import (
    NUMBER_BYTES,
    OPENER,
    REPLY_ALLOWANCE,
    Embedder,
    EmbeddingFailed,
    delay,
    error_detail,
    parsed,
    read_within,
    secured,
    send,
)
from ingest.run_ingest import TEXT_SEARCH_CONFIG

BM25_K1 = 1.2
BM25_B = 0.75
RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
# USD per input token, as DeepInfra's model list gave it on 2026-10-19. A model missing here has
# no known cost, which is recorded as absent: zero would count an unpriced model's spend as none.
RERANKER_PRICES = {RERANKER_MODEL: 0.010e-6}
# The query embedding's, keyed by the id DeepInfra lists, as its model list gave it on 2026-10-20,
# so that a model pinned in its place has no cost until it is priced here.
EMBEDDING_PRICES = {"Qwen/Qwen3-Embedding-0.6B": 0.010e-6}
# The turn fails when this fires, so it waits out the call's measured p95 at 50 candidates.
RERANK_TIMEOUT_S = 5.5

TRACER = trace.get_tracer(__name__)
# A count past what a double holds exactly is none a provider bills, and one past 2**1024 could not
# be priced at all.
MOST_COUNTED = 2**53


def lexemes(text: str) -> str:
    """The SQL for the distinct lexemes of `text`: the terms BM25 scores, which the cap counts."""
    return f"tsvector_to_array(to_tsvector('{TEXT_SEARCH_CONFIG}', {text}))"


DENSE = (
    "SELECT id, similarity FROM (SELECT id,"
    " 1 - (embedding <=> %(embedding)s::halfvec) AS similarity FROM chunks"
    " WHERE embedding IS NOT NULL ORDER BY embedding <=> %(embedding)s::halfvec LIMIT %(k)s)"
    " AS nearest ORDER BY similarity DESC, id"
)
# Every relation a search reads: both tables and each of their indexes, and through a function its
# owner defines, the chunks' TOAST table, which holds their text-search vectors and which this role
# may not read into the cache itself.
PREWARM = (
    "SELECT coalesce(sum(pg_prewarm(oid)), 0)::bigint FROM pg_class"
    " WHERE oid IN ('chunks'::regclass, 'documents'::regclass) OR oid IN (SELECT indexrelid"
    " FROM pg_index WHERE indrelid IN ('chunks'::regclass, 'documents'::regclass))"
)
PREWARM_TOAST = "SELECT prewarm_chunks_toast()"
STORED = (
    "SELECT chunks, mean_length FROM corpus_statistics"
    " WHERE index_version = %s AND first_chunk = %s AND last_chunk = %s"
)
BM25 = rf"""
WITH query AS MATERIALIZED (
    SELECT terms, (
        SELECT string_agg('''' || replace(replace(term, '\', '\\'), '''', '''''') || '''', ' | ')
        FROM unnest(terms) AS term
    )::tsquery AS any_term
    FROM (SELECT {lexemes("%(query)s")} AS terms) AS q
),
matched AS MATERIALIZED (
    SELECT c.id, {LENGTH} AS length,
        ts_filter(setweight(setweight(c.tsv, 'D'), 'A', query.terms), '{{a}}') AS hits
    FROM chunks AS c, query
    WHERE c.tsv @@ query.any_term
),
counts AS (
    SELECT m.id, m.length, u.lexeme, cardinality(u.positions) AS tf,
        count(*) OVER (PARTITION BY u.lexeme) AS df
    FROM matched AS m, unnest(m.hits) AS u
),
scored AS (
    SELECT id, sum(
        ln(1 + (%(chunks)s - df + 0.5) / (df + 0.5)) * tf * (%(k1)s + 1)
        / (tf + %(k1)s * (1 - %(b)s + %(b)s * length / %(mean_length)s))
        ORDER BY lexeme COLLATE "C"
    ) AS score
    FROM counts
    GROUP BY id
    ORDER BY score DESC, id
    LIMIT %(k)s
)
SELECT id, score FROM scored
ORDER BY score DESC, id
"""
READ = (
    "SELECT c.id, c.source_doc_id, c.paragraph_from, c.paragraph_to, c.text, c.index_version,"
    " d.title FROM chunks AS c LEFT JOIN documents AS d ON d.source_doc_id = c.source_doc_id"
    " WHERE c.id = ANY(%(ids)s)"
)
# BM25 scores every chunk holding any term, so its cost grows with them; the committed questions
# hold at most 20.
MAX_TERMS = 32
TERMS = (
    f"SELECT cardinality({lexemes('given.query')})"
    " FROM unnest(%(queries)s::text[]) WITH ORDINALITY AS given(query, place) ORDER BY place"
)
LOCK = "LOCK TABLE chunks IN ACCESS SHARE MODE"
LOCK_NOWAIT = f"{LOCK} NOWAIT"
EXPORT = "SELECT pg_export_snapshot()"


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    source_doc_id: str
    paragraph_from: int
    paragraph_to: int
    text: str
    index_version: str | None
    score: float
    title: str | None = None


@dataclass(frozen=True)
class Scored:
    chunk_id: int
    score: float


@dataclass(frozen=True)
class Corpus:
    """`mean_length` is in lexemes, counted with repeats."""

    chunks: int
    mean_length: float


class Scorer(Protocol):
    """A score per text, higher meaning more relevant, and the tokens billed, if reported."""

    model: str

    def __call__(self, query: str, texts: Sequence[str]) -> tuple[Sequence[float], int | None]: ...


Ranking = list[Hit]


@dataclass(frozen=True)
class Retrieval:
    """`cost_usd` is None when any call's cost is unknown."""

    ranking: Ranking
    cost_usd: float | None


def _searched(method: str, k: int, query_index: int | None = None) -> dict[str, Any]:
    searched = {
        "rag.retrieval.method": method,
        "rag.retrieval.k": k,
        "gen_ai.operation.name": "retrieval",
        "gen_ai.retrieval.top_k": k,
    }
    if query_index is not None:
        searched["rag.query.index"] = query_index
    return searched


def _found(hits: Sequence[Hit | Scored]) -> dict[str, list]:
    return {
        "rag.retrieval.doc_ids": [str(hit.chunk_id) for hit in hits],
        "rag.retrieval.scores": [hit.score for hit in hits],
    }


def _retrieved(hits: Sequence[Hit]) -> dict[str, Any]:
    retrieved: dict[str, Any] = _found(hits)
    if len(versions := {hit.index_version for hit in hits}) == 1 and None not in versions:
        retrieved["rag.index.version"] = versions.pop()
    return retrieved


def _rows(
    conn: psycopg.Connection,
    query: str,
    params: Mapping[str, Any] | Sequence[Any] | None = None,
) -> list[tuple[Any, ...]]:
    with conn.cursor(row_factory=tuple_row) as cursor:
        return cursor.execute(query, params).fetchall()


class Unservable(Exception):
    """The request cannot be served from what the database holds, or how it was reached."""


class TooManyTerms(Exception):
    """The query holds more search terms than MAX_TERMS, so no search is made for it."""


def terms(conn: psycopg.Connection, queries: Sequence[str]) -> list[int]:
    return [held for (held,) in _rows(conn, TERMS, {"queries": list(queries)})]


def bounded(conn: psycopg.Connection, queries: Sequence[str]) -> list[int]:
    """The places in `queries` of those within MAX_TERMS search terms; the first must be.

    Only the database's parser and stemmer give BM25's terms, so they are counted on the
    connection the search will use.
    """
    counts = terms(conn, queries)
    within = [place for place, held in enumerate(counts) if held <= MAX_TERMS]
    if len(within) < len(counts):
        telemetry.flag()
    if counts[0] > MAX_TERMS:
        raise TooManyTerms(f"the query holds {counts[0]} search terms, more than {MAX_TERMS}")
    return within


def marked(error: BaseException, call: str) -> BaseException:
    """A timeout or dropped connection is the same type anywhere, so this mark names the call."""
    error.hosted_call = call
    return error


def hosted_call(error: BaseException) -> str | None:
    return getattr(error, "hosted_call", None)


def _checked(conn: psycopg.Connection) -> psycopg.Connection:
    """Without autocommit, a lone read would open a transaction nothing ends, holding its locks."""
    if not conn.autocommit or conn.row_factory is not tuple_row:
        raise Unservable("the connection is not in autocommit mode with tuple rows")
    return conn


@contextmanager
def opened(connect: Callable[[], psycopg.Connection]) -> Iterator[psycopg.Connection]:
    conn = connect()
    try:
        yield _checked(conn)
    finally:
        conn.close()


def _connected(
    held: ExitStack, pool: Executor, connect: Callable[[], psycopg.Connection], n: int
) -> list[psycopg.Connection]:
    """Every opened one goes to `held` before any is checked, so a failure leaves none open."""
    attempts = [pool.submit(connect) for _ in range(n)]
    for attempt in attempts:
        if attempt.exception() is None:
            held.callback(attempt.result().close)
    return [_checked(attempt.result()) for attempt in attempts]


def _leading(held: ExitStack, conn: psycopg.Connection, export: bool) -> str | None:
    conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    held.enter_context(conn.transaction())
    conn.execute(LOCK)
    return _rows(conn, EXPORT)[0][0] if export else None


@contextmanager
def _joined(conn: psycopg.Connection, snapshot: str) -> Iterator[None]:
    """Take the lock without waiting, so the turn fails rather than deadlocks.

    A reingest's TRUNCATE queued behind the leading connection's lock would block this lock while
    the leading connection waits for this one, a deadlock Postgres cannot see.
    """
    conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    with conn.transaction():
        conn.execute(sql.SQL("SET TRANSACTION SNAPSHOT {}").format(sql.Literal(snapshot)))
        conn.execute(LOCK_NOWAIT)
        yield


def corpus(conn: psycopg.Connection) -> Corpus:
    """The pass over every chunk that the index build stores, and the service never makes."""
    return Corpus(*_rows(conn, CORPUS)[0])


def stored(conn: psycopg.Connection, key: Sequence[Any]) -> Corpus:
    """The statistics the index build stored for the corpus under `key`, refused if none."""
    if not (rows := _rows(conn, STORED, key)):
        raise Unservable(
            f"no corpus statistics are stored under the key {tuple(key)}; the index build stores"
            " them"
        )
    return Corpus(*rows[0])


class CorpusCache:
    """`stored`, read again once the key moves, as it does with every ingest.

    Chunk ids are never reused, so the key's id range moves even when the index version does not.
    The key is read with no lock held, so a caller waits only while another reads a new key's row.
    """

    def __init__(self) -> None:
        self._cached: tuple[tuple[Any, ...], Corpus] | None = None
        self._reading = threading.Lock()

    def __call__(self, conn: psycopg.Connection) -> Corpus:
        key, cached = _rows(conn, CORPUS_KEY)[0], self._cached
        if cached is None or cached[0] != key:
            with self._reading:
                # A caller that waited here may find its key read by the one before it.
                cached = self._cached
                if cached is None or cached[0] != key:
                    cached = self._cached = (key, stored(conn, key))
        return cached[1]


def _whole(count: object) -> int | None:
    whole = isinstance(count, int) and not isinstance(count, bool) and 0 <= count < MOST_COUNTED
    return count if whole else None


def _embedding(embedder: Embedder) -> dict[str, str]:
    return dict.fromkeys(("embedding.model", "embedding.model_name"), embedder.model)


def _vectors(queries: Sequence[str], embedder: Embedder) -> tuple[list[list[float]], float | None]:
    called = {
        **_embedding(embedder),
        "gen_ai.operation.name": "embeddings",
        "gen_ai.provider.name": telemetry.provider_named(embedder.provider),
        "gen_ai.request.model": embedder.model,
    }
    with telemetry.span(TRACER, "embed", "EMBEDDING", called, trace.SpanKind.CLIENT) as span:
        try:
            vectors, tokens = embedder.queries(queries)
        except Exception as error:
            if isinstance(error, EmbeddingFailed) and error.refusal is not None:
                span.set_attribute("app.embedding.refusal", error.refusal)
            marked(error, "embedding")
            raise
        billed = _billed(tokens, EMBEDDING_PRICES.get(embedder.model), "gen_ai.usage.input_tokens")
        span.set_attributes(billed)
    return vectors.tolist(), billed.get("app.cost_usd")


def dense(
    conn: psycopg.Connection,
    embedding: Sequence[float],
    k: int = RERANK_CANDIDATES,
    query_index: int = 0,
) -> list[Scored]:
    """An HNSW scan returns at most HNSW_EF_SEARCH rows, so a deeper `k` is refused."""
    if k > HNSW_EF_SEARCH:
        raise ValueError(f"k = {k} is deeper than hnsw.ef_search = {HNSW_EF_SEARCH} can return")
    searched = _searched("dense", k, query_index)
    with telemetry.span(
        TRACER, "retrieve.dense", "RETRIEVER", searched, trace.SpanKind.CLIENT
    ) as span:
        # Inside a transaction the setting lasts to its end and a block would only add a savepoint;
        # alone, the block is what keeps the setting for the search.
        idle = conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        with conn.transaction() if idle else nullcontext():
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(HNSW_EF_SEARCH),))
            hits = [Scored(*row) for row in _rows(conn, DENSE, {"embedding": embedding, "k": k})]
        span.set_attributes(_found(hits))
    return hits


def prewarmed(conn: psycopg.Connection) -> int:
    """The count of blocks of every relation a search reads, read into the database's cache.

    A search reads them a page at a time, and on a database that has just resumed each page is a
    trip to storage; read here in order, the pages a search needs are in the cache.
    """
    return sum(conn.execute(statement).fetchone()[0] for statement in (PREWARM, PREWARM_TOAST))


def bm25(
    conn: psycopg.Connection,
    query: str,
    corpus: Corpus,
    k: int = RERANK_CANDIDATES,
    query_index: int = 0,
) -> list[Scored]:
    """Okapi BM25 over any of `query`'s lexemes, summed in byte order so ties hold under any plan.

    The index build stores `corpus`, a pass over every chunk, so callers read it from a
    `CorpusCache`.
    """
    searched = _searched("bm25", k, query_index)
    with telemetry.span(
        TRACER, "retrieve.bm25", "RETRIEVER", searched, trace.SpanKind.CLIENT
    ) as span:
        params = {
            "query": query,
            "chunks": float(corpus.chunks),
            "mean_length": corpus.mean_length,
            "k1": BM25_K1,
            "b": BM25_B,
            "k": k,
        }
        hits = [Scored(*row) for row in _rows(conn, BM25, params)]
        span.set_attributes(_found(hits))
    return hits


def rrf(
    rankings: Sequence[Sequence[Scored]], k: int = RRF_K, depth: int = RERANK_CANDIDATES
) -> list[Scored]:
    """Sums are exact fractions, so chunks tie only when their sums are equal."""
    method = {"rag.retrieval.method": "rrf", "rag.retrieval.k": depth, "rag.retrieval.rrf_k": k}
    with telemetry.span(TRACER, "retrieve.fuse", "CHAIN", method) as span:
        sums: defaultdict[int, Fraction] = defaultdict(Fraction)
        for ranking in rankings:
            for rank, hit in enumerate(ranking, 1):
                sums[hit.chunk_id] += Fraction(1, k + rank)
        best = sorted(sums, key=lambda chunk_id: (-sums[chunk_id], chunk_id))[:depth]
        fused = [Scored(chunk_id, float(sums[chunk_id])) for chunk_id in best]
        span.set_attributes(_found(fused))
    return fused


def read(conn: psycopg.Connection, fused: Sequence[Scored]) -> Ranking:
    """Reads text only for the chunks fusion kept, in one statement, so it crosses once."""
    found = {row[0]: row for row in _rows(conn, READ, {"ids": [r.chunk_id for r in fused]})}
    hits = []
    for ranked in fused:
        *chunk, title = found[ranked.chunk_id]
        hits.append(Hit(*chunk, ranked.score, title))
    return hits


class RerankFailed(RuntimeError):
    """`retry_after` is the seconds an error response asked the client to wait, if any."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        refusal: str | None = None,
        retry_after: int | None = None,
    ):
        super().__init__(message)
        self.status, self.refusal, self.retry_after = status, refusal, retry_after


class Reranker:
    """Scores every text in one request to DeepInfra's inference API.

    A score is the model's probability that the text answers the query, so each must be a finite
    number in [0, 1]. No instruction is sent: the provider's default is the model's own.
    """

    def __init__(self, base_url: str, key: str, model: str = RERANKER_MODEL):
        self.endpoint, self.model = f"{base_url.rstrip('/')}/{model}", model
        self.provider = urlsplit(self.endpoint).hostname
        self._key = key

    @classmethod
    def from_env(cls) -> "Reranker":
        """Only the base is configured, so the endpoint cannot name a model the span does not."""
        names = ("RERANKER_BASE_URL", "RERANKER_API_KEY")
        base_url, key = (os.environ.get(name, "").strip() for name in names)
        if missing := [name for name, value in zip(names, (base_url, key)) if not value]:
            verb = "is" if len(missing) == 1 else "are"
            raise RuntimeError(f"{' and '.join(missing)} {verb} empty or not set; see .env.example")
        return cls(secured("RERANKER_BASE_URL", base_url), key)

    def __call__(self, query: str, texts: Sequence[str]) -> tuple[list[float], int | None]:
        body = {"queries": [query] * len(texts), "documents": list(texts)}
        sent = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )
        try:
            response = send(OPENER, sent, RERANK_TIMEOUT_S)
        except urllib.error.HTTPError as error:
            failure = f"{self.endpoint} answered {error.code}: {error_detail(error, self._key)}"
            wait = delay(error.headers)
            raise RerankFailed(failure, status=error.code, retry_after=wait) from error
        most = len(texts) * NUMBER_BYTES + REPLY_ALLOWANCE
        with response:
            raw = read_within(response, most)
        if raw is None:
            raise RerankFailed(
                f"{self.endpoint} answered more than {most:,} bytes", refusal="oversized"
            )
        reply = parsed(raw)
        scores = reply["scores"]
        if not isinstance(scores, list) or len(scores) != len(texts):
            raise RerankFailed(
                f"{self.endpoint} did not score each of its {len(texts)} texts once",
                refusal="unmatched_inputs",
            )
        # numpy would read a numeric string or a boolean as a number, which no probability is.
        if any(isinstance(score, str | bool) for score in scores):
            raise RerankFailed(
                f"{self.endpoint} answered scores that are not numbers", refusal="wrong_shape"
            )
        # A JSON integer too large for a double raises OverflowError, not ValueError.
        try:
            values = np.array(scores, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise RerankFailed(
                f"{self.endpoint} answered scores that are not numbers", refusal="wrong_shape"
            ) from error
        if values.shape != (len(texts),):
            raise RerankFailed(
                f"{self.endpoint} answered scores of shape {values.shape}, not {(len(texts),)}",
                refusal="wrong_shape",
            )
        if not np.isfinite(values).all():
            raise RerankFailed(
                f"{self.endpoint} answered a score that is not a finite number",
                refusal="not_finite",
            )
        if ((values < 0) | (values > 1)).any():
            raise RerankFailed(
                f"{self.endpoint} answered a score outside [0, 1], so not a probability",
                refusal="out_of_range",
            )
        return values.tolist(), _whole(reply.get("input_tokens"))


def _billed(tokens: int | None, price: float | None, counted: str) -> dict[str, int | float]:
    billed: dict[str, int | float] = {}
    if (tokens := _whole(tokens)) is not None:
        billed[counted] = tokens
        if price is not None:
            billed["app.cost_usd"] = tokens * price
    return billed


def rerank(query: str, candidates: Sequence[Hit], scorer: Scorer) -> Retrieval:
    ids = [str(hit.chunk_id) for hit in candidates]
    given = {
        "reranker.model_name": scorer.model,
        "rag.rerank.model": scorer.model,
        "rag.rerank.input_ids": ids,
    }
    with telemetry.span(TRACER, "rerank", "RERANKER", given, trace.SpanKind.CLIENT) as span:
        texts = [hit.text for hit in candidates]
        try:
            answered, tokens = scorer(query, texts) if texts else ([], 0)
        except Exception as error:
            if isinstance(error, RerankFailed) and error.refusal is not None:
                span.set_attribute("app.rerank.refusal", error.refusal)
            marked(error, "reranking")
            raise
        scores = [float(score) for score in answered]
        scored = [replace(hit, score=s) for hit, s in zip(candidates, scores, strict=True)]
        ranked = sorted(scored, key=lambda hit: -hit.score)
        billed = _billed(tokens, RERANKER_PRICES.get(scorer.model), "rag.rerank.input_tokens")
        span.set_attributes(
            {
                "rag.rerank.scores": scores,
                "rag.rerank.top_n": len(ranked),
                "reranker.top_k": len(ranked),
                **billed,
            }
        )
    return Retrieval(ranked, billed.get("app.cost_usd"))


def prompt_chunks(ranking: Sequence[Hit], n: int = PROMPT_CHUNKS) -> Ranking:
    return list(ranking[:n])


def hybrid(
    query: str,
    *,
    sub_queries: Sequence[str] = (),
    connect: Callable[[], psycopg.Connection],
    embedder: Embedder,
    statistics: Callable[[psycopg.Connection], Corpus],
    dense: Callable[..., list[Scored]] = dense,
    bm25: Callable[..., list[Scored]] = bm25,
    fuse: Callable[[Sequence[Sequence[Scored]]], list[Scored]] = rrf,
) -> Retrieval:
    """Every query is embedded before `connect` is called, so no connection waits on the call."""
    queries = [query, *sub_queries]
    setup = {**_searched("hybrid", RERANK_CANDIDATES), **_embedding(embedder)}
    with telemetry.span(TRACER, "retrieve", "RETRIEVER", setup) as span:
        vectors, cost = _vectors(queries, embedder)
        with ExitStack() as held, ThreadPoolExecutor(len(queries)) as pool:
            conns = _connected(held, pool, connect, len(queries))
            searched = bounded(conns[0], queries)
            snapshot = _leading(held, conns[0], export=len(searched) > 1)
            corpus_stats = statistics(conns[0])

            @telemetry.handed
            def search(i: int) -> list[list[Scored]]:
                with _joined(conns[i], snapshot) if i else nullcontext():
                    return [
                        dense(conns[i], vectors[i], query_index=i),
                        bm25(conns[i], queries[i], corpus_stats, query_index=i),
                    ]

            searches = [pool.submit(search, i) for i in searched]
            fused = read(conns[0], fuse([ranked for s in searches for ranked in s.result()]))
        span.set_attributes(_retrieved(fused))
    return Retrieval(fused, cost)


def lexical(
    query: str,
    *,
    connect: Callable[[], psycopg.Connection],
    statistics: Callable[[psycopg.Connection], Corpus],
    bm25: Callable[..., list[Scored]] = bm25,
) -> Retrieval:
    """One transaction under ACCESS SHARE, so a reingest waits rather than lands between reads."""
    with telemetry.span(
        TRACER, "retrieve", "RETRIEVER", _searched("bm25", RERANK_CANDIDATES)
    ) as span:
        with ExitStack() as held:
            conn = held.enter_context(opened(connect))
            bounded(conn, [query])
            _leading(held, conn, export=False)
            ranked = read(conn, bm25(conn, query, statistics(conn), query_index=0))
        span.set_attributes(_retrieved(ranked))
    return Retrieval(ranked, 0.0)


def retrieve(
    query: str,
    *,
    sub_queries: Sequence[str] = (),
    connect: Callable[[], psycopg.Connection],
    embedder: Embedder,
    scorer: Scorer,
    statistics: Callable[[psycopg.Connection], Corpus],
    dense: Callable[..., list[Scored]] = dense,
    bm25: Callable[..., list[Scored]] = bm25,
    fuse: Callable[[Sequence[Sequence[Scored]]], list[Scored]] = rrf,
    rerank: Callable[[str, Sequence[Hit], Scorer], Retrieval] = rerank,
    reranking: Callable[[Sequence[Hit]], None] = lambda candidates: None,
) -> Retrieval:
    """`reranking` gets the candidates first, so a caller can bound a rerank however it ends."""
    fused = hybrid(
        query,
        sub_queries=sub_queries,
        connect=connect,
        embedder=embedder,
        statistics=statistics,
        dense=dense,
        bm25=bm25,
        fuse=fuse,
    )
    reranking(fused.ranking)
    reranked = rerank(query, fused.ranking, scorer)
    cost = None
    if fused.cost_usd is not None and reranked.cost_usd is not None:
        cost = fused.cost_usd + reranked.cost_usd
    return Retrieval(reranked.ranking, cost)
