"""Hybrid retrieval: dense and BM25 arms, fused by Reciprocal Rank Fusion, then reranked.

`hybrid` returns the whole fused ranking and `retrieve` that ranking reranked, as deep as fusion
keeps it, because retrieval is measured over all of it; `prompt_chunks` cuts either to the prompt's
chunks afterwards. Each stage takes its collaborators as arguments and records its own span.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Protocol

import psycopg
from opentelemetry import trace
from psycopg.rows import tuple_row

from app import telemetry
from ingest.build_index import HNSW_EF_SEARCH, PROMPT_CHUNKS, RERANK_CANDIDATES, RRF_K
from ingest.embed import Embedder, EmbeddingFailed
from ingest.run_ingest import TEXT_SEARCH_CONFIG

BM25_K1 = 1.2
BM25_B = 0.75
RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
RERANK_BATCH = 1

TRACER = trace.get_tracer(__name__)

COLUMNS = "id, source_doc_id, paragraph_from, paragraph_to, text, index_version"
LENGTH = "(SELECT sum(cardinality(u.positions)) FROM unnest(tsv) AS u)"
DENSE = (
    f"SELECT {COLUMNS}, similarity FROM (SELECT {COLUMNS},"
    " 1 - (embedding <=> %(embedding)s::halfvec) AS similarity FROM chunks"
    " WHERE embedding IS NOT NULL ORDER BY embedding <=> %(embedding)s::halfvec LIMIT %(k)s)"
    " AS nearest ORDER BY similarity DESC, id"
)
CORPUS = f"SELECT count(*), coalesce(avg(coalesce({LENGTH}, 0)), 0)::float8 FROM chunks"
CORPUS_KEY = (
    "SELECT (SELECT index_version FROM chunks ORDER BY id LIMIT 1), min(id), max(id) FROM chunks"
)
BM25 = rf"""
WITH query AS MATERIALIZED (
    SELECT terms, (
        SELECT string_agg('''' || replace(replace(term, '\', '\\'), '''', '''''') || '''', ' | ')
        FROM unnest(terms) AS term
    )::tsquery AS any_term
    FROM (SELECT tsvector_to_array(to_tsvector('{TEXT_SEARCH_CONFIG}', %(query)s)) AS terms) AS q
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
SELECT {COLUMNS}, score FROM scored JOIN chunks USING (id)
ORDER BY score DESC, id
"""


@dataclass(frozen=True)
class Hit:
    """A chunk, and the score the stage that ranked it gave it."""

    chunk_id: int
    source_doc_id: str
    paragraph_from: int
    paragraph_to: int
    text: str
    index_version: str | None
    score: float


@dataclass(frozen=True)
class Corpus:
    """What BM25 needs of the whole corpus: the chunk count and their mean length in lexemes."""

    chunks: int
    mean_length: float


class Scorer(Protocol):
    """A reranker: one relevance score per text for `query`, higher meaning more relevant."""

    model: str

    def __call__(self, query: str, texts: Sequence[str]) -> Sequence[float]: ...


Ranking = list[Hit]


def _searched(method: str, k: int) -> dict[str, Any]:
    """A search's attributes under both conventions: how it ranks, and how deep."""
    return {
        "rag.retrieval.method": method,
        "rag.retrieval.k": k,
        "gen_ai.operation.name": "retrieval",
        "gen_ai.retrieval.top_k": k,
    }


def _found(hits: Sequence[Hit]) -> dict[str, list]:
    """The span attributes for `hits`: their chunk ids and scores, in rank order."""
    return {
        "rag.retrieval.doc_ids": [str(hit.chunk_id) for hit in hits],
        "rag.retrieval.scores": [hit.score for hit in hits],
    }


def _rows(
    conn: psycopg.Connection, query: str, params: Mapping[str, Any] | None = None
) -> list[tuple[Any, ...]]:
    """`query`'s rows as tuples, whatever row factory `conn` was opened with."""
    with conn.cursor(row_factory=tuple_row) as cursor:
        return cursor.execute(query, params).fetchall()


def corpus(conn: psycopg.Connection) -> Corpus:
    """The chunk count and mean chunk length that BM25 scores against."""
    return Corpus(*_rows(conn, CORPUS)[0])


class CorpusCache:
    """`corpus` for a connection, computed again whenever the chunks may have changed.

    Chunk ids are never reused, so the key's id range moves with every ingest and catches a
    reingest that leaves the configuration, and with it the index version, unchanged.
    """

    def __init__(self) -> None:
        self._key: tuple[Any, ...] | None = None
        self._corpus: Corpus | None = None

    def __call__(self, conn: psycopg.Connection) -> Corpus:
        key = _rows(conn, CORPUS_KEY)[0]
        if key != self._key:
            self._corpus, self._key = corpus(conn), key
        return self._corpus


def _embedding(embedder: Embedder) -> dict[str, str]:
    """The embedding model's attributes under both conventions."""
    return dict.fromkeys(("embedding.model", "embedding.model_name"), embedder.model)


def _vector(query: str, embedder: Embedder) -> list[float]:
    """`query`'s vector, from one embedding call traced as a client span of its own.

    A call that fails records why: the status of an error response, as every client span does, or
    the check that refused the reply. A timeout or a lost connection is named by its error type, and
    either way the span's duration is how long the call took.
    """
    called = {
        **_embedding(embedder),
        "gen_ai.operation.name": "embeddings",
        "gen_ai.provider.name": telemetry.provider_named(embedder.provider),
        "gen_ai.request.model": embedder.model,
    }
    with telemetry.span(TRACER, "embed", "EMBEDDING", called, trace.SpanKind.CLIENT) as span:
        try:
            vector = embedder.query(query)
        except EmbeddingFailed as error:
            if error.refusal is not None:
                span.set_attribute("app.embedding.refusal", error.refusal)
            raise
    return vector.tolist()


def dense(
    conn: psycopg.Connection, query: str, embedder: Embedder, k: int = RERANK_CANDIDATES
) -> Ranking:
    """The `k` chunks whose embeddings are nearest `query`'s, scored by cosine similarity.

    An HNSW scan returns at most `HNSW_EF_SEARCH` rows, so a deeper `k` is refused rather than
    returned short.
    """
    if k > HNSW_EF_SEARCH:
        raise ValueError(f"k = {k} is deeper than hnsw.ef_search = {HNSW_EF_SEARCH} can return")
    embedding = _vector(query, embedder)
    with telemetry.span(
        TRACER, "retrieve.dense", "RETRIEVER", _searched("dense", k), trace.SpanKind.CLIENT
    ) as span:
        with conn.transaction():
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(HNSW_EF_SEARCH),))
            hits = [Hit(*row) for row in _rows(conn, DENSE, {"embedding": embedding, "k": k})]
        span.set_attributes(_found(hits))
    return hits


def bm25(
    conn: psycopg.Connection, query: str, corpus: Corpus, k: int = RERANK_CANDIDATES
) -> Ranking:
    """The `k` chunks with the highest Okapi BM25 scores for any of `query`'s english lexemes.

    Terms are summed in byte order, so chunks whose terms score alike tie exactly under any plan.
    `corpus` takes a pass over every chunk, so callers take it from a `CorpusCache`, not per query.
    """
    with telemetry.span(
        TRACER, "retrieve.bm25", "RETRIEVER", _searched("bm25", k), trace.SpanKind.CLIENT
    ) as span:
        params = {
            "query": query,
            "chunks": float(corpus.chunks),
            "mean_length": corpus.mean_length,
            "k1": BM25_K1,
            "b": BM25_B,
            "k": k,
        }
        hits = [Hit(*row) for row in _rows(conn, BM25, params)]
        span.set_attributes(_found(hits))
    return hits


def rrf(
    rankings: Sequence[Sequence[Hit]], k: int = RRF_K, depth: int = RERANK_CANDIDATES
) -> Ranking:
    """The `depth` best chunks by Reciprocal Rank Fusion, the sum over rankings of 1 / (k + rank).

    Ranks count from 1 and the sums are exact fractions, so chunks tie only when their sums are
    equal. A tie goes to the smaller chunk id, whatever order the rankings come in.
    """
    method = {"rag.retrieval.method": "rrf", "rag.retrieval.k": depth, "rag.retrieval.rrf_k": k}
    with telemetry.span(TRACER, "retrieve.fuse", "CHAIN", method) as span:
        sums: defaultdict[int, Fraction] = defaultdict(Fraction)
        hits: dict[int, Hit] = {}
        for ranking in rankings:
            for rank, hit in enumerate(ranking, 1):
                sums[hit.chunk_id] += Fraction(1, k + rank)
                hits.setdefault(hit.chunk_id, hit)
        best = sorted(sums, key=lambda chunk_id: (-sums[chunk_id], chunk_id))[:depth]
        fused = [replace(hits[chunk_id], score=float(sums[chunk_id])) for chunk_id in best]
        span.set_attributes(_found(fused))
    return fused


class Reranker:
    """`model` at `revision` as a cross-encoder, weights at `precision`, with its files' prompt."""

    precision = "float32"

    def __init__(self, model: str = RERANKER_MODEL, revision: str = RERANKER_REVISION):
        import torch
        from sentence_transformers import CrossEncoder

        self.model, self.revision = model, revision
        self._cross_encoder = CrossEncoder(
            model,
            revision=revision,
            device="cpu",
            model_kwargs={"dtype": getattr(torch, self.precision)},
        )

    def __call__(self, query: str, texts: Sequence[str]) -> list[float]:
        """The log-odds, from the yes and no logits, that each text is relevant to `query`."""
        pairs = [(query, text) for text in texts]
        return self._cross_encoder.predict(
            pairs, batch_size=RERANK_BATCH, show_progress_bar=False
        ).tolist()


def rerank(query: str, candidates: Sequence[Hit], scorer: Scorer) -> Ranking:
    """`candidates` scored by `scorer` and sorted best first, equal scores in their given order."""
    ids = [str(hit.chunk_id) for hit in candidates]
    given = {
        "reranker.model_name": scorer.model,
        "rag.rerank.model": scorer.model,
        "rag.rerank.input_ids": ids,
    }
    with telemetry.span(TRACER, "rerank", "RERANKER", given) as span:
        texts = [hit.text for hit in candidates]
        scores = [float(score) for score in scorer(query, texts)] if texts else []
        scored = [replace(hit, score=s) for hit, s in zip(candidates, scores, strict=True)]
        ranked = sorted(scored, key=lambda hit: -hit.score)
        span.set_attributes(
            {
                "rag.rerank.scores": scores,
                "rag.rerank.top_n": len(ranked),
                "reranker.top_k": len(ranked),
            }
        )
    return ranked


def prompt_chunks(ranking: Sequence[Hit], n: int = PROMPT_CHUNKS) -> Ranking:
    """The first `n` chunks of a ranking, fused or reranked, for the prompt; it is left whole."""
    return list(ranking[:n])


def hybrid(
    query: str,
    *,
    conn: psycopg.Connection,
    embedder: Embedder,
    statistics: Callable[[psycopg.Connection], Corpus],
    dense: Callable[[psycopg.Connection, str, Embedder], Ranking] = dense,
    bm25: Callable[[psycopg.Connection, str, Corpus], Ranking] = bm25,
    fuse: Callable[[Sequence[Sequence[Hit]]], Ranking] = rrf,
) -> Ranking:
    """`query`'s fused ranking, not reranked, as deep as fusion keeps it; any stage may be replaced.

    Both arms and the statistics are read in one transaction that first takes ACCESS SHARE on
    `chunks`, so a reingest's TRUNCATE or a rebuild's DROP INDEX waits rather than lands between.
    """
    setup = {**_searched("hybrid", RERANK_CANDIDATES), **_embedding(embedder)}
    with telemetry.span(TRACER, "retrieve", "RETRIEVER", setup) as span:
        with conn.transaction():
            conn.execute("LOCK TABLE chunks IN ACCESS SHARE MODE")
            fused = fuse([dense(conn, query, embedder), bm25(conn, query, statistics(conn))])
        span.set_attributes(_found(fused))
        if len(versions := {hit.index_version for hit in fused}) == 1 and None not in versions:
            span.set_attribute("rag.index.version", versions.pop())
    return fused


def retrieve(
    query: str,
    *,
    conn: psycopg.Connection,
    embedder: Embedder,
    scorer: Scorer,
    statistics: Callable[[psycopg.Connection], Corpus],
    dense: Callable[[psycopg.Connection, str, Embedder], Ranking] = dense,
    bm25: Callable[[psycopg.Connection, str, Corpus], Ranking] = bm25,
    fuse: Callable[[Sequence[Sequence[Hit]]], Ranking] = rrf,
    rerank: Callable[[str, Sequence[Hit], Scorer], Ranking] = rerank,
) -> Ranking:
    """`query`'s hybrid ranking reranked by `scorer`; any stage may be replaced."""
    fused = hybrid(
        query,
        conn=conn,
        embedder=embedder,
        statistics=statistics,
        dense=dense,
        bm25=bm25,
        fuse=fuse,
    )
    return rerank(query, fused, scorer)
