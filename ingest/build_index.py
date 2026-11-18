import hashlib
import json
import time
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg import sql

from .chunk import CHUNKER_VERSION
from .embed import DOCUMENTS_TIMEOUT_S, Embedder
from .run_ingest import against_budget

RRF_K = 60
RERANK_CANDIDATES = 50
PROMPT_CHUNKS = 8
HNSW_EF_SEARCH = 100
HNSW = {"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": HNSW_EF_SEARCH}
HNSW_INDEX = "chunks_embedding_hnsw"
GIN_INDEX = "chunks_tsv_gin"
PROGRESS_SECONDS = 60

PENDING = (
    "SELECT id, text FROM chunks WHERE chunker_version = %(chunker_version)s AND"
    " (embedding IS NULL OR embedding_version IS DISTINCT FROM %(embedding_version)s) ORDER BY id"
)
EMBED = (
    "UPDATE chunks SET embedding = %(embedding)s::halfvec, embedding_model = %(model)s,"
    " embedding_provider = %(provider)s, embedding_version = %(embedding_version)s,"
    " index_version = NULL WHERE id = %(id)s"
)
STALE = (
    "SELECT count(*) FILTER (WHERE embedding IS NULL OR embedding_version IS DISTINCT FROM"
    " %(embedding_version)s), count(*) FILTER (WHERE index_version IS DISTINCT FROM"
    " %(index_version)s), count(*) FROM chunks"
)
RESTAMP = (
    "UPDATE chunks SET index_version = %(index_version)s"
    " WHERE index_version IS DISTINCT FROM %(index_version)s"
)
NEAREST = (
    "SELECT source_doc_id, paragraph_from, paragraph_to FROM chunks"
    " ORDER BY embedding <=> %(embedding)s::halfvec LIMIT %(k)s"
)
# A chunk's length as BM25 scores it: its lexemes, counted with repeats.
LENGTH = "(SELECT sum(cardinality(u.positions)) FROM unnest(tsv) AS u)"
MEAN = f"coalesce(avg(coalesce({LENGTH}, 0)), 0)::float8"
# A corpus's key: its lowest chunk's index version, which hashes the build's configuration rather
# than the corpus, with its lowest and highest chunk ids, which no reingest reuses.
KEYED = "(SELECT index_version FROM chunks ORDER BY id LIMIT 1), min(id), max(id)"
CORPUS_KEY = f"SELECT {KEYED} FROM chunks"
CORPUS = f"SELECT count(*), {MEAN} FROM chunks"
STATISTICS = (
    "INSERT INTO corpus_statistics (index_version, first_chunk, last_chunk, chunks, mean_length)"
    f" SELECT * FROM (SELECT {KEYED}, count(*), {MEAN} FROM chunks HAVING count(*) > 0)"
    " AS built (index_version, first_chunk, last_chunk, chunks, mean_length)"
    " WHERE NOT EXISTS (SELECT FROM corpus_statistics AS s WHERE (s.index_version, s.first_chunk,"
    " s.last_chunk) = (built.index_version, built.first_chunk, built.last_chunk))"
)


@dataclass(frozen=True)
class Built:
    embedding_version: str
    index_version: str
    embedded: int
    tokens: int
    restamped: int
    embed_seconds: float
    index_seconds: float


@dataclass(frozen=True)
class Sample:
    chunks: list[tuple[str, int, int]]
    embed_ms: float
    search_ms: float


def _digest(inputs: Mapping[str, Any]) -> str:
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def embedding_version(chunker_version: str, provider: str, model: str, dimensions: int) -> str:
    """The sha256 of everything that determines a chunk's vector, and nothing else."""
    return _digest(
        {
            "chunker_version": chunker_version,
            "embedding_provider": provider,
            "embedding_model": model,
            "embedding_dimensions": dimensions,
        }
    )


def index_version(embedding_version: str, hnsw: Mapping[str, int] = HNSW) -> str:
    return _digest({"embedding_version": embedding_version, **hnsw})


def versions(embedder: Embedder) -> tuple[str, str]:
    vectors = embedding_version(
        CHUNKER_VERSION, embedder.provider, embedder.model, embedder.dimensions
    )
    return vectors, index_version(vectors)


def build_index(conn: psycopg.Connection, embedder: Embedder) -> Built:
    """Batches commit with no index version, so a stopped build resumes and still rebuilds.

    Restamp and rebuild commit together, so an index version names a built graph.
    """
    vectors, graph = versions(embedder)
    stamp = {
        "chunker_version": CHUNKER_VERSION,
        "model": embedder.model,
        "provider": embedder.provider,
        "embedding_version": vectors,
        "index_version": graph,
    }
    pending = conn.execute(PENDING, stamp).fetchall()
    start = shown = time.monotonic()
    done, counted = 0, embedder.tokens
    try:
        for batch, embeddings in embedder.documents([text for _, text in pending]):
            rows = [
                {**stamp, "id": pending[i][0], "embedding": vector.tolist()}
                for i, vector in zip(batch, embeddings, strict=True)
            ]
            with conn.transaction(), conn.cursor() as cursor:
                cursor.executemany(EMBED, rows)
            done += len(rows)
            if time.monotonic() - shown >= PROGRESS_SECONDS:
                shown = time.monotonic()
                print(
                    f"embedded {done:,} of {len(pending):,} chunks in {shown - start:,.0f} s",
                    flush=True,
                )
    finally:
        # What was paid for prints before any step that can fail, a batch or the rebuild.
        print(
            f"embedded {done:,} of {len(pending):,} chunks, {embedder.tokens - counted:,} tokens"
            f" as the provider counted them, in {time.monotonic() - start:,.0f} s",
            flush=True,
        )
    embedded = time.monotonic()
    with conn.transaction():
        # Self-conflicting, so a second build waits here for the first rather than deadlocking
        # with it when both go on to drop the indexes; reads of the corpus still pass.
        conn.execute("LOCK TABLE chunks IN SHARE ROW EXCLUSIVE MODE")
        unembedded, restamped, total = conn.execute(STALE, stamp).fetchone()
        if unembedded:
            raise RuntimeError(
                f"{unembedded:,} of {total:,} chunks lack an embedding or the stamp of embedding"
                f" version {vectors}"
            )
        if restamped:
            _rebuild(conn, stamp)
        store_statistics(conn)
    return Built(
        vectors,
        graph,
        done,
        embedder.tokens - counted,
        restamped,
        embedded - start,
        time.monotonic() - embedded,
    )


def store_statistics(conn: psycopg.Connection) -> None:
    """Store BM25's statistics for the corpus the chunks hold, once for its key.

    The service reads them and never computes them, so it serves a corpus only once a build has
    stored them.
    """
    conn.execute(STATISTICS)


def sample_query(conn: psycopg.Connection, embedder: Embedder, query: str) -> Sample:
    start = time.perf_counter()
    # Offline, like a batch of documents, so it waits as long as one: a served query's timeout
    # would fail the tool after a build it had already paid for.
    embedding = embedder.query(query, timeout=DOCUMENTS_TIMEOUT_S).tolist()
    embedded = time.perf_counter()
    with conn.transaction():
        conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(HNSW_EF_SEARCH),))
        chunks = conn.execute(NEAREST, {"embedding": embedding, "k": RERANK_CANDIDATES}).fetchall()
    searched = time.perf_counter()
    return Sample(chunks, (embedded - start) * 1000, (searched - embedded) * 1000)


def report(built: Built, size: int, *, budget: int, limit: int) -> str:
    graph = (
        f"restamped {built.restamped:,} chunks with the index version; HNSW (m = {HNSW['hnsw_m']},"
        f" ef_construction = {HNSW['hnsw_ef_construction']}) and GIN indexes rebuilt in"
        f" {built.index_seconds:,.1f} s"
        if built.restamped
        else "every chunk already carries the index version; indexes left as they were"
    )
    return "\n".join(
        [
            f"embedding version: {built.embedding_version}",
            f"index version: {built.index_version}",
            f"embedded {built.embedded:,} chunks, {built.tokens:,} tokens as the provider counted"
            f" them, in {built.embed_seconds:,.0f} s; every chunk is embedded at the embedding"
            " version",
            graph,
            "documents + chunks on disk, indexes included:"
            f" {against_budget(size, budget=budget, limit=limit)}",
        ]
    )


def sampled(sample: Sample, gold: Mapping[str, Collection[int]]) -> str:
    ranks = [
        str(rank)
        for rank, (page, first, end) in enumerate(sample.chunks, 1)
        if any(first <= i < end for i in gold.get(page, ()))
    ]
    return (
        f"sample query: embedded in {sample.embed_ms:,.0f} ms, {len(sample.chunks)} chunks"
        f" found in {sample.search_ms:,.1f} ms at ef_search {HNSW_EF_SEARCH}; chunks covering"
        f" a gold paragraph at ranks {', '.join(ranks) or 'none'}"
    )


def _rebuild(conn: psycopg.Connection, stamp: Mapping[str, str]) -> None:
    schema = conn.execute(
        "SELECT relnamespace::regnamespace::text FROM pg_class WHERE oid = 'chunks'::regclass"
    ).fetchone()[0]
    for name in (HNSW_INDEX, GIN_INDEX):
        conn.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(schema, name)))
    conn.execute(RESTAMP, stamp)
    conn.execute(
        sql.SQL(
            "CREATE INDEX {} ON chunks USING hnsw (embedding halfvec_cosine_ops)"
            " WITH (m = {}, ef_construction = {})"
        ).format(sql.Identifier(HNSW_INDEX), HNSW["hnsw_m"], HNSW["hnsw_ef_construction"])
    )
    conn.execute(
        sql.SQL("CREATE INDEX {} ON chunks USING gin (tsv)").format(sql.Identifier(GIN_INDEX))
    )
    conn.execute("ANALYZE chunks")
