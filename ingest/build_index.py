"""Embed and stamp every chunk, then build the HNSW index on `embedding` and the GIN index on `tsv`.
"""

import hashlib
import json
import time
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg
from psycopg import sql

from .chunk import CHUNKER_VERSION, MAX_OVERLAP_PERCENT, MAX_TOKENS, MIN_OVERLAP_PERCENT, MIN_TOKENS
from .run_ingest import MIB

if TYPE_CHECKING:
    from .embed import Embedder

RRF_K = 60
RERANK_CANDIDATES = 50
PROMPT_CHUNKS = 8
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64
HNSW_EF_SEARCH = 100
PARAMETERS = {
    "chunk_tokens": [MIN_TOKENS, MAX_TOKENS],
    "chunk_overlap_percent": [MIN_OVERLAP_PERCENT, MAX_OVERLAP_PERCENT],
    "rrf_k": RRF_K,
    "rerank_candidates": RERANK_CANDIDATES,
    "prompt_chunks": PROMPT_CHUNKS,
    "hnsw_m": HNSW_M,
    "hnsw_ef_construction": HNSW_EF_CONSTRUCTION,
    "hnsw_ef_search": HNSW_EF_SEARCH,
}
HNSW_INDEX = "chunks_embedding_hnsw"
GIN_INDEX = "chunks_tsv_gin"
PROGRESS_SECONDS = 60

PENDING = (
    "SELECT id, text FROM chunks WHERE chunker_version = %(chunker_version)s"
    " AND (embedding IS NULL OR index_version IS DISTINCT FROM %(version)s) ORDER BY id"
)
EMBED = (
    "UPDATE chunks SET embedding = %(embedding)s::halfvec, embedding_model = %(model)s,"
    " embedding_revision = %(revision)s, index_version = %(version)s WHERE id = %(id)s"
)
UNSTAMPED = (
    "SELECT count(*) FILTER (WHERE embedding IS NULL OR index_version IS DISTINCT FROM"
    " %(version)s), count(*) FROM chunks"
)
NEAREST = (
    "SELECT source_doc_id, paragraph_from, paragraph_to FROM chunks"
    " ORDER BY embedding <=> %(embedding)s::halfvec LIMIT %(k)s"
)


@dataclass(frozen=True)
class Built:
    index_version: str
    embedded: int
    embed_seconds: float
    index_seconds: float


@dataclass(frozen=True)
class Sample:
    chunks: list[tuple[str, int, int]]
    embed_ms: float
    search_ms: float


def index_version(
    chunker_version: str,
    model: str,
    revision: str,
    precision: str,
    parameters: Mapping[str, Any] = PARAMETERS,
) -> str:
    """The sha256 of the chunker version, model, revision, precision and `parameters` as sorted
    JSON."""
    inputs = {
        "chunker_version": chunker_version,
        "embedding_model": model,
        "embedding_revision": revision,
        "embedding_precision": precision,
        **parameters,
    }
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def build_index(conn: psycopg.Connection, embedder: "Embedder") -> Built:
    """Embed and stamp the chunks that need it, then check every chunk and rebuild the indexes."""
    model, revision = embedder.model, embedder.revision
    version = index_version(CHUNKER_VERSION, model, revision, embedder.precision)
    stamp = {
        "chunker_version": CHUNKER_VERSION,
        "model": model,
        "revision": revision,
        "version": version,
    }
    pending = conn.execute(PENDING, stamp).fetchall()
    start = shown = time.monotonic()
    done = 0
    for batch, vectors in embedder.documents([text for _, text in pending]):
        rows = [
            {**stamp, "id": pending[i][0], "embedding": vector.tolist()}
            for i, vector in zip(batch, vectors, strict=True)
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
    embedded = time.monotonic()
    with conn.transaction():
        conn.execute("LOCK TABLE chunks IN SHARE MODE")
        unstamped, total = conn.execute(UNSTAMPED, stamp).fetchone()
        if unstamped:
            raise RuntimeError(
                f"{unstamped:,} of {total:,} chunks lack an embedding or the stamp of index"
                f" version {version}"
            )
        _rebuild(conn)
    return Built(version, done, embedded - start, time.monotonic() - embedded)


def sample_query(conn: psycopg.Connection, embedder: "Embedder", query: str) -> Sample:
    """The chunks nearest `query`, as many as are reranked, and the time to embed and search."""
    start = time.perf_counter()
    embedding = embedder.query(query).tolist()
    embedded = time.perf_counter()
    with conn.transaction():
        conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(HNSW_EF_SEARCH),))
        chunks = conn.execute(NEAREST, {"embedding": embedding, "k": RERANK_CANDIDATES}).fetchall()
    searched = time.perf_counter()
    return Sample(chunks, (embedded - start) * 1000, (searched - embedded) * 1000)


def report(
    built: Built,
    sample: Sample,
    gold: Mapping[str, Collection[int]],
    size: int,
    *,
    budget: int,
    limit: int,
) -> str:
    """The build, the sample query against its gold paragraphs, and the size on disk."""
    ranks = [
        str(rank)
        for rank, (page, first, end) in enumerate(sample.chunks, 1)
        if any(first <= i < end for i in gold.get(page, ()))
    ]
    return "\n".join(
        [
            f"index version: {built.index_version}",
            f"embedded {built.embedded:,} chunks in {built.embed_seconds:,.0f} s;"
            " every chunk is embedded and stamped",
            f"HNSW (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION}) and GIN indexes"
            f" rebuilt in {built.index_seconds:,.1f} s",
            f"sample query: embedded in {sample.embed_ms:,.0f} ms, {len(sample.chunks)} chunks"
            f" found in {sample.search_ms:,.1f} ms at ef_search {HNSW_EF_SEARCH}; chunks covering"
            f" a gold paragraph at ranks {', '.join(ranks) or 'none'}",
            f"documents + chunks on disk, indexes included: {size / MIB:,.1f} MiB,"
            f" {size / budget:.1%} of the {budget / MIB:,.1f} MiB budget for the index, which is"
            f" {budget / limit:.0%} of the {limit / MIB:,.0f} MiB storage limit",
        ]
    )


def _rebuild(conn: psycopg.Connection) -> None:
    """Drop and recreate both indexes beside `chunks`, then refresh its statistics."""
    schema = conn.execute(
        "SELECT relnamespace::regnamespace::text FROM pg_class WHERE oid = 'chunks'::regclass"
    ).fetchone()[0]
    for name in (HNSW_INDEX, GIN_INDEX):
        conn.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(schema, name)))
    conn.execute(
        sql.SQL(
            "CREATE INDEX {} ON chunks USING hnsw (embedding halfvec_cosine_ops)"
            " WITH (m = {}, ef_construction = {})"
        ).format(sql.Identifier(HNSW_INDEX), HNSW_M, HNSW_EF_CONSTRUCTION)
    )
    conn.execute(
        sql.SQL("CREATE INDEX {} ON chunks USING gin (tsv)").format(sql.Identifier(GIN_INDEX))
    )
    conn.execute("ANALYZE chunks")
