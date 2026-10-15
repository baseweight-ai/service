"""Embed and stamp every chunk, then build the HNSW index on `embedding` and GIN on `tsv`."""

import hashlib
import json
import time
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg
from psycopg import sql

from .chunk import CHUNKER_VERSION
from .run_ingest import MIB

if TYPE_CHECKING:
    from .embed import Embedder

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
    " embedding_revision = %(revision)s, embedding_version = %(embedding_version)s,"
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


@dataclass(frozen=True)
class Built:
    embedding_version: str
    index_version: str
    embedded: int
    restamped: int
    embed_seconds: float
    index_seconds: float


@dataclass(frozen=True)
class Sample:
    chunks: list[tuple[str, int, int]]
    embed_ms: float
    search_ms: float


def _digest(inputs: Mapping[str, Any]) -> str:
    """The sha256, in hex, of `inputs` as compact JSON with sorted keys."""
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def embedding_version(chunker_version: str, model: str, revision: str, precision: str) -> str:
    """The sha256 of everything that determines a chunk's vector, and nothing else."""
    return _digest(
        {
            "chunker_version": chunker_version,
            "embedding_model": model,
            "embedding_revision": revision,
            "embedding_precision": precision,
        }
    )


def index_version(embedding_version: str, hnsw: Mapping[str, int] = HNSW) -> str:
    """The sha256 of `embedding_version` and the HNSW build and search parameters."""
    return _digest({"embedding_version": embedding_version, **hnsw})


def build_index(conn: psycopg.Connection, embedder: "Embedder") -> Built:
    """Embed the chunks whose vectors are stale, then restamp and rebuild if the graph is.

    Each embedded batch commits with its embedding version and no index version, so a stopped
    build resumes without embedding a chunk twice and still rebuilds afterwards. The restamp and
    the rebuild commit together, so a row's index version means the graph was built under it;
    when every row already carries the current one, the indexes are left as they are.
    """
    model, revision = embedder.model, embedder.revision
    vectors = embedding_version(CHUNKER_VERSION, model, revision, embedder.precision)
    stamp = {
        "chunker_version": CHUNKER_VERSION,
        "model": model,
        "revision": revision,
        "embedding_version": vectors,
        "index_version": index_version(vectors),
    }
    pending = conn.execute(PENDING, stamp).fetchall()
    start = shown = time.monotonic()
    done = 0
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
    embedded = time.monotonic()
    with conn.transaction():
        conn.execute("LOCK TABLE chunks IN SHARE MODE")
        unembedded, restamped, total = conn.execute(STALE, stamp).fetchone()
        if unembedded:
            raise RuntimeError(
                f"{unembedded:,} of {total:,} chunks lack an embedding or the stamp of embedding"
                f" version {vectors}"
            )
        if restamped:
            _rebuild(conn, stamp)
    return Built(
        vectors,
        stamp["index_version"],
        done,
        restamped,
        embedded - start,
        time.monotonic() - embedded,
    )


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
            f"embedded {built.embedded:,} chunks in {built.embed_seconds:,.0f} s;"
            " every chunk is embedded at the embedding version",
            graph,
            f"sample query: embedded in {sample.embed_ms:,.0f} ms, {len(sample.chunks)} chunks"
            f" found in {sample.search_ms:,.1f} ms at ef_search {HNSW_EF_SEARCH}; chunks covering"
            f" a gold paragraph at ranks {', '.join(ranks) or 'none'}",
            f"documents + chunks on disk, indexes included: {size / MIB:,.1f} MiB,"
            f" {size / budget:.1%} of the {budget / MIB:,.1f} MiB budget for the index, which is"
            f" {budget / limit:.0%} of the {limit / MIB:,.0f} MiB storage limit",
        ]
    )


def _rebuild(conn: psycopg.Connection, stamp: Mapping[str, str]) -> None:
    """Drop both indexes beside `chunks`, restamp it, recreate them and refresh its statistics."""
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
