import hashlib
import json

import numpy as np
import pytest

from app import db
from corpora.kilt.parse import parse
from ingest.build_index import NEAREST, build_index, index_version, sample_query
from ingest.chunk import CHUNKER_VERSION
from ingest.embed import batches
from ingest.run_ingest import INSERT_CHUNK, connect, run_ingest
from tests.integration.test_ingest import SOURCE
from tests.unit.test_chunk import tokenize

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
# Chunker version 1; chunks of 512 to 800 tokens overlapping by 10 to 15%; the model's weights in
# float32; RRF at k = 60; the top 50 reranked and the top 8 into the prompt; HNSW built with
# m = 16 and ef_construction = 64 and searched with ef_search = 100. Keys sorted, no spaces.
RECIPE = (
    '{"chunk_overlap_percent":[10,15],"chunk_tokens":[512,800],"chunker_version":"1",'
    '"embedding_model":"Qwen/Qwen3-Embedding-0.6B","embedding_precision":"float32",'
    '"embedding_revision":"97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",'
    '"hnsw_ef_construction":64,"hnsw_ef_search":100,"hnsw_m":16,"prompt_chunks":8,'
    '"rerank_candidates":50,"rrf_k":60}'
)
VERSION = hashlib.sha256(RECIPE.encode()).hexdigest()
INDEXES = {
    "chunks_embedding_hnsw": (
        "hnsw",
        "embedding",
        "halfvec_cosine_ops",
        ["m=16", "ef_construction=64"],
    ),
    "chunks_tsv_gin": ("gin", "tsv", "tsvector_ops", None),
}
DEFINITION = (
    "SELECT a.amname, att.attname, opc.opcname, i.reloptions FROM pg_index x"
    " JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am a ON a.oid = i.relam"
    " JOIN pg_opclass opc ON opc.oid = x.indclass[0]"
    " JOIN pg_attribute att ON att.attrelid = x.indrelid AND att.attnum = x.indkey[0]"
    " WHERE x.indrelid = 'chunks'::regclass AND i.relname = %s"
)


def hashed(**changes):
    inputs = {**json.loads(RECIPE), **changes}
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def fake_version(precision):
    return hashed(
        embedding_model=Fake.model, embedding_revision=Fake.revision, embedding_precision=precision
    )


def late(conn, chunker_version):
    """Write one chunk outside the fixture, as ingest would."""
    late = {"source_doc_id": "late", "paragraph_from": 0, "paragraph_to": 1, "chunk_index": 0}
    conn.execute(
        INSERT_CHUNK,
        {**late, "text": "late", "chunker_version": chunker_version, "source_sha256": ""},
    )


def unit(text):
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest())
    vector = np.random.default_rng(seed).standard_normal(1024)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


class Fake:
    """Embeds a text as a unit vector seeded by its digest, calling `during` before the first."""

    model, revision = "fake/embedder", "f" * 40

    def __init__(self, during=None, precision="float64"):
        self.during, self.precision = during, precision

    def documents(self, texts):
        if self.during:
            self.during()
        for i, text in enumerate(texts):
            yield [i], unit(text)[None]

    def query(self, text):
        return unit(text)


def definitions(conn):
    return {name: conn.execute(DEFINITION, (name,)).fetchone() for name in INDEXES}


def plan(conn, query, params=()):
    """(node type, index name) for every node of the plan for `query`."""
    stack = [conn.execute(f"EXPLAIN (FORMAT JSON) {query}", params).fetchone()[0][0]["Plan"]]
    nodes = []
    while stack:
        node = stack.pop()
        nodes.append((node["Node Type"], node.get("Index Name")))
        stack += node.get("Plans", [])
    return nodes


def test_index_version_is_the_sha256_of_its_inputs_as_sorted_compact_json():
    assert index_version("1", MODEL, REVISION, "float32") == VERSION


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("chunker_version", "2"),
        ("embedding_model", "Qwen/Qwen3-Embedding-4B"),
        ("embedding_revision", "0" * 40),
        ("embedding_precision", "bfloat16"),
        ("chunk_tokens", [512, 801]),
        ("chunk_overlap_percent", [10, 16]),
        ("rrf_k", 61),
        ("rerank_candidates", 51),
        ("prompt_chunks", 9),
        ("hnsw_m", 32),
        ("hnsw_ef_construction", 128),
        ("hnsw_ef_search", 40),
    ],
)
def test_a_change_to_any_input_gives_a_new_index_version(key, value):
    inputs = {**json.loads(RECIPE), key: value}
    named = ("chunker_version", "embedding_model", "embedding_revision", "embedding_precision")
    parameters = {k: v for k, v in inputs.items() if k not in named}
    changed = index_version(*(inputs[k] for k in named), parameters)
    assert changed == hashed(**{key: value})
    assert changed != VERSION


def test_batches_take_the_longest_texts_first_up_to_the_token_budget():
    # Longest first: 10 (index 1), 7 (4), 4 (2), 3 (0), 2 (5), 1 (3). Each batch takes as many
    # texts as fit padded to its first: 12 // 10 = 1, 12 // 7 = 1, 12 // 4 = 3 (lengths 4, 3 and
    # 2 padded to 3 * 4 = 12), and 12 // 1 = 12 for the one text left.
    assert batches([3, 10, 4, 1, 7, 2], 12) == [[1], [4], [2, 0, 5], [3]]


def test_a_text_longer_than_the_budget_runs_alone_and_ties_keep_their_order():
    # 12 // 20 = 0 texts of 20 tokens fit, so it runs alone; then 12 // 5 = 2 texts of 5 a batch.
    assert batches([5, 20, 5, 5], 12) == [[1], [0, 2], [3]]


@pytest.fixture
def scratch():
    """An owner connection on which `documents` and `chunks` are temporary copies holding only
    the ingested fixture, so the real corpus is neither read nor changed."""
    with connect() as conn, conn.transaction(force_rollback=True):
        for table in ("documents", "chunks"):
            conn.execute(
                f"CREATE TEMP TABLE {table} (LIKE public.{table} INCLUDING ALL EXCLUDING INDEXES)"
            )
        run_ingest(SOURCE, parse, tokenize, gold={}, conn=conn)
        yield conn


@pytest.mark.db
def test_the_fixture_is_embedded_stamped_indexed_and_searchable(scratch):
    built = build_index(scratch, Fake())
    version = fake_version("float64")
    rows = scratch.execute(
        "SELECT text, embedding::text, embedding_model, embedding_revision, index_version"
        " FROM chunks"
    ).fetchall()
    # Larkmoor makes 5 chunks and each of the other 11 fixture pages 1: 5 + 11 = 16.
    assert built.embedded == len(rows) == 16
    for text, embedding, *stamps in rows:
        assert stamps == [Fake.model, Fake.revision, version]
        stored = np.array(json.loads(embedding), np.float16)
        assert np.array_equal(stored, unit(text).astype(np.float16))
    assert definitions(scratch) == INDEXES
    # Its own text is the nearest query to Larkmoor's History chunk, [2, 4); all 16 chunks come
    # back, fewer than the 50 asked for.
    sample = sample_query(scratch, Fake(), "Larkmoor > History.\nThe hamlet grew up around a ford.")
    assert sample.chunks[0] == ("9001", 2, 4)
    assert len(sample.chunks) == 16


@pytest.mark.db
def test_a_change_of_precision_embeds_every_chunk_again(scratch):
    build_index(scratch, Fake(precision="float64"))
    rebuilt = build_index(scratch, Fake(precision="bfloat16"))
    # All 16 fixture chunks carry the float64 version, so at bfloat16 all 16 are embedded again.
    assert rebuilt.embedded == 16
    stamps = scratch.execute("SELECT DISTINCT index_version FROM chunks").fetchall()
    assert stamps == [(fake_version("bfloat16"),)]


@pytest.mark.db
def test_a_chunk_written_while_the_build_embeds_fails_the_build(scratch):
    # The 16 fixture chunks are embedded; the one written after they were read is not: 1 of 17.
    with pytest.raises(RuntimeError, match="1 of 17 chunks"):
        build_index(scratch, Fake(during=lambda: late(scratch, CHUNKER_VERSION)))


@pytest.mark.db
def test_a_chunk_from_another_chunker_version_fails_the_build(scratch):
    late(scratch, "0")
    with pytest.raises(RuntimeError, match="1 of 17 chunks"):
        build_index(scratch, Fake())


@pytest.mark.db
def test_every_chunk_is_embedded_and_stamped_with_the_pinned_model_and_index_version():
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT embedding IS NOT NULL, embedding_model, embedding_revision, index_version,"
            " count(*) FROM chunks GROUP BY 1, 2, 3, 4"
        ).fetchall()
    assert [row[:4] for row in rows] == [(True, MODEL, REVISION, VERSION)]
    assert rows[0][4] > 0


@pytest.mark.db
def test_the_indexes_are_built_with_the_parameters_the_index_version_hashes():
    with db.connect() as conn:
        assert definitions(conn) == INDEXES


@pytest.mark.db
def test_a_vector_query_plans_the_hnsw_index_rather_than_a_sequential_scan():
    with db.connect() as conn, conn.transaction():
        conn.execute("SELECT set_config('hnsw.ef_search', '100', true)")
        row = conn.execute(
            "SELECT embedding FROM chunks WHERE embedding IS NOT NULL LIMIT 1"
        ).fetchone()
        assert row, "no chunk has an embedding"
        nodes = plan(conn, NEAREST, {"embedding": row[0], "k": 50})
    assert ("Index Scan", "chunks_embedding_hnsw") in nodes
    assert "Seq Scan" not in [kind for kind, _ in nodes]


@pytest.mark.db
def test_a_text_query_plans_the_gin_index_rather_than_a_sequential_scan():
    with db.connect() as conn:
        query = "SELECT id FROM chunks WHERE tsv @@ plainto_tsquery('english', 'larkmoor')"
        nodes = plan(conn, query)
    assert ("Bitmap Index Scan", "chunks_tsv_gin") in nodes
    assert "Seq Scan" not in [kind for kind, _ in nodes]
