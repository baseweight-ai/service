import hashlib
import json

import numpy as np
import pytest

from app import db
from corpora.kilt.parse import parse
from ingest.build_index import (
    CORPUS,
    CORPUS_KEY,
    HNSW,
    NEAREST,
    build_index,
    embedding_version,
    index_version,
    sample_query,
    versions,
)
from ingest.chunk import CHUNKER_VERSION
from ingest.embed import EmbeddingFailed
from ingest.run_ingest import INSERT_CHUNK, connect, run_ingest, search_indexes
from tests.integration.test_ingest import SOURCE
from tests.unit.test_chunk import tokenize

MODEL = "Qwen/Qwen3-Embedding-0.6B"
PROVIDER = "api.deepinfra.com"
DIMENSIONS = 1_024
CORPUS_CHUNKS = 29_907


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def embedding_recipe(chunker_version="1", provider=PROVIDER, model=MODEL, dimensions=DIMENSIONS):
    return (
        f'{{"chunker_version":"{chunker_version}","embedding_dimensions":{dimensions},'
        f'"embedding_model":"{model}","embedding_provider":"{provider}"}}'
    )


def index_recipe(embedding_version, hnsw_m=16, hnsw_ef_construction=64, hnsw_ef_search=100):
    return (
        f'{{"embedding_version":"{embedding_version}",'
        f'"hnsw_ef_construction":{hnsw_ef_construction},"hnsw_ef_search":{hnsw_ef_search},'
        f'"hnsw_m":{hnsw_m}}}'
    )


# Chunker version 1 and the pinned model at DeepInfra's endpoint, asked for 1,024 dimensions;
# then that embedding version and HNSW built with m = 16 and ef_construction = 64 and searched
# with ef_search = 100.
EMBEDDING_VERSION = sha(embedding_recipe())
INDEX_VERSION = sha(index_recipe(EMBEDDING_VERSION))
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
    """Tokens are characters; vectors are 1,024-dimensional whatever it names, as the column is."""

    def __init__(self, model=MODEL, provider=PROVIDER, dimensions=DIMENSIONS, during=None):
        self.model, self.provider, self.dimensions = model, provider, dimensions
        self.during, self.embedded, self.tokens, self.waited = during, 0, 0, None
        # Its queries are embedded as written, behind no prompt.
        self.query_prompt = ""

    def documents(self, texts):
        if self.during:
            self.during()
        for i, text in enumerate(texts):
            self.embedded += 1
            self.tokens += len(text)
            yield [i], unit(text)[None]

    def document(self, text):
        return unit(text), len(text)

    def query(self, text, timeout=None):
        self.waited = timeout
        return unit(text)

    def queries(self, texts):
        return np.array([unit(text) for text in texts]), sum(map(len, texts))


def definitions(conn):
    return {name: conn.execute(DEFINITION, (name,)).fetchone() for name in INDEXES}


def oids(conn):
    """The OID of each index, which a rebuild replaces."""
    return [conn.execute("SELECT to_regclass(%s)::oid", (name,)).fetchone()[0] for name in INDEXES]


def vectors(conn):
    return dict(conn.execute("SELECT id, embedding::text FROM chunks").fetchall())


def stamps(conn):
    return set(conn.execute("SELECT embedding_version, index_version FROM chunks").fetchall())


def plan(conn, query, params=()):
    """(node type, index name) for every node of the plan for `query`."""
    stack = [conn.execute(f"EXPLAIN (FORMAT JSON) {query}", params).fetchone()[0][0]["Plan"]]
    nodes = []
    while stack:
        node = stack.pop()
        nodes.append((node["Node Type"], node.get("Index Name")))
        stack += node.get("Plans", [])
    return nodes


VECTOR_CHANGES = [
    ("chunker_version", "2"),
    ("provider", "api.example.com"),
    ("model", "Qwen/Qwen3-Embedding-4B"),
    ("dimensions", 512),
]
GRAPH_CHANGES = [("hnsw_m", 32), ("hnsw_ef_construction", 128), ("hnsw_ef_search", 40)]


def test_the_embedding_version_is_the_sha256_of_what_determines_a_vector():
    assert embedding_version("1", PROVIDER, MODEL, DIMENSIONS) == EMBEDDING_VERSION


def test_the_index_version_is_the_sha256_of_the_embedding_version_and_the_graph_parameters():
    assert index_version(EMBEDDING_VERSION) == INDEX_VERSION


@pytest.mark.parametrize(("key", "value"), VECTOR_CHANGES)
def test_a_change_to_what_determines_a_vector_gives_new_versions(key, value):
    inputs = {
        "chunker_version": "1",
        "provider": PROVIDER,
        "model": MODEL,
        "dimensions": DIMENSIONS,
    }
    changed = embedding_version(**{**inputs, key: value})
    assert changed == sha(embedding_recipe(**{key: value}))
    assert changed != EMBEDDING_VERSION
    assert index_version(changed) == sha(index_recipe(changed))
    assert index_version(changed) != INDEX_VERSION


@pytest.mark.parametrize(("key", "value"), GRAPH_CHANGES)
def test_a_change_to_a_graph_parameter_gives_a_new_index_version_only(key, value):
    changed = index_version(EMBEDDING_VERSION, {**HNSW, key: value})
    assert changed == sha(index_recipe(EMBEDDING_VERSION, **{key: value}))
    assert changed != INDEX_VERSION


def test_an_embedder_implies_the_versions_of_its_provider_model_and_dimensions():
    assert versions(Fake()) == (EMBEDDING_VERSION, INDEX_VERSION)


@pytest.mark.parametrize(("key", "value"), VECTOR_CHANGES[1:])
def test_each_of_an_embedders_names_enters_the_embedding_version_under_its_own_key(key, value):
    changed = sha(embedding_recipe(**{key: value}))
    assert versions(Fake(**{key: value})) == (changed, sha(index_recipe(changed)))


def temporary(conn, *tables):
    """Shadow each of `tables` with an empty temporary copy until the transaction ends."""
    for table in tables:
        conn.execute(
            f"CREATE TEMP TABLE {table} (LIKE public.{table} INCLUDING ALL EXCLUDING INDEXES)"
        )


@pytest.fixture
def scratch():
    """The fixture in temporary tables, so the real corpus is neither read nor changed."""
    with connect() as conn, conn.transaction(force_rollback=True):
        temporary(conn, "documents", "chunks", "corpus_statistics")
        run_ingest(SOURCE, parse, tokenize, gold={}, conn=conn)
        yield conn


@pytest.mark.db
def test_the_build_stores_the_statistics_of_the_corpus_it_stamps_under_its_key_once(scratch):
    build_index(scratch, Fake())
    key = scratch.execute(CORPUS_KEY).fetchone()
    assert key[0] == INDEX_VERSION
    # A second build finds every chunk stamped and the row stored, and stores no other.
    build_index(scratch, Fake())
    stored = scratch.execute("SELECT * FROM corpus_statistics").fetchall()
    assert stored == [(*key, *scratch.execute(CORPUS).fetchone())]


@pytest.mark.db
def test_the_fixture_is_embedded_stamped_indexed_and_searchable(scratch):
    fake = Fake()
    built = build_index(scratch, fake)
    assert (built.embedding_version, built.index_version) == (EMBEDDING_VERSION, INDEX_VERSION)
    rows = scratch.execute(
        "SELECT text, embedding::text, embedding_model, embedding_provider, embedding_version,"
        " index_version FROM chunks"
    ).fetchall()
    # Larkmoor makes 5 chunks and each of the other 11 fixture pages 1: 5 + 11 = 16, all new, so
    # all 16 are embedded and stamped.
    assert fake.embedded == built.embedded == built.restamped == len(rows) == 16
    # The fake counts each text's characters as its tokens, so the build embedded all of theirs.
    assert built.tokens == sum(len(text) for text, *_ in rows)
    for text, embedding, *stamped in rows:
        assert stamped == [MODEL, PROVIDER, EMBEDDING_VERSION, INDEX_VERSION]
        stored = np.array(json.loads(embedding), np.float16)
        assert np.array_equal(stored, unit(text).astype(np.float16))
    assert definitions(scratch) == INDEXES
    # Its own text is the nearest query to Larkmoor's History chunk, [2, 4); all 16 chunks come
    # back, fewer than the 50 asked for.
    sampler = Fake()
    sample = sample_query(
        scratch, sampler, "Larkmoor > History.\nThe hamlet grew up around a ford."
    )
    assert sample.chunks[0] == ("9001", 2, 4)
    assert len(sample.chunks) == 16
    # The sample query is as offline as the build, so it waits as long as a batch does, 60 s.
    assert sampler.waited == 60.0


@pytest.mark.db
def test_a_second_build_with_nothing_changed_embeds_restamps_and_rebuilds_nothing(scratch):
    build_index(scratch, Fake())
    before, indexes = vectors(scratch), oids(scratch)
    again = Fake()
    built = build_index(scratch, again)
    assert (again.embedded, built.embedded, built.restamped) == (0, 0, 0)
    assert vectors(scratch) == before
    assert stamps(scratch) == {(EMBEDDING_VERSION, INDEX_VERSION)}
    assert oids(scratch) == indexes


@pytest.mark.db
@pytest.mark.parametrize(("key", "value"), GRAPH_CHANGES)
def test_a_graph_parameter_change_restamps_and_rebuilds_but_embeds_nothing(
    scratch, monkeypatch, key, value
):
    build_index(scratch, Fake())
    before, indexes = vectors(scratch), oids(scratch)
    monkeypatch.setitem(HNSW, key, value)
    again = Fake()
    built = build_index(scratch, again)
    # Every one of the 16 fixture chunks keeps its vector and its embedding version, and takes
    # the index version of the new graph parameters.
    assert (again.embedded, built.embedded, built.restamped) == (0, 0, 16)
    assert vectors(scratch) == before
    assert stamps(scratch) == {
        (EMBEDDING_VERSION, sha(index_recipe(EMBEDDING_VERSION, **{key: value})))
    }
    built_with = [f"m={HNSW['hnsw_m']}", f"ef_construction={HNSW['hnsw_ef_construction']}"]
    hnsw_index = INDEXES["chunks_embedding_hnsw"][:3]
    assert definitions(scratch)["chunks_embedding_hnsw"] == (*hnsw_index, built_with)
    assert all(new != old for new, old in zip(oids(scratch), indexes, strict=True))


@pytest.mark.db
@pytest.mark.parametrize(("key", "value"), VECTOR_CHANGES[1:])
def test_a_change_of_provider_model_or_dimensions_embeds_every_chunk_again(scratch, key, value):
    build_index(scratch, Fake())
    changed = Fake(**{key: value})
    built = build_index(scratch, changed)
    # All 16 fixture chunks carry the first build's embedding version, so all 16 are embedded
    # again and stamped with the versions of the changed input.
    assert (changed.embedded, built.embedded, built.restamped) == (16, 16, 16)
    version = sha(embedding_recipe(**{key: value}))
    assert stamps(scratch) == {(version, sha(index_recipe(version)))}


@pytest.mark.db
def test_a_chunk_written_while_the_build_embeds_fails_the_build(scratch, capsys):
    fake = Fake(during=lambda: late(scratch, CHUNKER_VERSION))
    # The 16 fixture chunks are embedded; the one written after they were read is not: 1 of 17.
    with pytest.raises(RuntimeError, match="1 of 17 chunks"):
        build_index(scratch, fake)
    # What the 16 cost was printed before the check that failed.
    spent = f"embedded 16 of 16 chunks, {fake.tokens:,} tokens as the provider counted them"
    assert spent in capsys.readouterr().out


@pytest.mark.db
def test_a_build_whose_embedding_fails_partway_prints_what_it_had_spent(scratch, capsys):
    fake = Fake()

    def failing(texts):
        batches = Fake.documents(fake, texts)
        for _ in range(3):
            yield next(batches)
        raise EmbeddingFailed("the provider failed")

    fake.documents = failing
    with pytest.raises(EmbeddingFailed):
        build_index(scratch, fake)
    spent = f"embedded 3 of 16 chunks, {fake.tokens:,} tokens as the provider counted them"
    assert spent in capsys.readouterr().out


@pytest.mark.db
def test_a_reingest_after_a_build_keeps_its_search_indexes_which_are_measured(scratch):
    # A btree, as on the tables' keys, is no search index.
    scratch.execute("CREATE INDEX ON chunks (source_doc_id)")
    assert search_indexes(scratch) == 0
    build_index(scratch, Fake())
    run_ingest(SOURCE, parse, tokenize, gold={}, conn=scratch, replace=True)
    # The truncate kept both indexes, and the inserts refilled the text one.
    kept = "SELECT pg_relation_size('chunks_tsv_gin') + pg_relation_size('chunks_embedding_hnsw')"
    assert search_indexes(scratch) == scratch.execute(kept).fetchone()[0]


@pytest.mark.db
def test_a_chunk_from_another_chunker_version_fails_the_build(scratch):
    late(scratch, "0")
    with pytest.raises(RuntimeError, match="1 of 17 chunks"):
        build_index(scratch, Fake())


@pytest.mark.db
def test_every_chunk_is_embedded_and_stamped_with_the_pinned_provider_model_and_both_versions():
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT embedding IS NOT NULL, embedding_model, embedding_provider, embedding_version,"
            " index_version, count(*) FROM chunks GROUP BY 1, 2, 3, 4, 5"
        ).fetchall()
    assert [row[:5] for row in rows] == [(True, MODEL, PROVIDER, EMBEDDING_VERSION, INDEX_VERSION)]
    assert rows[0][5] > 0


@pytest.mark.db
def test_the_whole_corpus_carries_the_current_versions_so_a_build_embeds_none():
    with connect() as conn, conn.transaction(force_rollback=True):
        rows = conn.execute(
            "SELECT embedding IS NOT NULL, embedding_version, index_version, count(*) FROM chunks"
            " GROUP BY 1, 2, 3"
        ).fetchall()
        # All 29,907 chunks carry the versions of chunker 1, the pinned model at DeepInfra's
        # endpoint at 1,024 dimensions and HNSW at 16, 64 and 100. Checked before the build,
        # which would otherwise rewrite every stale row before the transaction rolls back.
        assert rows == [(True, EMBEDDING_VERSION, INDEX_VERSION, CORPUS_CHUNKS)]
        fake = Fake()
        built = build_index(conn, fake)
    assert (fake.embedded, built.embedded, built.restamped) == (0, 0, 0)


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
