import math
import threading
import time
from functools import partial

import pytest
from opentelemetry.trace import SpanKind
from psycopg.rows import dict_row

from app import db
from app.retrieval import (
    BM25,
    DENSE,
    Corpus,
    CorpusCache,
    Reranker,
    bm25,
    corpus,
    dense,
    hybrid,
    prompt_chunks,
    rerank,
    retrieve,
)
from corpora.kilt.parse import parse
from corpora.kilt.pipeline import embedder
from ingest.build_index import RERANK_CANDIDATES, RESTAMP, build_index
from ingest.run_ingest import INSERT_CHUNK, connect, run_ingest
from tests.integration.test_index import INDEX_VERSION, MODEL, PROVIDER, Fake, plan
from tests.integration.test_ingest import SOURCE
from tests.unit.test_chunk import tokenize
from tests.unit.test_rrf import capture
from tests.unit.test_select_questions import committed

HISTORY = "Larkmoor > History.\nThe hamlet grew up around a ford."
OTTERS = ["otter otter river", "river bank", "river delta mud", "heron", "mud river delta"]
TWIN = "alpha alpha beta beta gamma gamma delta delta"
FILLERS = [
    "field garden beta delta beta meadow stone cloud delta stone river field harbor cloud",
    "beta river tower gamma cloud river field meadow stone beta cloud harbor delta tower delta"
    " gamma cloud stone gamma",
    "delta harbor garden alpha beta delta beta river harbor",
    "garden garden gamma gamma beta meadow cloud alpha delta alpha river meadow alpha meadow delta"
    " cloud field river",
    "meadow gamma gamma alpha field alpha cloud beta harbor field harbor",
    "harbor garden cloud meadow delta",
    "garden beta river meadow cloud tower",
    "alpha harbor beta beta field field harbor harbor harbor cloud cloud river",
    "gamma river tower field stone gamma garden beta gamma beta meadow tower",
    "gamma gamma tower gamma beta delta stone cloud",
]
STAGES = {"retrieve", "embed", "retrieve.dense", "retrieve.bm25", "retrieve.fuse", "rerank"}
SNAPSHOT = "retrieval_snapshot"


class ByLength:
    """Scores each text by its length in characters, and bills a token a character."""

    model = "fake-reranker"

    def __call__(self, query, texts):
        return [float(len(text)) for text in texts], sum(map(len, texts))


def temporary(conn, *tables):
    """Shadow each of `tables` with an empty temporary copy until the transaction ends."""
    for table in tables:
        conn.execute(
            f"CREATE TEMP TABLE {table} (LIKE public.{table} INCLUDING ALL EXCLUDING INDEXES)"
        )


def write(conn, texts):
    """Insert a one-paragraph chunk per text, named c1, c2 and so on in id order."""
    for i, text in enumerate(texts, 1):
        place = {"source_doc_id": f"c{i}", "paragraph_from": 0, "paragraph_to": 1, "chunk_index": 0}
        stamp = {"chunker_version": "1", "source_sha256": ""}
        conn.execute(INSERT_CHUNK, {**place, "text": text, **stamp})


def restamp(conn, index_version):
    conn.execute(RESTAMP, {"index_version": index_version})


@pytest.fixture
def owner():
    """An owner connection in a transaction that rolls back, so the real corpus is untouched."""
    with connect() as conn, conn.transaction(force_rollback=True):
        yield conn


@pytest.fixture
def otters(owner):
    """Five chunks, c1 to c5 in id order, few and short enough to score by hand."""
    temporary(owner, "chunks")
    write(owner, OTTERS)
    return owner


@pytest.fixture
def indexed(owner):
    """The fixture's 16 chunks in temporary tables, embedded by `Fake` and indexed."""
    temporary(owner, "documents", "chunks")
    run_ingest(SOURCE, parse, tokenize, gold={}, conn=owner)
    build_index(owner, Fake())
    return owner


@pytest.fixture
def shared():
    """The fixture's chunks, embedded by `Fake` and indexed, in a committed schema of their own."""
    with connect() as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SNAPSHOT} CASCADE")
        conn.execute(f"CREATE SCHEMA {SNAPSHOT}")
        try:
            conn.execute(f"SET search_path TO {SNAPSHOT}, public")
            for table in ("documents", "chunks"):
                conn.execute(
                    f"CREATE TABLE {table} (LIKE public.{table} INCLUDING ALL EXCLUDING INDEXES)"
                )
            run_ingest(SOURCE, parse, tokenize, gold={}, conn=conn)
            build_index(conn, Fake())
            yield
        finally:
            conn.execute(f"DROP SCHEMA {SNAPSHOT} CASCADE")


def search(conn, monkeypatch, query):
    """The ranking `retrieve` returns for `query` over `conn`, and its spans by name."""
    exporter = capture(monkeypatch)
    ranking = retrieve(query, conn=conn, embedder=Fake(), scorer=ByLength(), statistics=corpus)
    return ranking, {span.name: span for span in exporter.get_finished_spans()}


@pytest.mark.db
def test_bm25_ranks_chunks_by_their_hand_computed_okapi_scores(otters):
    # Lexeme counts: c1 otter 2, river 1, length 3; c2 river 1, bank 1, length 2; c3 river, delta
    # and mud 1 each, length 3; c4 heron 1, length 1; c5 as c3. N = 5 chunks of mean length
    # (3 + 2 + 3 + 1 + 3) / 5 = 12/5 = 2.4.
    assert corpus(otters) == Corpus(5, 2.4)
    # "the" and "and" are stop words, leaving otter, in 1 chunk, and river, in 4. Their idf,
    # ln(1 + (N - df + 0.5) / (df + 0.5)): otter ln(1 + 4.5/1.5) = ln 4; river
    # ln(1 + 1.5/4.5) = ln(4/3). With k1 = 1.2 and b = 0.75 a term in a chunk adds
    # idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / 2.4)), and 1.2 * (0.25 + 0.75 * l / 2.4)
    # is 1.425 at length 3 and 1.05 at length 2.
    # c1: ln 4 * 2 * 2.2 / (2 + 1.425) + ln(4/3) * 2.2 / (1 + 1.425)
    #   = ln 4 * 176/137 + ln(4/3) * 88/97 ≈ 2.0419
    # c2: ln(4/3) * 2.2 / (1 + 1.05) = ln(4/3) * 44/41 ≈ 0.3087
    # c3 and c5: ln(4/3) * 2.2 / (1 + 1.425) = ln(4/3) * 88/97 ≈ 0.2610 each, so the smaller chunk
    # id, c3's, goes first. c4 holds neither term.
    hits = bm25(otters, "the otter and the river", corpus(otters))
    assert [h.source_doc_id for h in hits] == ["c1", "c2", "c3", "c5"]
    assert [h.score for h in hits] == pytest.approx(
        [
            math.log(4) * 176 / 137 + math.log(4 / 3) * 88 / 97,
            math.log(4 / 3) * 44 / 41,
            math.log(4 / 3) * 88 / 97,
            math.log(4 / 3) * 88 / 97,
        ]
    )


@pytest.mark.db
def test_bm25_and_corpus_read_their_rows_correctly_on_a_dict_row_connection(otters):
    # The data and query of the hand-computed test above, read through a dict_row connection.
    otters.row_factory = dict_row
    assert corpus(otters) == Corpus(5, 2.4)
    hits = bm25(otters, "the otter and the river", corpus(otters))
    assert [h.source_doc_id for h in hits] == ["c1", "c2", "c3", "c5"]
    assert [h.score for h in hits] == pytest.approx(
        [
            math.log(4) * 176 / 137 + math.log(4 / 3) * 88 / 97,
            math.log(4 / 3) * 44 / 41,
            math.log(4 / 3) * 88 / 97,
            math.log(4 / 3) * 88 / 97,
        ]
    )


@pytest.mark.db
def test_bm25_finds_nothing_for_stop_words_or_words_no_chunk_holds(otters):
    assert bm25(otters, "the of and", corpus(otters)) == []
    assert bm25(otters, "zebra", corpus(otters)) == []


@pytest.mark.db
def test_bm25_counts_only_query_terms_whatever_weights_the_tsvector_carries(otters):
    # c2's bank is stored at weight A, which must not make it a query term. River alone scores as
    # in the hand computation above: c2 ln(4/3) * 44/41, then c1, c3 and c5 ln(4/3) * 88/97 each,
    # in id order.
    otters.execute(
        "UPDATE chunks SET tsv = setweight(tsv, 'A', '{bank}') WHERE source_doc_id = 'c2'"
    )
    hits = bm25(otters, "river", corpus(otters))
    assert [h.source_doc_id for h in hits] == ["c2", "c1", "c3", "c5"]
    assert [h.score for h in hits] == pytest.approx(
        [math.log(4 / 3) * 44 / 41] + [math.log(4 / 3) * 88 / 97] * 3
    )


@pytest.mark.db
def test_bm25_puts_the_smaller_chunk_id_first_between_equal_scores(owner):
    # c1 and c12 hold the same text, so they score equally. Each holds all four query terms, whose
    # total depends on the order they are added in. Grouping by sort need not keep a chunk's terms
    # in their input order, and an unordered sum hash-aggregated this data and passed, so the check
    # turns hash aggregation off.
    temporary(owner, "chunks")
    write(owner, [TWIN, *FILLERS, TWIN])
    owner.execute("SELECT set_config('enable_hashagg', 'off', true)")
    hits = bm25(owner, "alpha beta gamma delta", corpus(owner))
    twins = [h for h in hits if h.text == TWIN]
    assert [h.source_doc_id for h in twins] == ["c1", "c12"]
    assert twins[0].score == twins[1].score


@pytest.mark.db
def test_the_corpus_cache_recomputes_when_the_index_version_changes(otters):
    cache = CorpusCache()
    restamp(otters, "v1")
    assert cache(otters) == Corpus(5, 2.4)
    # c4 grows from 1 lexeme to 2 while the key holds, so the cache keeps what it computed.
    otters.execute(
        "UPDATE chunks SET text = 'heron heron', tsv = to_tsvector('english', 'heron heron')"
        " WHERE source_doc_id = 'c4'"
    )
    assert cache(otters) == Corpus(5, 2.4)
    # Under a new index version it computes again: lengths 3, 2, 3, 2 and 3, mean 13/5 = 2.6.
    restamp(otters, "v2")
    assert cache(otters) == Corpus(5, 2.6)


@pytest.mark.db
def test_the_corpus_cache_recomputes_after_a_reingest_that_keeps_the_index_version(otters):
    cache = CorpusCache()
    restamp(otters, "v1")
    assert cache(otters) == Corpus(5, 2.4)
    # A reingest writes new rows with new ids. Its c4 holds 2 lexemes rather than 1, so the mean
    # is (3 + 2 + 3 + 2 + 3) / 5 = 13/5 = 2.6, stamped with the same index version as before.
    otters.execute("TRUNCATE chunks")
    write(otters, [*OTTERS[:3], "heron heron", OTTERS[4]])
    restamp(otters, "v1")
    assert cache(otters) == Corpus(5, 2.6)


@pytest.mark.db
def test_dense_ranks_the_fixture_by_cosine_similarity_to_the_query(indexed):
    # The query is the text of Larkmoor's History chunk, [2, 4), which `Fake` embeds as that chunk's
    # own vector, so it comes first at similarity 1. All 16 chunks come back, fewer than 50.
    hits = dense(indexed, HISTORY, Fake())
    assert (hits[0].source_doc_id, hits[0].paragraph_from, hits[0].paragraph_to) == ("9001", 2, 4)
    assert hits[0].score == pytest.approx(1, abs=1e-6)
    assert len(hits) == 16
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert {h.index_version for h in hits} == {INDEX_VERSION}


@pytest.mark.db
def test_retrieval_over_the_fixture_records_a_span_for_each_stage(indexed, monkeypatch):
    ranking, spans = search(indexed, monkeypatch, "Larkmoor mills")
    assert set(spans) == STAGES
    retrieve_id = spans["retrieve"].context.span_id
    for name in ("embed", "retrieve.dense", "retrieve.bm25", "retrieve.fuse"):
        assert spans[name].parent.span_id == retrieve_id
    # The query's one embedding call, a client span of its own, with nothing failed.
    assert spans["embed"].kind is SpanKind.CLIENT
    assert dict(spans["embed"].attributes) == {
        "openinference.span.kind": "EMBEDDING",
        "embedding.model": MODEL,
        "embedding.model_name": MODEL,
        "gen_ai.operation.name": "embeddings",
        "gen_ai.provider.name": PROVIDER,
        "gen_ai.request.model": MODEL,
    }
    assert spans["rerank"].parent is None
    for name, method in (("retrieve.dense", "dense"), ("retrieve.bm25", "bm25")):
        attributes = spans[name].attributes
        assert (attributes["openinference.span.kind"], attributes["rag.retrieval.method"]) == (
            "RETRIEVER",
            method,
        )
    assert spans["retrieve"].attributes["rag.index.version"] == INDEX_VERSION
    # Every chunk is a dense neighbour, so fusion keeps all 16, and the scorer orders them longest
    # first, equal lengths in fused order. Only Larkmoor's 5 chunks hold larkmoor or mill.
    fused = [int(i) for i in spans["retrieve.fuse"].attributes["rag.retrieval.doc_ids"]]
    hits = {h.chunk_id: h for h in ranking}
    assert len(fused) == 16
    assert [h.chunk_id for h in ranking] == sorted(fused, key=lambda i: -len(hits[i].text))
    lexical = spans["retrieve.bm25"].attributes["rag.retrieval.doc_ids"]
    assert sorted(hits[int(i)].source_doc_id for i in lexical) == ["9001"] * 5


@pytest.mark.db
def test_a_query_of_stop_words_falls_back_to_the_dense_arm_alone(indexed, monkeypatch):
    ranking, spans = search(indexed, monkeypatch, "the of and")
    attributes = {name: span.attributes for name, span in spans.items()}
    assert attributes["retrieve.bm25"]["rag.retrieval.doc_ids"] == ()
    dense_ids = attributes["retrieve.dense"]["rag.retrieval.doc_ids"]
    assert attributes["retrieve.fuse"]["rag.retrieval.doc_ids"] == dense_ids
    assert sorted(str(h.chunk_id) for h in ranking) == sorted(dense_ids)
    assert len(ranking) == 16


@pytest.mark.db
def test_hybrid_and_retrieve_rank_a_query_alike_before_reranking(indexed, monkeypatch):
    exporter = capture(monkeypatch)
    fused = hybrid("Larkmoor mills", conn=indexed, embedder=Fake(), statistics=corpus)
    names = sorted(span.name for span in exporter.get_finished_spans())
    kept = retrieve(
        "Larkmoor mills",
        conn=indexed,
        embedder=Fake(),
        scorer=ByLength(),
        statistics=corpus,
        rerank=lambda query, candidates, scorer: list(candidates),
    )
    # Every chunk is a dense neighbour, so fusion keeps all 16, and an identity rerank keeps
    # retrieve's ranking as fusion gave it. Hybrid alone records no rerank span.
    assert len(fused) == 16
    assert kept == fused
    assert names == sorted(STAGES - {"rerank"})


@pytest.mark.db
@pytest.mark.parametrize(
    "caller", [partial(retrieve, scorer=ByLength()), hybrid], ids=["retrieve", "hybrid"]
)
def test_a_reingest_cannot_land_between_the_two_arms(shared, caller):
    # The statistics callable runs between the arms. It starts a reingest in another session and
    # returns once that session is blocked or done, so without a lock held across both arms the
    # reingest commits between them and BM25 reads the new rows.
    with connect() as reader, connect() as writer, connect() as monitor:
        for conn in (reader, writer):
            conn.execute(f"SET search_path TO {SNAPSHOT}, public")
        before = {chunk_id for (chunk_id,) in reader.execute("SELECT id FROM chunks")}
        failures, waited = [], []

        def reingest():
            try:
                with writer.transaction():
                    writer.execute("TRUNCATE chunks")
                    write(writer, ["Larkmoor mills, rebuilt."])
            except Exception as error:
                failures.append(error)

        thread = threading.Thread(target=reingest)

        def statistics(conn):
            thread.start()
            deadline = time.monotonic() + 10
            while thread.is_alive() and not waited and time.monotonic() < deadline:
                state = monitor.execute(
                    "SELECT wait_event_type FROM pg_stat_activity WHERE pid = %s",
                    (writer.info.backend_pid,),
                ).fetchone()
                if state and state[0] == "Lock":
                    waited.append(state)
                else:
                    time.sleep(0.05)
            return corpus(conn)

        ranking = caller("Larkmoor mills", conn=reader, embedder=Fake(), statistics=statistics)
        thread.join(timeout=30)
    assert not failures
    assert waited, "the reingest did not wait for retrieval to finish"
    assert {h.chunk_id for h in ranking} <= before


@pytest.mark.db
def test_the_dense_query_plans_the_hnsw_index_rather_than_a_sequential_scan():
    with db.connect() as conn, conn.transaction():
        conn.execute("SELECT set_config('hnsw.ef_search', '100', true)")
        row = conn.execute(
            "SELECT embedding FROM chunks WHERE embedding IS NOT NULL LIMIT 1"
        ).fetchone()
        assert row, "no chunk has an embedding"
        nodes = plan(conn, DENSE, {"embedding": row[0], "k": 50})
    assert ("Index Scan", "chunks_embedding_hnsw") in nodes
    assert "Seq Scan" not in [kind for kind, _ in nodes]


@pytest.mark.db
def test_the_bm25_query_finds_its_candidates_through_the_gin_index():
    params = {"query": "Larkmoor mills", "chunks": 1.0, "mean_length": 1.0}
    with db.connect() as conn:
        nodes = plan(conn, BM25, {**params, "k1": 1.2, "b": 0.75, "k": 50})
    assert ("Bitmap Index Scan", "chunks_tsv_gin") in nodes
    assert "Seq Scan" not in [kind for kind, _ in nodes]


@pytest.mark.db
def test_the_dense_arm_returns_its_full_depth_from_the_real_index():
    with db.connect() as conn:
        assert len(dense(conn, "any question at all", Fake())) == RERANK_CANDIDATES


@pytest.mark.network
@pytest.mark.paid
def test_a_real_query_returns_a_reranked_ranking_50_deep(monkeypatch):
    """The first committed question, embedded and reranked through the hosted APIs."""
    question = committed()[0]["question"]
    with db.connect() as conn:
        fused = hybrid(question, conn=conn, embedder=embedder(), statistics=corpus)
    exporter = capture(monkeypatch)
    ranking = rerank(question, fused, Reranker.from_env())
    (span,) = exporter.get_finished_spans()
    billed = span.attributes["rag.rerank.input_tokens"]
    print("reranked:", billed, "tokens,", span.attributes["app.cost_usd"], "USD")
    # Both arms find 50 chunks, so fusion keeps 50, and reranking reorders exactly those.
    assert len(fused) == 50
    assert sorted(h.chunk_id for h in ranking) == sorted(h.chunk_id for h in fused)
    assert [h.score for h in ranking] == sorted((h.score for h in ranking), reverse=True)
    assert all(0 <= h.score <= 1 for h in ranking)
    assert prompt_chunks(ranking) == ranking[:8]
    assert {h.index_version for h in ranking} == {INDEX_VERSION}
    # The provider's own count for the 50 pairs, priced at its listed $0.010 per million tokens.
    assert billed > 0
    assert span.attributes["app.cost_usd"] == pytest.approx(billed * 0.010e-6)
