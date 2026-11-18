import contextlib
import json
import math
import threading
import time
from functools import partial
from types import SimpleNamespace

import psycopg
import pytest
from opentelemetry.trace import SpanKind
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row, tuple_row

from app import db, retrieval
from app.retrieval import (
    BM25,
    DENSE,
    Corpus,
    CorpusCache,
    Hit,
    Reranker,
    Retrieval,
    Scored,
    Unservable,
    bm25,
    corpus,
    dense,
    hybrid,
    prompt_chunks,
    read,
    rerank,
    retrieve,
)
from corpora.kilt import page_id
from corpora.kilt.parse import parse
from corpora.kilt.pipeline import embedder
from ingest.build_index import (
    HNSW,
    RERANK_CANDIDATES,
    RESTAMP,
    build_index,
    store_statistics,
)
from ingest.run_ingest import INSERT_CHUNK, INSERT_DOCUMENT, connect, run_ingest
from tests.integration.test_index import INDEX_VERSION, MODEL, PROVIDER, Fake, plan, temporary, unit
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
LOCK_TIMEOUT_S = 5


class ByLength:
    """Scores each text by its length in characters, and bills a token a character."""

    model = "fake-reranker"

    def __call__(self, query, texts):
        return [float(len(text)) for text in texts], sum(map(len, texts))


def write(conn, texts):
    for i, text in enumerate(texts, 1):
        place = {"source_doc_id": f"c{i}", "paragraph_from": 0, "paragraph_to": 1, "chunk_index": 0}
        stamp = {"chunker_version": "1", "source_sha256": ""}
        conn.execute(INSERT_CHUNK, {**place, "text": text, **stamp})


def restamp(conn, index_version):
    conn.execute(RESTAMP, {"index_version": index_version})


def named(conn, ranked):
    with conn.cursor(row_factory=tuple_row) as cursor:
        pages = dict(cursor.execute("SELECT id, source_doc_id FROM chunks").fetchall())
    return [pages[r.chunk_id] for r in ranked]


@pytest.fixture
def owner():
    """An owner connection in a transaction that rolls back, so the real corpus is untouched."""
    with connect() as conn, conn.transaction(force_rollback=True):
        yield conn


@pytest.fixture
def otters(owner):
    """Five chunks, c1 to c5 in id order, few and short enough to score by hand."""
    temporary(owner, "chunks", "corpus_statistics")
    write(owner, OTTERS)
    return owner


@pytest.fixture
def indexed(owner):
    temporary(owner, "documents", "chunks", "corpus_statistics")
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
            for table in ("documents", "chunks", "corpus_statistics"):
                conn.execute(
                    f"CREATE TABLE {table} (LIKE public.{table} INCLUDING ALL EXCLUDING INDEXES)"
                )
            run_ingest(SOURCE, parse, tokenize, gold={}, conn=conn)
            build_index(conn, Fake())
            yield
        finally:
            conn.execute(f"DROP SCHEMA {SNAPSHOT} CASCADE")


def sharing():
    conn = connect()
    conn.execute(f"SET search_path TO {SNAPSHOT}, public")
    return conn


def bounded():
    """A `sharing` connection that waits at most LOCK_TIMEOUT_S for a lock, so no test hangs."""
    conn = sharing()
    conn.execute(f"SET lock_timeout = '{LOCK_TIMEOUT_S}s'")
    return conn


def queued(writer, monitor, reingest):
    """Watching gives up after 10 s or once the reingest ends; the caller joins the thread."""
    started = SimpleNamespace(failures=[], waited=False, at=None)

    def run():
        try:
            with writer.transaction():
                reingest()
        except Exception as error:
            started.failures.append(error)

    started.thread = threading.Thread(target=run)
    started.thread.start()
    deadline = time.monotonic() + 10
    while started.thread.is_alive() and not started.waited and time.monotonic() < deadline:
        state = monitor.execute(
            "SELECT wait_event_type FROM pg_stat_activity WHERE pid = %s",
            (writer.info.backend_pid,),
        ).fetchone()
        started.waited, started.at = bool(state and state[0] == "Lock"), time.monotonic()
        time.sleep(0 if started.waited else 0.05)
    return started


def search(monkeypatch, query):
    exporter = capture(monkeypatch)
    ranking = retrieve(
        query, connect=sharing, embedder=Fake(), scorer=ByLength(), statistics=corpus
    ).ranking
    return ranking, {span.name: span for span in exporter.get_finished_spans()}


@pytest.mark.db
@pytest.mark.parametrize("rows", [tuple_row, dict_row], ids=["tuple-rows", "dict-rows"])
def test_bm25_ranks_chunks_by_their_hand_computed_okapi_scores(otters, rows):
    # Each arm reads through tuple rows of its own, so a dict_row connection gets the same results.
    otters.row_factory = rows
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
    # An arm returns each chunk's id and score alone; the rest is read once fusion has kept it.
    assert {type(h) for h in hits} == {Scored}
    assert named(otters, hits) == ["c1", "c2", "c3", "c5"]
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
    assert named(otters, hits) == ["c2", "c1", "c3", "c5"]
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
    twins = [(page, h.score) for page, h in zip(named(owner, hits), hits) if page in {"c1", "c12"}]
    assert [page for page, _ in twins] == ["c1", "c12"]
    assert twins[0][1] == twins[1][1]


class Keyed:
    def __init__(self, name, key, row=(5, 2.0)):
        self.name, self.key, self.row = name, key, row


def read_by(monkeypatch, reading):

    def rows(conn, query, params=None):
        if query == retrieval.CORPUS_KEY:
            return [conn.key]
        reading(conn)
        return [conn.row]

    monkeypatch.setattr(retrieval, "_rows", rows)


class Blocked:
    def __init__(self, status):
        self.info, self.blocks = SimpleNamespace(transaction_status=status), 0

    @contextlib.contextmanager
    def transaction(self):
        self.blocks += 1
        yield

    def execute(self, query, params=None):
        return self

    def cursor(self, row_factory=None):
        return contextlib.nullcontext(self)

    def fetchall(self):
        return []


@pytest.mark.parametrize(
    ("status", "blocks"),
    [(TransactionStatus.IDLE, 1), (TransactionStatus.INTRANS, 0)],
    ids=["alone", "inside a transaction"],
)
def test_dense_opens_a_transaction_for_its_setting_only_where_none_is_open(status, blocks):
    # Inside one, psycopg would make the block a savepoint, two statements more, while the setting
    # lasts to the transaction's end either way; alone, the block is what keeps it for the search.
    conn = Blocked(status)
    assert dense(conn, [0.0]) == []
    assert conn.blocks == blocks


def test_callers_that_find_the_same_new_key_at_once_read_the_statistics_once(monkeypatch):
    read, inside, released = [], threading.Event(), threading.Event()

    def reading(conn):
        read.append(conn.name)
        inside.set()
        released.wait(5)

    read_by(monkeypatch, reading)
    cache = CorpusCache()
    first = threading.Thread(target=cache, args=(Keyed("first", (11, 20)),))
    first.start()
    inside.wait(5)
    second = threading.Thread(target=cache, args=(Keyed("second", (11, 20)),))
    second.start()
    # The key the second read is not cached yet, so it waits on the first's read.
    second.join(0.5)
    released.set()
    for caller in (first, second):
        caller.join(5)
    assert read == ["first"]


def test_a_caller_whose_key_is_cached_is_answered_while_another_reads_a_new_one(monkeypatch):
    inside, released = threading.Event(), threading.Event()

    def reading(conn):
        if conn.name == "new":
            inside.set()
            released.wait(5)

    read_by(monkeypatch, reading)
    cache = CorpusCache()
    assert cache(Keyed("cached", (1, 10))) == Corpus(5, 2.0)
    new = threading.Thread(target=cache, args=(Keyed("new", (11, 20), (6, 3.0)),))
    new.start()
    inside.wait(5)
    try:
        # The key is read and compared with no lock held, so this caller never waits on the other.
        assert cache(Keyed("again", (1, 10), (9, 9.0))) == Corpus(5, 2.0)
    finally:
        released.set()
        new.join(5)


@pytest.mark.db
def test_the_corpus_cache_reads_what_the_build_stored_under_each_index_version(otters):
    cache = CorpusCache()
    restamp(otters, "v1")
    store_statistics(otters)
    assert cache(otters) == Corpus(5, 2.4)
    # c4 grows from 1 lexeme to 2 while the key holds, so the cache keeps what it read.
    otters.execute(
        "UPDATE chunks SET text = 'heron heron', tsv = to_tsvector('english', 'heron heron')"
        " WHERE source_doc_id = 'c4'"
    )
    assert cache(otters) == Corpus(5, 2.4)
    # Under a new index version the build stores again: lengths 3, 2, 3, 2 and 3, mean 13/5 = 2.6.
    restamp(otters, "v2")
    store_statistics(otters)
    assert cache(otters) == Corpus(5, 2.6)


@pytest.mark.db
def test_the_corpus_cache_reads_the_new_corpus_after_a_reingest_that_keeps_the_index_version(
    otters,
):
    cache = CorpusCache()
    restamp(otters, "v1")
    store_statistics(otters)
    assert cache(otters) == Corpus(5, 2.4)
    # A reingest writes new rows with new ids. Its c4 holds 2 lexemes rather than 1, so the mean
    # is (3 + 2 + 3 + 2 + 3) / 5 = 13/5 = 2.6, stamped with the same index version as before.
    otters.execute("TRUNCATE chunks")
    write(otters, [*OTTERS[:3], "heron heron", OTTERS[4]])
    restamp(otters, "v1")
    # The old corpus's row, under the same version and the old ids, is not taken for this one.
    with pytest.raises(Unservable, match="no corpus statistics are stored"):
        cache(otters)
    store_statistics(otters)
    assert cache(otters) == Corpus(5, 2.6)


@pytest.mark.db
def test_the_real_corpus_reads_back_the_statistics_its_pass_gives():
    # As the service's own role, which reads the stored statistics and computes none.
    with db.connect() as conn:
        assert CorpusCache()(conn) == corpus(conn)


@pytest.mark.db
def test_dense_ranks_the_fixture_by_cosine_similarity_to_the_query(indexed):
    # The query is the text of Larkmoor's History chunk, [2, 4), which `Fake` embeds as that chunk's
    # own vector, so it comes first at similarity 1. All 16 chunks come back, fewer than 50.
    ranked = dense(indexed, Fake().query(HISTORY).tolist())
    assert {type(r) for r in ranked} == {Scored}
    hits = read(indexed, ranked)
    assert (hits[0].source_doc_id, hits[0].paragraph_from, hits[0].paragraph_to) == ("9001", 2, 4)
    assert hits[0].score == pytest.approx(1, abs=1e-6)
    assert len(hits) == 16
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert {h.index_version for h in hits} == {INDEX_VERSION}


@pytest.mark.db
def test_the_read_gives_each_ranked_chunk_its_text_page_range_version_and_title(owner):
    temporary(owner, "documents", "chunks")
    owner.cursor().executemany(INSERT_DOCUMENT, [("c1", "Otters"), ("c3", "Deltas")])
    write(owner, OTTERS)
    restamp(owner, "v1")
    rows = owner.execute("SELECT id, source_doc_id FROM chunks").fetchall()
    ids = {page: chunk_id for chunk_id, page in rows}
    ranked = [Scored(ids["c3"], 0.5), Scored(ids["c1"], 0.25), Scored(ids["c2"], 0.125)]
    # In the order and with the scores ranked, each chunk as stored; c2's page has no row in
    # documents, so its title is None, which the turn refuses for a prompt chunk.
    assert read(owner, ranked) == [
        Hit(ids["c3"], "c3", 0, 1, OTTERS[2], "v1", 0.5, "Deltas"),
        Hit(ids["c1"], "c1", 0, 1, OTTERS[0], "v1", 0.25, "Otters"),
        Hit(ids["c2"], "c2", 0, 1, OTTERS[1], "v1", 0.125, None),
    ]


@pytest.mark.db
def test_retrieval_over_the_fixture_records_a_span_for_each_stage(shared, monkeypatch):
    ranking, spans = search(monkeypatch, "Larkmoor mills")
    assert set(spans) == STAGES
    retrieve_id = spans["retrieve"].context.span_id
    for name in ("embed", "retrieve.dense", "retrieve.bm25", "retrieve.fuse"):
        assert spans[name].parent.span_id == retrieve_id
    # The query's one embedding call, a client span of its own, with nothing failed. The fake bills
    # a token a character, 14 for "Larkmoor mills", at $0.010 per million: 14 x 0.010 / 10^6.
    assert spans["embed"].kind is SpanKind.CLIENT
    assert dict(spans["embed"].attributes) == {
        "openinference.span.kind": "EMBEDDING",
        "embedding.model": MODEL,
        "embedding.model_name": MODEL,
        "gen_ai.operation.name": "embeddings",
        "gen_ai.provider.name": PROVIDER,
        "gen_ai.request.model": MODEL,
        "gen_ai.usage.input_tokens": 14,
        "app.cost_usd": pytest.approx(0.00000014),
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
    # Each chunk carries the title the fixture gives its page.
    lines = SOURCE.read_bytes().splitlines()
    titles = {page_id(line): json.loads(line)["wikipedia_title"] for line in lines}
    assert [h.title for h in ranking] == [titles[h.source_doc_id] for h in ranking]


@pytest.mark.db
def test_a_query_of_stop_words_falls_back_to_the_dense_arm_alone(shared, monkeypatch):
    ranking, spans = search(monkeypatch, "the of and")
    attributes = {name: span.attributes for name, span in spans.items()}
    assert attributes["retrieve.bm25"]["rag.retrieval.doc_ids"] == ()
    dense_ids = attributes["retrieve.dense"]["rag.retrieval.doc_ids"]
    assert attributes["retrieve.fuse"]["rag.retrieval.doc_ids"] == dense_ids
    assert sorted(str(h.chunk_id) for h in ranking) == sorted(dense_ids)
    assert len(ranking) == 16


@pytest.mark.db
def test_hybrid_and_retrieve_rank_a_query_alike_before_reranking(shared, monkeypatch):
    exporter = capture(monkeypatch)
    fused = hybrid("Larkmoor mills", connect=sharing, embedder=Fake(), statistics=corpus).ranking
    names = sorted(span.name for span in exporter.get_finished_spans())
    kept = retrieve(
        "Larkmoor mills",
        connect=sharing,
        embedder=Fake(),
        scorer=ByLength(),
        statistics=corpus,
        rerank=lambda query, candidates, scorer: Retrieval(list(candidates), 0.0),
    ).ranking
    # Every chunk is a dense neighbour, so fusion keeps all 16, and an identity rerank keeps
    # retrieve's ranking as fusion gave it. Hybrid alone records no rerank span.
    assert len(fused) == 16
    assert kept == fused
    assert names == sorted(STAGES - {"rerank"})


@pytest.mark.db
def test_each_query_runs_both_arms_once_under_its_own_index(shared, monkeypatch):
    exporter = capture(monkeypatch)
    retrieve(
        "Larkmoor mills",
        sub_queries=["ford", "mill"],
        connect=sharing,
        embedder=Fake(),
        scorer=ByLength(),
        statistics=corpus,
    )
    spans = exporter.get_finished_spans()
    [parent] = [span.context.span_id for span in spans if span.name == "retrieve"]
    arms = [span for span in spans if span.name in {"retrieve.dense", "retrieve.bm25"}]
    # Index 0 is the original query; each arm runs once for it and once for each sub-query.
    indexed = sorted((span.name, span.attributes["rag.query.index"]) for span in arms)
    assert indexed == [(name, i) for name in ("retrieve.bm25", "retrieve.dense") for i in range(3)]
    assert {span.parent.span_id for span in arms} == {parent}
    assert [span.name for span in spans].count("retrieve.fuse") == 1


@pytest.mark.db
def test_a_reingest_queued_while_a_turn_retrieves_fails_the_turn_rather_than_hanging_it(shared):
    # The statistics are read on the first connection once it holds its lock and has exported its
    # snapshot, before the second takes its own lock. A reingest started there queues behind the
    # first lock, and a second lock waiting behind the reingest would wait for the first
    # connection, which waits for the second: a deadlock Postgres cannot see. NOWAIT refuses the
    # second lock at once; a lock that waited would end only at the test's lock timeout.
    with sharing() as writer, connect() as monitor:
        reingests = []

        def statistics(conn):
            reingests.append(queued(writer, monitor, lambda: writer.execute("TRUNCATE chunks")))
            return corpus(conn)

        with pytest.raises(psycopg.errors.LockNotAvailable):
            try:
                retrieve(
                    "Larkmoor mills",
                    sub_queries=["mill"],
                    connect=bounded,
                    embedder=Fake(),
                    scorer=ByLength(),
                    statistics=statistics,
                )
            finally:
                failed = time.monotonic()
        [reingest] = reingests
        reingest.thread.join(timeout=30)
    assert reingest.waited, "the reingest never queued behind the turn's lock"
    assert failed - reingest.at < LOCK_TIMEOUT_S / 2
    # The turn's connections closed as it failed, so the reingest went ahead.
    assert (reingest.thread.is_alive(), reingest.failures) == (False, [])


class Held:
    def __init__(self, conn, then):
        self.conn, self.then = conn, then

    def execute(self, query, *args, **kwargs):
        executed = self.conn.execute(query, *args, **kwargs)
        if isinstance(query, str) and query.startswith("LOCK TABLE chunks"):
            self.then()
        return executed

    def __getattr__(self, name):
        return getattr(self.conn, name)


@pytest.mark.db
def test_two_builds_at_once_take_turns_rather_than_deadlock(shared, monkeypatch):
    # A new graph parameter has both builds restamp and rebuild. The first, holding its lock on
    # `chunks`, waits for the second to ask for its own, any lock above the ACCESS SHARE of its
    # reads. Were that lock granted, each would then wait for the other to drop its indexes.
    monkeypatch.setitem(HNSW, "hnsw_ef_search", 99)
    asked = (
        "SELECT count(*) FROM pg_locks WHERE pid = %s AND relation = 'chunks'::regclass"
        " AND mode <> 'AccessShareLock'"
    )
    built, failures = {}, []
    with bounded() as first, bounded() as second, sharing() as monitor:

        def build(name, conn):
            try:
                built[name] = build_index(conn, Fake())
            except Exception as error:
                failures.append(error)

        later = threading.Thread(target=build, args=("second", second))

        def waiting():
            # The second build starts only once the first holds its lock, so it cannot lock first.
            later.start()
            deadline = time.monotonic() + 10
            while not monitor.execute(asked, (second.info.backend_pid,)).fetchone()[0]:
                assert time.monotonic() < deadline, "the second build never asked for its lock"
                time.sleep(0.01)

        build("first", Held(first, waiting))
        if later.ident is not None:
            later.join(timeout=30)
    assert failures == []
    # The first restamped all 16 of the fixture's chunks; the second, after it, found none to.
    assert (built["first"].restamped, built["second"].restamped) == (16, 0)


@pytest.mark.db
def test_every_query_reads_the_snapshot_the_first_connection_exported(shared, monkeypatch):
    exporter = capture(monkeypatch)
    with sharing() as writer:
        added = []

        def statistics(conn):
            # Committed once the first connection has exported its snapshot and before the second
            # reads it: a chunk of the sub-query's own text and vector, which would top both of
            # the sub-query's arms on any snapshot taken later.
            with writer.transaction():
                write(writer, ["millrace"])
                [(chunk_id,)] = writer.execute("SELECT max(id) FROM chunks").fetchall()
                writer.execute(
                    "UPDATE chunks SET embedding = %s::halfvec WHERE id = %s",
                    (unit("millrace").tolist(), chunk_id),
                )
            added.append(chunk_id)
            return corpus(conn)

        retrieve(
            "Larkmoor mills",
            sub_queries=["millrace"],
            connect=sharing,
            embedder=Fake(),
            scorer=ByLength(),
            statistics=statistics,
        )
        arms = [s for s in exporter.get_finished_spans() if s.name.startswith("retrieve.")]
        [chunk_id] = added
        # Searched now, on a snapshot of its own, the chunk tops the sub-query's dense arm.
        assert dense(writer, unit("millrace").tolist())[0].chunk_id == chunk_id
    found = {i for span in arms for i in span.attributes["rag.retrieval.doc_ids"]}
    assert str(chunk_id) not in found


@pytest.mark.db
@pytest.mark.parametrize(
    "caller", [partial(retrieve, scorer=ByLength()), hybrid], ids=["retrieve", "hybrid"]
)
def test_a_reingest_cannot_land_between_the_two_arms(shared, caller):
    # The BM25 arm runs after the dense arm. It starts a reingest in another session and searches
    # once that session is blocked or done, so without a lock held across both arms the reingest
    # commits between them and BM25 reads the new rows.
    with sharing() as reader, sharing() as writer, connect() as monitor:
        before = {chunk_id for (chunk_id,) in reader.execute("SELECT id FROM chunks")}
        reingests = []

        def rebuild():
            writer.execute("TRUNCATE chunks")
            write(writer, ["Larkmoor mills, rebuilt."])

        def lexical(conn, query, statistics, query_index):
            reingests.append(queued(writer, monitor, rebuild))
            return bm25(conn, query, statistics, query_index=query_index)

        ranking = caller(
            "Larkmoor mills", connect=sharing, embedder=Fake(), statistics=corpus, bm25=lexical
        ).ranking
        [reingest] = reingests
        reingest.thread.join(timeout=30)
    assert not reingest.failures
    assert reingest.waited, "the reingest did not wait for retrieval to finish"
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
        assert len(dense(conn, Fake().query("any question at all").tolist())) == RERANK_CANDIDATES


# Both tables, each of their indexes, and the chunks' TOAST table with its index.
SEARCHED = """
SELECT (sum(pg_relation_size(r)) / current_setting('block_size')::int)::bigint FROM (
    SELECT 'chunks'::regclass AS r UNION ALL SELECT 'documents'::regclass
    UNION ALL SELECT indexrelid FROM pg_index
        WHERE indrelid IN ('chunks'::regclass, 'documents'::regclass)
    UNION ALL SELECT reltoastrelid FROM pg_class WHERE oid = 'chunks'::regclass
    UNION ALL SELECT i.indexrelid FROM pg_index AS i
        JOIN pg_class AS c ON i.indrelid = c.reltoastrelid WHERE c.oid = 'chunks'::regclass
) AS searched
"""


@pytest.mark.db
def test_the_service_role_prewarms_every_block_a_search_reads():
    # db.connect() connects as the service's own role, which owns no table.
    with db.connect() as conn:
        # pg_prewarm counts the blocks it read; a whole main fork is its size over a block's.
        assert retrieval.prewarmed(conn) == conn.execute(SEARCHED).fetchone()[0]


@pytest.mark.network
@pytest.mark.paid
def test_a_real_query_returns_a_reranked_ranking_50_deep(monkeypatch):
    question = committed()[0]["question"]
    fused = hybrid(question, connect=db.connect, embedder=embedder(), statistics=corpus).ranking
    exporter = capture(monkeypatch)
    ranking = rerank(question, fused, Reranker.from_env()).ranking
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
