import threading
from contextlib import contextmanager, nullcontext
from dataclasses import astuple
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import psycopg
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import StatusCode
from psycopg import sql
from psycopg.rows import dict_row, tuple_row

from app import retrieval
from app.retrieval import (
    Hit,
    Scored,
    dense,
    hybrid,
    lexical,
    prompt_chunks,
    rerank,
    retrieve,
    rrf,
)
from ingest.build_index import HNSW_EF_SEARCH

UNLIMITED = SpanLimits(
    max_attributes=SpanLimits.UNSET,
    max_events=SpanLimits.UNSET,
    max_links=SpanLimits.UNSET,
    max_span_attributes=SpanLimits.UNSET,
    max_event_attributes=SpanLimits.UNSET,
    max_link_attributes=SpanLimits.UNSET,
    max_attribute_length=SpanLimits.UNSET,
    max_span_attribute_length=SpanLimits.UNSET,
)


def hit(chunk_id, score=0.0):
    return Hit(chunk_id, str(chunk_id), 0, 1, f"chunk {chunk_id}", "v1", score)


def arm(*chunk_ids):
    """A ranking of `chunk_ids`, best first, scored as an arm might score it."""
    return [Scored(chunk_id, 1 / rank) for rank, chunk_id in enumerate(chunk_ids, 1)]


def ids(hits):
    return [h.chunk_id for h in hits]


def scores(hits):
    return [h.score for h in hits]


class FakeEmbedder:
    """Embeds query i as [i, 1], billing 5 tokens a query, and notes each call in `events`."""

    model, provider = "fake-embedder", "embedder.example"

    def __init__(self, events=None):
        self.events, self.asked = [] if events is None else events, []

    def queries(self, texts):
        self.events.append("embed")
        self.asked.append(list(texts))
        return np.array([[i, 1.0] for i in range(len(texts))], np.float32), 5 * len(texts)


class FakeConnection:
    """A connection noting in `events` each step it takes and its statements.

    It exports the snapshot snap-1, reads each chunk asked for as `hit` builds it, on a page titled
    by its id, counts the search terms `terms` maps a query to and one in any other, raises what
    `refusing` maps a step to, and its other statements return no rows.
    """

    def __init__(self, events=None, autocommit=True, row_factory=tuple_row, refusing=(), terms=()):
        self.events, self.steps = [] if events is None else events, []
        self.autocommit, self.row_factory, self.isolation_level = autocommit, row_factory, None
        self.refusing, self.terms = dict(refusing), dict(terms)
        self._note("connect")

    def _note(self, step):
        self.events.append(step)
        self.steps.append(step)
        if step in self.refusing:
            raise self.refusing[step]

    @contextmanager
    def transaction(self):
        self._note("begin")
        yield
        self._note("commit")

    def cursor(self, row_factory=None):
        return nullcontext(self)

    def execute(self, query, params=None):
        text = query.as_string() if isinstance(query, sql.Composable) else query
        named = {retrieval.READ: "read", retrieval.EXPORT: "export", retrieval.LOCK: "lock"}
        named |= {retrieval.LOCK_NOWAIT: "lock nowait", retrieval.TERMS: "terms"}
        imported = text.startswith("SET TRANSACTION SNAPSHOT")
        self._note(f"import {text.split()[-1]}" if imported else named.get(text, text.split()[0]))
        if text == retrieval.READ:
            rows = [(*astuple(hit(i))[:6], f"Page {i}") for i in params["ids"]]
        elif text == retrieval.TERMS:
            rows = [(self.terms.get(query, 1),) for query in params["queries"]]
        else:
            rows = [("snap-1",)] if text == retrieval.EXPORT else []
        return SimpleNamespace(fetchall=lambda: rows)

    def close(self):
        self._note("close")


class ByChunkId:
    """Scores each text by the chunk id it ends with, bills 10 tokens a text, and records calls."""

    model = "fake-reranker"

    def __init__(self):
        self.calls = []

    def __call__(self, query, texts):
        self.calls.append(list(texts))
        return [float(text.rsplit(" ", 1)[1]) for text in texts], 10 * len(texts)


def stages(dense=(), bm25=()):
    """Retrieval's stages, with arms that return `dense` and `bm25`, best first, and no database."""
    return {
        "connect": FakeConnection,
        "embedder": FakeEmbedder(),
        "statistics": lambda conn: None,
        "dense": lambda conn, embedding, query_index: arm(*dense),
        "bm25": lambda conn, query, corpus, query_index: arm(*bm25),
    }


def run(scorer, dense=(), bm25=()):
    """The ranking `retrieve` gives over `stages`."""
    return retrieve("q", scorer=scorer, **stages(dense, bm25)).ranking


def capture(monkeypatch, *modules):
    """Send the spans of `modules`, or of retrieval when none is given, to an in-memory exporter.

    Only those modules' tracers are swapped, so a span opened on another module's tracer goes
    uncaught, and nothing OTEL_* says changes that.
    """
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=UNLIMITED)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(__name__)
    for module in modules or (retrieval,):
        monkeypatch.setattr(module, "TRACER", tracer)
    return exporter


def test_fusion_orders_chunks_by_their_hand_computed_rrf_scores():
    # At k = 60 a chunk at rank r of an arm earns 1 / (60 + r), summed over the arms.
    # 30: dense rank 3, BM25 rank 1: 1/63 + 1/61 = (61 + 63) / (61 * 63) = 124/3843 ≈ 0.032266
    # 20: dense rank 2, BM25 rank 3: 1/62 + 1/63 = (63 + 62) / (62 * 63) = 125/3906 ≈ 0.032002
    # 10: dense rank 1 alone: 1/61 ≈ 0.016393
    # 50: BM25 rank 2 alone: 1/62 ≈ 0.016129
    # 40: dense rank 4 alone: 1/64 = 0.015625
    fused = rrf([arm(10, 20, 30, 40), arm(30, 50, 20)])
    assert ids(fused) == [30, 20, 10, 50, 40]
    assert scores(fused) == pytest.approx([124 / 3843, 125 / 3906, 1 / 61, 1 / 62, 1 / 64])
    assert fused[0] == Scored(30, fused[0].score)


def test_fusion_keeps_the_50_best_of_two_disjoint_arms():
    # Dense's chunk r and BM25's chunk 100 + r both earn 1 / (60 + r), and the smaller id goes
    # first, so ranks 1 to 25 of each arm fill the 50 places: 1, 101, 2, 102, ..., 25, 125.
    fused = rrf([arm(*range(1, 51)), arm(*range(101, 151))])
    assert ids(fused) == [i for r in range(1, 26) for i in (r, 100 + r)]
    assert scores(fused) == pytest.approx([1 / (60 + r) for r in range(1, 26) for _ in "ab"])


def test_equal_scores_go_to_the_smaller_chunk_id_whatever_the_arm_order():
    # 7 is first in one arm and 3 in the other: 1/61 each. 9 and 5 swap ranks 1 and 2:
    # 1/61 + 1/62 each. In the three rotated arms each chunk holds ranks 1, 2 and 3 once:
    # 1/61 + 1/62 + 1/63 each.
    assert ids(rrf([arm(7), arm(3)])) == ids(rrf([arm(3), arm(7)])) == [3, 7]
    assert ids(rrf([arm(9, 5), arm(5, 9)])) == ids(rrf([arm(5, 9), arm(9, 5)])) == [5, 9]
    for arms in permutations([arm(1, 2, 3), arm(2, 3, 1), arm(3, 1, 2)]):
        assert ids(rrf(list(arms))) == [1, 2, 3]


def test_a_tie_only_exact_sums_see_still_goes_to_the_smaller_chunk_id():
    # 9, dense rank 6 and BM25 rank 39: 1/66 + 1/99 = (99 + 66) / (66 * 99) = 165/6534 = 5/198.
    # 3, dense rank 12 and BM25 rank 28: 1/72 + 1/88 = (88 + 72) / (72 * 88) = 160/6336 = 5/198.
    # As floats the two sums differ in the last bit. Every other chunk is in one arm only, so it
    # earns at most 1/61, less than 5/198.
    dense_ids = {r: 100 + r for r in range(1, 40)} | {6: 9, 12: 3}
    bm25_ids = {r: 200 + r for r in range(1, 40)} | {28: 3, 39: 9}
    fused = rrf([arm(*dense_ids.values()), arm(*bm25_ids.values())])
    assert ids(fused)[:2] == [3, 9]
    assert scores(fused)[:2] == pytest.approx([5 / 198, 5 / 198])


def test_equal_rerank_scores_keep_the_fused_order():
    class Constant:
        model = "constant"

        def __call__(self, query, texts):
            return [0.5] * len(texts), 1

    assert ids(rerank("q", [hit(5), hit(3), hit(8)], Constant()).ranking) == [5, 3, 8]


def test_an_empty_arm_leaves_the_other_arms_order_and_scores():
    # 8, 4 and 6 hold ranks 1, 2 and 3 of the only arm: 1/61, 1/62, 1/63, in that arm's order.
    for arms in ([[], arm(8, 4, 6)], [arm(8, 4, 6), []]):
        fused = rrf(arms)
        assert ids(fused) == [8, 4, 6]
        assert scores(fused) == pytest.approx([1 / 61, 1 / 62, 1 / 63])
    assert rrf([[], []]) == []


@pytest.mark.parametrize("returning", ["dense", "bm25"])
def test_retrieval_reranks_the_other_arm_when_one_comes_back_empty(returning):
    scorer = ByChunkId()
    ranking = run(scorer, **{returning: (2, 9, 4)})
    # Fusion keeps the arm's order 2, 9, 4; the scorer then ranks by chunk id: 9, 4, 2.
    assert scorer.calls == [["chunk 2", "chunk 9", "chunk 4"]]
    assert ids(ranking) == [9, 4, 2]
    assert scores(ranking) == [9.0, 4.0, 2.0]


def test_retrieval_with_both_arms_empty_returns_nothing_without_calling_the_scorer():
    scorer = ByChunkId()
    assert run(scorer) == []
    assert scorer.calls == []


def test_the_prompt_takes_the_reranked_top_8_and_the_50_deep_ranking_survives_the_cut():
    scorer = ByChunkId()
    ranking = run(scorer, dense=range(1, 51))
    whole = list(ranking)
    prompt = prompt_chunks(ranking)
    # Fusion ranks chunks 1 to 50 in id order, and the scorer reverses them. A cut before
    # reranking would have shown the scorer 8 texts and kept chunks 1 to 8.
    assert [len(texts) for texts in scorer.calls] == [50]
    assert ids(prompt) == [50, 49, 48, 47, 46, 45, 44, 43]
    assert ranking == whole
    assert ids(ranking) == list(range(50, 0, -1))


def test_retrieval_reports_what_its_embedding_and_its_rerank_cost(monkeypatch):
    exporter = capture(monkeypatch)
    monkeypatch.setitem(retrieval.EMBEDDING_PRICES, FakeEmbedder.model, 0.010e-6)
    monkeypatch.setitem(retrieval.RERANKER_PRICES, ByChunkId.model, 0.010e-6)
    fused = hybrid("q", **stages(dense=(1, 2), bm25=(2, 3)))
    reranked = retrieve("q", scorer=ByChunkId(), **stages(dense=(1, 2), bm25=(2, 3)))
    # The one query bills 5 tokens at $0.010 per million: 5 x 0.010 / 10^6 = $0.00000005. Fusion
    # keeps chunks 1, 2 and 3, which the scorer bills 10 tokens each: 30 x 0.010 / 10^6 more.
    assert fused.cost_usd == pytest.approx(0.00000005)
    assert reranked.cost_usd == pytest.approx(0.00000005 + 0.0000003)
    embeds = [span.attributes for span in exporter.get_finished_spans() if span.name == "embed"]
    assert [(e["gen_ai.usage.input_tokens"], e["app.cost_usd"]) for e in embeds] == [
        (5, pytest.approx(0.00000005))
    ] * 2


@pytest.mark.parametrize(
    "priced", [(), ("embedder",), ("reranker",)], ids=["neither", "embedder", "reranker"]
)
def test_a_call_whose_cost_is_not_known_leaves_retrievals_unknown_and_records_none(
    monkeypatch, priced
):
    exporter = capture(monkeypatch)
    if "embedder" in priced:
        monkeypatch.setitem(retrieval.EMBEDDING_PRICES, FakeEmbedder.model, 0.010e-6)
    if "reranker" in priced:
        monkeypatch.setitem(retrieval.RERANKER_PRICES, ByChunkId.model, 0.010e-6)
    assert retrieve("q", scorer=ByChunkId(), **stages(dense=(1,))).cost_usd is None
    (embed,) = [span.attributes for span in exporter.get_finished_spans() if span.name == "embed"]
    # The tokens are known whatever the price, and a cost not known is left out, never zeroed.
    assert embed["gen_ai.usage.input_tokens"] == 5
    assert ("app.cost_usd" in embed) == ("embedder" in priced)


@pytest.mark.parametrize("tokens", [-5, True, 2.5], ids=["negative", "boolean", "fraction"])
def test_a_count_no_provider_could_have_billed_is_unknown_and_never_priced(monkeypatch, tokens):
    exporter = capture(monkeypatch)
    monkeypatch.setitem(retrieval.EMBEDDING_PRICES, FakeEmbedder.model, 0.010e-6)
    monkeypatch.setitem(retrieval.RERANKER_PRICES, ByChunkId.model, 0.010e-6)

    class Embedding(FakeEmbedder):
        def queries(self, texts):
            return super().queries(texts)[0], tokens

    class Scoring(ByChunkId):
        def __call__(self, query, texts):
            return super().__call__(query, texts)[0], tokens

    retrieved = retrieve("q", scorer=Scoring(), **{**stages(dense=(1,)), "embedder": Embedding()})
    assert retrieved.cost_usd is None
    spans = {span.name: span.attributes for span in exporter.get_finished_spans()}
    billed = {"gen_ai.usage.input_tokens", "rag.rerank.input_tokens", "app.cost_usd"}
    assert not billed & {*spans["embed"], *spans["rerank"]}


def test_retrieval_embeds_then_reads_under_its_lock_and_reranks_only_once_disconnected():
    events = []

    class Noting(ByChunkId):
        def __call__(self, query, texts):
            events.append("rerank")
            return super().__call__(query, texts)

    ranking = retrieve(
        "q",
        connect=lambda: FakeConnection(events),
        embedder=FakeEmbedder(events),
        scorer=Noting(),
        statistics=lambda conn: events.append("statistics"),
        dense=lambda conn, embedding, query_index: events.append("dense") or arm(2, 1),
        bm25=lambda conn, query, corpus, query_index: events.append("bm25") or arm(1),
        reranking=lambda candidates: events.append(("candidates", ids(candidates))),
    ).ranking
    # No connection is open while the query is embedded or the candidates reranked. The query's
    # terms are counted first, then the one transaction takes its lock before any read, and reads
    # the fused chunks whole last; they are handed out, in fused order, before the scorer is called.
    assert events == [
        *("embed", "connect", "terms", "begin", "lock", "statistics", "dense", "bm25", "read"),
        *("commit", "close", ("candidates", [1, 2]), "rerank"),
    ]
    # Fused, chunk 1 leads with 1/61 + 1/62 against chunk 2's 1/61; reranked by id, 2 leads.
    assert [(h.chunk_id, h.title) for h in ranking] == [(2, "Page 2"), (1, "Page 1")]


def test_bm25_alone_reads_its_ranking_whole_under_its_lock_and_embeds_nothing(monkeypatch):
    exporter, events = capture(monkeypatch), []
    found = lexical(
        "q",
        connect=lambda: FakeConnection(events),
        statistics=lambda conn: events.append("statistics") or "corpus",
        bm25=lambda conn, query, corpus, query_index: events.append((query, corpus)) or arm(2, 1),
    )
    # One connection counts the query's terms, reads the statistics and the arm under its lock, and
    # the ranking whole last.
    assert events == [
        *("connect", "terms", "begin", "lock", "statistics", ("q", "corpus"), "read", "commit"),
        "close",
    ]
    assert [(h.chunk_id, h.title) for h in found.ranking] == [(2, "Page 2"), (1, "Page 1")]
    # It calls no other service, so it costs nothing.
    assert found.cost_usd == 0.0
    [span] = exporter.get_finished_spans()
    assert (span.name, span.attributes["rag.retrieval.method"]) == ("retrieve", "bm25")
    assert list(span.attributes["rag.retrieval.doc_ids"]) == ["2", "1"]


def test_every_query_is_embedded_in_one_request_searched_by_both_arms_and_fused_once():
    events, fused, connections = [], [], []
    embedder = FakeEmbedder(events)

    def connect():
        connections.append(FakeConnection(events))
        return connections[-1]

    def dense_arm(conn, embedding, query_index):
        conn.steps.append(("dense", query_index, embedding))
        return arm(10 + query_index)

    def bm25_arm(conn, query, corpus, query_index):
        conn.steps.append(("bm25", query_index, query, corpus))
        return arm(20 + query_index)

    def fuse(rankings):
        events.append("fuse")
        fused.append(list(rankings))
        return rrf(rankings)

    class Asked(ByChunkId):
        def __call__(self, query, texts):
            events.append(("rerank", query))
            return super().__call__(query, texts)

    retrieve(
        "q",
        sub_queries=["s1", "s2"],
        connect=connect,
        embedder=embedder,
        scorer=Asked(),
        statistics=lambda conn: conn.steps.append("statistics") or "corpus",
        dense=dense_arm,
        bm25=bm25_arm,
        fuse=fuse,
    )
    # One embedding request holds all three queries, before any connection opens. The leading
    # connection locks, exports its snapshot and has the statistics read on it; the others read
    # that snapshot and take their lock with NOWAIT. Each query's arms run on its own connection,
    # with its own vector or text under its index, and the rerank, with every connection closed,
    # takes the original query alone.
    assert embedder.asked == [["q", "s1", "s2"]]
    leading = [*("connect", "terms", "begin", "lock", "export", "statistics")]
    leading += [("dense", 0, [0.0, 1.0]), ("bm25", 0, "q", "corpus"), "read", "commit", "close"]

    def joined(i, text):
        searched = [("dense", i, [float(i), 1.0]), ("bm25", i, text, "corpus")]
        return ["connect", "begin", "import 'snap-1'", "lock nowait", *searched, "commit", "close"]

    expected = [leading, joined(1, "s1"), joined(2, "s2")]
    assert sorted((c.steps for c in connections), key=repr) == sorted(expected, key=repr)
    closes = [i for i, event in enumerate(events) if event == "close"]
    assert (events[0], len(closes), events[-1]) == ("embed", 3, ("rerank", "q"))
    assert events.index("fuse") < min(closes)
    # Every connection reads REPEATABLE READ, so that the others can read the first's snapshot.
    assert {c.isolation_level for c in connections} == {psycopg.IsolationLevel.REPEATABLE_READ}
    # Six lists, each query's dense list and then its BM25 list, enter the one fusion unmerged.
    assert fused == [[arm(10), arm(20), arm(11), arm(21), arm(12), arm(22)]]


@pytest.mark.parametrize(
    "mode", [{"autocommit": False}, {"row_factory": dict_row}], ids=["transaction", "dict-rows"]
)
def test_retrieval_refuses_a_connection_not_in_autocommit_with_tuple_rows_and_closes_it(mode):
    # On such a connection a read outside a transaction of retrieval's own would begin one that
    # nothing ends, holding its lock on chunks for as long as the connection lived.
    events = []
    with pytest.raises(retrieval.Unservable, match="autocommit"):
        retrieve(
            "q",
            connect=lambda: FakeConnection(events, **mode),
            embedder=FakeEmbedder(events),
            scorer=ByChunkId(),
            statistics=lambda conn: None,
        )
    assert events == ["embed", "connect", "close"]


def test_every_connection_opened_is_closed_when_the_first_is_refused_for_its_mode():
    connections = []

    def connect():
        connections.append(FakeConnection(autocommit=False))
        return connections[-1]

    with pytest.raises(retrieval.Unservable, match="autocommit"):
        retrieve(
            "q",
            sub_queries=["s1", "s2"],
            connect=connect,
            embedder=FakeEmbedder(),
            scorer=ByChunkId(),
            statistics=lambda conn: None,
        )
    # Each is handed to be closed before any is checked, so the first refusal leaves none open.
    assert [conn.steps for conn in connections] == [["connect", "close"]] * 3


def test_an_arm_that_fails_still_closes_the_connection_and_nothing_is_reranked():
    events, scorer, handed = [], ByChunkId(), []

    def failing(conn, query, corpus, query_index):
        raise RuntimeError("bm25 down")

    with pytest.raises(RuntimeError, match="bm25 down"):
        retrieve(
            "q",
            connect=lambda: FakeConnection(events),
            embedder=FakeEmbedder(events),
            scorer=scorer,
            statistics=lambda conn: None,
            dense=lambda conn, embedding, query_index: arm(1),
            bm25=failing,
            reranking=handed.append,
        )
    assert (events, scorer.calls) == (["embed", "connect", "terms", "begin", "lock", "close"], [])
    # No candidate was read, so none is handed out and no rerank call can have been made.
    assert handed == []


def test_a_lock_refused_to_the_later_connections_closes_every_connection_and_reranks_nothing():
    scorer, connections = ByChunkId(), []
    refused = psycopg.errors.LockNotAvailable('could not obtain lock on relation "chunks"')

    def connect():
        connections.append(FakeConnection(refusing={"lock nowait": refused}))
        return connections[-1]

    with pytest.raises(psycopg.errors.LockNotAvailable):
        retrieve(
            "q",
            sub_queries=["s1", "s2"],
            connect=connect,
            embedder=FakeEmbedder(),
            scorer=scorer,
            statistics=lambda conn: None,
            dense=lambda conn, embedding, query_index: [],
            bm25=lambda conn, query, corpus, query_index: [],
        )
    # A reingest queued behind the leading connection's lock refuses the others theirs, so the turn
    # fails: nothing is read or reranked, and every connection closes, the leading lock with it.
    later = ["connect", "begin", "import 'snap-1'", "lock nowait", "close"]
    expected = [["connect", "terms", "begin", "lock", "export", "close"], later, later]
    assert sorted((c.steps for c in connections), key=repr) == sorted(expected, key=repr)
    assert scorer.calls == []


def test_a_query_past_the_search_terms_it_may_hold_is_refused_before_anything_is_searched():
    events, connections = [], []

    def connect():
        connections.append(FakeConnection(events, terms={"q": retrieval.MAX_TERMS + 1}))
        return connections[-1]

    with pytest.raises(retrieval.TooManyTerms):
        retrieve(
            "q",
            sub_queries=["s1"],
            connect=connect,
            embedder=FakeEmbedder(events),
            scorer=ByChunkId(),
            statistics=lambda conn: events.append("statistics"),
            dense=lambda conn, embedding, query_index: events.append("dense") or arm(1),
            bm25=lambda conn, query, corpus, query_index: events.append("bm25") or arm(1),
        )
    # The count comes first on the first connection, so nothing is locked or searched, and every
    # connection closes.
    expected = [["connect", "terms", "close"], ["connect", "close"]]
    assert sorted((c.steps for c in connections), key=repr) == sorted(expected, key=repr)
    assert not {"statistics", "dense", "bm25"} & set(events)


def test_a_sub_query_past_the_search_terms_it_may_hold_is_dropped_and_the_rest_searched():
    connections, searched, fused = [], [], []

    def connect():
        connections.append(FakeConnection(terms={"s1": retrieval.MAX_TERMS + 1}))
        return connections[-1]

    retrieve(
        "q",
        sub_queries=["s1", "s2"],
        connect=connect,
        embedder=FakeEmbedder(),
        scorer=ByChunkId(),
        statistics=lambda conn: None,
        dense=lambda conn, embedding, query_index: searched.append(query_index) or arm(1),
        bm25=lambda conn, query, corpus, query_index: arm(2),
        fuse=lambda rankings: fused.append(len(rankings)) or rrf(rankings),
    )
    # All three counted in one statement on the first connection; s1 is past the cap, so only the
    # question and s2 are searched, four lists fuse, and s1's connection only opens and closes.
    assert (sorted(searched), fused) == ([0, 2], [4])
    assert sum(c.steps.count("terms") for c in connections) == 1
    assert ["connect", "close"] in [c.steps for c in connections]


def test_the_connections_open_and_every_querys_arms_run_at_once_in_the_retrieve_span(monkeypatch):
    capture(monkeypatch)
    opening, searching = threading.Barrier(3, timeout=5), threading.Barrier(3, timeout=5)
    seen = []

    def connect():
        opening.wait()
        return FakeConnection()

    def dense_arm(conn, embedding, query_index):
        searching.wait()
        seen.append((query_index, trace.get_current_span().name))
        return []

    retrieve(
        "q",
        sub_queries=["s1", "s2"],
        connect=connect,
        embedder=FakeEmbedder(),
        scorer=ByChunkId(),
        statistics=lambda conn: None,
        dense=dense_arm,
        bm25=lambda conn, query, corpus, query_index: [],
    )
    # Each barrier breaks unless all three of its calls reach it together: the three connections
    # opening at once, then the three queries' arms in flight at once, each in a thread handed the
    # retrieve span's context, which a thread does not inherit.
    assert sorted(seen) == [(0, "retrieve"), (1, "retrieve"), (2, "retrieve")]


def test_fusion_and_reranking_record_spans_beside_and_under_the_retrieve_span(monkeypatch):
    exporter = capture(monkeypatch)
    with retrieval.TRACER.start_as_current_span("chat.turn") as turn:
        run(ByChunkId(), dense=(10, 20, 30, 40), bm25=(30, 50, 20))
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {"chat.turn", "retrieve", "embed", "retrieve.fuse", "rerank"}
    parent = {name: span.parent.span_id for name, span in spans.items() if span.parent}
    retrieve_id = spans["retrieve"].context.span_id
    turn_id = turn.get_span_context().span_id
    assert parent == {
        "retrieve": turn_id,
        "embed": retrieve_id,
        "retrieve.fuse": retrieve_id,
        "rerank": turn_id,
    }
    # The fused order and scores are those of the hand-computed fusion test.
    fused_ids = ("30", "20", "10", "50", "40")
    fused_scores = [124 / 3843, 125 / 3906, 1 / 61, 1 / 62, 1 / 64]
    for name in ("retrieve", "retrieve.fuse"):
        attributes = spans[name].attributes
        assert attributes["rag.retrieval.k"] == 50
        assert attributes["rag.retrieval.doc_ids"] == fused_ids
        assert list(attributes["rag.retrieval.scores"]) == pytest.approx(fused_scores)
    fuse = spans["retrieve.fuse"].attributes
    assert (fuse["openinference.span.kind"], fuse["rag.retrieval.method"]) == ("CHAIN", "rrf")
    assert fuse["rag.retrieval.rrf_k"] == 60
    hybrid = spans["retrieve"].attributes
    assert (hybrid["openinference.span.kind"], hybrid["rag.retrieval.method"]) == (
        "RETRIEVER",
        "hybrid",
    )
    assert hybrid["rag.index.version"] == "v1"
    assert hybrid["embedding.model"] == "fake-embedder"
    # A model behind an API has no revision to record.
    assert "embedding.revision" not in hybrid
    # Five texts at 10 tokens each; the fake model has no listed price, so no cost is recorded.
    assert dict(spans["rerank"].attributes) == {
        "openinference.span.kind": "RERANKER",
        "reranker.model_name": "fake-reranker",
        "reranker.top_k": 5,
        "rag.rerank.model": "fake-reranker",
        "rag.rerank.input_ids": fused_ids,
        "rag.rerank.scores": (30.0, 20.0, 10.0, 50.0, 40.0),
        "rag.rerank.top_n": 5,
        "rag.rerank.input_tokens": 50,
    }


def test_the_dense_arm_refuses_a_depth_its_index_search_cannot_return():
    # An HNSW scan returns at most hnsw.ef_search rows, so a deeper k would come back short.
    with pytest.raises(ValueError, match="ef_search"):
        dense(None, [1.0, 0.0], k=HNSW_EF_SEARCH + 1)


def test_span_capture_ignores_the_otel_environment(monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "1")
    exporter = capture(monkeypatch)
    rrf([arm(1)])
    (span,) = exporter.get_finished_spans()
    assert span.attributes["rag.retrieval.rrf_k"] == 60
    assert span.attributes["rag.retrieval.doc_ids"] == ("1",)


def test_a_stage_that_raises_marks_its_span_as_an_error(monkeypatch):
    class Down:
        model = "down"

        def __call__(self, query, texts):
            raise RuntimeError("scorer down")

    exporter = capture(monkeypatch)
    with pytest.raises(RuntimeError, match="scorer down"):
        rerank("q", [hit(1)], Down())
    (span,) = exporter.get_finished_spans()
    assert span.name == "rerank"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert [event.name for event in span.events] == ["exception"]
