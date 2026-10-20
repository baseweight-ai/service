from contextlib import nullcontext
from itertools import permutations

import pytest
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import StatusCode

from app import retrieval
from app.retrieval import Hit, dense, prompt_chunks, rerank, retrieve, rrf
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
    return [hit(chunk_id, 1 / rank) for rank, chunk_id in enumerate(chunk_ids, 1)]


def ids(hits):
    return [h.chunk_id for h in hits]


def scores(hits):
    return [h.score for h in hits]


class FakeEmbedder:
    model = "fake-embedder"


class FakeConnection:
    """A connection whose transactions and statements do nothing."""

    def transaction(self):
        return nullcontext()

    def execute(self, query, params=None):
        return None


class ByChunkId:
    """Scores each text by the chunk id it ends with, bills 10 tokens a text, and records calls."""

    model = "fake-reranker"

    def __init__(self):
        self.calls = []

    def __call__(self, query, texts):
        self.calls.append(list(texts))
        return [float(text.rsplit(" ", 1)[1]) for text in texts], 10 * len(texts)


def run(scorer, dense=(), bm25=()):
    """`retrieve` with arms that return `dense` and `bm25`, best first, touching no database."""
    return retrieve(
        "q",
        conn=FakeConnection(),
        embedder=FakeEmbedder(),
        scorer=scorer,
        statistics=lambda conn: None,
        dense=lambda conn, query, embedder: arm(*dense),
        bm25=lambda conn, query, corpus: arm(*bm25),
    )


def capture(monkeypatch):
    """Send the retrieval stages' spans to an in-memory exporter, whatever OTEL_* says."""
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=ALWAYS_ON, span_limits=UNLIMITED)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(retrieval, "TRACER", provider.get_tracer(__name__))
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
    assert fused[0] == hit(30, fused[0].score)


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

    assert ids(rerank("q", arm(5, 3, 8), Constant())) == [5, 3, 8]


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


def test_fusion_and_reranking_record_spans_beside_and_under_the_retrieve_span(monkeypatch):
    exporter = capture(monkeypatch)
    with retrieval.TRACER.start_as_current_span("chat.turn") as turn:
        run(ByChunkId(), dense=(10, 20, 30, 40), bm25=(30, 50, 20))
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {"chat.turn", "retrieve", "retrieve.fuse", "rerank"}
    parent = {name: span.parent.span_id for name, span in spans.items() if span.parent}
    retrieve_id = spans["retrieve"].context.span_id
    turn_id = turn.get_span_context().span_id
    assert parent == {"retrieve": turn_id, "retrieve.fuse": retrieve_id, "rerank": turn_id}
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
        dense(None, "q", FakeEmbedder(), k=HNSW_EF_SEARCH + 1)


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
        rerank("q", arm(1), Down())
    (span,) = exporter.get_finished_spans()
    assert span.name == "rerank"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert [event.name for event in span.events] == ["exception"]
