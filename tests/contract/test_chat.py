"""A turn's response: markers rendered from the claims, citations, ratio, usage, trace and steps."""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

from app import api, retrieval
from app.generation import GenerationFailed, Usage
from app.rewrite import Rewrite
from app.verification import JudgeFailed
from tests.contract.fakes import (
    EMBEDDER,
    FORD,
    GENERATOR,
    HITS,
    JUDGE,
    MILL,
    QUESTION,
    SETTINGS,
    Runs,
    Service,
    client,
    posted,
)
from tests.unit.test_rrf import capture


def chat(service):
    """The body of a successful chat served by `service`."""
    response = posted(service)
    assert response.status_code == 200, response.text
    return response.json()


def test_each_citation_gets_a_marker_after_its_claim_numbered_in_answer_order():
    body = chat(Service(claims=((MILL, "c1"), (FORD, "c2"))))
    assert body["answer"] == f"{FORD}[c1] {MILL}[c2]"
    assert [(c["marker"], c["chunk_id"]) for c in body["citations"]] == [("c1", "12"), ("c2", "11")]


def test_a_claim_citing_two_chunks_gets_two_markers_and_a_chunk_cited_twice_two_citations():
    service = Service(
        claims=((FORD, "c1"), (FORD, "c2"), (MILL, "c1")), verdicts=(True, False, True)
    )
    body = chat(service)
    assert body["answer"] == f"{FORD}[c1][c2] {MILL}[c3]"
    cited = [(c["marker"], c["chunk_id"], c["supported"]) for c in body["citations"]]
    assert cited == [("c1", "11", True), ("c2", "12", False), ("c3", "11", True)]
    assert body["citation_supported_ratio"] == pytest.approx(2 / 3)


def test_each_citation_names_its_chunk_page_snippet_score_and_verdict():
    def cited(marker, chunk_id, hit, supported):
        return {
            "marker": marker,
            "chunk_id": chunk_id,
            "source_doc_id": "7",
            "page_title": "Larkmoor",
            "url": "https://pages.example/7/Larkmoor",
            "snippet": hit.text,
            "score": hit.score,
            "supported": supported,
        }

    body = chat(Service(verdicts=(True, False)))
    assert body["citations"] == [
        cited("c1", "11", HITS[0], True),
        cited("c2", "12", HITS[1], False),
    ]
    assert body["citation_supported_ratio"] == 0.5


def test_an_answer_citing_nothing_has_a_null_ratio_not_zero():
    body = chat(Service(answer="The passages do not say.", claims=()))
    assert body["answer"] == "The passages do not say."
    assert body["citations"] == []
    assert "citation_supported_ratio" in body
    assert body["citation_supported_ratio"] is None


def test_usage_counts_the_language_model_tokens_and_every_calls_cost_an_unknown_staying_null():
    # Tokens from the rewrite, generation and judging: input 450 + 1,000 + 600 = 2,050, output
    # 83 + 200 + 12 = 295. Cost $0.0001173 for the rewrite + $0.0000024 for retrieval + $0.00027
    # + $0.000528 = $0.0009177.
    rewritten = Rewrite((), False, Usage(450, 0, 83, 0.0001173))
    assert chat(Service(rewritten=rewritten, retrieved_cost=0.0000024))["usage"] == {
        "input_tokens": 2050,
        "output_tokens": 295,
        "cost_usd": pytest.approx(0.0009177),
    }
    # A rewrite its timeout cut may still have been billed, so the turn reports no figure at all.
    cut = Rewrite((), True, Usage(None, None, None, None))
    assert set(chat(Service(rewritten=cut))["usage"].values()) == {None}
    unreported = Service(verified_usage=Usage(600, 0, None, None))
    assert chat(unreported)["usage"] == {
        "input_tokens": 1600,
        "output_tokens": None,
        "cost_usd": None,
    }
    # A retrieval whose cost is not known leaves the turn's unknown, whatever the rest cost.
    assert chat(Service(retrieved_cost=None))["usage"]["cost_usd"] is None


def test_the_response_names_the_model_that_answered_the_index_and_the_latency():
    body = chat(Service(model="openai/gpt-oss-120b-served"))
    assert (body["model"], body["index_version"]) == ("openai/gpt-oss-120b-served", "v1")
    # The turn's stages take 1.875 s by the fake clock.
    assert body["latency_ms"] == 1875
    body = chat(Service(model=None))
    assert "model" in body
    assert body["model"] is None


def test_the_latency_runs_from_before_the_first_stage_of_the_turn_to_after_its_last():
    # By the fake clock the rewrite, retrieval, generation and judging take
    # 0.125 + 0.5 + 1.0 + 0.25 = 1.875 s.
    assert chat(Service())["latency_ms"] == 1875
    # A generation two seconds slower makes the turn two seconds slower: 1.875 + 2 = 3.875 s.
    assert chat(Service(took={**Service.took, "generate": 3.0}))["latency_ms"] == 3875


def test_the_prompt_takes_the_fused_ranking_in_order():
    service = Service()
    chat(service)
    assert service.prompts == [(QUESTION["query"], HITS[:8])]


def test_the_question_is_rewritten_then_retrieved_with_its_sub_queries_beside_it():
    service = Service(rewritten=Rewrite(("age of the ford",), False, Usage()))
    chat(service)
    # The question is rewritten once, and retrieval searches it and its sub-query together.
    assert service.rewrites == service.questions == [QUESTION["query"]]
    assert service.sub_queries == [("age of the ford",)]


def test_trace_id_is_null_while_nothing_records_and_the_turns_trace_once_something_does(
    monkeypatch,
):
    assert chat(Service())["trace_id"] is None
    exporter = capture(monkeypatch, api)
    trace_id = chat(Service())["trace_id"]
    [turn] = exporter.get_finished_spans()
    assert turn.name == "chat.turn"
    assert trace_id == format(turn.context.trace_id, "032x")


def test_a_turn_sampled_out_names_no_trace_though_its_span_has_a_valid_id(monkeypatch):
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    tracer = TracerProvider(sampler=ALWAYS_OFF).get_tracer(__name__)
    with tracer.start_as_current_span("probe") as span:
        assert span.get_span_context().is_valid and not span.is_recording()
    monkeypatch.setattr(api, "TRACER", tracer)
    assert chat(Service())["trace_id"] is None


@pytest.mark.parametrize(
    "fails",
    [
        {},
        {"generate": GenerationFailed(["a", "b"], Usage())},
        {"verify": JudgeFailed("c", Usage())},
    ],
)
def test_max_steps_is_the_number_of_generation_steps_a_turn_can_take(fails):
    service = Service(fails=fails)
    api_client = client(service)
    api_client.post("/v1/chat", json=QUESTION)
    assert len(service.prompts) == api_client.get("/v1/meta").json()["limits"]["max_steps"] == 1


def test_meta_reports_models_and_licences_the_corpus_the_pipeline_and_the_limits():
    assert client(Service()).get("/v1/meta").json() == {
        "models": {
            "generator": {"id": GENERATOR, "license": "Apache-2.0"},
            "judge": {"id": JUDGE, "license": "Apache-2.0"},
            "embedding": {"id": EMBEDDER, "license": "Apache-2.0"},
            "reranker": {"id": retrieval.RERANKER_MODEL, "license": "Apache-2.0"},
        },
        "corpus": "fixture-corpus",
        "attribution": "Fixture text, CC BY-SA 4.0.",
        "pipeline": "full",
        "limits": {"max_turns_per_hour": 20, "max_output_tokens": 4096, "max_steps": 1},
        "public_mode": "read_only",
    }
    other = client(Service(judge=Runs("other/model"))).get("/v1/meta").json()
    assert other["models"]["judge"] == {"id": "other/model", "license": None}


def test_health_reports_the_models_its_stages_run_the_reranker_among_them():
    assert client(Service()).get("/v1/health").json() == {
        "status": "ok",
        "git_sha": SETTINGS.git_sha,
        "index_version": "v1",
        "generator_model": GENERATOR,
        "embedding_model": EMBEDDER,
        "reranker_model": retrieval.RERANKER_MODEL,
        "corpus": "fixture-corpus",
        "doc_count": 2,
        "chunk_count": 10,
    }
    served = client(
        Service(
            generator=Runs("served/generator"),
            embedder=Runs("served/embedder"),
            scorer=Runs("served/reranker"),
        )
    )
    health = served.get("/v1/health").json()
    assert (health["generator_model"], health["embedding_model"], health["reranker_model"]) == (
        "served/generator",
        "served/embedder",
        "served/reranker",
    )


def test_a_turn_hands_each_model_stage_the_object_health_and_meta_name():
    service = Service()
    chat(service)
    # By identity, since an equal copy of the object that health and meta name is not what ran.
    # The generator rewrites the question before it answers it.
    named = [service.generator, service.embedder, service.scorer, service.generator, service.judge]
    assert len(service.handed) == len(named)
    assert all(handed is name for handed, name in zip(service.handed, named))
