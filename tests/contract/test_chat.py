"""A turn's response: markers rendered from the claims, citations, ratio, usage, trace and steps."""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

from app import api, retrieval
from app.generation import GenerationFailed, Usage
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
    # The first sentence cites the prompt's c2 and the second its c1, so the markers are not the
    # prompt's labels: they run c1, c2 through the answer, each naming one citation.
    body = chat(Service(claims=((MILL, "c1"), (FORD, "c2"))))
    assert body["answer"] == f"{FORD}[c1] {MILL}[c2]"
    assert [(c["marker"], c["chunk_id"]) for c in body["citations"]] == [("c1", "12"), ("c2", "11")]


def test_a_claim_citing_two_chunks_gets_two_markers_and_a_chunk_cited_twice_two_citations():
    # FORD spans [0, 31) and cites c1 and c2; MILL spans [32, 56) and cites c1 again.
    service = Service(
        claims=((FORD, "c1"), (FORD, "c2"), (MILL, "c1")), verdicts=(True, False, True)
    )
    body = chat(service)
    assert body["answer"] == f"{FORD}[c1][c2] {MILL}[c3]"
    cited = [(c["marker"], c["chunk_id"], c["supported"]) for c in body["citations"]]
    assert cited == [("c1", "11", True), ("c2", "12", False), ("c3", "11", True)]
    # Two of the three citations are supported.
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
    # One supported citation of two.
    assert body["citation_supported_ratio"] == 0.5


def test_an_answer_citing_nothing_has_a_null_ratio_not_zero():
    body = chat(Service(answer="The passages do not say.", claims=()))
    assert body["answer"] == "The passages do not say."
    assert body["citations"] == []
    assert "citation_supported_ratio" in body
    assert body["citation_supported_ratio"] is None


def test_usage_sums_generation_and_judging_and_an_unreported_count_stays_null():
    # Input 1,000 + 600 = 1,600 tokens, output 200 + 12 = 212,
    # cost $0.00027 + $0.000528 = $0.000798.
    assert chat(Service())["usage"] == {
        "input_tokens": 1600,
        "output_tokens": 212,
        "cost_usd": pytest.approx(0.000798),
    }
    unreported = Service(verified_usage=Usage(600, 0, None, None))
    assert chat(unreported)["usage"] == {
        "input_tokens": 1600,
        "output_tokens": None,
        "cost_usd": None,
    }


def test_the_response_names_the_model_that_answered_the_index_and_the_latency():
    body = chat(Service(model="openai/gpt-oss-120b-served"))
    assert (body["model"], body["index_version"]) == ("openai/gpt-oss-120b-served", "v1")
    # The fake clock reads 1.0 s at the start of the turn and 1.25 s at the end.
    assert body["latency_ms"] == 250
    # A response that names no model reports none, not the one the request asked for.
    body = chat(Service(model=None))
    assert "model" in body
    assert body["model"] is None


def test_the_prompt_takes_the_fused_ranking_in_order_and_no_connection_is_held_meanwhile():
    service = Service()
    chat(service)
    assert service.prompts == [(QUESTION["query"], HITS[:8], True)]


def test_trace_id_is_null_while_nothing_records_and_the_turns_trace_once_something_does(
    monkeypatch,
):
    assert chat(Service())["trace_id"] is None
    exporter = capture(monkeypatch)
    monkeypatch.setattr(api, "TRACER", retrieval.TRACER)
    trace_id = chat(Service())["trace_id"]
    [turn] = exporter.get_finished_spans()
    assert turn.name == "chat.turn"
    assert trace_id == format(turn.context.trace_id, "032x")


def test_a_turn_sampled_out_names_no_trace_though_its_span_has_a_valid_id(monkeypatch):
    # A dropped span still gets a trace id, but no backend will ever hold that trace.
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
    # With no agent loop a turn generates once, whether it then succeeds or fails.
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
        },
        "corpus": "fixture-corpus",
        "attribution": "Fixture text, CC BY-SA 4.0.",
        "pipeline": "hybrid",
        # No rate limiter exists, so no hourly limit is claimed; a turn takes one step.
        "limits": {"max_turns_per_hour": None, "max_output_tokens": 4096, "max_steps": 1},
        "public_mode": "read_only",
    }
    other = client(Service(judge=Runs("other/model"))).get("/v1/meta").json()
    assert other["models"]["judge"] == {"id": "other/model", "license": None}


def test_health_reports_the_models_its_stages_run_and_no_reranker_because_none_is_served():
    assert client(Service()).get("/v1/health").json() == {
        "status": "ok",
        "git_sha": SETTINGS.git_sha,
        "index_version": "v1",
        "generator_model": GENERATOR,
        "embedding_model": EMBEDDER,
        "reranker_model": None,
        "corpus": "fixture-corpus",
        "doc_count": 2,
        "chunk_count": 10,
    }
    served = client(Service(generator=Runs("served/generator"), embedder=Runs("served/embedder")))
    health = served.get("/v1/health").json()
    assert (health["generator_model"], health["embedding_model"]) == (
        "served/generator",
        "served/embedder",
    )


def test_a_turn_hands_each_model_stage_the_object_health_and_meta_name():
    service = Service()
    chat(service)
    # By identity, since an equal copy of the object that health and meta name is not what ran.
    named = [service.embedder, service.generator, service.judge]
    assert len(service.handed) == len(named)
    assert all(handed is name for handed, name in zip(service.handed, named))
