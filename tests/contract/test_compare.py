import threading
from datetime import timedelta

import pytest

from app import api
from app.budget import DAILY_CAP_USD, DailyCap, Limiter, Limits
from tests.contract.fakes import FORD, MILL, ORIGIN, QUESTION, Service, client
from tests.contract.test_errors import SECRET, enveloped, logged
from tests.contract.test_limits import MOST
from tests.contract.test_telemetry import by_shape, served
from tests.unit.test_budget import NOON, Clock
from tests.unit.test_rrf import capture

QUERY = QUESTION["query"]
# Each rung generates for $0.00027 and verifies for $0.000528, and no search of the fake costs.
USAGE = {"input_tokens": 1600, "output_tokens": 212, "cost_usd": pytest.approx(0.000798)}
# The served pipeline in the order it runs: the rewrite, the query's embedding, the dense and BM25
# arms, their fusion, the rerank, generation and verification.
PIPELINE = ["rewrite", "embed", "dense", "bm25", "fuse", "rerank", "generate", "verify"]
# By the ladder: closed_book searches nothing and cites nothing to verify, bm25 searches BM25
# alone, hybrid embeds, searches both arms and fuses them, and full is the whole pipeline.
RUNS = {
    "closed_book": {"generate"},
    "bm25": {"bm25", "generate", "verify"},
    "hybrid": {"embed", "dense", "bm25", "fuse", "generate", "verify"},
    "full": set(PIPELINE),
}
# The span each stage records; `retrieve` only groups the search's stages and `judge` serves verify.
SPANS = {
    "rewrite": "query.rewrite",
    "embed": "embed",
    "dense": "retrieve.dense",
    "bm25": "retrieve.bm25",
    "fuse": "retrieve.fuse",
    "rerank": "rerank",
    "generate": "generate",
    "verify": "verify.citations",
}


def compared(service, limits=None, body=QUESTION):
    return client(service, limits=limits).post("/v1/compare", json=body)


def rungs(response):
    assert response.status_code == 200, response.text
    return {rung["name"]: rung for rung in response.json()["rungs"]}


def stated(rung):
    return [(stage["name"], stage["runs"]) for stage in rung["stages"]]


def setup(name):
    return [(stage, stage in RUNS[name]) for stage in PIPELINE]


def test_each_rung_answers_in_ladder_order_under_its_name_and_a_plain_label_of_its_own():
    body = compared(Service()).json()
    assert [rung["name"] for rung in body["rungs"]] == ["closed_book", "bm25", "hybrid", "full"]
    assert len({rung["label"] for rung in body["rungs"]}) == 4
    assert all(rung["label"] and rung["error"] is None for rung in body["rungs"])
    # Nothing records spans here, so there is no trace to name.
    assert body["trace_id"] is None and isinstance(body["latency_ms"], int)


def test_each_rung_answers_from_its_own_search_and_cites_as_a_chat_does():
    service = Service()
    answered = rungs(compared(service))
    assert sorted(service.searched) == [("fused", QUERY), ("lexical", QUERY)]
    assert service.rewrites == service.questions == [QUERY]
    for rung in (answered[name] for name in ("bm25", "hybrid", "full")):
        assert rung["answer"] == f"{FORD}[c1] {MILL}[c2]"
        cited = [(c["marker"], c["chunk_id"], c["supported"]) for c in rung["citations"]]
        assert cited == [("c1", "11", True), ("c2", "12", True)]
        # The titles of the eight passages the prompt took, in rank order.
        assert rung["passage_titles"] == ["Larkmoor"] * 2 + ["Elsewhere"] * 6
        assert rung["usage"] == USAGE
        assert isinstance(rung["latency_ms"], int) and rung["latency_ms"] >= 0
    assert len(service.prompts) == len(service.judged) == 3


def test_closed_book_answers_with_no_search_citing_nothing_and_costs_its_generation_alone():
    service = Service()
    recalled = rungs(compared(service))["closed_book"]
    assert service.recalled == [QUERY]
    nothing_cited = (recalled["citations"], recalled["passage_titles"], recalled["error"])
    assert (recalled["answer"], nothing_cited) == (Service.recalled_answer, ([], [], None))
    # No search and no citation to judge: the fake's 500 tokens in, 80 out, $0.000123.
    assert recalled["usage"] == {"input_tokens": 500, "output_tokens": 80, "cost_usd": 0.000123}


def test_a_rung_that_fails_is_named_with_its_error_and_the_others_answer(caplog):
    answered = rungs(compared(Service(fails={"fused": RuntimeError(SECRET)})))
    failed = answered["hybrid"]
    assert (failed["answer"], failed["citations"], failed["passage_titles"]) == (None, [], [])
    assert failed["usage"] == {"input_tokens": None, "output_tokens": None, "cost_usd": None}
    assert (failed["error"]["code"], failed["error"]["message"]) == (
        "internal",
        "the service failed",
    )
    assert answered["bm25"]["error"] is None and answered["full"]["error"] is None
    # Logged as a failed request is, under the id its error names, and none of its text.
    [record] = logged(caplog)
    assert failed["error"]["request_id"] in record.getMessage()
    assert SECRET not in caplog.text


def test_the_comparison_and_each_rung_invoke_their_workflows_under_one_operation(monkeypatch):
    exporter = capture(monkeypatch, api)
    rungs(compared(Service()))
    invoking = [s for s in exporter.get_finished_spans() if "gen_ai.workflow.name" in s.attributes]
    named = {(s.name, s.attributes["gen_ai.workflow.name"]) for s in invoking}
    assert named == {("compare.turn", "compare")} | {
        ("compare.rung", rung) for rung in ("closed_book", "bm25", "hybrid", "full")
    }
    # Whatever the operation is called, a rung calls it what a turn does.
    operation = api.invoked("compare")["gen_ai.operation.name"]
    assert {s.attributes["gen_ai.operation.name"] for s in invoking} == {operation}


def test_a_search_that_finds_nothing_is_declined_on_each_rung_that_searches_not_failed():
    # A question of stop words alone finds nothing, and the generator, given no passage, declines.
    declined = "The passages do not say who he was."
    answered = rungs(compared(Service(ranking=[], answer=declined, claims=())))
    for rung in (answered[name] for name in ("bm25", "hybrid", "full")):
        assert (rung["error"], rung["answer"], rung["citations"]) == (None, declined, [])
        assert rung["passage_titles"] == []


def test_the_rungs_run_at_once_each_in_a_thread_of_its_own():
    together = threading.Barrier(4, timeout=5)

    class Together(Service):
        # Each rung's first stage waits until the other three have reached theirs.
        def closed_book(self, question, generator):
            together.wait()
            return super().closed_book(question, generator)

        def lexical(self, query):
            together.wait()
            return super().lexical(query)

        def fused(self, query, embedder):
            together.wait()
            return super().fused(query, embedder)

        def rewrite(self, query, generator):
            together.wait()
            return super().rewrite(query, generator)

    assert [rung["error"] for rung in rungs(compared(Together())).values()] == [None] * 4


def test_every_rung_is_charged_to_the_days_cap():
    cap = DailyCap(DAILY_CAP_USD, Clock(NOON))
    rungs(compared(Service(), Limits(MOST, cap)))
    # Three rungs that search, each $0.00027 to generate and $0.000528 to verify, $0.002394, and
    # closed_book's $0.000123 to generate: $0.002517.
    assert cap.spent() == pytest.approx(0.002517)


def test_a_spent_day_answers_503_before_any_rung_runs():
    service, cap = Service(), DailyCap(DAILY_CAP_USD, Clock(NOON))
    cap.charge(DAILY_CAP_USD)
    enveloped(compared(service, Limits(MOST, cap)), 503, "budget_exhausted")
    assert service.searched == service.rewrites == service.recalled == []


def test_each_rung_whose_next_stage_the_day_has_no_room_to_hold_answers_in_place_as_spent():
    service, cap = Service(), DailyCap(DAILY_CAP_USD, Clock(NOON))
    # $0.0001 is left: room for hybrid's embedding, and not for the rewrite or any generation.
    assert MOST.retrieval([QUERY]) < 0.0001 < MOST.rewrite(QUERY)
    cap.charge(DAILY_CAP_USD - 0.0001)
    answered = rungs(compared(service, Limits(MOST, cap)))
    assert {name: rung["error"]["code"] for name, rung in answered.items()} == dict.fromkeys(
        ("closed_book", "bm25", "hybrid", "full"), "budget_exhausted"
    )
    # bm25 and hybrid searched before generation was refused them, and nothing else ran.
    assert sorted(service.searched) == [("fused", QUERY), ("lexical", QUERY)]
    assert service.rewrites == service.prompts == service.recalled == []
    assert cap.spent() == pytest.approx(DAILY_CAP_USD - 0.0001)


def test_a_client_past_its_comparisons_an_hour_is_refused_429_and_its_chats_are_counted_apart():
    hour = Limiter(1, 3600.0, Clock(0.0))
    limits = Limits(MOST, DailyCap(DAILY_CAP_USD, Clock(NOON)), comparisons=hour)
    api = client(Service(), limits=limits)
    assert api.post("/v1/compare", json=QUESTION).status_code == 200
    refused = api.post("/v1/compare", json=QUESTION, headers={"Origin": ORIGIN})
    enveloped(refused, 429, "rate_limited")
    # The comparison, at 0 s, leaves the hour at 3,600 s, and the clock still reads 0 s.
    assert refused.headers["Retry-After"] == "3600"
    # The page that asked may read the wait, and no header a browser keeps from it otherwise.
    assert refused.headers["Access-Control-Allow-Origin"] == ORIGIN
    assert refused.headers["Access-Control-Expose-Headers"] == "Retry-After"
    assert api.post("/v1/chat", json=QUESTION).status_code == 200


def test_a_clients_comparisons_are_counted_by_the_address_flys_proxy_names():
    hour = Limiter(1, 3600.0, Clock(0.0))
    api = client(
        Service(), limits=Limits(MOST, DailyCap(DAILY_CAP_USD, Clock(NOON)), comparisons=hour)
    )
    first, second = ({"Fly-Client-IP": address} for address in ("203.0.113.1", "203.0.113.2"))
    statuses = [
        api.post("/v1/compare", json=QUESTION, headers=headers).status_code
        for headers in (first, second, first)
    ]
    # Each named address has its one comparison an hour, though all three share one peer address.
    assert statuses == [200, 200, 429]


def test_a_spent_day_answers_a_comparison_503_without_counting_it_against_the_clients_hour():
    day = Clock(NOON)
    cap = DailyCap(DAILY_CAP_USD, day)
    api = client(Service(), limits=Limits(MOST, cap, comparisons=Limiter(1, 3600.0, Clock(0.0))))
    cap.charge(DAILY_CAP_USD)
    assert api.post("/v1/compare", json=QUESTION).status_code == 503
    # A new UTC day, and the client still has the one comparison its hour allows.
    day.now = NOON + timedelta(days=1)
    assert [api.post("/v1/compare", json=QUESTION).status_code for _ in range(2)] == [200, 429]


def test_a_comparison_takes_a_question_and_a_session_and_nothing_else():
    enveloped(compared(Service(), body={**QUESTION, "top_k": 4}), 400, "invalid_request")
    enveloped(compared(Service(), body={"query": ""}), 400, "invalid_request")
    rungs(compared(Service(), body={**QUESTION, "session_id": "a-session"}))


def test_every_rung_states_every_stage_of_the_served_pipeline_in_the_order_it_runs():
    for rung in compared(Service()).json()["rungs"]:
        assert [stage["name"] for stage in rung["stages"]] == PIPELINE, rung["name"]


def test_each_rung_states_the_stages_it_skips_as_not_run_beside_those_it_runs():
    answered = rungs(compared(Service()))
    assert {name: stated(rung) for name, rung in answered.items()} == {
        name: setup(name) for name in RUNS
    }


def test_a_rung_that_fails_partway_still_states_each_stage_it_runs_and_each_it_skips():
    # full's rerank fails after its rewrite and its search, before it generates or verifies.
    answered = rungs(compared(Service(fails={"rerank": RuntimeError(SECRET)})))
    assert answered["full"]["error"]["code"] == "internal"
    assert stated(answered["full"]) == setup("full")


def test_rungs_the_spent_day_refuses_in_place_still_state_their_stages():
    cap = DailyCap(DAILY_CAP_USD, Clock(NOON))
    # $0.0001 is left: no rung reaches generation, and closed_book, which only generates, runs
    # nothing at all.
    cap.charge(DAILY_CAP_USD - 0.0001)
    answered = rungs(compared(Service(), Limits(MOST, cap)))
    assert {rung["error"]["code"] for rung in answered.values()} == {"budget_exhausted"}
    assert {name: stated(rung) for name, rung in answered.items()} == {
        name: setup(name) for name in RUNS
    }


def test_the_stages_each_rung_states_it_runs_are_the_ones_its_live_run_records(monkeypatch):
    response, spans = served(monkeypatch, route="/v1/compare", respond=by_shape)
    by_id = {span.context.span_id: span for span in spans}

    def rung(span):
        while span.name != "compare.rung":
            span = by_id[span.parent.span_id]
        return span.attributes["app.rung"]

    recorded = {name: set() for name in RUNS}
    for span in (span for span in spans if span.name in SPANS.values()):
        recorded[rung(span)].add(span.name)
    claimed = {
        rung["name"]: {SPANS[stage["name"]] for stage in rung["stages"] if stage["runs"]}
        for rung in response.json()["rungs"]
    }
    assert claimed == recorded
