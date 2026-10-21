"""The service's own limits on /v1/chat: the daily spend cap and each client's hourly chats."""

from datetime import UTC, datetime, timedelta
from functools import partial

import pytest
from starlette.testclient import TestClient

from app import api
from app.api import ceilings, create_app
from app.budget import DAILY_CAP_USD, DailyCap, Limiter, Limits
from app.citations import bind, labelled
from app.generation import Usage
from app.rewrite import Rewrite
from app.verification import JudgeFailed
from ingest.build_index import PROMPT_CHUNKS
from tests.contract.fakes import HITS, ORIGIN, QUESTION, SETTINGS, Runs, Service
from tests.contract.test_errors import enveloped, logged, provider_error
from tests.contract.test_service import SHA
from tests.integration.test_index import Fake
from tests.unit.test_budget import Clock

NOON = datetime(2026, 10, 20, 12, tzinfo=UTC)
UNKNOWN = Usage(None, None, None, None)
QUERY, PROMPTED = QUESTION["query"], HITS[:PROMPT_CHUNKS]
CITED = bind(Service.answer, Service.claims, labelled(PROMPTED)).citations
# What each stage would send in the fake's chat bounds what it is charged when its cost is unknown.
MOST = ceilings(Service().stages())
# What the fake's generation and verification report they cost.
GENERATED, VERIFIED = 0.00027, 0.000528


def served(service, cap_usd=DAILY_CAP_USD):
    """The day's cap, and a client of the API over `service` that charges it."""
    cap = DailyCap(cap_usd, Clock(NOON))
    limits = Limits(ceilings(service.stages()), cap)
    return cap, TestClient(create_app(SETTINGS, service.stages(), limits))


def guarded(service, per_hour):
    """The day's cap, and a client of the API over `service` allowing `per_hour` chats a client.

    The hour's clock stays at 0 s, so every chat it admits is admitted at the same moment.
    """
    cap = DailyCap(DAILY_CAP_USD, Clock(NOON))
    limits = Limits(ceilings(service.stages()), cap, Limiter(per_hour, 3600.0, Clock(0.0)))
    return cap, TestClient(create_app(SETTINGS, service.stages(), limits))


def test_a_client_past_its_hourly_chats_is_refused_429_with_retry_after_and_nothing_run(caplog):
    service = Service()
    cap, client = guarded(service, per_hour=2)
    assert [client.post("/v1/chat", json=QUESTION).status_code for _ in range(2)] == [200, 200]
    spent = cap.spent()
    response = client.post("/v1/chat", json=QUESTION, headers={"Origin": ORIGIN})
    enveloped(response, 429, "rate_limited")
    # The earliest chat, at 0 s, leaves the hour at 3,600 s, and the clock still reads 0 s.
    assert response.headers["Retry-After"] == "3600"
    assert "retry-after" in response.headers["Access-Control-Expose-Headers"].lower()
    # It ran no stage and cost nothing, and a limit the client reached is no failure to log.
    assert (len(service.rewrites), cap.spent()) == (2, spent)
    assert logged(caplog) == []


def test_clients_are_told_apart_by_the_address_flys_proxy_names_or_else_by_their_own():
    _, client = guarded(Service(), per_hour=1)
    first, second = ({"Fly-Client-IP": address} for address in ("203.0.113.1", "203.0.113.2"))
    statuses = [
        client.post("/v1/chat", json=QUESTION, headers=headers).status_code
        for headers in (first, second, first, {}, {})
    ]
    # Each named address has its one chat an hour, and so does the connection's own address.
    assert statuses == [200, 200, 429, 200, 429]


def test_a_spent_day_answers_503_without_counting_the_chat_against_the_clients_hour():
    day = Clock(NOON)
    cap = DailyCap(DAILY_CAP_USD, day)
    limits = Limits(MOST, cap, Limiter(1, 3600.0, Clock(0.0)))
    client = TestClient(create_app(SETTINGS, Service().stages(), limits))
    cap.charge(DAILY_CAP_USD)
    assert client.post("/v1/chat", json=QUESTION).status_code == 503
    # A new UTC day, and the client still has the one chat its hour allows.
    day.now = NOON + timedelta(days=1)
    assert [client.post("/v1/chat", json=QUESTION).status_code for _ in range(2)] == [200, 429]


def test_meta_reports_each_clients_hourly_chats_as_the_limit_enforced():
    _, client = guarded(Service(), per_hour=7)
    assert client.get("/v1/meta").json()["limits"]["max_turns_per_hour"] == 7


def test_a_chat_is_refused_503_budget_exhausted_with_no_stage_run_once_the_cap_is_reached():
    service = Service()
    cap, client = served(service)
    cap.charge(DAILY_CAP_USD)
    enveloped(client.post("/v1/chat", json=QUESTION), 503, "budget_exhausted")
    assert service.rewrites == service.questions == service.prompts == []


def test_a_chat_is_admitted_while_the_days_charges_are_under_the_cap_though_it_takes_them_past():
    # The fake's chat costs $0.00027 to generate and $0.000528 to verify, $0.000798 in all, so a
    # cap of $0.0015 admits two chats, the second taking the day to $0.001596, and no third.
    cap, client = served(Service(), cap_usd=0.0015)
    assert [client.post("/v1/chat", json=QUESTION).status_code for _ in range(3)] == [200, 200, 503]
    assert cap.spent() == pytest.approx(0.001596)


@pytest.mark.parametrize(
    "changes, charged",
    [
        ({}, GENERATED + VERIFIED),
        # The rewrite its timeout cut is counted at the most its request could bill.
        ({"rewritten": Rewrite((), True, UNKNOWN)}, MOST.rewrite(QUERY) + GENERATED + VERIFIED),
        # Retrieval, once its candidates are in hand, at the most they and the query could bill.
        ({"retrieved_cost": None}, MOST.retrieval([QUERY], HITS) + GENERATED + VERIFIED),
        ({"generated_usage": UNKNOWN}, MOST.generation(QUERY, PROMPTED) + VERIFIED),
        ({"verified_usage": UNKNOWN}, GENERATED + MOST.verification(Service.answer, CITED)),
    ],
    ids=["reported", "rewrite", "retrieval", "generation", "verification"],
)
def test_an_answered_chat_is_charged_each_calls_cost_and_an_unreported_one_its_ceiling(
    changes, charged
):
    cap, client = served(Service(**changes))
    assert client.post("/v1/chat", json=QUESTION).status_code == 200
    assert cap.spent() == pytest.approx(charged)


def priced_refusal():
    """A provider's 429 on generation's second attempt, its first having cost $0.0002."""
    error = provider_error(429, "slow down")
    error.usage = Usage(cost_usd=0.0002)
    return error


@pytest.mark.parametrize(
    "fails, status, charged",
    [
        # The judge's failure carries verification's cost, $0.0004, beside generation's $0.00027.
        ({"verify": JudgeFailed("invalid verdict", Usage(cost_usd=0.0004))}, 502, 0.00067),
        # A refusal bills nothing, so generation cost only its first attempt, $0.0002.
        ({"generate": priced_refusal()}, 429, 0.0002),
        # Retrieval failed before any candidate was read, so no rerank: its embedding alone.
        ({"retrieve": RuntimeError("the arms failed")}, 500, MOST.retrieval([QUERY])),
        # The rerank itself failed, after its candidates were handed to the turn: their bytes.
        ({"rerank": TimeoutError("no reply")}, 500, MOST.retrieval([QUERY], HITS)),
    ],
    ids=["judge", "refused", "retrieval", "rerank"],
)
def test_a_failed_chat_is_charged_what_it_spent_up_to_and_in_the_stage_that_failed(
    fails, status, charged
):
    cap, client = served(Service(fails=fails))
    assert client.post("/v1/chat", json=QUESTION).status_code == status
    assert cap.spent() == pytest.approx(charged)


def test_the_service_refuses_to_start_on_a_model_whose_spend_the_cap_cannot_bound(monkeypatch):
    stages, probed = Service(generator=Runs("unlisted/generator")).stages(), []
    monkeypatch.setenv("CORS_ORIGINS", "https://site.example")
    monkeypatch.setattr(api, "revision", lambda: SHA)
    monkeypatch.setattr(api.telemetry, "install", lambda git_sha: None)
    monkeypatch.setattr(api, "live", lambda load: stages)
    monkeypatch.setattr(api, "ready", probed.append)
    launch = partial(api.launched, "fixture-corpus", "Fixture text.", lambda *_: "", Fake)
    with pytest.raises(RuntimeError, match="cannot bound the generator:"):
        launch()
    # Refused before the startup probe's paid call.
    assert probed == []
