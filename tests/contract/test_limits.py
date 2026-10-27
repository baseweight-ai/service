"""The service's limits: the daily cap, each client's hourly chats, and requests refused unread."""

import json
import threading
import time
from datetime import timedelta

import pytest

from app import api, db, retrieval
from app.api import ceilings
from app.budget import DAILY_CAP_USD, DailyCap, Limiter, Limits, completion
from app.citations import bind, labelled
from app.generation import OpenAICompatible, Usage, generate
from app.rewrite import Rewrite
from app.verification import JudgeFailed
from ingest.build_index import PROMPT_CHUNKS
from ingest.embed import Embedder, EmbeddingFailed
from tests.contract.fakes import (
    GENERATOR,
    HITS,
    JUDGE,
    ORIGIN,
    QUESTION,
    Runs,
    Service,
    client,
    posted,
    posted_raw,
)
from tests.contract.test_errors import enveloped, logged, provider_error
from tests.contract.test_service import launching
from tests.contract.test_telemetry import ANSWERS, REWRITTEN, ROWS, SPLIT, by_shape, chatted
from tests.contract.test_telemetry import served as traced
from tests.integration.test_generation import answering, serving
from tests.integration.test_index import Fake
from tests.unit.test_budget import NOON, Clock

UNKNOWN = Usage(None, None, None, None)
QUERY, PROMPTED = QUESTION["query"], HITS[:PROMPT_CHUNKS]
CITED = bind(Service.answer, Service.claims, labelled(PROMPTED)).citations
# What each stage would send in the fake's chat bounds what it is charged when its cost is unknown.
MOST = ceilings(Service().stages())
# What the fake's generation and verification report they cost.
GENERATED, VERIFIED = 0.00027, 0.000528
# The most of a request's body the service reads, 32 KiB.
BOUND = 32_768
ELSEWHERE = "https://elsewhere.example"
PREFLIGHT = {
    "Access-Control-Request-Method": "POST",
    "Access-Control-Request-Headers": "content-type",
}


def served(service, cap_usd=DAILY_CAP_USD):
    """The day's cap, and a client of the API over `service` that charges it."""
    cap = DailyCap(cap_usd, Clock(NOON))
    limits = Limits(ceilings(service.stages()), cap)
    return cap, client(service, limits=limits)


def guarded(service, per_hour):
    """The day's cap, and a client of the API over `service` allowing `per_hour` chats a client.

    The hour's clock stays at 0 s, so every chat it admits is admitted at the same moment.
    """
    cap = DailyCap(DAILY_CAP_USD, Clock(NOON))
    limits = Limits(ceilings(service.stages()), cap, Limiter(per_hour, 3600.0, Clock(0.0)))
    return cap, client(service, limits=limits)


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


def test_an_ipv6_client_is_its_whole_64_and_an_ipv4_client_its_own_address():
    _, client = guarded(Service(), per_hour=2)

    def chat(address):
        headers = {"Fly-Client-IP": address}
        return client.post("/v1/chat", json=QUESTION, headers=headers).status_code

    # Three addresses inside 2001:db8:1:2::/64 share its two chats, and the next /64 has its own.
    inside = ("2001:db8:1:2::1", "2001:db8:1:2:aaaa::5", "2001:db8:1:2:ffff:ffff:ffff:ffff")
    assert [chat(address) for address in (*inside, "2001:db8:1:3::1")] == [200, 200, 429, 200]
    # An IPv4 address is a client of its own, written plainly or mapped into IPv6.
    ipv4 = ("203.0.113.1", "::ffff:203.0.113.1", "203.0.113.1", "203.0.113.2")
    assert [chat(address) for address in ipv4] == [200, 200, 429, 200]


def test_a_spent_day_answers_503_without_counting_the_chat_against_the_clients_hour():
    day = Clock(NOON)
    cap = DailyCap(DAILY_CAP_USD, day)
    limits = Limits(MOST, cap, Limiter(1, 3600.0, Clock(0.0)))
    app = client(Service(), limits=limits)
    cap.charge(DAILY_CAP_USD)
    assert app.post("/v1/chat", json=QUESTION).status_code == 503
    # A new UTC day, and the client still has the one chat its hour allows.
    day.now = NOON + timedelta(days=1)
    assert [app.post("/v1/chat", json=QUESTION).status_code for _ in range(2)] == [200, 429]


def test_the_hourly_limit_answers_429_with_retry_after_rounded_up_and_admits_at_the_hour():
    clock = Clock(0.0)
    limits = Limits(MOST, DailyCap(DAILY_CAP_USD, Clock(NOON)), Limiter(2, 3600.0, clock))
    app = client(Service(), limits=limits)

    def chat(at):
        clock.now = at
        response = app.post("/v1/chat", json=QUESTION)
        return response.status_code, response.headers.get("Retry-After")

    # Chats at 0 s and 1,000.5 s fill the hour. At 3,599.25 s the first is 0.75 s from leaving
    # it, rounded up to 1. At 3,600 s it has left, so one more is admitted, and the next waits for
    # the chat of 1,000.5 s, which leaves at 4,600.5 s, 1,000.5 s away, rounded up to 1,001.
    assert [chat(at) for at in (0.0, 1000.5, 3599.25, 3600.0, 3600.0)] == [
        (200, None),
        (200, None),
        (429, "1"),
        (200, None),
        (429, "1001"),
    ]


# The code Groq's error object names when an organisation's spend limit is reached.
SPENT = "blocked_api_access"


@pytest.mark.parametrize(
    "status, body, answered",
    [
        # The code follows a message longer than the 2,000 bytes an error's text keeps.
        (
            400,
            json.dumps({"error": {"message": "x" * 3000, "type": "invalid", "code": SPENT}}),
            (503, "budget_exhausted"),
        ),
        (
            403,
            json.dumps({"error": {"message": "Blocked.", "code": SPENT}}),
            (503, "budget_exhausted"),
        ),
        # Text that quotes the code is not an error object naming it.
        (400, f'a proxy failed: "code": "{SPENT}" was not passed on', (502, "upstream_error")),
    ],
    ids=["after-a-long-message", "another-status", "only-quoted"],
)
def test_the_providers_spend_limit_is_503_budget_exhausted_by_its_code_not_its_text(
    status, body, answered
):
    with serving(answering((status, body.encode()))) as url:
        provider = OpenAICompatible(url, "key", GENERATOR)
        enveloped(posted(Service(generate=generate, generator=provider)), *answered)


def replies(*answers):
    """A loopback responder answering each request with the next status, headers and body.

    An answer of None sends nothing for a second, past the rerank's timeout in these tests.
    """
    pending = list(answers)

    def respond(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        answer = pending.pop(0)
        if answer is None:
            time.sleep(1.0)
            return
        status, headers, body = answer
        handler.send_response(status)
        for name, value in headers:
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(body)

    return respond


# The rewrite's answer, which keeps no sub-query, so that the turn goes on to retrieve.
REWRITES = (200, (), json.dumps(REWRITTEN).encode())
BUSY = [("Retry-After", "3")], b'{"detail": "Model busy, retry later"}'


@pytest.mark.parametrize(
    "reranked, status, code, wait",
    [
        ((429, *BUSY), 429, "rate_limited", "3"),
        ((503, (), b'{"detail": "unavailable"}'), 502, "upstream_error", None),
        # One score for the two candidates, which the scorer refuses.
        ((200, (), b'{"scores": [0.9], "input_tokens": 300}'), 502, "upstream_error", None),
        (None, 502, "upstream_error", None),
    ],
    ids=["rate-limited", "error-status", "refused-reply", "no-reply-in-time"],
)
def test_a_rerank_that_fails_is_its_providers_failure_not_the_services(
    monkeypatch, reranked, status, code, wait
):
    if reranked is None:
        # Only the rerank given no reply waits out its timeout, which `replies` holds it past.
        monkeypatch.setattr(retrieval, "RERANK_TIMEOUT_S", 0.1)
    response = chatted(monkeypatch, respond=replies(REWRITES, reranked))
    enveloped(response, status, code)
    assert response.headers.get("Retry-After") == wait


RERANKS = (200, (), b'{"scores": [0.9, 0.4], "input_tokens": 300}')
# The busy 429 with its length declared twice, as a proxy can merge two headers, which http.client
# reads as no length at all.
TWICE = (429, [*BUSY[0], ("Content-Length", f"{len(BUSY[1])}, {len(BUSY[1])}")], BUSY[1])


@pytest.mark.parametrize(
    "answers",
    [
        (REWRITES, TWICE),
        (REWRITES, RERANKS, TWICE),
        # Nested past the JSON decoder's depth, which raises RecursionError, not ValueError.
        (REWRITES, RERANKS, (429, BUSY[0], b"[" * 20_000)),
    ],
    ids=["rerank-length-twice", "generation-length-twice", "generation-nested-body"],
)
def test_a_providers_429_keeps_its_status_and_delay_however_its_body_is_framed(
    monkeypatch, answers
):
    response = chatted(monkeypatch, respond=replies(*answers))
    enveloped(response, 429, "rate_limited")
    assert response.headers.get("Retry-After") == "3"


def test_a_query_embeddings_429_carries_the_delay_its_response_asked_for():
    with serving(replies((429, *BUSY))) as url:
        embedder = Embedder(f"{url}/v1/openai/embeddings", "served/embedder", "", "key", 2)
        with pytest.raises(EmbeddingFailed) as refused:
            embedder.queries(["where is it?"])
    assert (refused.value.status, refused.value.retry_after) == (429, 3)


def refused_for_load():
    """The query embedding's 429 asking for 3 seconds, raised as the embedder raises one."""
    url = "https://api.example.com/v1/openai/embeddings"
    return EmbeddingFailed(f"{url} answered 429: busy", status=429, retry_after=3)


@pytest.mark.parametrize(
    "raised, status, code, wait",
    [
        (refused_for_load(), 429, "rate_limited", "3"),
        (EmbeddingFailed("answered 503: unavailable", status=503), 502, "upstream_error", None),
        (EmbeddingFailed("a zero vector", refusal="zero_vector"), 502, "upstream_error", None),
        (TimeoutError("timed out"), 502, "upstream_error", None),
    ],
    ids=["rate-limited", "error-status", "refused-reply", "no-reply-in-time"],
)
def test_a_query_embedding_that_fails_is_its_providers_failure_not_the_services(
    monkeypatch, raised, status, code, wait
):
    def failing(self, texts):
        raise raised

    monkeypatch.setattr(Fake, "queries", failing)
    response = chatted(monkeypatch, respond=replies(REWRITES))
    enveloped(response, status, code)
    assert response.headers.get("Retry-After") == wait


def test_a_comparison_answers_a_failed_embedding_in_place_on_each_rung_that_embeds(monkeypatch):
    def failing(self, texts):
        raise TimeoutError("timed out")

    monkeypatch.setattr(Fake, "queries", failing)
    response = chatted(monkeypatch, respond=by_shape, route="/v1/compare")
    assert response.status_code == 200
    failed = {
        rung["name"]: rung["error"] and rung["error"]["code"] for rung in response.json()["rungs"]
    }
    # closed_book and bm25 embed nothing, so they answer, while hybrid and full fail as the
    # embedding provider's failure.
    assert failed == {
        "closed_book": None,
        "bm25": None,
        "hybrid": "upstream_error",
        "full": "upstream_error",
    }


def test_a_chat_whose_query_holds_more_than_32_search_terms_is_refused_400_before_any_search(
    monkeypatch,
):
    # The count is the database's, read first on the connection retrieval opens.
    monkeypatch.setitem(ROWS, retrieval.TERMS, [(33,)])
    response, spans = traced(monkeypatch)
    assert enveloped(response, 400, "invalid_request") == "query: holds more than 32 search terms"
    names = {span.name for span in spans}
    # The rewrite and the query's embedding came before the count, and no search after it.
    assert {"query.rewrite", "embed"} <= names
    assert not {"retrieve.dense", "retrieve.bm25", "rerank", "generate"} & names


def test_a_chat_whose_query_holds_32_search_terms_is_served(monkeypatch):
    monkeypatch.setitem(ROWS, retrieval.TERMS, [(32,)])
    assert chatted(monkeypatch).status_code == 200


def test_a_sub_query_past_32_search_terms_is_dropped_and_the_turn_goes_on(monkeypatch):
    # The question's 2 terms and the sub-query's 33, counted in one statement.
    monkeypatch.setitem(ROWS, retrieval.TERMS, [(2,), (33,)])
    response, spans = traced(monkeypatch, answers=((200, json.dumps(SPLIT).encode()), *ANSWERS[1:]))
    assert response.status_code == 200
    arms = [s for s in spans if s.name in ("retrieve.dense", "retrieve.bm25")]
    # Both arms searched the question, under its index of 0, and nothing searched the sub-query.
    assert sorted(s.attributes["rag.query.index"] for s in arms) == [0, 0]


def test_a_comparison_past_32_search_terms_is_refused_in_place_on_each_rung_that_searches(
    monkeypatch,
):
    monkeypatch.setitem(ROWS, retrieval.TERMS, [(33,)])
    response = chatted(monkeypatch, respond=by_shape, route="/v1/compare")
    assert response.status_code == 200
    rungs = response.json()["rungs"]
    # closed_book searches nothing, so it answers.
    assert {rung["name"]: rung["error"] and rung["error"]["code"] for rung in rungs} == {
        "closed_book": None,
        "bm25": "invalid_request",
        "hybrid": "invalid_request",
        "full": "invalid_request",
    }


@pytest.mark.db
def test_search_terms_are_counted_as_bm25_counts_them():
    within, past = (" ".join(f"w{i}" for i in range(n)) for n in (32, 33))
    with retrieval.opened(db.connect) as conn:
        # "w0" to "w32" are each a lexeme of its own, so 33 of them are one past the cap: a
        # sub-query past it is dropped from those searched, and a question past it is refused.
        assert retrieval.bounded(conn, [within, past, within]) == [0, 2]
        with pytest.raises(retrieval.TooManyTerms):
            retrieval.bounded(conn, [past, within])
        # Stop words count for nothing, a hyphenated word counts as itself and each part, and
        # "mills" stems to the mill already there: north-east, north, east and mill.
        assert retrieval.terms(conn, ["the north-east of the mill and its mills"]) == [4]


def flooding(size, declared):
    """A loopback responder answering 200 with `size` bytes of spaces, declaring them if asked.

    The body goes out 64 KiB at a time for as long as the client takes it, and `written` holds how
    many bytes each request was sent before its client hung up or the body ended.
    """
    written = []

    def respond(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        handler.send_response(200)
        if declared:
            handler.send_header("Content-Length", str(size))
        handler.end_headers()
        written.append(0)
        try:
            while written[-1] < size:
                handler.wfile.write(b" " * 65_536)
                written[-1] += 65_536
        except OSError:
            pass

    return respond, written


@pytest.mark.parametrize("declared", [False, True], ids=["unannounced", "declared"])
def test_an_oversized_provider_response_is_refused_before_it_is_read_whole(declared):
    # Generation asks for at most 4,096 tokens, so a reply is bounded at 4,096 x 192 + 65,536 =
    # 851,968 bytes. A body of 32 MiB is refused once, not retried, and the client hangs up before
    # the server has sent it all.
    respond, written = flooding(32 * 2**20, declared)
    with serving(respond) as url:
        provider = OpenAICompatible(url, "key", GENERATOR)
        enveloped(posted(Service(generate=generate, generator=provider)), 502, "upstream_error")
    assert len(written) == 1 and written[0] < 32 * 2**20


def test_meta_reports_each_clients_hourly_chats_as_the_limit_enforced():
    _, client = guarded(Service(), per_hour=7)
    assert client.get("/v1/meta").json()["limits"]["max_turns_per_hour"] == 7


def test_a_chat_is_refused_503_budget_exhausted_with_no_stage_run_once_the_cap_is_reached():
    service = Service()
    cap, client = served(service)
    cap.charge(DAILY_CAP_USD)
    enveloped(client.post("/v1/chat", json=QUESTION), 503, "budget_exhausted")
    assert service.rewrites == service.questions == service.prompts == []


def test_a_chat_whose_next_stage_the_day_has_no_room_to_hold_is_refused_503_at_that_stage():
    # $0.004 has room to hold the rewrite's ceiling and then retrieval's, and not generation's.
    assert MOST.rewrite(QUERY) + MOST.retrieval([QUERY], HITS) < 0.004
    assert 0.004 < MOST.generation(QUERY, PROMPTED)
    service = Service()
    cap, client = served(service, cap_usd=0.004)
    enveloped(client.post("/v1/chat", json=QUESTION), 503, "budget_exhausted")
    # The rewrite and retrieval ran, reporting nothing spent, and generation never started.
    assert (service.rewrites, service.questions, service.prompts) == ([QUERY], [QUERY], [])
    assert cap.spent() == 0.0


def test_a_chat_is_refused_at_generation_while_another_holds_what_the_day_has_left():
    service, entered, released, first = Service(), threading.Event(), threading.Event(), []
    generate = service.generate

    def holding(question, chunks, generator):
        # The first chat's generation waits here, holding its ceiling, until the second has ended.
        if not entered.is_set():
            entered.set()
            released.wait(5.0)
        return generate(question, chunks, generator)

    service.generate = holding
    # $0.008 has room for one generation's hold beside a rewrite's, and not for two generations'.
    one = MOST.generation(QUERY, PROMPTED)
    assert one + MOST.rewrite(QUERY) < 0.008 < 2 * one
    cap, client = served(service, cap_usd=0.008)
    chat = threading.Thread(target=lambda: first.append(client.post("/v1/chat", json=QUESTION)))
    chat.start()
    entered.wait(5.0)
    second = client.post("/v1/chat", json=QUESTION)
    released.set()
    chat.join(5.0)
    enveloped(second, 503, "budget_exhausted")
    assert first[0].status_code == 200
    # The first chat's generation and verification reported $0.00027 and $0.000528, $0.000798, and
    # the second spent nothing before it was refused.
    assert cap.spent() == pytest.approx(0.000798)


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
    response = client.post("/v1/chat", json=QUESTION)
    assert response.status_code == 200
    assert cap.spent() == pytest.approx(charged)
    assert response.json()["charged_usd"] == pytest.approx(charged)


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
        # Marked as the real rerank marks a failure, it is its provider's.
        (
            {"rerank": retrieval.marked(TimeoutError("no reply"), "reranking")},
            502,
            MOST.retrieval([QUERY], HITS),
        ),
    ],
    ids=["judge", "refused", "retrieval", "rerank"],
)
def test_a_failed_chat_is_charged_what_it_spent_up_to_and_in_the_stage_that_failed(
    fails, status, charged
):
    cap, client = served(Service(fails=fails))
    assert client.post("/v1/chat", json=QUESTION).status_code == status
    assert cap.spent() == pytest.approx(charged)


def test_each_rung_reports_what_the_cap_charged_it_a_failed_rung_included():
    cap, client = served(Service(fails={"fused": RuntimeError("the arms failed")}))
    rungs = client.post("/v1/compare", json=QUESTION).json()["rungs"]
    charged = {rung["name"]: rung["charged_usd"] for rung in rungs}
    # closed_book's generation reported $0.000123, and bm25's and full's answers $0.00027 and
    # $0.000528, their searches nothing. hybrid's failed before any candidate was read, so it is
    # charged its embedding's ceiling: the query's 41 bytes and an end-of-text token, 42 tokens at
    # $0.010 per million, $0.00000042.
    each = {"closed_book": 0.000123, "bm25": 0.000798, "hybrid": 0.00000042, "full": 0.000798}
    assert charged == pytest.approx(each)
    assert cap.spent() == pytest.approx(sum(each.values()))


def test_a_stage_whose_spend_the_cap_cannot_bound_is_refused_before_it_runs():
    # The judge's model has no price on record, so verification has no ceiling to hold.
    service = Service(judge=Runs("unlisted/judge"))
    cap, client = served(service)
    enveloped(client.post("/v1/chat", json=QUESTION), 503, "budget_exhausted")
    # Generation reported $0.00027, and the judge was never asked.
    assert (service.judged, cap.spent()) == ([], pytest.approx(0.00027))


def test_a_call_is_bounded_by_the_smaller_of_its_bytes_and_its_models_context_window():
    def asked(size):
        return {"messages": [{"role": "user", "content": "a" * size}], "max_completion_tokens": 64}

    # The judge's window is 131,072 tokens, so a request of that many bytes or more reads that
    # many at $0.80 per million, $0.1048576, beside 64 written at $4.00, $0.000256: $0.1051136.
    assert completion(JUDGE, asked(131_072)) == pytest.approx(0.1051136)
    assert completion(JUDGE, asked(524_288)) == pytest.approx(0.1051136)
    # A byte fewer is read a token a byte: 131,071 x $0.80 per million + $0.000256, $0.1051128.
    assert completion(JUDGE, asked(131_071)) == pytest.approx(0.1051128)
    # An embedded text and a reranked pair each read at most their models' 32,768 tokens: a query
    # of 40,000 bytes and its one pair, 65,536 tokens at $0.010 per million.
    assert MOST.retrieval(["a" * 40_000], HITS[:1]) == pytest.approx(0.00065536)


def test_the_service_refuses_to_start_on_a_model_whose_spend_the_cap_cannot_bound(monkeypatch):
    stages, probed = Service(generator=Runs("unlisted/generator")).stages(), []
    monkeypatch.setenv("CORS_ORIGINS", "https://site.example")
    launch = launching(monkeypatch, stages, probed.append)
    with pytest.raises(RuntimeError, match="cannot bound the generator:"):
        launch()
    # Refused before the startup probe's paid call.
    assert probed == []


def test_the_service_starts_under_a_cap_of_0_15_a_day_20_chats_and_7_comparisons_an_hour(
    monkeypatch,
):
    built, stages = [], Service().stages()
    monkeypatch.setenv("CORS_ORIGINS", "https://site.example")
    monkeypatch.setattr(api, "create_app", lambda settings, stages, limits: built.append(limits))
    launching(monkeypatch, stages, lambda stages: None)()
    [limits] = built
    each = (limits.cap.usd, limits.chats.limit, limits.comparisons.limit)
    assert each == (0.15, 20, 7) and limits.chats.window_s == limits.comparisons.window_s == 3600


@pytest.mark.parametrize(
    "method, path, headers",
    [("options", "/v1/chat", PREFLIGHT), ("post", "/v1/chat", {}), ("get", "/v1/meta", {})],
    ids=["preflight", "chat", "meta"],
)
def test_an_unlisted_origin_is_refused_403_with_the_envelope_and_nothing_run(
    method, path, headers, caplog
):
    service = Service()
    sent = {"json": QUESTION} if method == "post" else {}
    response = getattr(client(service), method)(
        path, headers={"Origin": ELSEWHERE, **headers}, **sent
    )
    enveloped(response, 403, "invalid_request")
    # No origin is allowed, so a browser keeps even the refusal from the page that asked, and the
    # connection closes rather than carry on reading a body nothing will read.
    assert "access-control-allow-origin" not in response.headers
    assert response.headers["connection"] == "close"
    assert service.rewrites == []
    assert logged(caplog) == []


def test_a_listed_origins_preflight_is_still_allowed():
    response = client(Service()).options("/v1/chat", headers={"Origin": ORIGIN, **PREFLIGHT})
    assert (response.status_code, response.headers["access-control-allow-origin"]) == (200, ORIGIN)


# Requests answered with their body unread: by no route, by none for their method, by a route that
# takes no body, and by CORS for a listed origin.
UNREAD = {
    "a path no route serves": ("POST", "/v1/nowhere", {}),
    "a method the route does not serve": ("PUT", "/v1/chat", {}),
    "health": ("GET", "/v1/health", {}),
    "meta": ("GET", "/v1/meta", {}),
    "a listed origin's preflight": ("OPTIONS", "/v1/chat", {"Origin": ORIGIN, **PREFLIGHT}),
}


@pytest.mark.parametrize(("method", "path", "headers"), UNREAD.values(), ids=UNREAD)
def test_an_answer_sent_with_the_body_unread_closes_the_connection(method, path, headers):
    # Left open, the server would read the rest of the body to discard it, however long it ran.
    response = client(Service()).request(method, path, headers=headers, content=b" " * 4096)
    assert response.headers["connection"] == "close"


def test_an_answer_to_a_body_read_whole_or_to_no_body_leaves_the_connection_open():
    app = client(Service())
    for response in (app.post("/v1/chat", json=QUESTION), app.get("/v1/health")):
        assert response.status_code == 200
        assert "connection" not in response.headers


def test_a_route_whose_limit_is_zero_refuses_every_request_429_with_the_window_to_wait():
    cap = DailyCap(DAILY_CAP_USD, Clock(NOON))
    limits = Limits(MOST, cap, Limiter(0, 3600.0, Clock(0.0)))
    response = client(Service(), limits=limits).post("/v1/chat", json=QUESTION)
    enveloped(response, 429, "rate_limited")
    # No admission is in the window to wait out, so the wait is the whole window.
    assert response.headers["retry-after"] == "3600"


@pytest.mark.parametrize("route", ["/v1/chat", "/v1/compare"])
def test_a_spent_day_answers_503_before_the_request_is_traced_to_a_client(monkeypatch, route):
    def untraceable(http):
        raise RuntimeError("no client can be named")

    monkeypatch.setattr(api, "client", untraceable)
    cap = DailyCap(DAILY_CAP_USD, Clock(NOON))
    cap.charge(DAILY_CAP_USD)
    response = client(Service(), limits=Limits(MOST, cap)).post(route, json=QUESTION)
    enveloped(response, 503, "budget_exhausted")


def padded(size):
    """A valid chat request of exactly `size` bytes: the question, then whitespace JSON allows."""
    opened = json.dumps(QUESTION).encode()[:-1]
    return opened + b" " * (size - len(opened) - 1) + b"}"


def posted_in(chunks, declared=None):
    """The status, headers and body of a chat posted in `chunks`, and how many the app asked for.

    Each chunk is handed over only when the app asks for more of the body, so the count shows how
    far into the body the app read before it answered. `declared` is the length the request states.
    """
    service, pending = Service(), list(chunks)

    async def receive():
        if not pending:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": pending.pop(0), "more_body": len(pending) > 0}

    length = [] if declared is None else [(b"content-length", str(declared).encode())]
    status, headers, body = posted_raw(service, receive, length)
    return status, headers, body, len(chunks) - len(pending), service


def test_a_request_declaring_a_body_past_the_bound_is_refused_413_before_any_of_it_is_read():
    body = padded(BOUND + 1)
    status, headers, reply, read, service = posted_in([body], declared=len(body))
    assert (status, reply["error"]["code"], read) == (413, "invalid_request", 0)
    assert (headers["connection"], service.rewrites) == ("close", [])


def test_a_body_sent_without_a_length_is_refused_413_as_soon_as_it_passes_the_bound():
    body = padded(4 * BOUND)
    chunks = [body[at : at + 4096] for at in range(0, len(body), 4096)]
    status, headers, reply, read, service = posted_in(chunks)
    # Eight chunks of 4,096 bytes reach the bound of 32,768 and the ninth passes it, so the body
    # is refused at the ninth of its 32 chunks, with no stage run.
    assert (status, reply["error"]["code"], read) == (413, "invalid_request", 9)
    assert (headers["connection"], service.rewrites) == ("close", [])


def test_a_request_of_exactly_the_bound_is_served():
    body = padded(BOUND)
    status, _, _, read, service = posted_in([body], declared=len(body))
    assert (status, read, len(service.rewrites)) == (200, 1, 1)


def test_the_longest_request_the_schema_allows_written_compactly_is_within_the_bound():
    # 2,000 query characters and 128 of session id outside the BMP, each escaped as a 12-byte
    # surrogate pair: 24,000 + 1,536 bytes, and with the keys, quotes, colons, commas, braces and
    # top_k's one digit 38 more, 25,574 in all.
    longest = {"query": "\U0001f600" * 2000, "session_id": "\U0001f600" * 128, "top_k": 8}
    body = json.dumps(longest, separators=(",", ":")).encode()
    assert len(body) == 25_574 <= BOUND
    response = client(Service()).post(
        "/v1/chat", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 200
