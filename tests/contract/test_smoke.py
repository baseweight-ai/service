"""The smoke run: every check it cannot make fails it, and no reply it gets ends it early."""

import json
import math

import pytest

from app.api import ceilings
from app.budget import DailyCap, Limits
from app.generation import Usage
from app.retrieval import RERANKER_MODEL
from tests.contract import smoke
from tests.contract.fakes import EMBEDDER, GENERATOR, JUDGE, Runs, Service, client
from tests.integration.test_generation import serving

FIRST, SECOND = "Where is Larkmoor?", "What closed there?"
CAP_USD = 0.05


class Transport:
    """Requests to the API over fake stages, recorded; one that `answers` names gets that reply.

    The smoke's own cap is what is tested, so the service's daily cap is set where none reaches it.
    """

    def __init__(self, service=None, answers=None):
        service = service or Service()
        uncapped = Limits(ceilings(service.stages()), DailyCap(math.inf))
        self.client, self.answers, self.sent = client(service, limits=uncapped), answers or {}, []

    def __call__(self, url, method, path, body):
        self.sent.append((method, path, body))
        key = (method, path, (body or {}).get("query"))
        if key in self.answers:
            return self.answers[key]
        response = self.client.request(method, path, json=body)
        return response.status_code, response.json()

    def chats(self):
        """The body of each paid chat sent: each but the empty query."""
        return [body for _, path, body in self.sent if path == "/v1/chat" and body["query"]]

    def comparisons(self):
        """The body of each comparison sent."""
        return [body for _, path, body in self.sent if path == "/v1/compare"]


@pytest.fixture
def questions(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text("".join(json.dumps({"question": q}) + "\n" for q in (FIRST, SECOND)))
    return path


def run(send, questions, cap=CAP_USD):
    return smoke.main("http://unused.invalid", questions, cap, send)


def last_line(capsys):
    return capsys.readouterr().out.splitlines()[-1]


def test_every_route_answering_as_the_contract_says_passes_with_both_chats_asked(questions, capsys):
    send = Transport()
    assert run(send, questions) == 0
    assert last_line(capsys) == "every check passed"
    # A chat costs $0.00027 + $0.000528 = $0.000798; with the first's spent, the total and the
    # dearest come to $0.001596, within $0.05, so the second is asked too, with its options.
    assert send.chats() == [
        {"query": FIRST},
        {"query": SECOND, "top_k": 4, "session_id": "smoke"},
    ]
    # Then $0.001596 and the dearest chat for each of four rungs, $0.003192, come to $0.004788,
    # within $0.05 too, so the first question is compared across the rungs.
    assert send.comparisons() == [{"query": FIRST}]


def test_a_comparison_the_cap_keeps_from_being_asked_fails_the_run(questions, capsys):
    send = Transport()
    # Both chats fit $0.003, but $0.001596 and four rungs at $0.000798 each, $0.004788, do not.
    assert run(send, questions, 0.003) == 1
    assert (len(send.chats()), send.comparisons()) == (2, [])
    assert last_line(capsys) == "FAILED: paid comparison"


def test_a_rung_that_answers_with_an_error_fails_the_run(questions, capsys):
    send = Transport(Service(fails={"fused": RuntimeError("the arms failed")}))
    assert run(send, questions) == 1
    assert send.comparisons() == [{"query": FIRST}]
    assert last_line(capsys) == "FAILED: rung hybrid"


@pytest.mark.parametrize("cap", [0.0, -0.05, math.nan, math.inf])
def test_a_cap_that_is_not_a_positive_finite_number_is_refused_before_any_request(
    questions, cap, capsys
):
    send = Transport()
    assert run(send, questions, cap) == 1
    assert send.sent == []
    assert last_line(capsys).startswith("FAILED")


def test_a_chat_the_cap_keeps_from_being_asked_fails_the_run(questions, capsys):
    send = Transport()
    # After the first chat's $0.000798, the total and the dearest come to $0.001596, past $0.0015,
    # and a comparison, at least as dear, is not asked either.
    assert run(send, questions, 0.0015) == 1
    assert (send.chats(), send.comparisons()) == ([{"query": FIRST}], [])
    assert last_line(capsys) == "FAILED: paid chat 2, paid comparison"


@pytest.mark.parametrize(
    ("cap", "chats", "comparisons"), [(1.76, 2, 1), (0.60, 2, 0), (0.50, 1, 0)]
)
def test_a_chat_whose_cost_went_unreported_is_charged_the_most_it_could_have_cost(
    questions, cap, chats, comparisons
):
    send = Transport(Service(verified_usage=Usage(600, 0, None, None)))
    # A chat with two citations has the ceiling computed in the test below, $0.29243392 under
    # full, so the total and the dearest come to $0.58486784: within $0.60 and past $0.50. A
    # comparison then needs the dearest for each of four rungs, $1.16973568 more, $1.75460352.
    assert run(send, questions, cap) == (0 if comparisons else 1)
    assert (len(send.chats()), len(send.comparisons())) == (chats, comparisons)


def test_the_ceiling_reads_each_call_whole_writes_it_to_its_limit_and_counts_what_full_adds():
    models = {"generator": GENERATOR, "judge": JUDGE, "embedding": EMBEDDER}
    meta = {"pipeline": "hybrid", "models": {role: {"id": m} for role, m in models.items()}}
    answer = {"citations": [{}, {}]}
    # Hybrid at the listed prices per million: two generation attempts of 131,072 x $0.15 + 4,096 x
    # $0.60, $0.0442368; a judge call a citation of 131,072 x $0.80 + 64 x $4.00, two $0.2102272;
    # the query's embedding of 32,768 x $0.010, $0.00032768; together $0.25479168.
    assert smoke.ceiling(meta, answer) == pytest.approx(0.25479168)
    # Full adds the rewrite, 131,072 x $0.15 + 1,024 x $0.60, $0.0202752, three sub-queries'
    # embeddings, 3 x $0.00032768, and 50 candidates of 32,768 x $0.010, $0.016384: $0.29243392.
    meta["pipeline"], meta["models"]["reranker"] = "full", {"id": RERANKER_MODEL}
    assert smoke.ceiling(meta, answer) == pytest.approx(0.29243392)


def test_each_rung_is_bounded_by_the_calls_it_makes_and_a_failed_rung_by_none():
    models = {"generator": GENERATOR, "judge": JUDGE, "embedding": EMBEDDER}
    models["reranker"] = RERANKER_MODEL
    meta = {"pipeline": "full", "models": {role: {"id": m} for role, m in models.items()}}

    def rung(name, error=None):
        return {"name": name, "citations": [{}, {}], "error": error}

    # bm25 searches by calling nothing, so it is generation's $0.0442368 and two judge calls'
    # $0.2102272: $0.254464. hybrid adds the query's embedding, $0.00032768: $0.25479168. full
    # is a chat's pipeline, $0.29243392, as above.
    expected = {"bm25": 0.254464, "hybrid": 0.25479168, "full": 0.29243392}
    for name, most in expected.items():
        assert smoke.rung_ceiling(meta, rung(name)) == pytest.approx(most)
    # closed_book cites nothing, so it is generation's two attempts alone, $0.0442368.
    recalled = {"name": "closed_book", "citations": [], "error": None}
    assert smoke.rung_ceiling(meta, recalled) == pytest.approx(0.0442368)
    # A rung that failed says nothing of what it called, so nothing bounds it.
    assert smoke.rung_ceiling(meta, rung("hybrid", {"code": "internal"})) is None


def test_a_chat_of_unknown_cost_on_a_model_with_no_context_window_on_record_stops_the_run(
    questions, capsys
):
    unlisted = Service(judge=Runs("unlisted/judge"), verified_usage=Usage(600, 0, None, None))
    send = Transport(unlisted)
    assert run(send, questions, 1.0) == 1
    assert (send.chats(), send.comparisons()) == ([{"query": FIRST}], [])
    assert last_line(capsys) == "FAILED: paid chat 2, paid comparison"


def test_a_cost_that_no_comparison_can_pass_keeps_the_next_chat_from_being_asked(questions, capsys):
    status, answer = Transport()(None, "POST", "/v1/chat", {"query": FIRST})
    answer["usage"]["cost_usd"] = math.nan
    send = Transport(answers={("POST", "/v1/chat", FIRST): (status, answer)})
    assert run(send, questions) == 1
    assert (send.chats(), send.comparisons()) == ([{"query": FIRST}], [])
    assert last_line(capsys) == "FAILED: paid chat 2, paid comparison"


@pytest.mark.parametrize(
    "reply",
    [
        (None, None),
        (200, None),
        (200, ["ok"]),
        (200, {"status": "ok"}),
        (502, {"error": {"code": "upstream_error"}}),
    ],
)
def test_a_reply_that_is_not_the_contracts_fails_its_check_and_the_run_reports(
    questions, reply, capsys
):
    send = Transport(
        answers={("GET", "/v1/health", None): reply, ("POST", "/v1/chat", FIRST): reply}
    )
    assert run(send, questions) == 1
    # The first chat's cost is unknown, so neither the second nor the comparison is asked.
    assert (
        last_line(capsys) == "FAILED: GET /v1/health, POST /v1/chat, paid chat 2, paid comparison"
    )


@pytest.mark.parametrize(
    "contents",
    [
        None,
        "",
        json.dumps({"question": FIRST}) + "\n",
        json.dumps({"question": FIRST}) + "\nnot json\n",
        json.dumps({"query": FIRST}) + "\n" + json.dumps({"query": SECOND}) + "\n",
        json.dumps({"question": FIRST}) + "\n" + json.dumps({"question": 2}) + "\n",
    ],
)
def test_a_questions_file_without_two_questions_fails_the_run_and_asks_no_chat(
    tmp_path, contents, capsys
):
    questions = tmp_path / "short.jsonl"
    if contents is not None:
        questions.write_text(contents)
    send = Transport()
    assert run(send, questions) == 1
    assert send.chats() == []
    assert last_line(capsys) == "FAILED: two questions from short.jsonl"


def test_a_body_that_is_not_json_is_none_with_its_status():
    def respond(handler):
        handler.send_response(500)
        handler.send_header("Content-Type", "text/plain")
        handler.end_headers()
        handler.wfile.write(b"Internal Server Error")

    with serving(respond) as url:
        assert smoke.call(url, "GET", "/v1/health") == (500, None)


def test_a_request_that_gets_no_response_has_no_status_and_no_body():
    assert smoke.call("http://127.0.0.1:9", "GET", "/v1/health") == (None, None)
