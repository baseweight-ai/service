"""Every non-2xx response is the one error envelope, and no failure is ever served as an answer."""

import email.message
import gzip
import io
import json
import re
import urllib.error
from dataclasses import replace

import pytest
from psycopg.rows import dict_row, tuple_row

from app import api, retrieval
from app.api import create_app
from app.db import Index
from app.generation import (
    GenerationFailed,
    GenerationTruncated,
    OpenAICompatible,
    ProviderError,
    Usage,
    generate,
    refused,
)
from app.rewrite import rewrite
from app.verification import JudgeFailed, JudgeTruncated
from tests.contract.fakes import (
    GENERATOR,
    HITS,
    ORIGIN,
    QUESTION,
    SETTINGS,
    Service,
    client,
    posted,
    posted_raw,
)
from tests.integration.test_generation import FORD, WELL_FORMED, answering, reply, serving
from tests.unit.test_rrf import capture

REQUEST_ID = re.compile(r"[0-9a-f]{32}")
SECRET = "detail-the-caller-must-not-see"
AS_JSON, AS_TEXT = {"Content-Type": "application/json"}, {"Content-Type": "text/plain"}
AS_GZIP = {**AS_JSON, "Content-Encoding": "gzip"}


def logged(caplog):
    """The records the API's own logger wrote."""
    return [record for record in caplog.records if record.name == "app.api"]


def enveloped(response, status, code):
    """`response`'s message, once it is checked to be the envelope with `status` and `code`."""
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == code
    assert REQUEST_ID.fullmatch(body["error"]["request_id"])
    assert SECRET not in response.text
    return body["error"]["message"]


def provider_error(status, body, headers=()):
    """A ProviderError for a whole error response, built as OpenAICompatible builds one."""
    received = email.message.Message()
    for name, value in headers:
        received[name] = value
    url = "https://llm.example/v1"
    sent = io.BytesIO(body.encode())
    cause = urllib.error.HTTPError(f"{url}/chat/completions", status, "", received, sent)
    error = refused(url, cause, "test-key")
    error.__cause__ = cause
    return error


def failing(stage, error, **headers):
    """The response to a chat whose `stage` raises `error`."""
    return posted(Service(fails={stage: error}), **headers)


def replying(status, body, headers=()):
    """A loopback responder answering every request whole, with `status`, `headers` and `body`."""

    def respond(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        sent = json.dumps(body).encode()
        handler.send_response(status)
        for name, value in [*headers, ("Content-Length", str(len(sent)))]:
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(sent)

    return respond


@pytest.mark.parametrize(
    "method, path, sent, status",
    [
        ("post", "/v1/chat", {"json": {"query": ""}}, 400),
        ("post", "/v1/chat", {"content": b"{not json", "headers": AS_JSON}, 400),
        ("post", "/v1/chat", {"content": b'{"query": "q"}', "headers": AS_TEXT}, 400),
        ("post", "/v1/chat", {"content": b'{"query": "\xff\xfe"}', "headers": AS_JSON}, 400),
        (
            "post",
            "/v1/chat",
            {"content": gzip.compress(b'{"query": "q"}'), "headers": AS_GZIP},
            400,
        ),
        ("post", "/v1/chat/", {"json": QUESTION}, 404),
        ("get", "/v1/nowhere", {}, 404),
        ("get", "/docs", {}, 404),
        ("get", "/v1/chat", {}, 405),
    ],
)
def test_a_request_the_api_cannot_take_is_an_invalid_request(method, path, sent, status, caplog):
    enveloped(getattr(client(Service()), method)(path, **sent), status, "invalid_request")
    assert logged(caplog) == []


def test_a_client_that_disconnects_mid_body_is_an_invalid_request(caplog):
    received = [{"type": "http.request", "body": b'{"query": "Wh', "more_body": True}]

    async def receive():
        return received.pop(0) if received else {"type": "http.disconnect"}

    status, _, body = posted_raw(Service(), receive)
    assert status == 400
    assert body["error"]["code"] == "invalid_request"
    assert logged(caplog) == []


def test_an_invalid_request_names_the_field_and_never_echoes_the_value():
    response = client(Service()).post("/v1/chat", json={"query": SECRET * 100})
    assert enveloped(response, 400, "invalid_request").startswith("query: ")


def test_an_invalid_request_echoes_no_field_the_schema_does_not_name():
    # About 19 KB of keys, inside the body's bound, so that validation is what refuses them.
    unknown = {f"{SECRET}-{i}": 1 for i in range(500)}
    response = posted(Service(), {"query": "q", **unknown})
    message = enveloped(response, 400, "invalid_request")
    assert message == "unknown field: Extra inputs are not permitted"


@pytest.mark.parametrize(
    ("route", "body"),
    [("/v1/compare", {"query": "q", "top_k": 8}), ("/v1/chat", {"query": "q", "body": 1})],
    ids=["a chat's field sent to compare", "a key named body"],
)
def test_a_key_the_routes_schema_does_not_take_is_an_unknown_field_on_either_route(route, body):
    response = client(Service()).post(route, json=body)
    message = enveloped(response, 400, "invalid_request")
    assert message == "unknown field: Extra inputs are not permitted"


def test_a_failure_is_logged_by_its_type_and_code_without_its_text(caplog):
    failing("generate", GenerationFailed([f"invalid reply: {SECRET}"] * 2, Usage()))
    failing("verify", provider_error(500, SECRET))
    records = logged(caplog)
    assert [record.exc_info for record in records] == [None, None]
    assert SECRET not in caplog.text
    assert "upstream_error GenerationFailed" in records[0].getMessage()
    assert "upstream_error ProviderError" in records[1].getMessage()


def raised_from_a_cause():
    """A RuntimeError raised from a KeyError, each carrying the secret, with both tracebacks."""
    try:
        try:
            raise KeyError(SECRET)
        except KeyError as cause:
            raise RuntimeError(SECRET) from cause
    except RuntimeError as error:
        return error


def test_an_internal_failure_logs_where_it_broke_and_from_what_but_not_what_it_said(caplog):
    failing("retrieve", raised_from_a_cause())
    [record] = logged(caplog)
    message = record.getMessage()
    assert message.splitlines()[0].endswith("answered 500 internal RuntimeError")
    for function in ("turn", "_fail", "raised_from_a_cause"):
        assert re.search(rf'File "[^"]+\.py", line \d+, in {function}$', message, re.M), function
    assert "from KeyError" in message.splitlines()
    assert SECRET not in caplog.text
    assert record.exc_info is None


@pytest.mark.parametrize("given, waited", [("7", "7"), ("1.5", "2"), ("0", "0")])
def test_a_provider_429_with_a_delay_is_rate_limited_with_retry_after_in_seconds(given, waited):
    error = provider_error(429, SECRET, [("Retry-After", given)])
    response = failing("generate", error, Origin=ORIGIN)
    enveloped(response, 429, "rate_limited")
    assert response.headers["Retry-After"] == waited
    assert "retry-after" in response.headers["Access-Control-Expose-Headers"].lower()


@pytest.mark.parametrize(
    "headers",
    [
        (),
        [("Retry-After", "Fri, 16 Oct 2026 20:00:00 GMT")],
        [("Retry-After", "9" * 400)],
    ],
)
def test_a_provider_429_without_a_delay_in_seconds_is_still_rate_limited_with_no_retry_after(
    headers,
):
    response = failing("verify", provider_error(429, SECRET, headers))
    enveloped(response, 429, "rate_limited")
    assert "Retry-After" not in response.headers


# Groq answers every key of an organisation with this 400 once its spend limit is reached.
SPENT = {"message": SECRET, "type": "invalid_request_error", "code": "blocked_api_access"}


@pytest.mark.parametrize(
    "status, body, headers, answered, code",
    [
        (429, {"error": {"message": SECRET}}, [("Retry-After", "3")], 429, "rate_limited"),
        (400, {"error": SPENT}, (), 503, "budget_exhausted"),
        (
            400,
            {"error": {"message": SECRET, "code": "json_validate_failed"}},
            (),
            502,
            "upstream_error",
        ),
    ],
)
def test_a_provider_error_through_the_real_client_keeps_its_meaning(
    status, body, headers, answered, code
):
    with serving(replying(status, body, headers)) as url:
        provider = OpenAICompatible(url, "key", GENERATOR)
        response = posted(Service(generate=generate, generator=provider))
    enveloped(response, answered, code)
    assert response.headers.get("Retry-After") == dict(headers).get("Retry-After")


@pytest.mark.parametrize(
    "status, body, headers, answered, code",
    [
        (429, {"error": {"message": SECRET}}, [("Retry-After", "3")], 429, "rate_limited"),
        (400, {"error": SPENT}, (), 503, "budget_exhausted"),
        # The code follows a message longer than the 2,000 bytes an error's text keeps.
        (400, {"error": {**SPENT, "message": "x" * 3000}}, (), 503, "budget_exhausted"),
    ],
)
def test_the_rewrites_rate_limit_and_spend_limit_fail_the_turn_as_generations_do(
    status, body, headers, answered, code
):
    with serving(replying(status, body, headers)) as url:
        provider = OpenAICompatible(url, "key", GENERATOR)
        service = Service(rewrite=rewrite, generator=provider)
        response = posted(service)
    enveloped(response, answered, code)
    assert response.headers.get("Retry-After") == dict(headers).get("Retry-After")
    # Neither refusal falls back: the turn ends before anything is retrieved.
    assert service.questions == []


@pytest.mark.parametrize(
    "stage, error",
    [
        ("generate", GenerationFailed([f"invalid reply: {SECRET}"] * 2, Usage())),
        ("generate", GenerationTruncated(Usage())),
        ("verify", JudgeFailed(f"invalid verdict: {SECRET}", Usage())),
        ("verify", JudgeTruncated(Usage())),
        ("generate", ProviderError(f"https://llm.example/v1 failed: TimeoutError: {SECRET}")),
        ("verify", provider_error(500, SECRET)),
    ],
)
def test_a_generator_judge_or_provider_failure_is_an_upstream_error_never_an_answer(stage, error):
    service = Service(fails={stage: error})
    enveloped(posted(service), 502, "upstream_error")


MARKED = {"answer": f"{FORD} [c1]", "claims": [{"text": FORD, "source_id": "c1"}]}


@pytest.mark.parametrize(
    "retried, status, judged", [(MARKED, 502, 0), (WELL_FORMED, 200, 1)], ids=["twice", "once"]
)
def test_an_answer_holding_marker_syntax_is_retried_and_never_reaches_the_judge(
    retried, status, judged
):
    answers = [(200, json.dumps(reply(answer)).encode()) for answer in (MARKED, retried)]
    with serving(answering(*answers)) as url:
        service = Service(generate=generate, generator=OpenAICompatible(url, "key", GENERATOR))
        response = posted(service)
    assert (response.status_code, len(service.judged)) == (status, judged)


def test_an_unexpected_failure_is_internal_and_says_nothing_of_it():
    enveloped(failing("retrieve", RuntimeError(SECRET)), 500, "internal")


@pytest.mark.parametrize(
    "connection",
    [
        {"autocommit": False, "row_factory": tuple_row},
        {"autocommit": True, "row_factory": dict_row},
    ],
)
def test_the_app_is_not_built_over_a_connection_not_in_autocommit_with_tuple_rows(connection):
    # A chat's connection is retrieval's own, which refuses such a connection the same way.
    service = Service(connection=connection)
    with pytest.raises(retrieval.Unservable, match="autocommit"):
        client(service)
    assert [c.closed for c in service.connections] == [True]


@pytest.mark.parametrize(
    "changes",
    [
        {"ranking": [HITS[0], replace(HITS[1], index_version="v2")]},
        {"ranking": [replace(HITS[0], index_version=None)]},
        {"implied": "v2"},
    ],
    ids=["two-versions", "no-version", "not-implied"],
)
def test_a_chat_over_an_index_its_embedder_cannot_serve_is_internal_and_unpaid(changes):
    service = Service(**changes)
    enveloped(posted(service), 500, "internal")
    assert service.prompts == []


def test_a_chat_whose_search_finds_nothing_is_declined_not_refused_as_another_index():
    # Nothing found carries no version to differ, and the generator, given no passage, declines.
    declined = "The passages do not say who he was."
    response = posted(Service(ranking=[], answer=declined, claims=()))
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["answer"], body["citations"], body["citation_supported_ratio"]) == (
        declined,
        [],
        None,
    )


def test_the_app_is_not_built_over_an_index_not_built_under_one_version():
    with pytest.raises(retrieval.Unservable, match="not built under one version"):
        client(Service(index=Index(None, 2, 10)))


def test_an_error_carries_cors_headers_for_a_configured_origin_and_none_for_another():
    response = failing("generate", GenerationTruncated(Usage()), Origin=ORIGIN)
    enveloped(response, 502, "upstream_error")
    assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
    elsewhere = client(Service()).get("/v1/meta", headers={"Origin": "https://elsewhere.example"})
    assert "Access-Control-Allow-Origin" not in elsewhere.headers


@pytest.mark.parametrize("origins", [(), ("*",), (ORIGIN, "*")])
def test_the_app_refuses_to_start_without_origins_or_with_a_wildcard(origins):
    with pytest.raises(ValueError, match="origin"):
        create_app(replace(SETTINGS, origins=origins), Service().stages())


def test_a_prompt_chunk_whose_page_has_no_title_is_refused_before_anything_is_paid_for():
    service = Service(ranking=[*HITS[:2], *(replace(hit, title=None) for hit in HITS[2:])])
    enveloped(posted(service), 500, "internal")
    assert service.prompts == []


def test_a_version_refusal_names_what_the_ranking_carried_and_the_embedder_implies(monkeypatch):
    exporter = capture(monkeypatch, api)
    # Every chunk of the fake ranking carries v1; the embedder implies v2.
    enveloped(posted(Service(implied="v2")), 500, "internal")
    [turn] = exporter.get_finished_spans()
    carried, implied = (
        turn.attributes.get(f"rag.index.{name}") for name in ("carried_versions", "implied_version")
    )
    assert (carried, implied) == (("v1",), "v2")
    with pytest.raises(
        api.Unservable, match=r"carries versions \['v1'\], but the embedder implies v2"
    ):
        api.matched({"v1"}, "v2")
