"""The hosted reranker: what it sends and accepts back, what its span records, and how it fails."""

import json
import math
import threading
import traceback

import pytest
from opentelemetry.trace import SpanKind, StatusCode

from app import retrieval
from app.retrieval import RERANKER_MODEL, Reranker, RerankFailed, rerank
from tests.contract.test_limits import flooding
from tests.integration.test_generation import answering, serving
from tests.unit.test_embed import Undeclared, unproxied
from tests.unit.test_kilt_pipeline import example
from tests.unit.test_rrf import capture, hit

TEXTS = ["A ford.", "A mill."]


def reply(**fields):
    return 200, json.dumps(fields).encode()


def scored(*scores, tokens=42):
    """A rerank reply giving `scores`, in order, for `tokens` input tokens."""
    return reply(scores=list(scores), input_tokens=tokens, request_id=None)


def hosted(url, model=RERANKER_MODEL):
    return Reranker(f"{url}/v1/inference", "test-key", model)


def test_one_request_scores_every_text_against_the_query_under_the_pinned_model():
    requests = []
    with serving(answering(scored(0.25, 0.75), seen=requests)) as url:
        answered = hosted(url)("where is it?", TEXTS)
    assert answered == ([0.25, 0.75], 42)
    # The endpoint pairs queries with documents by position, so the query goes once per text.
    assert requests == [
        (
            f"/v1/inference/{RERANKER_MODEL}",
            "Bearer test-key",
            {"queries": ["where is it?", "where is it?"], "documents": TEXTS},
        )
    ]


@pytest.mark.parametrize(
    ("answer", "check"),
    [
        (scored(0.5), "unmatched_inputs"),
        (scored(0.5, 0.5, 0.5), "unmatched_inputs"),
        (reply(scores={"0": 0.5, "1": 0.5}, input_tokens=1), "unmatched_inputs"),
        (scored("high", "low"), "wrong_shape"),
        (scored([0.5], [0.5]), "wrong_shape"),
        (scored(0.5, None), "not_finite"),
        (scored(0.5, math.nan), "not_finite"),
        (scored(0.5, math.inf), "not_finite"),
        (scored(0.5, 1.5), "out_of_range"),
        (scored(-0.25, 0.5), "out_of_range"),
    ],
    ids=[
        "one-missing",
        "one-extra",
        "not-a-list",
        "not-numbers",
        "nested",
        "null",
        "nan",
        "inf",
        "above-1",
        "below-0",
    ],
)
def test_a_reply_that_does_not_give_each_text_one_probability_is_refused(answer, check):
    with serving(answering(answer)) as url, pytest.raises(RerankFailed) as refused:
        hosted(url)("where is it?", TEXTS)
    # The check that refused the reply is named, and a reply that came back has no error status.
    assert (refused.value.refusal, refused.value.status) == (check, None)


@pytest.mark.parametrize(
    "count",
    [{}, {"input_tokens": None}, {"input_tokens": "42"}, {"input_tokens": -1}]
    + [{"input_tokens": 4.5}, {"input_tokens": True}],
    ids=["missing", "null", "string", "negative", "fraction", "boolean"],
)
def test_a_token_count_that_is_not_a_whole_number_is_reported_as_unknown(count):
    with serving(answering(reply(scores=[0.5], **count))) as url:
        assert hosted(url)("where is it?", TEXTS[:1]) == ([0.5], None)


@pytest.mark.parametrize("declared", [False, True], ids=["unannounced", "declared"])
def test_a_reply_past_its_bound_is_refused_before_it_is_read_whole(declared):
    # Two texts' scores are bounded at 2 x 64 + 65,536 = 65,664 bytes, so a reply of 32 MiB is
    # refused, and the client hangs up before the server has sent it all.
    respond, written = flooding(32 * 2**20, declared)
    with serving(respond) as url, pytest.raises(RerankFailed) as refused:
        hosted(url)("where is it?", TEXTS)
    assert (refused.value.refusal, refused.value.status) == ("oversized", None)
    assert len(written) == 1 and written[0] < 32 * 2**20


def test_an_error_status_is_raised_with_the_start_of_its_body():
    respond = answering((429, b'{"detail":"rate limited"}'))
    with (
        serving(respond) as url,
        pytest.raises(RerankFailed, match="answered 429: .*rate limited") as failed,
    ):
        hosted(url)("where is it?", TEXTS)
    assert (failed.value.status, failed.value.refusal) == (429, None)


# urllib follows a POST only on 301, 302 and 303; a 307 or 308 it refuses itself, proving nothing.
@pytest.mark.parametrize("status", [301, 302, 303])
def test_a_redirect_is_not_followed_so_the_key_reaches_no_other_host(status):
    forwarded = []

    def elsewhere(handler):
        forwarded.append(handler.headers.get("Authorization"))
        handler.send_response(200)
        handler.end_headers()
        handler.wfile.write(scored(0.5, 0.5)[1])

    with serving(elsewhere) as target:

        def redirect(handler):
            handler.rfile.read(int(handler.headers["Content-Length"]))
            handler.send_response(status)
            handler.send_header("Location", f"{target}/v1/inference/{RERANKER_MODEL}")
            handler.end_headers()

        with serving(redirect) as url, pytest.raises(RerankFailed, match=f"answered {status}"):
            hosted(url)("where is it?", TEXTS)
    assert forwarded == []


class Opener:
    """Answers each request with a score a text, recording the timeout it was sent with."""

    def __init__(self):
        self.timeouts = []

    def open(self, request, timeout):
        self.timeouts.append(timeout)
        texts = json.loads(request.data)["documents"]
        return Undeclared(scored(*[0.5] * len(texts))[1])


def test_a_rerank_waits_out_its_measured_p95_rounded_up_to_a_quarter_second(monkeypatch):
    opener = Opener()
    monkeypatch.setattr(retrieval, "OPENER", opener)
    hosted("http://127.0.0.1:9")("where is it?", TEXTS)
    # p95 of 399 reranks 50 deep, 5,488.4 ms: ceil(5,488.4 / 250) = 22 quarter seconds = 5.5 s
    assert opener.timeouts == [5.5]


@pytest.mark.parametrize(
    "key", ["SECRET-1\r\nTAIL-2", "SECRET-1 TAIL-2"], ids=["line-break", "not-latin-1"]
)
def test_a_key_the_header_layer_refuses_appears_in_no_error(key):
    scorer = Reranker("http://127.0.0.1:9/v1/inference", key)
    with pytest.raises(ValueError) as refused:
        scorer("where is it?", TEXTS)
    # Refused before any connection opens. No part of the key is in the error, its arguments or
    # anything chained to it, so no traceback can print it.
    shown = "".join(traceback.format_exception(refused.value)) + repr(refused.value.args)
    assert "SECRET-1" not in shown and "TAIL-2" not in shown
    assert (refused.value.__cause__, refused.value.__context__) == (None, None)


def test_env_example_documents_deepinfras_base_url_which_the_pinned_model_extends(monkeypatch):
    monkeypatch.setenv("RERANKER_BASE_URL", example()["RERANKER_BASE_URL"])
    monkeypatch.setenv("RERANKER_API_KEY", "test-key")
    scorer = Reranker.from_env()
    assert (scorer.endpoint, scorer.provider, scorer.model) == (
        "https://api.deepinfra.com/v1/inference/Qwen/Qwen3-Reranker-0.6B",
        "api.deepinfra.com",
        "Qwen/Qwen3-Reranker-0.6B",
    )


def test_both_variables_are_read_without_the_whitespace_around_them(monkeypatch):
    unproxied(monkeypatch)
    requests = []
    with serving(answering(scored(0.5), seen=requests)) as url:
        monkeypatch.setenv("RERANKER_BASE_URL", f" {url}/v1/inference/\n")
        monkeypatch.setenv("RERANKER_API_KEY", "\ttest-key\r\n")
        Reranker.from_env()("where is it?", TEXTS[:1])
    assert [(path, key) for path, key, _ in requests] == [
        (f"/v1/inference/{RERANKER_MODEL}", "Bearer test-key")
    ]


@pytest.mark.parametrize("variable", ["RERANKER_BASE_URL", "RERANKER_API_KEY"])
@pytest.mark.parametrize("value", [None, "", " \n"], ids=["unset", "empty", "blank"])
def test_an_unset_empty_or_blank_variable_is_refused_by_name(monkeypatch, variable, value):
    monkeypatch.setenv("RERANKER_BASE_URL", "https://api.deepinfra.com/v1/inference")
    monkeypatch.setenv("RERANKER_API_KEY", "test-key")
    if value is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, value)
    with pytest.raises(RuntimeError, match=f"^{variable} is empty or not set; see .env.example$"):
        Reranker.from_env()


@pytest.mark.parametrize("value", [None, "", " \n"], ids=["unset", "empty", "blank"])
def test_both_variables_unset_empty_or_blank_are_named_in_one_refusal(monkeypatch, value):
    for variable in ("RERANKER_BASE_URL", "RERANKER_API_KEY"):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)
    with pytest.raises(RuntimeError) as refused:
        Reranker.from_env()
    # Both at once, so setting the first does not only uncover the second.
    assert str(refused.value) == (
        "RERANKER_BASE_URL and RERANKER_API_KEY are empty or not set; see .env.example"
    )


def test_a_plain_http_base_url_is_refused_before_a_reranker_exists(monkeypatch):
    unproxied(monkeypatch)
    monkeypatch.setenv("RERANKER_BASE_URL", "http://api.deepinfra.com/v1/inference")
    monkeypatch.setenv("RERANKER_API_KEY", "test-key")
    with pytest.raises(RuntimeError, match="^RERANKER_BASE_URL uses http://, not https://"):
        Reranker.from_env()


def test_a_rerank_records_its_input_tokens_and_their_cost_on_a_client_span(monkeypatch):
    exporter = capture(monkeypatch)
    with serving(answering(scored(0.25, 0.75, tokens=17_771))) as url:
        reranked = rerank("where is it?", [hit(1), hit(2)], hosted(url))
    assert [hit.chunk_id for hit in reranked.ranking] == [2, 1]
    # The cost comes back with the ranking, the figure the span records below.
    assert reranked.cost_usd == pytest.approx(0.00017771)
    (span,) = exporter.get_finished_spans()
    assert (span.name, span.kind) == ("rerank", SpanKind.CLIENT)
    # 17,771 input tokens at DeepInfra's listed $0.010 per million: 17,771 x 0.010 / 10^6
    # = $0.00017771.
    assert dict(span.attributes) == {
        "openinference.span.kind": "RERANKER",
        "reranker.model_name": RERANKER_MODEL,
        "reranker.top_k": 2,
        "rag.rerank.model": RERANKER_MODEL,
        "rag.rerank.input_ids": ("1", "2"),
        "rag.rerank.scores": (0.25, 0.75),
        "rag.rerank.top_n": 2,
        "rag.rerank.input_tokens": 17_771,
        "app.cost_usd": pytest.approx(0.00017771),
    }


class Billed:
    """A scorer giving every text the same score, billed `tokens` under `model`."""

    def __init__(self, model, tokens):
        self.model, self.tokens = model, tokens

    def __call__(self, query, texts):
        return [0.5] * len(texts), self.tokens


@pytest.mark.parametrize(
    ("model", "tokens", "billed"),
    [
        # A model with no listed price: its tokens are known, their cost is not.
        ("unlisted/reranker", 42, {"rag.rerank.input_tokens": 42}),
        # A count the provider did not report leaves both unknown.
        (RERANKER_MODEL, None, {}),
    ],
    ids=["unpriced-model", "unreported-count"],
)
def test_a_cost_that_is_not_known_is_left_out_and_never_recorded_as_zero(
    monkeypatch, model, tokens, billed
):
    exporter = capture(monkeypatch)
    assert rerank("where is it?", [hit(1)], Billed(model, tokens)).cost_usd is None
    (span,) = exporter.get_finished_spans()
    keys = ("rag.rerank.input_tokens", "app.cost_usd")
    assert {key: span.attributes[key] for key in keys if key in span.attributes} == billed


@pytest.mark.parametrize(
    ("answer", "cause"),
    [
        ((503, b'{"detail":"overloaded"}'), {"http.response.status_code": 503}),
        (scored(0.5, 1.5), {"app.rerank.refusal": "out_of_range"}),
    ],
    ids=["error-status", "refused-reply"],
)
def test_a_failed_rerank_records_its_cause_on_its_client_span(monkeypatch, answer, cause):
    exporter = capture(monkeypatch)
    with serving(answering(answer)) as url, pytest.raises(RerankFailed):
        rerank("where is it?", [hit(1), hit(2)], hosted(url))
    (span,) = exporter.get_finished_spans()
    assert (span.name, span.kind, span.status.status_code) == (
        "rerank",
        SpanKind.CLIENT,
        StatusCode.ERROR,
    )
    # The status of an error response, or the check that refused a reply, never both, and no text.
    assert dict(span.attributes) == {
        "openinference.span.kind": "RERANKER",
        "reranker.model_name": RERANKER_MODEL,
        "rag.rerank.model": RERANKER_MODEL,
        "rag.rerank.input_ids": ("1", "2"),
        "error.type": "RerankFailed",
        **cause,
    }


def test_a_rerank_that_times_out_records_its_type_and_how_long_it_waited(monkeypatch):
    monkeypatch.setattr(retrieval, "RERANK_TIMEOUT_S", 0.1)
    exporter = capture(monkeypatch)
    answer = threading.Event()

    def stall(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        answer.wait(10)

    with serving(stall) as url:
        try:
            with pytest.raises(TimeoutError):
                rerank("where is it?", [hit(1)], hosted(url))
        finally:
            answer.set()
    (span,) = exporter.get_finished_spans()
    # No status line came within the 0.1 s timeout, so the span lasted at least 100,000,000 ns.
    assert span.attributes["error.type"] == "TimeoutError"
    assert span.end_time - span.start_time >= 100_000_000
    assert "http.response.status_code" not in span.attributes
