"""The hosted embedder: what it sends and accepts back, where its key may go, and how it fails."""

import http.client
import io
import json
import math
import threading
import traceback

import numpy as np
import pytest
from opentelemetry.trace import SpanKind, StatusCode

from app.retrieval import dense
from ingest import embed
from ingest.embed import Embedder, EmbeddingFailed, secured
from tests.integration.test_generation import answering, cut_off, serving
from tests.unit.test_rrf import capture

PROMPT = "Instruct: find it\nQuery:"


def embedded(*vectors, tokens=7, indices=None):
    """An embeddings reply holding `vectors` at `indices`, by default in order."""
    indices = range(len(vectors)) if indices is None else indices
    data = [{"index": i, "embedding": list(v)} for i, v in zip(indices, vectors, strict=True)]
    body = {"data": data, "model": "served/embedder", "usage": {"prompt_tokens": tokens}}
    return 200, json.dumps(body).encode()


def hosted(url):
    return Embedder(f"{url}/v1/openai/embeddings", "served/embedder", PROMPT, "test-key", 2)


def test_a_query_is_sent_behind_the_prompt_and_a_document_as_written():
    requests = []
    with serving(answering(embedded([1, 0]), embedded([0, 1]), seen=requests)) as url:
        embedder = hosted(url)
        embedder.query("where is it?")
        list(embedder.documents(["Larkmoor > History.\nA ford."]))
    expected = {"model": "served/embedder", "dimensions": 2, "encoding_format": "float"}
    assert requests == [
        (
            "/v1/openai/embeddings",
            "Bearer test-key",
            {**expected, "input": [f"{PROMPT}where is it?"]},
        ),
        (
            "/v1/openai/embeddings",
            "Bearer test-key",
            {**expected, "input": ["Larkmoor > History.\nA ford."]},
        ),
    ]


def test_the_provider_is_the_endpoints_host():
    endpoint = "https://api.deepinfra.com/v1/openai/embeddings"
    assert Embedder(endpoint, "m", PROMPT, "test-key").provider == "api.deepinfra.com"


def test_each_vector_is_scaled_to_unit_length_and_kept_with_its_input():
    # Sent back out of order, input 1's first: [3, 4] / 5 = [0.6, 0.8] and [0, 2] / 2 = [0, 1].
    with serving(answering(embedded([0, 2], [3, 4], indices=[1, 0]))) as url:
        [(batch, vectors)] = hosted(url).documents(["first", "second"])
    assert batch == [0, 1]
    assert vectors.dtype == np.float32
    assert np.allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])


def test_documents_go_a_batch_at_a_time_and_their_tokens_are_counted(monkeypatch):
    monkeypatch.setattr(embed, "BATCH_TEXTS", 2)
    requests = []
    respond = answering(
        embedded([1, 0], [1, 0], tokens=3),
        embedded([1, 0], [1, 0], tokens=4),
        embedded([1, 0], tokens=5),
        seen=requests,
    )
    with serving(respond) as url:
        embedder = hosted(url)
        batches = [batch for batch, _ in embedder.documents(["a", "b", "c", "d", "e"])]
    # Five texts two at a time: [0, 1], [2, 3] and [4], with 3 + 4 + 5 = 12 tokens counted.
    assert batches == [[0, 1], [2, 3], [4]]
    assert [body["input"] for _, _, body in requests] == [["a", "b"], ["c", "d"], ["e"]]
    assert embedder.tokens == 12


@pytest.mark.parametrize(
    "reply, message, check",
    [
        (embedded([1, 0]), "inputs", "unmatched_inputs"),
        (embedded([1, 0], [1, 0], indices=[0, 0]), "inputs", "unmatched_inputs"),
        (embedded([1, 0, 0], [1, 0, 0]), "shape", "wrong_shape"),
        (embedded([1, 0], [0, 0]), "zero", "zero_vector"),
        (embedded([1, 0], [math.nan, 1]), "finite", "not_finite"),
        (embedded([1, 0], [None, 1]), "finite", "not_finite"),
        (embedded([1, 0], [math.inf, 1]), "finite", "not_finite"),
        (embedded([1, 0], [1]), "shape", "wrong_shape"),
        (embedded([1, 0], ["a", "b"]), "shape", "wrong_shape"),
    ],
    ids=[
        "one-missing",
        "index-repeated",
        "wrong-dimensions",
        "zero-vector",
        "nan",
        "null",
        "inf",
        "ragged",
        "not-numbers",
    ],
)
def test_a_reply_that_does_not_answer_each_input_with_a_direction_is_refused(reply, message, check):
    with serving(answering(reply)) as url, pytest.raises(EmbeddingFailed, match=message) as refused:
        list(hosted(url).documents(["first", "second"]))
    # The check that refused the reply is named, and a reply that came back has no error status.
    assert (refused.value.refusal, refused.value.status) == (check, None)


def test_an_error_status_is_raised_with_the_start_of_its_body():
    respond = answering((401, b'{"error":{"message":"missing API key"}}'))
    with (
        serving(respond) as url,
        pytest.raises(EmbeddingFailed, match="answered 401: .*missing API") as failed,
    ):
        hosted(url).query("where is it?")
    assert (failed.value.status, failed.value.refusal) == (401, None)


# urllib follows a POST only on 301, 302 and 303; a 307 or 308 it refuses itself, proving nothing.
@pytest.mark.parametrize("status", [301, 302, 303])
def test_a_redirect_is_not_followed_so_the_key_reaches_no_other_host(status):
    forwarded = []

    def elsewhere(handler):
        forwarded.append(handler.headers.get("Authorization"))
        handler.send_response(200)
        handler.end_headers()
        handler.wfile.write(embedded([1, 0])[1])

    with serving(elsewhere) as target:

        def redirect(handler):
            handler.rfile.read(int(handler.headers["Content-Length"]))
            handler.send_response(status)
            handler.send_header("Location", f"{target}/v1/openai/embeddings")
            handler.end_headers()

        with serving(redirect) as url, pytest.raises(EmbeddingFailed, match=f"answered {status}"):
            hosted(url).query("where is it?")
    assert forwarded == []


class Opener:
    """Answers each request with a vector an input, recording the timeout it was sent with."""

    def __init__(self):
        self.timeouts = []

    def open(self, request, timeout):
        self.timeouts.append(timeout)
        inputs = json.loads(request.data)["input"]
        return io.BytesIO(embedded(*[[1, 0]] * len(inputs))[1])


def test_a_query_waits_for_its_measured_p95_and_a_batch_of_documents_longer(monkeypatch):
    opener = Opener()
    monkeypatch.setattr(embed, "OPENER", opener)
    embedder = hosted("http://127.0.0.1:9")
    embedder.query("where is it?")
    list(embedder.documents(["Larkmoor > History.\nA ford."]))
    # The p95 of 756 single query embeddings measured in two runs, 4,778 ms, rounded up to the
    # next quarter second, 5,000 ms. A batch of documents is offline and keeps 60 s.
    assert opener.timeouts == [5.0, 60.0]


@pytest.mark.parametrize(
    "reply, cause",
    [
        ((503, b'{"error":{"message":"overloaded"}}'), {"http.response.status_code": 503}),
        (embedded([0, 0]), {"app.embedding.refusal": "zero_vector"}),
    ],
    ids=["error-status", "refused-reply"],
)
def test_a_failed_query_embedding_records_its_cause_on_a_span_of_its_own(monkeypatch, reply, cause):
    exporter = capture(monkeypatch)
    with serving(answering(reply)) as url, pytest.raises(EmbeddingFailed):
        dense(None, "where is it?", hosted(url))
    (span,) = exporter.get_finished_spans()
    assert (span.name, span.kind, span.status.status_code) == (
        "embed",
        SpanKind.CLIENT,
        StatusCode.ERROR,
    )
    # The status of an error response, or the check that refused a reply, never both, and no text.
    assert dict(span.attributes) == {
        "openinference.span.kind": "EMBEDDING",
        "embedding.model": "served/embedder",
        "embedding.model_name": "served/embedder",
        "gen_ai.operation.name": "embeddings",
        "gen_ai.provider.name": "127.0.0.1",
        "gen_ai.request.model": "served/embedder",
        "error.type": "EmbeddingFailed",
        **cause,
    }


def test_a_query_embedding_that_times_out_records_its_type_and_how_long_it_waited(monkeypatch):
    monkeypatch.setattr(embed, "QUERY_TIMEOUT_S", 0.1)
    exporter = capture(monkeypatch)
    answer = threading.Event()

    def stall(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        answer.wait(10)

    with serving(stall) as url:
        try:
            with pytest.raises(TimeoutError):
                dense(None, "where is it?", hosted(url))
        finally:
            answer.set()
    (span,) = exporter.get_finished_spans()
    # No status line came within the 0.1 s timeout, so the span lasted at least 100,000,000 ns.
    assert span.attributes["error.type"] == "TimeoutError"
    assert span.end_time - span.start_time >= 100_000_000
    assert "http.response.status_code" not in span.attributes


@pytest.mark.parametrize(
    "key", ["SECRET-1\r\nTAIL-2", "SECRET-1\u2028TAIL-2"], ids=["line-break", "not-latin-1"]
)
def test_a_key_the_header_layer_refuses_appears_in_no_error(key):
    embedder = Embedder("http://127.0.0.1:9/v1/openai/embeddings", "m", PROMPT, key, 2)
    with pytest.raises(ValueError) as refused:
        embedder.query("where is it?")
    # Refused before any connection opens. No part of the key is in the error, its arguments or
    # anything chained to it, so no traceback can print it.
    shown = "".join(traceback.format_exception(refused.value)) + repr(refused.value.args)
    assert "SECRET-1" not in shown and "TAIL-2" not in shown
    assert (refused.value.__cause__, refused.value.__context__) == (None, None)


@pytest.mark.parametrize(
    "headers",
    [{"Content-Length": "100"}, {"Transfer-Encoding": "chunked"}],
    ids=["length", "chunks"],
)
def test_an_error_response_whose_body_breaks_off_lends_the_failure_no_status(headers):
    # Only a whole error response gives a failure its status; one cut short is a broken read.
    with serving(cut_off(503, headers)) as url, pytest.raises(http.client.IncompleteRead):
        hosted(url).query("where is it?")


def test_an_offline_query_can_wait_as_long_as_a_batch_of_documents(monkeypatch):
    opener = Opener()
    monkeypatch.setattr(embed, "OPENER", opener)
    hosted("http://127.0.0.1:9").query("where is it?", timeout=embed.DOCUMENTS_TIMEOUT_S)
    assert opener.timeouts == [60.0]


def unproxied(monkeypatch):
    """Clears the proxy variables urllib reads for plain http, so a test sees only what it sets."""
    for name in ("http_proxy", "HTTP_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.groq.com/openai/v1",
        "http://127.0.0.1:9/v1",
        "http://127.8.9.10:9/v1",
        "http://[::1]:9/v1",
    ],
)
def test_https_and_plain_http_to_a_loopback_address_are_secured(monkeypatch, url):
    unproxied(monkeypatch)
    assert secured("LLM_BASE_URL", url) == url


def test_plain_http_to_loopback_is_refused_while_an_environment_proxy_would_carry_it(monkeypatch):
    unproxied(monkeypatch)
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:3128")
    with pytest.raises(RuntimeError, match="^LLM_BASE_URL uses http://, not https://"):
        secured("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    assert secured("LLM_BASE_URL", "http://127.0.0.1:9/v1") == "http://127.0.0.1:9/v1"


def test_a_plain_http_url_whose_host_does_not_parse_is_refused_not_crashed():
    # urlsplit raises ValueError on the unclosed bracket; the rule must answer with its refusal.
    with pytest.raises(RuntimeError, match="^LLM_BASE_URL uses http://, not https://"):
        secured("LLM_BASE_URL", "http://[::1/v1")


def test_a_refusal_gives_the_loopback_form_that_plain_http_is_accepted_for():
    with pytest.raises(RuntimeError) as refused:
        secured("LLM_BASE_URL", "http://localhost:11434/v1")
    assert str(refused.value) == (
        "LLM_BASE_URL uses http://, not https://; plain http is accepted only for a loopback"
        " address written as an IP, such as http://127.0.0.1:<port>, and reached without a"
        " proxy; see .env.example"
    )
