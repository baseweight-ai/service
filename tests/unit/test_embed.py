"""The hosted embedder: what it sends and accepts back, where its key may go, and how it fails."""

import contextlib
import http.client
import io
import json
import math
import traceback
import urllib.request

import numpy as np
import pytest
from opentelemetry.trace import SpanKind, StatusCode

from app import generation, retrieval
from app.retrieval import hybrid
from corpora.kilt.pipeline import embedder
from ingest import embed
from ingest.embed import Embedder, EmbeddingFailed, secured
from tests.contract.test_limits import flooding
from tests.integration.test_generation import answering, cut_off, redirecting, serving, stalled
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


def unconnected(*args):
    raise AssertionError("retrieval reached the database though the query's embedding failed")


def retrieving(url):
    """Retrieval of one question embedded at `url`, refused if it reaches the database."""
    return hybrid("where is it?", connect=unconnected, embedder=hosted(url), statistics=unconnected)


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


def test_queries_go_in_one_request_behind_the_prompt_and_come_back_in_their_order():
    requests = []
    with serving(answering(embedded([0, 1], [3, 4], indices=[1, 0]), seen=requests)) as url:
        vectors, tokens = hosted(url).queries(["where is it?", "what closed?"])
    asked = [f"{PROMPT}where is it?", f"{PROMPT}what closed?"]
    assert [body["input"] for _, _, body in requests] == [asked]
    # The reply lists the second input first; by index the first is [3, 4], 5 long, so [0.6, 0.8].
    assert vectors.tolist() == [pytest.approx([0.6, 0.8]), pytest.approx([0.0, 1.0])]
    # The tokens are the 7 the one request's reply counted.
    assert tokens == 7


@pytest.mark.parametrize("scale", [1e200, 1e-200], ids=["squares-overflow", "squares-underflow"])
def test_a_vector_too_large_or_too_small_to_square_is_still_scaled_to_unit_length(scale):
    # [3, 4] is 5 long, so [0.6, 0.8] at any scale. At 1e200 its squares, 9e400 and 1.6e401, pass a
    # double's largest, about 1.8e308; at 1e-200 they fall below its smallest, about 4.9e-324.
    with serving(answering(embedded([3 * scale, 4 * scale]))) as url:
        vectors, _ = hosted(url).queries(["where is it?"])
    assert vectors.tolist() == [pytest.approx([0.6, 0.8])]


@pytest.mark.parametrize("body", [b"not json", b"[" * 20_000], ids=["not-json", "nested"])
def test_a_reply_the_json_decoder_cannot_read_fails_as_a_value_error_whatever_stops_it(body):
    # Nested 20,000 deep, the decoder raises RecursionError, which a fault of the service's own
    # would raise too; a reply it cannot read is the provider's, and fails as one that is not JSON.
    with serving(answering((200, body), (200, body))) as url:
        with pytest.raises(ValueError):
            hosted(url).queries(["where is it?"])
        with pytest.raises(ValueError):
            retrieval.Reranker(url, "test-key")("where is it?", ["Larkmoor."])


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


# Replies whose usage gives no whole count of at least 0: no usage, a null or empty one, then a
# count that is null, a string, negative, a fraction, or true, which Python takes for the int 1.
UNCOUNTED = [
    {},
    {"usage": None},
    {"usage": {}},
    {"usage": {"prompt_tokens": None}},
    {"usage": {"prompt_tokens": "42"}},
    {"usage": {"prompt_tokens": -1}},
    {"usage": {"prompt_tokens": 4.5}},
    {"usage": {"prompt_tokens": True}},
]
UNCOUNTED_IDS = ["none", "null", "empty", "null-count", "string", "negative", "fraction", "true"]


def uncounted(usage):
    """A reply embedding one input as [1, 0], with `usage`'s fields where a count would be."""
    body = {"data": [{"index": 0, "embedding": [1, 0]}], "model": "served/embedder", **usage}
    return 200, json.dumps(body).encode()


@pytest.mark.parametrize("usage", UNCOUNTED, ids=UNCOUNTED_IDS)
def test_a_query_reply_with_no_whole_count_keeps_its_vectors_and_its_count_unknown(usage):
    with serving(answering(uncounted(usage))) as url:
        vectors, tokens = hosted(url).queries(["where is it?"])
    # The vectors arrived whole, so the query is served; what it billed is unknown, never a guess.
    assert vectors.tolist() == [[1.0, 0.0]]
    assert tokens is None


@pytest.mark.parametrize("usage", UNCOUNTED, ids=UNCOUNTED_IDS)
def test_a_batch_of_documents_with_no_whole_count_is_refused_as_uncounted(usage):
    with (
        serving(answering(uncounted(usage))) as url,
        pytest.raises(EmbeddingFailed, match="token count") as refused,
    ):
        list(hosted(url).documents(["first"]))
    # The build reports the tokens it embedded, and a total with an unknown part is unknown.
    assert (refused.value.refusal, refused.value.status) == ("uncounted", None)


@pytest.mark.parametrize(
    ("reply", "billed"),
    [(embedded([1, 0], tokens=9), 9), (uncounted({}), None)],
    ids=["counted", "uncounted"],
)
def test_one_document_is_sent_as_written_and_returned_with_its_count_or_none(reply, billed):
    requests = []
    with serving(answering(reply, seen=requests)) as url:
        vector, tokens = hosted(url).document("Larkmoor > History.\nA ford.")
    # It is compared with a stored document's vector, so no query prompt goes with it, and a reply
    # that counted nothing still gives its vector.
    assert [body["input"] for _, _, body in requests] == [["Larkmoor > History.\nA ford."]]
    assert (vector.tolist(), tokens) == ([1.0, 0.0], billed)


def test_one_document_waits_as_long_as_a_batch_of_documents(monkeypatch):
    opener = Opener()
    monkeypatch.setattr(embed, "OPENER", opener)
    hosted("http://127.0.0.1:9").document("Larkmoor > History.\nA ford.")
    assert opener.timeouts == [60.0]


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
        (embedded([1, 0], ["0.6", 0.8]), "shape", "wrong_shape"),
        (embedded([1, 0], [True, 0]), "shape", "wrong_shape"),
        (embedded([1, 0], [10**400, 1]), "shape", "wrong_shape"),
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
        "a-numeric-string",
        "a-boolean",
        "too-large-for-a-double",
    ],
)
def test_a_reply_that_does_not_answer_each_input_with_a_direction_is_refused(reply, message, check):
    with serving(answering(reply)) as url, pytest.raises(EmbeddingFailed, match=message) as refused:
        list(hosted(url).documents(["first", "second"]))
    # The check that refused the reply is named, and a reply that came back has no error status.
    assert (refused.value.refusal, refused.value.status) == (check, None)


@pytest.mark.parametrize("declared", [False, True], ids=["unannounced", "declared"])
def test_a_reply_past_its_bound_is_refused_before_it_is_read_whole(declared):
    # Two queries of two dimensions are bounded at 2 x 2 x 64 + 65,536 = 65,792 bytes, so a reply
    # of 32 MiB is refused, and the client hangs up before the server has sent it all.
    respond, written = flooding(32 * 2**20, declared)
    with serving(respond) as url, pytest.raises(EmbeddingFailed) as refused:
        hosted(url).queries(["where is it?", "and here?"])
    assert (refused.value.refusal, refused.value.status) == ("oversized", None)
    assert len(written) == 1 and written[0] < 32 * 2**20


def test_a_reply_of_its_whole_bound_is_read_and_one_byte_more_is_refused():
    # One query of two dimensions is bounded at 1 x 2 x 64 + 65,536 = 65,664 bytes, which JSON's
    # whitespace after the reply fills.
    status, body = embedded([3.0, 4.0])
    whole = body + b" " * (65_664 - len(body))
    with serving(answering((status, whole), (status, whole + b" "))) as url:
        vectors, _ = hosted(url).queries(["where is it?"])
        with pytest.raises(EmbeddingFailed, match="more than 65,664 bytes"):
            hosted(url).queries(["where is it?"])
    assert vectors.tolist() == [[pytest.approx(0.6), pytest.approx(0.8)]]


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
    with (
        redirecting(status, "/v1/openai/embeddings", embedded([1, 0])[1]) as (url, forwarded),
        pytest.raises(EmbeddingFailed, match=f"answered {status}"),
    ):
        hosted(url).query("where is it?")
    assert forwarded == []


class Undeclared(io.BytesIO):
    """A response's body, sent with no length declared, as a reply's can be."""

    length = None


class Opener:
    """Answers each request with a vector an input, recording the timeout it was sent with."""

    def __init__(self):
        self.timeouts = []

    def open(self, request, timeout):
        self.timeouts.append(timeout)
        inputs = json.loads(request.data)["input"]
        return Undeclared(embedded(*[[1, 0]] * len(inputs))[1])


def test_a_query_waits_for_its_measured_p95_and_a_batch_of_documents_longer(monkeypatch):
    opener = Opener()
    monkeypatch.setattr(embed, "OPENER", opener)
    embedder = hosted("http://127.0.0.1:9")
    embedder.query("where is it?")
    embedder.queries(["where is it?", "what closed?"])
    list(embedder.documents(["Larkmoor > History.\nA ford."]))
    # The p95 of 756 single query embeddings measured in two runs, 4,778 ms, rounded up to the
    # next quarter second, 5,000 ms, for one query or several. A batch of documents is offline
    # and keeps 60 s.
    assert opener.timeouts == [5.0, 5.0, 60.0]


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
        retrieving(url)
    spans = {span.name: span for span in exporter.get_finished_spans()}
    # The embedding comes before any connection, so retrieval failed with no arm run.
    assert set(spans) == {"retrieve", "embed"}
    span = spans["embed"]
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
    with stalled() as url, pytest.raises(TimeoutError):
        retrieving(url)
    span = {span.name: span for span in exporter.get_finished_spans()}["embed"]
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


def test_an_endpoint_the_request_line_cannot_carry_fails_as_itself_not_as_a_refused_header():
    embedder = Embedder("http://127.0.0.1:9/v1/openai/embéddings", "m", PROMPT, "test-key", 2)
    with pytest.raises(UnicodeEncodeError) as refused:
        embedder.query("where is it?")
    # http.client writes the request line in ASCII, so the é stops the request before it is sent.
    # No header was refused, so the error is http.client's own, naming the character, and it holds
    # no header's value.
    assert (refused.value.encoding, refused.value.object[refused.value.start]) == ("ascii", "é")
    assert "test-key" not in "".join(traceback.format_exception(refused.value))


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


KEYS = ("embedding-key", "llm-key", "reranker-key")


def configured(monkeypatch, url):
    """Every client's variables, set to reach `url`, each client with a key of its own."""
    variables = {
        "EMBEDDING_ENDPOINT": f"{url}/v1/openai/embeddings",
        "EMBEDDING_API_KEY": KEYS[0],
        "LLM_BASE_URL": f"{url}/v1",
        "LLM_API_KEY": KEYS[1],
        "LLM_MODEL": "served/generator",
        "RERANKER_BASE_URL": f"{url}/v1/inference",
        "RERANKER_API_KEY": KEYS[2],
    }
    for name, value in variables.items():
        monkeypatch.setenv(name, value)


def echoing(cut_into=None, missing=0, chunked=None):
    """A responder answering 401 with a body that echoes the request's Authorization header.

    `cut_into` ends the 2,000 bytes an error quotes that far into the key; `missing` declares that
    many bytes more than are sent; `chunked` sends one whole chunk and then one that breaks off, or,
    "unframed", the body bare, so that http.client reads its first line for a chunk's size.
    """

    def respond(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        padding = 0 if cut_into is None else 2_000 - len("Bearer ") - cut_into
        body = b"x" * padding + handler.headers["Authorization"].encode()
        handler.send_response(401)
        if chunked:
            handler.send_header("Transfer-Encoding", "chunked")
            sent = body if chunked == "unframed" else b"%x\r\n%s\r\nff\r\nx" % (len(body), body)
        else:
            handler.send_header("Content-Length", str(len(body) + missing))
            sent = body
        handler.end_headers()
        handler.wfile.write(sent)

    return respond


def shown(error):
    """All `error` holds: its traceback and the arguments of every error linked to it.

    Both links are followed, since a cause keeps a context out of the traceback but not off the
    error, which still holds it.
    """
    text, pending, visited = "".join(traceback.format_exception(error)), [error], set()
    while pending:
        if id(held := pending.pop()) not in visited:
            visited.add(id(held))
            text += repr(held.args)
            pending += [linked for linked in (held.__cause__, held.__context__) if linked]
    return text


# Each client the environment configures, as the service builds it, and one call of it.
CLIENTS = [
    (embedder, lambda client: client.queries(["where is it?"])),
    (generation.OpenAICompatible.from_env, lambda client: client({"max_completion_tokens": 1})),
    (retrieval.Reranker.from_env, lambda client: client("where is it?", ["Larkmoor."])),
]


@pytest.mark.parametrize("no_proxy", ["127.0.0.1,::1", "127.0.0.1,[::1]"])
@pytest.mark.parametrize(
    "target", ["http://[::1]:9", "http://127.0.0.1:9", "http://user:pw@127.0.0.1:9"]
)
def test_a_client_is_refused_a_loopback_url_that_urllib_would_send_through_the_proxy(
    monkeypatch, target, no_proxy
):
    proxied = []
    with serving(answering(*[(502, b"")] * len(CLIENTS), seen=proxied)) as proxy:
        unproxied(monkeypatch)
        monkeypatch.setenv("http_proxy", proxy)
        monkeypatch.setenv("no_proxy", no_proxy)
        # The opener a process started with this environment builds as it imports the clients.
        opener = urllib.request.build_opener(embed.Unredirected)
        for module in (embed, generation, retrieval):
            monkeypatch.setattr(module, "OPENER", opener)
        configured(monkeypatch, target)
        for build, call in CLIENTS:
            try:
                client = build()
            except RuntimeError:
                continue
            # A client let through may fail at its target; what counts is that no proxy saw it.
            with contextlib.suppress(Exception):
                call(client)
    assert proxied == []


@pytest.mark.parametrize(
    "echo",
    [
        echoing(),
        echoing(cut_into=4),
        echoing(missing=100),
        echoing(chunked="broken"),
        echoing(chunked="unframed"),
    ],
    ids=["whole", "cut by the quote", "broken off", "chunked, broken off", "chunked, unframed"],
)
def test_no_error_shows_any_of_a_key_that_a_providers_error_body_echoes(monkeypatch, echo):
    unproxied(monkeypatch)
    with serving(echo) as url:
        configured(monkeypatch, url)
        for build, call in CLIENTS:
            # Each client fails in its own type, a body that broke off as IncompleteRead.
            with pytest.raises(Exception) as failed:
                call(build())
            assert all(f"Bearer {key[0]}" not in shown(failed.value) for key in KEYS)


@pytest.mark.parametrize(
    "url",
    [
        "https://user:hunter2@api.deepinfra.com/v1/openai/embeddings",
        "https://:hunter2@api.groq.com/openai/v1",
        "https://hunter2@api.deepinfra.com/v1/inference",
        "http://user:hunter2@127.0.0.1:9/v1",
        # A host urlsplit cannot parse, which urllib would still send to.
        "https://user:hunter2@[::1/v1",
    ],
)
def test_a_url_holding_a_user_name_or_password_is_refused_without_showing_it(monkeypatch, url):
    unproxied(monkeypatch)
    with pytest.raises(RuntimeError) as refused:
        secured("EMBEDDING_ENDPOINT", url)
    assert str(refused.value) == (
        "EMBEDDING_ENDPOINT holds a user name or password, which errors that quote the URL would"
        " show; see .env.example"
    )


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
