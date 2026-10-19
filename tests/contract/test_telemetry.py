"""What one turn records: the span tree, both attribute namespaces, and failures without text."""

import contextlib
import hashlib
import json
import logging
import os
import time
from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.util._once import Once
from psycopg.rows import tuple_row
from starlette.testclient import TestClient

from app import api, db, generation, retrieval, telemetry, verification
from app.api import create_app, live
from app.generation import OpenAICompatible
from tests.contract.fakes import GENERATOR, JUDGE, SETTINGS
from tests.contract.test_errors import SECRET, logged
from tests.contract.test_service import ENVIRONMENT
from tests.integration.test_generation import FORD, MILL, answering, reply, serving
from tests.integration.test_index import INDEX_VERSION, Fake

QUESTION = "Where did Larkmoor grow up?"
# Every chunk carries the index version the live wiring's fake embedder implies.
FORDED = (11, "7", 0, 2, f"Larkmoor > History.\n{FORD}", INDEX_VERSION)
MILLED = (12, "7", 2, 4, f"Larkmoor > Industry.\n{MILL}", INDEX_VERSION)
ROWS = {
    retrieval.DENSE: [(*FORDED, 0.9), (*MILLED, 0.8)],
    retrieval.BM25: [(*MILLED, 2.0), (*FORDED, 1.5)],
    retrieval.CORPUS_KEY: [(INDEX_VERSION, 11, 12)],
    retrieval.CORPUS: [(2, 9.0)],
    db.TITLES: [("7", "Larkmoor")],
}
GENERATED = reply(
    {"answer": FORD, "claims": [{"text": FORD, "source_id": "c1"}]},
    GENERATOR,
    {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "prompt_tokens_details": {"cached_tokens": 600},
    },
)
JUDGED = reply({"supported": True}, JUDGE, {"prompt_tokens": 400, "completion_tokens": 6})
ANSWERS = ((200, json.dumps(GENERATED).encode()), (200, json.dumps(JUDGED).encode()))
TREE = [
    ("chat.turn", None),
    ("retrieve", "chat.turn"),
    ("embed", "retrieve"),
    ("retrieve.dense", "retrieve"),
    ("retrieve.bm25", "retrieve"),
    ("retrieve.fuse", "retrieve"),
    ("generate", "chat.turn"),
    ("verify.citations", "chat.turn"),
    ("judge", "verify.citations"),
]
FAILING = ((500, json.dumps({"error": {"message": SECRET}}).encode()),)


class Database:
    """A connection answering each statement a turn sends with the rows `ROWS` holds for it."""

    def __init__(self):
        self.autocommit, self.row_factory = True, tuple_row

    def transaction(self):
        return contextlib.nullcontext()

    def cursor(self, row_factory=None):
        return contextlib.nullcontext(self)

    def execute(self, statement, params=None):
        rows = ROWS.get(statement, [])
        return SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: rows[0] if rows else None)

    def close(self):
        pass


def cleared(monkeypatch):
    """Unset every OTEL_* variable, so that no setting of the caller's changes what is recorded."""
    for name in [name for name in os.environ if name.startswith("OTEL_")]:
        monkeypatch.delenv(name)


def unset(monkeypatch):
    """Let this process's tracer provider be set again, and leave it unset after the test.

    Each module's tracer forwards to the first provider it finds and keeps it, so it is reset too.
    """
    cleared(monkeypatch)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace, "_TRACER_PROVIDER_SET_ONCE", Once())
    for module in (api, retrieval, generation, verification):
        monkeypatch.setattr(module.TRACER, "_real_tracer", None)


@contextlib.contextmanager
def receiving(delay=0.0):
    """A loopback OTLP/HTTP traces endpoint that answers each export `delay` seconds after it."""
    received = []

    def respond(handler):
        body = handler.rfile.read(int(handler.headers["Content-Length"]))
        received.append(ExportTraceServiceRequest.FromString(body))
        time.sleep(delay)
        handler.send_response(200)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    with serving(respond) as url:
        yield f"{url}/v1/traces", received


def served(monkeypatch, **chat):
    """The response to one chat through the live wiring, and the spans it recorded in memory."""
    cleared(monkeypatch)
    exporter = InMemorySpanExporter()
    tracing = telemetry.provider(SETTINGS.git_sha, SimpleSpanProcessor(exporter))
    for module in (api, retrieval, generation, verification):
        monkeypatch.setattr(module, "TRACER", tracing.get_tracer(module.__name__))
    return chatted(monkeypatch, **chat), exporter.get_finished_spans()


def chatted(monkeypatch, answers=ANSWERS, capture=False, base_url=None, **fields):
    """The response to one chat about `QUESTION` through the live wiring, traced as the process is.

    Only what lies past the process is faked: the database's rows, the provider behind a loopback
    server, and an embedder that loads no model.
    """
    if capture:
        monkeypatch.setenv(telemetry.CAPTURE, "true")
    monkeypatch.setattr(db, "connect", Database)
    with serving(answering(*answers)) as url:
        provider = {"LLM_BASE_URL": base_url or url, "LLM_MODEL": GENERATOR, "JUDGE_MODEL": JUDGE}
        for name, value in {**ENVIRONMENT, **provider}.items():
            monkeypatch.setenv(name, value)
        client = TestClient(create_app(SETTINGS, live(Fake)))
        return client.post("/v1/chat", json={"query": QUESTION, **fields})


def named(spans):
    """Each span by its name, refused if two share one."""
    by_name = {span.name: span for span in spans}
    assert len(by_name) == len(spans)
    return by_name


def test_one_turn_records_the_span_tree_the_served_pipeline_runs(monkeypatch):
    response, spans = served(monkeypatch)
    assert response.status_code == 200, response.text
    names = {span.context.span_id: span.name for span in spans}
    tree = [(span.name, names[span.parent.span_id] if span.parent else None) for span in spans]
    assert sorted(tree) == sorted(TREE)
    assert len({span.context.trace_id for span in spans}) == 1
    assert response.json()["trace_id"] == format(spans[0].context.trace_id, "032x")


def test_every_span_carries_openinference_and_each_genai_operation_gen_ai_too(monkeypatch):
    _, spans = served(monkeypatch)
    attributes = {name: span.attributes for name, span in named(spans).items()}
    assert {name: found["openinference.span.kind"] for name, found in attributes.items()} == {
        "chat.turn": "CHAIN",
        "retrieve": "RETRIEVER",
        "embed": "EMBEDDING",
        "retrieve.dense": "RETRIEVER",
        "retrieve.bm25": "RETRIEVER",
        "retrieve.fuse": "CHAIN",
        "generate": "LLM",
        "verify.citations": "EVALUATOR",
        "judge": "LLM",
    }
    # Fusing two rankings and judging a whole answer are no GenAI operation the conventions name.
    assert {name: found.get("gen_ai.operation.name") for name, found in attributes.items()} == {
        "chat.turn": "invoke_workflow",
        "retrieve": "retrieval",
        "embed": "embeddings",
        "retrieve.dense": "retrieval",
        "retrieve.bm25": "retrieval",
        "retrieve.fuse": None,
        "generate": "chat",
        "verify.citations": None,
        "judge": "chat",
    }


def test_each_call_to_another_service_is_a_client_span_and_every_other_span_internal(monkeypatch):
    _, spans = served(monkeypatch)
    # The provider's model for generate and each judge, the embedding endpoint for the query's
    # vector, and Postgres for each retrieval arm.
    calls = {"generate", "judge", "embed", "retrieve.dense", "retrieve.bm25"}
    assert {name: span.kind for name, span in named(spans).items()} == {
        name: SpanKind.CLIENT if name in calls else SpanKind.INTERNAL for name, _ in TREE
    }


def test_the_query_is_embedded_once_under_retrieve_not_in_the_dense_arm(monkeypatch):
    embedded_under = []
    query = Fake.query

    def watched(self, text):
        embedded_under.append(getattr(trace.get_current_span(), "name", None))
        return query(self, text)

    monkeypatch.setattr(Fake, "query", watched)
    _, spans = served(monkeypatch)
    names = {span.context.span_id: span.name for span in spans}
    # Nothing warms a hosted embedder as the stages are built, so the turn's query is the only one,
    # embedded in a span of its own under retrieve, beside the dense arm rather than inside it.
    assert embedded_under == ["embed"]
    assert names[named(spans)["embed"].parent.span_id] == "retrieve"


def test_the_turn_names_its_workflow_route_and_session(monkeypatch):
    _, spans = served(monkeypatch, session_id="s-1")
    turn = named(spans)["chat.turn"].attributes
    expected = {
        "gen_ai.workflow.name": "hybrid",
        "app.route": "/v1/chat",
        "session.id": "s-1",
        "gen_ai.conversation.id": "s-1",
    }
    assert {key: turn.get(key) for key in expected} == expected


def test_retrieval_records_its_ranking_and_embedder_under_both_conventions(monkeypatch):
    _, spans = served(monkeypatch)
    retrieve = named(spans)["retrieve"].attributes
    # Chunk 11 is first in dense search and second in BM25, chunk 12 the reverse, so each sums
    # 1/61 + 1/62 and the tie goes to the smaller id.
    expected = {
        "gen_ai.retrieval.top_k": 50,
        "rag.retrieval.k": 50,
        "rag.retrieval.doc_ids": ("11", "12"),
        "rag.index.version": INDEX_VERSION,
        "embedding.model": Fake().model,
        "embedding.model_name": Fake().model,
    }
    assert {key: retrieve.get(key) for key in expected} == expected


def test_generate_records_the_call_under_both_conventions(monkeypatch):
    _, spans = served(monkeypatch)
    attributes = dict(named(spans)["generate"].attributes)
    host = attributes.pop("server.address")
    assert (host, attributes.pop("server.port") > 0) == ("127.0.0.1", True)
    assert json.loads(attributes.pop("llm.invocation_parameters")) == {
        "max_completion_tokens": 4096
    }
    # The prompt's version is the digest of the system message, prompt file and schema together.
    version = hashlib.sha256(generation.SYSTEM.encode()).hexdigest()
    # 1,000 input tokens, 600 of them cached, and 200 output: 400 x $0.15 + 600 x $0.075 + 200 x
    # $0.60 per million is $0.00006 + $0.000045 + $0.00012 = $0.000225.
    assert attributes == {
        "openinference.span.kind": "LLM",
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": host,
        "llm.provider": host,
        "gen_ai.request.model": GENERATOR,
        "gen_ai.response.model": GENERATOR,
        "llm.model_name": GENERATOR,
        "gen_ai.output.type": "json",
        "gen_ai.request.max_tokens": 4096,
        "gen_ai.response.finish_reasons": ("stop",),
        "gen_ai.usage.input_tokens": 1000,
        "gen_ai.usage.cache_read.input_tokens": 600,
        "gen_ai.usage.output_tokens": 200,
        "llm.token_count.prompt": 1000,
        "llm.token_count.prompt_details.cache_read": 600,
        "llm.token_count.completion": 200,
        "llm.token_count.total": 1200,
        "app.cost_usd": pytest.approx(0.000225),
        "gen_ai.prompt.name": "generate",
        "app.prompt.name": "generate",
        "gen_ai.prompt.version": version,
        "app.prompt.version": version,
        "llm.prompt_template.version": version,
        "rag.citations": ("11",),
    }


def test_generate_records_both_attempts_usage_when_the_retry_reports_none(monkeypatch):
    unbound = reply(
        {"answer": FORD, "claims": [{"text": FORD, "source_id": "c9"}]},
        GENERATOR,
        GENERATED["usage"],
    )
    unreported = reply({"answer": FORD, "claims": [{"text": FORD, "source_id": "c1"}]}, None, None)
    answers = [(200, json.dumps(unbound).encode()), (200, json.dumps(unreported).encode())]
    response, spans = served(monkeypatch, answers=[*answers, ANSWERS[1]])
    assert response.status_code == 200, response.text
    attributes = named(spans)["generate"].attributes
    # The first reply cites an id no chunk has, so the second is asked for, and it reports no
    # tokens and names no model. The sum of the two is then unknown but for the cached tokens:
    # the first reply's 600, and 0 for the second, as an unreported cached count is taken to be.
    expected = {
        "gen_ai.response.model": None,
        "gen_ai.usage.input_tokens": None,
        "gen_ai.usage.cache_read.input_tokens": 600,
        "gen_ai.usage.output_tokens": None,
        "llm.token_count.prompt": None,
        "llm.token_count.prompt_details.cache_read": 600,
        "llm.token_count.completion": None,
        "llm.token_count.total": None,
        "app.cost_usd": None,
    }
    assert {key: attributes.get(key) for key in expected} == expected
    assert response.json()["usage"] == {
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
    }


def test_each_judge_call_is_an_llm_span_with_its_own_cost(monkeypatch):
    _, spans = served(monkeypatch)
    attributes = dict(named(spans)["judge"].attributes)
    host = attributes.pop("server.address")
    attributes.pop("server.port")
    parameters = {"max_completion_tokens": 64, "temperature": 0, "reasoning_effort": "none"}
    assert json.loads(attributes.pop("llm.invocation_parameters")) == parameters
    # 400 input tokens, none cached, and 6 output: 400 x $0.80 + 6 x $4.00 per million is
    # $0.00032 + $0.000024 = $0.000344.
    assert attributes == {
        "openinference.span.kind": "LLM",
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": host,
        "llm.provider": host,
        "gen_ai.request.model": JUDGE,
        "gen_ai.response.model": JUDGE,
        "llm.model_name": JUDGE,
        "gen_ai.output.type": "json",
        "gen_ai.request.max_tokens": 64,
        "gen_ai.request.temperature": 0.0,
        "gen_ai.request.reasoning.level": "none",
        "gen_ai.response.finish_reasons": ("stop",),
        "gen_ai.usage.input_tokens": 400,
        "gen_ai.usage.cache_read.input_tokens": 0,
        "gen_ai.usage.output_tokens": 6,
        "llm.token_count.prompt": 400,
        "llm.token_count.prompt_details.cache_read": 0,
        "llm.token_count.completion": 6,
        "llm.token_count.total": 406,
        "app.cost_usd": pytest.approx(0.000344),
        "gen_ai.prompt.name": "judge",
        "app.prompt.name": "judge",
        "gen_ai.prompt.version": verification.PROMPT_VERSION,
        "app.prompt.version": verification.PROMPT_VERSION,
        "llm.prompt_template.version": verification.PROMPT_VERSION,
    }


def test_every_span_names_the_pinned_genai_schema_and_the_commit(monkeypatch):
    _, spans = served(monkeypatch)
    pinned = "semantic-conventions-genai@f3c6d0c9bb66ebd474668a3a0be25c61226f02c2"
    for span in spans:
        resource = span.resource.attributes
        assert (resource["telemetry.genai_schema_ref"], resource["service.version"]) == (
            pinned,
            SETTINGS.git_sha,
        )


def test_a_failure_is_recorded_by_type_and_frames_as_the_log_records_it(monkeypatch, caplog):
    response, spans = served(monkeypatch, answers=FAILING)
    assert response.status_code == 502
    [record] = logged(caplog)
    frames = record.getMessage().split("\n", 1)[1]
    by_name = named(spans)
    for name, opened_in in (("chat.turn", "turn"), ("generate", "generate")):
        span = by_name[name]
        assert (span.status.status_code, span.attributes["error.type"]) == (
            StatusCode.ERROR,
            "ProviderError",
        )
        [event] = span.events
        assert (event.name, sorted(event.attributes)) == (
            "exception",
            ["exception.stacktrace", "exception.type"],
        )
        assert event.attributes["exception.type"] == "app.generation.ProviderError"
        stacktrace = event.attributes["exception.stacktrace"]
        # Every frame from the one that opened the span to the raise, then the error it was raised
        # from; the log carries the same frames after those outside the span.
        assert stacktrace.split("\n")[0].endswith(f", in {opened_in}")
        assert "\nfrom HTTPError\n" in stacktrace
        assert frames.endswith(stacktrace)
    for span in spans:
        assert SECRET not in span.to_json()


@pytest.mark.parametrize(
    ("answers", "called"), [(FAILING, "generate"), ((ANSWERS[0], *FAILING), "judge")]
)
def test_a_client_span_records_the_status_of_the_error_response_that_failed_it(
    monkeypatch, answers, called
):
    response, spans = served(monkeypatch, answers=answers)
    assert response.status_code == 502
    by_name = named(spans)
    # The provider answered 500 to the call. The turn failed with the service's own 502 and is no
    # client span, so it carries no status of the provider's.
    assert by_name[called].attributes["http.response.status_code"] == 500
    assert "http.response.status_code" not in by_name["chat.turn"].attributes


def test_no_question_or_answer_is_recorded_unless_capture_is_opted_into(monkeypatch):
    _, spans = served(monkeypatch)
    for span in spans:
        recorded = span.to_json()
        assert QUESTION not in recorded and FORD not in recorded


def test_capture_opted_into_records_the_question_and_answer_on_the_turn_alone(monkeypatch):
    response, spans = served(monkeypatch, capture=True)
    answer = response.json()["answer"]
    by_name = named(spans)
    turn = by_name.pop("chat.turn").attributes
    holding = {key for key, value in turn.items() if QUESTION in str(value) or FORD in str(value)}
    assert holding == {"input.value", "output.value"}
    assert (turn["input.value"], turn["output.value"]) == (QUESTION, answer)
    for span in by_name.values():
        recorded = span.to_json()
        assert QUESTION not in recorded and FORD not in recorded


def test_capture_keeps_the_question_of_a_turn_that_fails(monkeypatch):
    response, spans = served(monkeypatch, answers=FAILING, capture=True)
    assert response.status_code == 502
    turn = named(spans)["chat.turn"].attributes
    assert (turn.get("input.value"), turn.get("output.value")) == (QUESTION, None)


def test_the_sdk_keeps_every_span_for_the_collector_whatever_the_environment_asks(monkeypatch):
    cleared(monkeypatch)
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    exporter = InMemorySpanExporter()
    tracer = telemetry.provider(SETTINGS.git_sha, SimpleSpanProcessor(exporter)).get_tracer(
        __name__
    )
    with tracer.start_as_current_span("kept"):
        pass
    assert [span.name for span in exporter.get_finished_spans()] == ["kept"]


@pytest.mark.parametrize(
    ("url", "name", "host", "port"),
    [
        ("https://api.groq.com/openai/v1", "groq", "api.groq.com", 443),
        # A host the conventions name no provider for is named by the host itself.
        ("http://127.0.0.1:8123", "127.0.0.1", "127.0.0.1", 8123),
    ],
)
def test_the_provider_is_named_by_the_host_it_calls(url, name, host, port):
    called = OpenAICompatible(url, "unused", GENERATOR)
    found = telemetry.requested(called, {"max_completion_tokens": 1}, ("p", "v1"))
    keys = ("gen_ai.provider.name", "llm.provider", "server.address", "server.port")
    assert tuple(found[key] for key in keys) == (name, name, host, port)


@pytest.mark.parametrize("url", ["http://127.0.0.1:99999/v1", "https://[::1/v1"])
def test_a_provider_url_that_does_not_parse_fails_as_the_provider_failing(monkeypatch, url):
    response, spans = served(monkeypatch, base_url=url)
    assert (response.status_code, response.json()["error"]["code"]) == (502, "upstream_error")
    assert named(spans)["generate"].attributes["error.type"] == "ProviderError"


def test_a_span_ends_and_stops_being_current_even_when_marking_it_failed_raises(monkeypatch):
    cleared(monkeypatch)
    exporter = InMemorySpanExporter()
    tracer = telemetry.provider(SETTINGS.git_sha, SimpleSpanProcessor(exporter)).get_tracer(
        __name__
    )

    def broken(span, error, client):
        raise RuntimeError("marking failed")

    monkeypatch.setattr(telemetry, "failed", broken)
    with pytest.raises(RuntimeError, match="marking failed") as raised:
        with telemetry.span(tracer, "opened", "CHAIN", {}):
            raise ValueError
    # The failure is still held, as by a caller up the stack that has yet to handle it.
    assert isinstance(raised.value.__context__, ValueError)
    assert [span.name for span in exporter.get_finished_spans()] == ["opened"]
    assert trace.get_current_span() is trace.INVALID_SPAN


def test_install_refuses_a_process_whose_tracer_provider_was_set_before_it(monkeypatch):
    unset(monkeypatch)
    trace.set_tracer_provider(trace.NoOpTracerProvider())
    with pytest.raises(RuntimeError, match="set before"):
        telemetry.install(SETTINGS.git_sha)


def test_install_exports_a_turn_over_otlp_through_each_module_s_own_tracer(monkeypatch):
    unset(monkeypatch)
    with receiving() as (url, received):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", url)
        telemetry.install(SETTINGS.git_sha)
        installed = trace.get_tracer_provider()
        try:
            response = chatted(monkeypatch)
        finally:
            installed.shutdown()
    assert response.status_code == 200, response.text
    batches = [batch for export in received for batch in export.resource_spans]
    spans = [span for batch in batches for scope in batch.scope_spans for span in scope.spans]
    assert sorted(span.name for span in spans) == sorted(name for name, _ in TREE)
    [turn] = [span for span in spans if span.name == "chat.turn"]
    assert response.json()["trace_id"] == turn.trace_id.hex()
    resource = {
        "service.name": "baseweight-service",
        "service.version": SETTINGS.git_sha,
        "telemetry.genai_schema_ref": telemetry.SCHEMA_REF,
    }
    for batch in batches:
        found = {kv.key: kv.value.string_value for kv in batch.resource.attributes}
        assert {key: found.get(key) for key in resource} == resource


def test_install_gives_each_export_its_own_timeout_whatever_the_environment_sets(
    monkeypatch, caplog
):
    unset(monkeypatch)
    # The endpoint answers half a second after reading an export: within the service's own
    # timeout, and past the one this variable would set.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_TIMEOUT", "0.05")
    with receiving(delay=0.5) as (url, received):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", url)
        telemetry.install(SETTINGS.git_sha)
        installed = trace.get_tracer_provider()
        try:
            with trace.get_tracer(__name__).start_as_current_span("answered late"):
                pass
        finally:
            installed.shutdown()
    assert received
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert warned == []
