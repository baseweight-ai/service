"""What one turn records: the span tree, both attribute namespaces, and failures without text."""

import contextlib
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.util._once import Once
from psycopg import sql
from psycopg.rows import tuple_row
from starlette.testclient import TestClient

from app import api, db, generation, retrieval, rewrite, telemetry, verification
from app.api import create_app, live
from app.generation import OpenAICompatible
from tests.contract.fakes import GENERATOR, JUDGE, SETTINGS
from tests.contract.test_errors import SECRET, enveloped, logged
from tests.contract.test_service import ENVIRONMENT
from tests.integration.test_generation import FORD, MILL, answering, reply, serving
from tests.integration.test_index import INDEX_VERSION, Fake

QUESTION = "Where did Larkmoor grow up?"
# The modules a turn's spans come from, each opening them through a TRACER of its own.
TRACED = (api, retrieval, rewrite, generation, verification)
# Every chunk carries the index version the live wiring's fake embedder implies.
FORDED = (11, "7", 0, 2, f"Larkmoor > History.\n{FORD}", INDEX_VERSION)
MILLED = (12, "7", 2, 4, f"Larkmoor > Industry.\n{MILL}", INDEX_VERSION)
ROWS = {
    retrieval.DENSE: [(11, 0.9), (12, 0.8)],
    retrieval.BM25: [(12, 2.0), (11, 1.5)],
    retrieval.CORPUS_KEY: [(INDEX_VERSION, 11, 12)],
    retrieval.CORPUS: [(2, 9.0)],
    retrieval.READ: [(*FORDED, "Larkmoor"), (*MILLED, "Larkmoor")],
    retrieval.EXPORT: [("snap-1",)],
    # Two search terms a query: larkmoor and grow in the question, age and ford in the sub-query,
    # their other words being stop words.
    retrieval.TERMS: lambda params: [(2,)] * len(params["queries"]),
    # What the app reads of its index as it is built: one page and its two chunks.
    db.SNAPSHOT: [("1:1:",)],
    db.INDEX: [(INDEX_VERSION, 1, 2)],
}
# The question needs one search, so the rewrite adds none, and the reranker keeps 11 before 12.
REWRITTEN = reply({"sub_queries": []}, GENERATOR, {"prompt_tokens": 450, "completion_tokens": 83})
RERANKED = {"scores": [0.9, 0.4], "input_tokens": 300}
LEAD = ((200, json.dumps(REWRITTEN).encode()), (200, json.dumps(RERANKED).encode()))
# A rewrite that adds one sub-query, so that the turn searches twice.
SPLIT = reply({"sub_queries": ["age of the ford"]}, GENERATOR, REWRITTEN["usage"])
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
RECALLED = reply(
    {"answer": FORD, "claims": []}, GENERATOR, {"prompt_tokens": 500, "completion_tokens": 80}
)
ANSWERS = (*LEAD, (200, json.dumps(GENERATED).encode()), (200, json.dumps(JUDGED).encode()))
TREE = [
    ("chat.turn", None),
    ("query.rewrite", "chat.turn"),
    ("retrieve", "chat.turn"),
    ("embed", "retrieve"),
    ("retrieve.dense", "retrieve"),
    ("retrieve.bm25", "retrieve"),
    ("retrieve.fuse", "retrieve"),
    ("rerank", "chat.turn"),
    ("generate", "chat.turn"),
    ("verify.citations", "chat.turn"),
    ("judge", "verify.citations"),
]
FAILING = ((500, json.dumps({"error": {"message": SECRET}}).encode()),)
# A rung's answer and its check, under the rung's span.
ANSWERING = [("generate", "compare.rung"), ("verify.citations", "compare.rung")]
ANSWERING.append(("judge", "verify.citations"))
FUSING = [("retrieve", "compare.rung"), ("embed", "retrieve"), ("retrieve.dense", "retrieve")]
FUSING += [("retrieve.bm25", "retrieve"), ("retrieve.fuse", "retrieve")]
RUNG_STAGES = {
    "closed_book": [("generate", "compare.rung")],
    "bm25": [("retrieve", "compare.rung"), ("retrieve.bm25", "retrieve"), *ANSWERING],
    "hybrid": [*FUSING, *ANSWERING],
    "full": [("query.rewrite", "compare.rung"), *FUSING, ("rerank", "compare.rung"), *ANSWERING],
}
COMPARED = [(None, "compare.turn", None)] + [
    (rung, name, parent)
    for rung, stages in RUNG_STAGES.items()
    for name, parent in [("compare.rung", "compare.turn"), *stages]
]


def by_shape(handler):
    """A loopback provider answering each request by what it asks, in whatever order they come."""
    body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
    if "documents" in body:
        reply = {"scores": [0.9, 0.4][: len(body["documents"])], "input_tokens": 300}
    elif body["response_format"]["type"] == "json_object":
        reply = JUDGED
    elif body["response_format"]["json_schema"]["name"] == "sub_queries":
        reply = REWRITTEN
    elif "<untrusted" not in body["messages"][1]["content"]:
        # A question with no passage is closed_book's, which cites nothing.
        reply = RECALLED
    else:
        reply = GENERATED
    handler.send_response(200)
    handler.end_headers()
    handler.wfile.write(json.dumps(reply).encode())


class Database:
    """A connection answering each statement a turn sends with the rows `ROWS` holds for it.

    Rows that depend on what the statement is sent are held as a function of its parameters.
    """

    def __init__(self):
        self.autocommit, self.row_factory = True, tuple_row
        # A turn's searches read inside the transaction retrieval opens.
        self.info = SimpleNamespace(transaction_status=psycopg.pq.TransactionStatus.INTRANS)

    def transaction(self):
        return contextlib.nullcontext()

    def cursor(self, row_factory=None):
        return contextlib.nullcontext(self)

    def execute(self, statement, params=None):
        text = statement.as_string() if isinstance(statement, sql.Composable) else statement
        rows = ROWS.get(text, [])
        rows = rows(params) if callable(rows) else rows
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
    for module in TRACED:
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
    for module in TRACED:
        monkeypatch.setattr(module, "TRACER", tracing.get_tracer(module.__name__))
    return chatted(monkeypatch, **chat), exporter.get_finished_spans()


def chatted(
    monkeypatch,
    answers=ANSWERS,
    capture=False,
    base_url=None,
    respond=None,
    database=Database,
    route="/v1/chat",
    **fields,
):
    """The response to `QUESTION` posted to `route` through the live wiring, traced as it runs.

    Only what lies past the process is faked: the database's rows, the provider behind a loopback
    server answering `answers` unless `respond` answers instead, and an embedder loading no model.
    """
    if capture:
        monkeypatch.setenv(telemetry.CAPTURE, "true")
    monkeypatch.setattr(db, "connect", database)
    with serving(respond or answering(*answers)) as url:
        provider = {
            "LLM_BASE_URL": base_url or url,
            "LLM_MODEL": GENERATOR,
            "JUDGE_MODEL": JUDGE,
            "RERANKER_BASE_URL": f"{url}/v1/inference",
        }
        for name, value in {**ENVIRONMENT, **provider}.items():
            monkeypatch.setenv(name, value)
        client = TestClient(create_app(SETTINGS, live(Fake)))
        return client.post(route, json={"query": QUESTION, **fields})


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


def test_one_comparison_is_one_trace_with_each_rungs_stages_under_a_span_of_its_own(monkeypatch):
    response, spans = served(monkeypatch, route="/v1/compare", respond=by_shape)
    assert response.status_code == 200, response.text
    by_id = {span.context.span_id: span for span in spans}

    def rung(span):
        """The rung whose span `span` is or lies under, None above the rungs."""
        while span is not None and span.name != "compare.rung":
            span = by_id[span.parent.span_id] if span.parent else None
        return span.attributes["app.rung"] if span else None

    parent = {
        span.context.span_id: by_id[span.parent.span_id].name for span in spans if span.parent
    }
    tree = [(rung(span), span.name, parent.get(span.context.span_id)) for span in spans]
    assert sorted(tree, key=repr) == sorted(COMPARED, key=repr)
    assert len({span.context.trace_id for span in spans}) == 1
    assert response.json()["trace_id"] == format(spans[0].context.trace_id, "032x")
    for rung_span in (span for span in spans if span.name == "compare.rung"):
        assert rung_span.attributes["gen_ai.workflow.name"] == rung_span.attributes["app.rung"]
        assert rung_span.attributes["openinference.span.kind"] == "CHAIN"
        assert rung_span.attributes["app.cost_usd"] > 0
    prompts = {
        rung(span): span.attributes["app.prompt.name"] for span in spans if span.name == "generate"
    }
    assert prompts == {
        "closed_book": "closed_book",
        "bm25": "generate",
        "hybrid": "generate",
        "full": "generate",
    }


def test_every_span_carries_openinference_and_each_genai_operation_gen_ai_too(monkeypatch):
    _, spans = served(monkeypatch)
    attributes = {name: span.attributes for name, span in named(spans).items()}
    assert {name: found["openinference.span.kind"] for name, found in attributes.items()} == {
        "chat.turn": "CHAIN",
        "query.rewrite": "LLM",
        "retrieve": "RETRIEVER",
        "embed": "EMBEDDING",
        "retrieve.dense": "RETRIEVER",
        "retrieve.bm25": "RETRIEVER",
        "retrieve.fuse": "CHAIN",
        "rerank": "RERANKER",
        "generate": "LLM",
        "verify.citations": "EVALUATOR",
        "judge": "LLM",
    }
    # Fusing rankings, reranking and judging a whole answer are no operation the conventions name.
    assert {name: found.get("gen_ai.operation.name") for name, found in attributes.items()} == {
        "chat.turn": "invoke_workflow",
        "query.rewrite": "chat",
        "retrieve": "retrieval",
        "embed": "embeddings",
        "retrieve.dense": "retrieval",
        "retrieve.bm25": "retrieval",
        "retrieve.fuse": None,
        "rerank": None,
        "generate": "chat",
        "verify.citations": None,
        "judge": "chat",
    }


def test_each_call_to_another_service_is_a_client_span_and_every_other_span_internal(monkeypatch):
    _, spans = served(monkeypatch)
    # The provider's model for the rewrite, generate and each judge, the embedding endpoint for the
    # query's vector, the reranking one for the candidates, and Postgres for each retrieval arm.
    calls = {
        "query.rewrite",
        "generate",
        "judge",
        "embed",
        "rerank",
        "retrieve.dense",
        "retrieve.bm25",
    }
    assert {name: span.kind for name, span in named(spans).items()} == {
        name: SpanKind.CLIENT if name in calls else SpanKind.INTERNAL for name, _ in TREE
    }


def test_the_query_is_embedded_once_under_retrieve_not_in_the_dense_arm(monkeypatch):
    embedded_under = []
    queries = Fake.queries

    def watched(self, texts):
        embedded_under.append(getattr(trace.get_current_span(), "name", None))
        return queries(self, texts)

    monkeypatch.setattr(Fake, "queries", watched)
    _, spans = served(monkeypatch)
    names = {span.context.span_id: span.name for span in spans}
    # Nothing warms a hosted embedder as the stages are built, so the turn's query is the only one,
    # embedded in a span of its own under retrieve, beside the dense arm rather than inside it.
    assert embedded_under == ["embed"]
    assert names[named(spans)["embed"].parent.span_id] == "retrieve"


def test_no_database_connection_is_open_while_a_turn_calls_another_service(monkeypatch):
    open_during = []

    class Counted(Database):
        """A fake connection counting how many of its kind are open."""

        open = 0

        def __init__(self):
            super().__init__()
            Counted.open += 1

        def close(self):
            Counted.open -= 1

    queries, answer = Fake.queries, answering(*ANSWERS)

    def embedding(self, texts):
        open_during.append(("embed", Counted.open))
        return queries(self, texts)

    def respond(handler):
        open_during.append(("provider", Counted.open))
        answer(handler)

    monkeypatch.setattr(Fake, "queries", embedding)
    response = chatted(monkeypatch, respond=respond, database=Counted)
    assert response.status_code == 200, response.text
    # The rewrite, the query's embedding, the rerank, generation and the one judge call, each with
    # no connection open.
    assert open_during == [("provider", 0), ("embed", 0), *[("provider", 0)] * 3]


def test_a_rewritten_turn_embeds_once_searches_each_query_fuses_once_and_reranks_the_question(
    monkeypatch,
):
    embedded, seen, queries = [], [], Fake.queries

    def embedding(self, texts):
        embedded.append(list(texts))
        return queries(self, texts)

    monkeypatch.setattr(Fake, "queries", embedding)
    answers = ((200, json.dumps(SPLIT).encode()), *ANSWERS[1:])
    response, spans = served(monkeypatch, respond=answering(*answers, seen=seen))
    assert response.status_code == 200, response.text
    # One embedding request for both queries, both arms for each under its index, one fusion, and
    # a rerank of the fused chunks against the question alone, whose score a citation gives.
    assert embedded == [[QUESTION, "age of the ford"]]
    names = ("retrieve.bm25", "retrieve.dense")
    arms = sorted((s.name, s.attributes["rag.query.index"]) for s in spans if s.name in names)
    assert arms == [(name, index) for name in names for index in (0, 1)]
    assert [s.name for s in spans].count("retrieve.fuse") == 1
    [reranked] = [body for path, _, body in seen if path.startswith("/v1/inference/")]
    assert set(reranked["queries"]) == {QUESTION}
    assert response.json()["citations"][0]["score"] == 0.9


def test_a_declined_question_is_answered_with_no_citation_no_ratio_and_no_judge_call(monkeypatch):
    declined = "The passages do not answer the question."
    refusal = reply({"answer": declined, "claims": []}, GENERATOR, GENERATED["usage"])
    seen = []
    respond = answering(*LEAD, (200, json.dumps(refusal).encode()), seen=seen)
    response, spans = served(monkeypatch, respond=respond)
    assert response.status_code == 200, response.text
    body = response.json()
    # A refusal is an ordinary answer: its sentence as written with no marker, no citation, and no
    # ratio, since a ratio over no citations does not exist.
    assert (body["answer"], body["citations"], body["citation_supported_ratio"]) == (
        declined,
        [],
        None,
    )
    # Nothing cited is nothing judged: the provider saw the rewrite, the rerank and generation.
    assert [path for path, _, _ in seen] == [
        "/chat/completions",
        f"/v1/inference/{retrieval.RERANKER_MODEL}",
        "/chat/completions",
    ]
    assert "judge" not in {span.name for span in spans}
    # The cost test's figures less the judge's: $0.0001173 + $0.00000027 + $0.000003 + $0.000225 is
    # $0.00034557, and the tokens 450 + 1,000 = 1,450 in and 83 + 200 = 283 out.
    assert body["usage"] == {
        "input_tokens": 1450,
        "output_tokens": 283,
        "cost_usd": pytest.approx(0.00034557),
    }


def test_a_lock_refused_to_a_sub_querys_connection_fails_the_served_turn_as_internal(
    monkeypatch, caplog
):
    class Queued(Database):
        """A reingest waits behind the leading connection's lock, so each later one is refused."""

        def execute(self, statement, params=None):
            if statement == retrieval.LOCK_NOWAIT:
                raise psycopg.errors.LockNotAvailable('could not obtain lock on relation "chunks"')
            return super().execute(statement, params)

    seen = []
    respond = answering((200, json.dumps(SPLIT).encode()), seen=seen)
    response, spans = served(monkeypatch, respond=respond, database=Queued)
    # Neither the request nor a provider failed: the service's own index is changing beneath it.
    enveloped(response, 500, "internal")
    [record] = logged(caplog)
    assert record.getMessage().splitlines()[0].endswith("answered 500 internal LockNotAvailable")
    [retrieved] = [span for span in spans if span.name == "retrieve"]
    assert retrieved.attributes["error.type"] == "LockNotAvailable"
    # The turn fails rather than going on without its sub-query: the rewrite is the only call that
    # reached a provider, so nothing was reranked, generated or judged.
    assert [path for path, _, _ in seen] == ["/chat/completions"]


def test_the_turn_names_its_workflow_route_and_session(monkeypatch):
    _, spans = served(monkeypatch, session_id="s-1")
    turn = named(spans)["chat.turn"].attributes
    expected = {
        "gen_ai.workflow.name": "full",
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
    response, spans = served(monkeypatch, answers=[*LEAD, *answers, ANSWERS[-1]])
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


def test_a_turns_cost_adds_its_rewrite_embedding_and_rerank_to_generation_and_judging(monkeypatch):
    response, spans = served(monkeypatch)
    assert response.status_code == 200, response.text
    # Per million tokens: the rewrite 450 x $0.15 + 83 x $0.60, $0.0001173; the embedding 27 x
    # $0.010, $0.00000027, the fake counting the question's 27 characters; the rerank 300 x
    # $0.010, $0.000003; generation 400 x $0.15 + 600 cached x $0.075 + 200 x $0.60, $0.000225;
    # the judge 400 x $0.80 + 6 x $4.00, $0.000344. They sum to $0.00068957. The tokens count the
    # language-model calls alone: 450 + 1,000 + 400 = 1,850 in and 83 + 200 + 6 = 289 out.
    assert response.json()["usage"] == {
        "input_tokens": 1850,
        "output_tokens": 289,
        "cost_usd": pytest.approx(0.00068957),
    }
    embed = named(spans)["embed"].attributes
    assert (embed["gen_ai.usage.input_tokens"], embed["app.cost_usd"]) == (
        27,
        pytest.approx(0.00000027),
    )


def test_a_turn_whose_embedding_went_uncounted_is_served_with_its_cost_unknown(monkeypatch):
    queries = Fake.queries

    def uncounted(self, texts):
        return queries(self, texts)[0], None

    monkeypatch.setattr(Fake, "queries", uncounted)
    response, spans = served(monkeypatch)
    assert response.status_code == 200, response.text
    # The tokens count the language-model calls as before, but the cost has an unknown part, so it
    # is unknown, and the embed span records neither figure rather than a zero.
    assert response.json()["usage"] == {
        "input_tokens": 1850,
        "output_tokens": 289,
        "cost_usd": None,
    }
    embed = named(spans)["embed"].attributes
    assert {"gen_ai.usage.input_tokens", "app.cost_usd"}.isdisjoint(embed)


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
    response, spans = served(monkeypatch, answers=(*LEAD, *FAILING))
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
    ("answers", "called"), [((*LEAD, *FAILING), "generate"), ((*ANSWERS[:3], *FAILING), "judge")]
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


# The attribute the Collector keeps every trace by that holds a span with it true.
FLAG = "app.guard.flagged"
COLLECTOR = Path(__file__).resolve().parents[2] / "ops" / "otel-collector.yaml"
NUL = reply({"sub_queries": ["age of the\x00 ford"]}, GENERATOR, REWRITTEN["usage"])
REPEAT = reply({"sub_queries": [QUESTION]}, GENERATOR, REWRITTEN["usage"])
# 17 claims, one past the cap; then a reply whose answer fails another check of the same schema.
CLAIMS = [{"text": FORD, "source_id": "c1"}]
CAPPED = reply({"answer": FORD, "claims": CLAIMS * 17}, GENERATOR, GENERATED["usage"])
WORDLESS = reply({"answer": "...", "claims": CLAIMS}, GENERATOR, GENERATED["usage"])
LIMITED = (429, json.dumps({"error": {"message": SECRET}}).encode())


def ok(completion):
    """The provider's 200 carrying `completion`."""
    return 200, json.dumps(completion).encode()


# Each turn: the search terms counted, if not the usual, the provider's answers, the turn's status
# and the spans flagged.
GUARDED = {
    "nothing refused": (None, ANSWERS, 200, ()),
    "the question past the term cap": ([(33,)], ANSWERS, 400, ("retrieve",)),
    "a sub-query past the term cap": ([(2,), (33,)], (ok(SPLIT), *ANSWERS[1:]), 200, ("retrieve",)),
    "a sub-query holding a nul": (None, (ok(NUL), *ANSWERS[1:]), 200, ("query.rewrite",)),
    "a sub-query repeating the question": (None, (ok(REPEAT), *ANSWERS[1:]), 200, ()),
    "a reply past the claim cap": (None, (*LEAD, ok(CAPPED), *ANSWERS[2:]), 200, ("generate",)),
    "a reply with no word": (None, (*LEAD, ok(WORDLESS), *ANSWERS[2:]), 200, ()),
    "the rewrite's rate limit": (None, (LIMITED,), 429, ("query.rewrite",)),
    "the reranker's rate limit": (None, (LEAD[0], LIMITED), 429, ("rerank",)),
    "the generator's rate limit": (None, (*LEAD, LIMITED), 429, ("generate",)),
    "the judge's rate limit": (None, (*ANSWERS[:3], LIMITED), 429, ("judge",)),
    "the generator's server error": (None, (*LEAD, *FAILING), 502, ()),
}


@pytest.mark.parametrize(("terms", "answers", "status", "flagged"), GUARDED.values(), ids=GUARDED)
def test_a_guard_that_refuses_flags_the_span_it_refused_in_and_nothing_else_flags_one(
    monkeypatch, terms, answers, status, flagged
):
    if terms is not None:
        monkeypatch.setitem(ROWS, retrieval.TERMS, terms)
    response, spans = served(monkeypatch, answers=answers)
    assert response.status_code == status
    flags = [(span.name, span.attributes[FLAG]) for span in spans if FLAG in span.attributes]
    # True as a boolean, the one value the Collector's policy matches.
    assert sorted(flags) == [(name, True) for name in flagged]
    assert all(value is True for _, value in flags)


def test_the_flag_is_the_attribute_the_collectors_guard_policy_keeps_a_trace_by():
    policies = COLLECTOR.read_text().split("      - name: ")
    [guarded] = [policy for policy in policies if policy.startswith("guard-flagged\n")]
    assert f"key: {FLAG}\n" in guarded and "value: true\n" in guarded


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
    response, spans = served(monkeypatch, answers=(*LEAD, *FAILING), capture=True)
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
    # The rewrite reaches no server, falls back, and leaves the rest of the answers to the others.
    response, spans = served(monkeypatch, base_url=url, answers=ANSWERS[1:])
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


@pytest.mark.parametrize(
    "variable", ["OTEL_EXPORTER_OTLP_TRACES_HEADERS", "OTEL_EXPORTER_OTLP_HEADERS"]
)
@pytest.mark.parametrize(
    "value",
    [
        # The SDK's parse logs the first two, refused for the colon and the quote; it decodes the
        # third's %0A into the header, which its transport refuses and logs at every export.
        "Authorization: Basic fake-secret",
        'Authorization=Basic "fake-secret"',
        "Authorization=Basic%20fake-secret%0Aagain",
    ],
)
def test_install_refuses_exporter_headers_the_sdk_would_log_before_it_reads_them(
    monkeypatch, caplog, variable, value
):
    unset(monkeypatch)
    monkeypatch.setenv(variable, value)
    with pytest.raises(RuntimeError) as refused:
        telemetry.install(SETTINGS.git_sha)
    assert str(refused.value) == (
        f"{variable} holds a header the OpenTelemetry exporter would log, secret and all, rather"
        " than send; its value is not shown; see .env.example"
    )
    assert refused.value.__cause__ is refused.value.__context__ is None
    assert "fake-secret" not in caplog.text


@pytest.mark.parametrize(
    "value",
    ["Authorization=Basic%20ZmFrZQ%3D%3D", "Authorization=Basic ZmFrZQ==, x-langfuse-ingestion=4"],
)
def test_install_accepts_exporter_headers_the_sdk_sends_as_written(monkeypatch, caplog, value):
    unset(monkeypatch)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", value)
    telemetry.install(SETTINGS.git_sha)
    trace.get_tracer_provider().shutdown()
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []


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
