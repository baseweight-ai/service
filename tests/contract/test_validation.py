"""A chat request is checked at its boundaries before anything is retrieved or paid for."""

import json

import pytest

from tests.contract.fakes import Service, client, posted


def chat(body):
    """The status of `body` posted to /v1/chat, and the fake service that served it."""
    service = Service()
    return posted(service, body).status_code, service


@pytest.mark.parametrize("length, status", [(0, 400), (1, 200), (2000, 200), (2001, 400)])
def test_a_query_holds_1_to_2000_characters(length, status):
    # "é" is one character in two UTF-8 bytes, so the bound counts characters, not bytes.
    query = "é" * length
    answered, service = chat({"query": query})
    assert answered == status
    # The bound is what caps a query's BM25 terms, so a refused query reaches no stage.
    assert service.questions == ([query] if status == 200 else [])
    assert len(service.connections) == (1 if status == 200 else 0)


@pytest.mark.parametrize("top_k, status", [(0, 400), (1, 200), (8, 200), (9, 400)])
def test_top_k_is_1_to_8_and_is_how_many_chunks_the_prompt_takes(top_k, status):
    answered, service = chat({"query": "Where is Larkmoor?", "top_k": top_k})
    assert answered == status
    assert [len(chunks) for _, chunks, _ in service.prompts] == ([top_k] if status == 200 else [])


@pytest.mark.parametrize("extra", [{}, {"top_k": None}, {"session_id": "s-1"}])
def test_without_top_k_the_prompt_takes_8_of_the_10_fused_chunks(extra):
    answered, service = chat({"query": "Where is Larkmoor?", **extra})
    assert answered == 200
    assert [len(chunks) for _, chunks, _ in service.prompts] == [8]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": None},
        {"query": 7},
        {"query": "q", "top_k": "8"},
        {"query": "q", "top_k": 8.0},
        {"query": "q", "top_k": True},
        {"query": "q", "session_id": 7},
        {"query": "q", "topk": 8},
        ["q"],
    ],
)
def test_a_body_outside_the_schema_is_refused_without_coercion(body):
    answered, service = chat(body)
    assert answered == 400
    assert service.connections == []


@pytest.mark.parametrize(
    "query, status", [("a\x00b", 400), ("a\ud800b", 400), ("tab\there,\nnewline", 200)]
)
def test_a_query_postgres_text_cannot_store_is_refused_before_any_stage(query, status):
    # Postgres text holds no NUL and UTF-8 no lone surrogate; a tab or a newline is ordinary text.
    # Each goes as a JSON escape, as a client sends it: the test client cannot encode a surrogate.
    service = Service()
    sent = json.dumps({"query": query})
    headers = {"Content-Type": "application/json"}
    assert client(service).post("/v1/chat", content=sent, headers=headers).status_code == status
    assert service.questions == ([query] if status == 200 else [])


@pytest.mark.parametrize("length, status", [(128, 200), (129, 400)])
def test_a_session_id_holds_at_most_128_characters(length, status):
    answered, service = chat({"query": "Where is Larkmoor?", "session_id": "s" * length})
    assert answered == status
    assert len(service.connections) == (1 if status == 200 else 0)
