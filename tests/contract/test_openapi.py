"""The committed openapi.json is the schema the app generates, and names what the contract names."""

import json
from pathlib import Path

from tests.contract.fakes import Service, client

GOLDEN = Path(__file__).parents[2] / "openapi.json"
# Each shape's fields as the contract lists them, plus the meta limits it names.
CONTRACT = {
    "ChatRequest": "query session_id top_k",
    "ChatResponse": "answer citations citation_supported_ratio trace_id model index_version usage"
    " latency_ms",
    "Citation": "marker chunk_id source_doc_id page_title url snippet score supported",
    "Usage": "input_tokens output_tokens cost_usd",
    "Health": "status git_sha index_version generator_model embedding_model reranker_model corpus"
    " doc_count chunk_count",
    "Limits": "max_turns_per_hour max_output_tokens max_steps",
    "Envelope": "error",
    "Error": "code message request_id",
}
CODES = "rate_limited budget_exhausted invalid_request upstream_error internal"


def test_the_generated_schema_is_the_committed_golden_file():
    # Any change to a request, response or error shape changes the schema and fails here.
    assert client(Service()).app.openapi() == json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_the_golden_file_holds_the_contracts_routes_and_fields():
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    shapes = golden["components"]["schemas"]
    assert set(golden["paths"]) == {"/v1/health", "/v1/meta", "/v1/chat"}
    for name, listed in CONTRACT.items():
        assert set(shapes[name]["properties"]) == set(listed.split()), name
    assert set(shapes["Error"]["properties"]["code"]["enum"]) == set(CODES.split())
    # Every non-2xx is the envelope, so no route documents FastAPI's own 422 body.
    responses = [op["responses"] for path in golden["paths"].values() for op in path.values()]
    assert not any("422" in documented for documented in responses)
    assert "HTTPValidationError" not in shapes
    # Docstrings are notes on the code, so none is published as a shape's description.
    assert [name for name, shape in shapes.items() if "description" in shape] == []
