"""Exercise every route of the API running at a URL, stopping paid requests at a spend cap.

Run as `python -m tests.contract.smoke URL QUESTIONS CAP_USD`. Each body is checked against the
contract's own models. Two chats and a comparison are asked, each charged what it reported or else
the most it could have cost, rung by rung for the comparison, and none is asked once a charge is
unbounded or could pass the cap; one not asked, or a rung that failed, fails the run.
"""

import http.client
import itertools
import json
import math
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, ValidationError

from app import generation, retrieval, rewrite, schemas, verification
from ingest.build_index import RERANK_CANDIDATES
from tests.contract.fakes import GOLDEN

TIMEOUT_S = 300.0
INDENT = " " * 24
HEALTH = (
    "git_sha index_version doc_count chunk_count generator_model embedding_model reranker_model"
)
CHAT = "model index_version latency_ms trace_id citation_supported_ratio usage"
# The rungs a comparison answers with, as the contract names them.
RUNGS = get_args(schemas.Rung.model_fields["name"].annotation)
# Each model's context window in tokens, which bounds what one request to it can read, as Groq's
# model pages and DeepInfra's model records gave them on 2026-10-20. A model missing here has no
# bound, so a chat on it whose cost went unreported stops the run.
CONTEXT_TOKENS = {
    "openai/gpt-oss-120b": 131_072,
    "qwen/qwen3.8-27b": 131_072,
    "Qwen/Qwen3-Embedding-0.6B": 32_768,
    "Qwen/Qwen3-Reranker-0.6B": 32_768,
}


def parsed(raw: bytes) -> Any:
    """`raw` read as JSON, None if it is not."""
    try:
        return json.loads(raw)
    except ValueError:
        return None


def call(url: str, method: str, path: str, body: dict | None = None) -> tuple[int | None, Any]:
    """The status and JSON body of one request to the API at `url`.

    A body that is not JSON is None, and so is the status of a request that got no response.
    """
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    sent = urllib.request.Request(url + path, data, headers, method=method)
    try:
        try:
            with urllib.request.urlopen(sent, timeout=TIMEOUT_S) as response:
                return response.status, parsed(response.read())
        except urllib.error.HTTPError as error:
            return error.code, parsed(error.read())
    except (OSError, http.client.HTTPException):
        return None, None


def head(method: str, path: str, status: int) -> str:
    """The start of a request's first line: its method, path and status in fixed columns."""
    return f"{method:4} {path:13} {status}  "


def fields(body: dict, keys: str) -> str:
    """Each of the space-separated `keys` of `body` as key=value, a missing one as None."""
    return " ".join(f"{key}={body.get(key)}" for key in keys.split())


def code(reply: Any) -> str | None:
    """The error code of an envelope, and None for any other body."""
    error = reply.get("error") if isinstance(reply, dict) else None
    return error.get("code") if isinstance(error, dict) else None


def came(got: int | None, reply: Any) -> str:
    """What came back from a request that failed its check."""
    if got is None:
        return "no response"
    return "a body that is not JSON" if reply is None else code(reply) or "another body"


def two_questions(path: Path) -> list[str] | None:
    """The first two questions of the JSON-lines file at `path`, None unless it holds two."""
    try:
        with path.open(encoding="utf-8") as lines:
            found = [json.loads(line)["question"] for line in itertools.islice(lines, 2)]
    except (OSError, ValueError, LookupError, TypeError):
        return None
    return found if len(found) == 2 and all(isinstance(q, str) for q in found) else None


def _written(model: str, tokens: int) -> float | None:
    """The most one completion by `model` bills: its whole context read and `tokens` written."""
    price, window = generation.PRICES.get(model), CONTEXT_TOKENS.get(model)
    if price is None or window is None:
        return None
    return window * price.input + tokens * price.output


def _read(model: str, prices: Mapping[str, float], texts: int) -> float | None:
    """The most one call by `model` bills for reading `texts` inputs, each its context long."""
    price, window = prices.get(model), CONTEXT_TOKENS.get(model)
    return None if price is None or window is None else texts * window * price


def _answering(models: Mapping[str, str], citations: list) -> list[float | None]:
    """The most each call of an answer bills: generation's attempts and a judge call a citation."""
    return [
        *[_written(models["generator"], generation.MAX_OUTPUT_TOKENS)] * generation.ATTEMPTS,
        *[_written(models["judge"], verification.MAX_OUTPUT_TOKENS)] * len(citations),
    ]


def ceiling(meta: dict | None, answer: dict) -> float | None:
    """The most the chat that gave `answer` could have cost, None if a call of it has no bound.

    It counts the calls `meta` says the service makes: generation's attempts, a judge call for each
    citation, the query's embedding, the rewrite and its sub-queries under `full`, and the rerank.
    """
    if meta is None:
        return None
    models = {role: model["id"] for role, model in meta["models"].items()}
    full = meta["pipeline"] == "full"
    texts = 1 + (rewrite.MAX_SUB_QUERIES if full else 0)
    calls = [
        *_answering(models, answer["citations"]),
        _read(models["embedding"], retrieval.EMBEDDING_PRICES, texts),
    ]
    if full:
        calls.append(_written(models["generator"], rewrite.MAX_OUTPUT_TOKENS))
    if "reranker" in models:
        calls.append(_read(models["reranker"], retrieval.RERANKER_PRICES, RERANK_CANDIDATES))
    return None if None in calls else sum(calls)


def rung_ceiling(meta: dict | None, rung: dict) -> float | None:
    """The most a comparison's `rung` could have cost, None if it failed or a call has no bound.

    `full` is the chat's pipeline; `hybrid` embeds the query alone before answering, and `bm25`
    searches with no call at all. A rung that failed lists no citations to count judge calls by.
    """
    if meta is None or rung["error"] is not None:
        return None
    if rung["name"] == "full":
        return ceiling(meta, rung)
    models = {role: model["id"] for role, model in meta["models"].items()}
    calls = _answering(models, rung["citations"])
    if rung["name"] == "hybrid":
        calls.append(_read(models["embedding"], retrieval.EMBEDDING_PRICES, 1))
    return None if None in calls else sum(calls)


def main(
    url: str,
    questions: Path,
    cap: float,
    send: Callable[[str, str, str, dict | None], tuple[int | None, Any]] = call,
) -> int:
    if not (cap > 0 and math.isfinite(cap)):
        print(f"FAILED: the cap must be a positive, finite number of dollars, not {cap}")
        return 1
    failures = []

    def asked(method, path, status, shape: type[BaseModel], body=None) -> dict | None:
        """The body of a request whose status and shape are what the contract says, else None.

        A request that fails its check is counted, and printed with what came back instead.
        """
        got, reply = send(url, method, path, body)
        try:
            checked = shape.model_validate(reply).model_dump()
        except ValidationError:
            checked = None
        if checked is not None and got == status:
            return checked
        failures.append(f"{method} {path}")
        wanted = f"wanted {status} with a {shape.__name__}, got {came(got, reply)}"
        print(head(method, path, got) + f"FAILED: {wanted}")
        return None

    if health := asked("GET", "/v1/health", 200, schemas.Health):
        print(head("GET", "/v1/health", 200) + fields(health, HEALTH))
        print(f"{INDENT}corpus={health['corpus']}")
    if meta := asked("GET", "/v1/meta", 200, schemas.Meta):
        roles = meta["models"].items()
        print(head("GET", "/v1/meta", 200) + fields(meta, "pipeline limits"))
        print(INDENT + " ".join(f"{role}={m['id']} ({m['license']})" for role, m in roles))
    got, spec = send(url, "GET", "/openapi.json", None)
    same = got == 200 and spec == json.loads(GOLDEN.read_text(encoding="utf-8"))
    if not same:
        failures.append("GET /openapi.json")
    verdict = "matches" if same else "FAILED: differs from"
    print(head("GET", "/openapi.json", got) + f"{verdict} {GOLDEN.name}")
    if refused := asked("POST", "/v1/chat", 400, schemas.Envelope, {"query": ""}):
        print(head("POST", "/v1/chat", 400) + f"empty query: {code(refused)}")
    if unrouted := asked("GET", "/v1/nowhere", 404, schemas.Envelope):
        print(head("GET", "/v1/nowhere", 404) + str(code(unrouted)))

    if (asks := two_questions(questions)) is None:
        failures.append(f"two questions from {questions.name}")
        print(f"FAILED: {questions} does not hold two questions, so no chat was asked")
        asks = []
    chats = zip(asks, [{}, {"top_k": 4, "session_id": "smoke"}])
    costs: list[float | None] = []
    charged: list[float | None] = []
    for n, (question, options) in enumerate(chats, 1):
        # A comparison NaN cannot pass, so a cost no sum can be made of stops the run too.
        within = None not in charged and sum(charged) + max(charged, default=0.0) <= cap
        if not within:
            failures.append(f"paid chat {n}")
            reason = "a chat so far has no bound, or the spend could pass the cap"
            print(f"FAILED: paid chat {n} not asked: {reason}")
            break
        body = {"query": question, **options}
        answer = asked("POST", "/v1/chat", 200, schemas.ChatResponse, body)
        costs.append(answer["usage"]["cost_usd"] if answer else None)
        # The cap is a guard, so a cost the API could not report is charged the most the chat
        # could have cost; a chat with no answer to bound it by has no charge at all.
        unreported = answer is not None and costs[-1] is None
        charged.append(ceiling(meta, answer) if unreported else costs[-1])
        if answer is None:
            continue
        print(head("POST", "/v1/chat", 200) + f"question {n} of {questions.name} {options}")
        print(INDENT + fields(answer, CHAT))
        for c in answer["citations"]:
            supported = "supported" if c["supported"] else "unsupported"
            print(
                f"{INDENT}[{c['marker']}] chunk {c['chunk_id']}, page {c['source_doc_id']}"
                f" ({c['page_title']}), score {c['score']:.6f}, {supported}"
            )
        print(f"{INDENT}answer: {answer['answer']}")

    chatted, compared = len(costs), None
    # A comparison answers with every rung, so the dearest chat so far stands in for each one.
    within = None not in charged and sum(charged) + len(RUNGS) * max(charged, default=0.0) <= cap
    if asks and not within:
        failures.append("paid comparison")
        reason = "a chat so far has no bound, or the spend could pass the cap"
        print(f"FAILED: paid comparison not asked: {reason}")
    elif asks:
        body = {"query": asks[0]}
        compared = asked("POST", "/v1/compare", 200, schemas.CompareResponse, body)
        rungs = compared["rungs"] if compared else []
        reported = [rung["usage"]["cost_usd"] for rung in rungs]
        each = [rung_ceiling(meta, r) if c is None else c for r, c in zip(rungs, reported)]
        costs.append(None if not rungs or None in reported else sum(reported))
        charged.append(None if not rungs or None in each else sum(each))
    if compared:
        print(head("POST", "/v1/compare", 200) + f"question 1 of {questions.name}")
        print(INDENT + fields(compared, "latency_ms trace_id"))
        for rung in compared["rungs"]:
            if rung["error"] is not None:
                failures.append(f"rung {rung['name']}")
            outcome = "answered" if rung["error"] is None else f"FAILED: {rung['error']['code']}"
            print(
                f"{INDENT}{rung['name']}: {outcome}, {len(rung['passage_titles'])} passages,"
                f" {len(rung['citations'])} citations, latency_ms={rung['latency_ms']},"
                f" cost_usd={rung['usage']['cost_usd']}"
            )
    total = "unknown" if None in costs else f"${sum(costs):.8f}"
    bounded = "no bound" if None in charged else f"${sum(charged):.8f}"
    print(
        f"paid: {chatted} chats and {len(costs) - chatted} comparison, {total} as the API reported"
        f" it, {bounded} charged against a ${cap} cap"
    )
    print("FAILED: " + ", ".join(failures) if failures else "every check passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])))
