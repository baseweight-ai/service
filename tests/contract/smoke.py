"""Exercise every route of the API running at a URL, stopping paid chats at a spend cap.

Run as `python -m tests.contract.smoke URL QUESTIONS CAP_USD`. Each body is checked against the
contract's own models. A chat reports what it cost, so no chat is asked once the dearest so far
could take the total past the cap, or once a chat's cost went unreported; a chat not asked, like
any other check not passed, fails the run.
"""

import http.client
import itertools
import json
import math
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from app import schemas
from tests.contract.fakes import GOLDEN

TIMEOUT_S = 300.0
# A request's lines after its first start under the text that follows its method, path and status.
INDENT = " " * 24
HEALTH = (
    "git_sha index_version doc_count chunk_count generator_model embedding_model reranker_model"
)
CHAT = "model index_version latency_ms trace_id citation_supported_ratio usage"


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
        # Refused, reset, timed out or cut short.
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
    # What each chat asked so far reported it cost, None where it reported none.
    costs: list[float | None] = []
    for n, (question, options) in enumerate(chats, 1):
        # A comparison NaN cannot pass, so a cost no sum can be made of stops the run too.
        within = None not in costs and sum(costs) + max(costs, default=0.0) <= cap
        if not within:
            failures.append(f"paid chat {n}")
            reason = "the spend so far is unknown or could pass the cap"
            print(f"FAILED: paid chat {n} not asked: {reason}")
            break
        body = {"query": question, **options}
        answer = asked("POST", "/v1/chat", 200, schemas.ChatResponse, body)
        costs.append(answer["usage"]["cost_usd"] if answer else None)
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
    total = "unknown" if None in costs else f"${sum(costs):.8f}"
    print(f"paid: {len(costs)} chats, {total} as the API reported it, against a ${cap} cap")
    print("FAILED: " + ", ".join(failures) if failures else "every check passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])))
