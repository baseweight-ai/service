"""Select the golden_kilt question set from KILT's HotpotQA and NQ validation tasks.

Each task file is fetched from its pinned URL and refused unless its sha256 matches the pin. A
question is a candidate when its outputs cite at least one paragraph; ADR 0001 found every
candidate's provenance in the knowledge source, so the corpus is not read here. Within each task,
candidates are ranked by the sha256 of seed, task and KILT id, and the first PER_TASK are kept.
TriviaQA is not in TASKS and is never read.

Run with `uv run python -m evals.select_questions`.
"""

import hashlib
import json
import urllib.request
from collections.abc import Sequence
from pathlib import Path

SEED = 0
PER_TASK = 200
TASKS = {
    "hotpotqa": (
        "https://dl.fbaipublicfiles.com/KILT/hotpotqa-dev-kilt.jsonl",
        "7f2efbc22c462eb5710e5ecd99447702e7f48203eecd4489bf32a332389d70b6",
    ),
    "nq": (
        "https://dl.fbaipublicfiles.com/KILT/nq-dev-kilt.jsonl",
        "1bcdb150fb10504bd80b915730cde1b384c21647bcf14a4592e4e5df42cc6dfb",
    ),
}
OUT = Path(__file__).with_name("golden_kilt_questions.jsonl")


def fetch(url: str, sha256: str) -> bytes:
    """The file at `url`, refused unless its sha256 is `sha256`."""
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{url} has sha256 {digest}, not the pinned {sha256}")
    return data


def question(task: str, row: dict) -> dict | None:
    """A task file row as a question citing pages and paragraph ids, or None if it cites none."""
    cited: dict[str, set[int]] = {}
    for output in row["output"]:
        for p in output.get("provenance", ()):
            paragraphs = range(p["start_paragraph_id"], p["end_paragraph_id"] + 1)
            cited.setdefault(p["wikipedia_id"], set()).update(paragraphs)
    if not cited or not all(cited.values()):
        return None
    return {
        "kilt_id": row["id"],
        "task": task,
        "question": row["input"],
        "provenance": [
            {"page_id": page, "paragraph_ids": sorted(cited[page])}
            for page in sorted(cited, key=int)
        ],
    }


def select(questions: Sequence[dict], seed: int = SEED) -> list[dict]:
    """The first PER_TASK questions of each task by rank, ordered by task and then KILT id."""
    selected = []
    for task in TASKS:
        pool = sorted((q for q in questions if q["task"] == task), key=lambda q: _rank(seed, q))
        if len(pool) < PER_TASK:
            raise ValueError(f"{task} has {len(pool)} candidates, fewer than {PER_TASK}")
        selected += sorted(pool[:PER_TASK], key=lambda q: q["kilt_id"])
    return selected


def _rank(seed: int, q: dict) -> str:
    return hashlib.sha256(f"{seed}:{q['task']}:{q['kilt_id']}".encode()).hexdigest()


def main() -> None:
    candidates = [
        q
        for task, (url, sha256) in TASKS.items()
        for line in fetch(url, sha256).splitlines()
        if (q := question(task, json.loads(line)))
    ]
    selected = select(candidates)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in selected)
    pages = {p["page_id"] for q in selected for p in q["provenance"]}
    print(f"{len(candidates)} candidates; wrote {len(selected)} questions, {len(pages)} pages")


if __name__ == "__main__":
    main()
