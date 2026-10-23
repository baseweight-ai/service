"""Fetch the KILT subset that ingest indexes, with the arguments that produced it, and ingest it.

BUDGET is the share of the deployed store's STORAGE_LIMIT that the index should stay within, the
rest kept as headroom; ingest and index report the size on disk as a share of BUDGET, and BUDGET
as a share of STORAGE_LIMIT.
"""

import json
import os
import sys
from functools import partial
from pathlib import Path

from ingest.build_index import build_index, sample_query, sampled
from ingest.build_index import report as index_report
from ingest.embed import Embedder, floor, secured
from ingest.fetch import SUBSET, fetch
from ingest.run_ingest import MIB, connect, on_disk, pretrained, report, run_ingest

from .parse import parse
from .select import OUT as QUESTIONS
from .source import PINNED_HEADERS, URL, page_id

CAP = 5_787
SEED = 0
OUT = Path(__file__).parents[2] / "data"
FLOORS = Path(__file__).parents[2] / "app" / "probe.toml"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"

QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
STORAGE_LIMIT = 512 * MIB
BUDGET = STORAGE_LIMIT * 3 // 5


def embedder() -> Embedder:
    """The hosted embedder for EMBEDDING_MODEL at EMBEDDING_ENDPOINT, keyed by EMBEDDING_API_KEY.

    The model is a design choice, pinned here; the endpoint and key are deployment settings. Both
    are read without the whitespace around them, such as the line break a file or a secret store
    can leave, which would otherwise travel inside the request.
    """
    names = ("EMBEDDING_ENDPOINT", "EMBEDDING_API_KEY")
    endpoint, key = (os.environ.get(name, "").strip() for name in names)
    if missing := [name for name, value in zip(names, (endpoint, key)) if not value]:
        verb = "is" if len(missing) == 1 else "are"
        raise RuntimeError(f"{' and '.join(missing)} {verb} empty or not set; see .env.example")
    return Embedder(secured("EMBEDDING_ENDPOINT", endpoint), EMBEDDING_MODEL, QUERY_PROMPT, key)


def main(out: Path = OUT) -> None:
    manifest = fetch(URL, PINNED_HEADERS, page_id, gold=set(_cited()), cap=CAP, out=out, seed=SEED)
    print(
        f"wrote {manifest['gold_pages']} gold and {manifest['distractor_pages']} distractor pages"
        f" to {out}, sha256 {manifest['sha256']}"
    )


def ingest(replace: bool = False) -> None:
    gold = _cited()
    with connect() as conn:
        tokenize = pretrained(EMBEDDING_MODEL, EMBEDDING_REVISION)
        ingested = run_ingest(OUT / SUBSET, parse, tokenize, gold=gold, conn=conn, replace=replace)
        size = on_disk(conn)
    print(report(ingested, size, budget=BUDGET, limit=STORAGE_LIMIT))


def index() -> None:
    question = json.loads(QUESTIONS.read_text(encoding="utf-8").splitlines()[0])
    gold = {page["page_id"]: set(page["paragraph_ids"]) for page in question["provenance"]}
    hosted = embedder()
    floor(hosted.provider, hosted.model, FLOORS)
    with connect() as conn:
        built = build_index(conn, hosted)
        # The build has committed what it paid for, so its figures print before the sample can fail.
        print(index_report(built, on_disk(conn), budget=BUDGET, limit=STORAGE_LIMIT), flush=True)
        sample = sample_query(conn, hosted, question["question"])
    print(f"sample question: {question['kilt_id']}")
    print(sampled(sample, gold))


def _cited() -> dict[str, set[int]]:
    """Each page the committed question set cites as provenance, with the paragraph ids it cites."""
    cited: dict[str, set[int]] = {}
    with QUESTIONS.open(encoding="utf-8") as f:
        for line in f:
            for page in json.loads(line)["provenance"]:
                cited.setdefault(page["page_id"], set()).update(page["paragraph_ids"])
    return cited


STEPS = {"fetch": main, "ingest": ingest, "reingest": partial(ingest, replace=True), "index": index}

if __name__ == "__main__":
    STEPS[sys.argv[1] if sys.argv[1:] else "fetch"]()
