"""Fetch the KILT subset that ingest indexes, with the arguments that produced it, and ingest it.

The subset keeps every page the committed question set cites as provenance and fills the rest of
CAP with distractors sampled under SEED. It is written to OUT with its manifest.

Ingest is given KILT's parse step, the embedding model's tokenizer at its pinned revision, the
paragraphs the question set cites as gold, and BUDGET, the share of the deployed store's
STORAGE_LIMIT that CAP was sized to fill.

Run with `make fetch` or `uv run python -m corpora.kilt.pipeline`, and with `make ingest` or
`uv run python -m corpora.kilt.pipeline ingest`.
"""

import json
import sys
from pathlib import Path

from ingest.fetch import SUBSET, fetch
from ingest.run_ingest import connect, on_disk, pretrained, report, run_ingest

from .parse import parse
from .select import OUT as QUESTIONS
from .source import PINNED_HEADERS, URL, page_id

CAP = 5_787
SEED = 0
OUT = Path(__file__).parents[2] / "data"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
STORAGE_LIMIT = 1 << 30
BUDGET = STORAGE_LIMIT * 3 // 5


def main(out: Path = OUT) -> None:
    manifest = fetch(URL, PINNED_HEADERS, page_id, gold=set(_cited()), cap=CAP, out=out, seed=SEED)
    print(
        f"wrote {manifest['gold_pages']} gold and {manifest['distractor_pages']} distractor pages"
        f" to {out}, sha256 {manifest['sha256']}"
    )


def ingest() -> None:
    gold = _cited()
    with connect() as conn:
        tokenize = pretrained(EMBEDDING_MODEL, EMBEDDING_REVISION)
        ingested = run_ingest(OUT / SUBSET, parse, tokenize, gold=gold, conn=conn)
        size = on_disk(conn)
    print(report(ingested, size, budget=BUDGET, limit=STORAGE_LIMIT))


def _cited() -> dict[str, set[int]]:
    """Each page the committed question set cites as provenance, with the paragraph ids it cites."""
    cited: dict[str, set[int]] = {}
    with QUESTIONS.open(encoding="utf-8") as f:
        for line in f:
            for page in json.loads(line)["provenance"]:
                cited.setdefault(page["page_id"], set()).update(page["paragraph_ids"])
    return cited


STEPS = {"fetch": main, "ingest": ingest}

if __name__ == "__main__":
    STEPS[sys.argv[1] if sys.argv[1:] else "fetch"]()
