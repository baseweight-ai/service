"""Fetch the KILT subset that ingest indexes, with the arguments that produced it.

The subset keeps every page the committed question set cites as provenance and fills the rest of
CAP with distractors sampled under SEED. It is written to OUT with its manifest.

Run with `make fetch` or `uv run python -m corpora.kilt.pipeline`.
"""

import json
from pathlib import Path

from ingest.fetch import fetch

from .select import OUT as QUESTIONS
from .source import PINNED_HEADERS, URL, page_id

CAP = 5_787
SEED = 0
OUT = Path(__file__).parents[2] / "data"


def main(out: Path = OUT) -> None:
    with QUESTIONS.open(encoding="utf-8") as f:
        gold = {page["page_id"] for line in f for page in json.loads(line)["provenance"]}
    manifest = fetch(URL, PINNED_HEADERS, page_id, gold=gold, cap=CAP, out=out, seed=SEED)
    print(
        f"wrote {manifest['gold_pages']} gold and {manifest['distractor_pages']} distractor pages"
        f" to {out}, sha256 {manifest['sha256']}"
    )


if __name__ == "__main__":
    main()
