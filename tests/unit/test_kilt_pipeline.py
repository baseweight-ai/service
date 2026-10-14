from pathlib import Path
from unittest.mock import create_autospec

from corpora.kilt import PINNED_HEADERS, URL, page_id, pipeline
from ingest.fetch import fetch
from tests.unit.test_select_questions import committed

ROOT = Path(__file__).resolve().parents[2]


def test_the_committed_caller_passes_the_recorded_cap_seed_and_page_set(monkeypatch):
    manifest = {"gold_pages": 0, "distractor_pages": 0, "sha256": ""}
    recorder = create_autospec(fetch, return_value=manifest)
    monkeypatch.setattr(pipeline, "fetch", recorder)
    pipeline.main()
    gold = {page["page_id"] for q in committed() for page in q["provenance"]}
    assert len(gold) == 733
    # floor(0.6 * 1,073,741,824 / 111,308) = floor(5,787.95) = 5,787 pages.
    recorder.assert_called_once_with(
        URL, PINNED_HEADERS, page_id, gold=gold, cap=5_787, out=ROOT / "data", seed=0
    )
