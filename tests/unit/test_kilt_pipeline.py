import contextlib
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from corpora.kilt import PINNED_HEADERS, URL, page_id, pipeline
from ingest.build_index import Built
from ingest.fetch import fetch
from tests.integration.test_generation import answering, serving
from tests.unit.test_embed import embedded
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


def test_the_embedder_is_the_pinned_model_at_deepinfra_behind_the_models_query_prompt(
    monkeypatch,
):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-key")
    embedder = pipeline.embedder()
    assert (embedder.endpoint, embedder.provider, embedder.model, embedder.dimensions) == (
        "https://api.deepinfra.com/v1/openai/embeddings",
        "api.deepinfra.com",
        "Qwen/Qwen3-Embedding-0.6B",
        1_024,
    )
    # The query prompt the model's sentence-transformers config names; its document prompt is empty.
    assert embedder.query_prompt == (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query"
        "\nQuery:"
    )


def test_the_embedder_is_refused_without_its_key(monkeypatch):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPINFRA_API_KEY"):
        pipeline.embedder()


@pytest.mark.parametrize("written", ["test-key\n", "test-key\r\n", "  test-key\t"])
def test_the_key_goes_out_without_the_whitespace_a_file_or_a_secret_store_leaves_on_it(
    monkeypatch, written
):
    monkeypatch.setenv("DEEPINFRA_API_KEY", written)
    seen = []
    with serving(answering(embedded([1.0] + [0.0] * 1023), seen=seen)) as url:
        monkeypatch.setattr(pipeline, "EMBEDDING_ENDPOINT", f"{url}/v1/openai/embeddings")
        pipeline.embedder().query("where is it?")
    assert [authorization for _, authorization, _ in seen] == ["Bearer test-key"]


def test_the_build_report_prints_before_the_sample_query_can_fail(monkeypatch, capsys):
    built = Built("e-version", "i-version", 3, 30, 3, 1.0, 2.0)
    monkeypatch.setattr(pipeline, "embedder", lambda: None)
    monkeypatch.setattr(pipeline, "connect", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(pipeline, "build_index", lambda conn, embedder: built)
    monkeypatch.setattr(pipeline, "on_disk", lambda conn: 1 << 20)
    monkeypatch.setattr(pipeline, "sample_query", create_autospec(pipeline.sample_query))
    pipeline.sample_query.side_effect = TimeoutError("timed out")
    with pytest.raises(TimeoutError):
        pipeline.index()
    # The build committed what it paid for, so its figures are out before the sample is asked.
    assert "embedded 3 chunks, 30 tokens as the provider counted them" in capsys.readouterr().out
