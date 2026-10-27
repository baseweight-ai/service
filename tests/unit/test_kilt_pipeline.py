import contextlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from corpora.kilt import PINNED_HEADERS, URL, page_id, pipeline
from ingest.build_index import Built, Sample
from ingest.fetch import fetch
from ingest.run_ingest import Ingested
from tests.integration.test_generation import answering, put, recording, serving
from tests.unit.test_embed import embedded
from tests.unit.test_select_questions import committed

ROOT = Path(__file__).resolve().parents[2]
DEEPINFRA = "https://api.deepinfra.com/v1/openai/embeddings"
LISTED = SimpleNamespace(provider="api.deepinfra.com", model="Qwen/Qwen3-Embedding-0.6B")


# A blank line, a comment, or NAME=value with no whitespace, quote, backslash, $ or # in the value.
PLAIN = re.compile(r"|#.*|(?P<name>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>[^\s'\"\\$#]*)")


def example(path=ROOT / ".env.example"):
    """The variables `path` sets, read where this parse and uv's env-file parser agree.

    The parse takes only PLAIN lines, split at line feeds alone, as uv splits them. Any other line,
    or a name set twice, fails the test rather than be read in a way uv might not.
    """
    values = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not (plain := PLAIN.fullmatch(line)):
            raise AssertionError(f"{path.name} line {number} may read otherwise in uv: {line!r}")
        if (name := plain["name"]) in values:
            raise AssertionError(f"{path.name} sets {name} twice, and uv keeps only one")
        if name:
            values[name] = plain["value"]
    return values


@pytest.mark.parametrize("separator", ["\x85", " ", " "])
def test_a_question_holding_a_line_separator_is_read_whole(monkeypatch, tmp_path, separator):
    # select.py writes each question as JSON with ensure_ascii=False, which leaves these three raw
    # inside a question, and str.splitlines ends a line at each of them.
    questions = [{"kilt_id": "1", "question": f"Where{separator}is it?"}, {"kilt_id": "2"}]
    written = tmp_path / "questions.jsonl"
    lines = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    written.write_text(lines, encoding="utf-8")
    monkeypatch.setattr(pipeline, "QUESTIONS", written)
    assert pipeline._questions() == questions


def test_the_committed_caller_passes_the_recorded_cap_seed_and_page_set(monkeypatch):
    manifest = {"gold_pages": 0, "distractor_pages": 0, "sha256": ""}
    recorder = create_autospec(fetch, return_value=manifest)
    monkeypatch.setattr(pipeline, "fetch", recorder)
    pipeline.main()
    gold = {page["page_id"] for q in committed() for page in q["provenance"]}
    assert len(gold) == 733
    recorder.assert_called_once_with(
        URL, PINNED_HEADERS, page_id, gold=gold, cap=5_787, out=ROOT / "data", seed=0
    )


def test_the_embedder_is_the_pinned_model_at_deepinfra_behind_the_models_query_prompt(
    monkeypatch,
):
    monkeypatch.setenv("EMBEDDING_ENDPOINT", example()["EMBEDDING_ENDPOINT"])
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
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


@pytest.mark.parametrize(
    "line, refusal",
    [
        # Lines uv's env-file parser reads otherwise than as a name and its value as written.
        ("export EMBEDDING_ENDPOINT=https://elsewhere.example/v1/embeddings", "line 2"),
        ('NOTE="opens a value that runs on over the lines below it', "line 2"),
        ("RERANKER_BASE_URL='https://api.deepinfra.com/v1/inference'", "line 2"),
        ("RERANKER_BASE_URL=https://api.deepinfra.com/v1/inference # DeepInfra", "line 2"),
        ("RERANKER_BASE_URL=${BASE}/inference", "line 2"),
        # uv keeps one of the two, and the parse does not guess which.
        ("EMBEDDING_ENDPOINT=https://elsewhere.example/v1/embeddings", "twice"),
    ],
)
def test_the_examples_parse_fails_on_a_line_uv_could_read_otherwise(tmp_path, line, refusal):
    written = tmp_path / ".env.example"
    written.write_text(f"EMBEDDING_ENDPOINT={DEEPINFRA}\n{line}\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=refusal):
        example(written)


def test_the_embedder_sends_to_the_endpoint_the_environment_names(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    seen = []
    with serving(answering(embedded([1.0] + [0.0] * 1023), seen=seen)) as url:
        configured = f"{url}/configured/embeddings"
        monkeypatch.setenv("EMBEDDING_ENDPOINT", configured)
        embedder = pipeline.embedder()
        # Checked before the request, so a wrong endpoint sends nothing. The host is the provider
        # that the embedding version hashes, so it must follow the endpoint too.
        assert (embedder.endpoint, embedder.provider) == (configured, "127.0.0.1")
        embedder.query("where is it?")
    assert [path for path, _, _ in seen] == ["/configured/embeddings"]


@pytest.mark.parametrize(
    "written, scheme",
    [
        ("http://api.deepinfra.com/v1/openai/embeddings", "http://"),
        # A name resolves wherever its resolver says, so even localhost is not taken as loopback.
        ("http://localhost:8080/v1/embeddings", "http://"),
        # An address that is not loopback would carry the key off the machine in cleartext.
        ("http://10.0.0.5:8000/v1/embeddings", "http://"),
        ("http://[2001:db8::5]:8000/v1/embeddings", "http://"),
        ("ftp://api.deepinfra.com/v1/openai/embeddings", "ftp://"),
        ("api.deepinfra.com/v1/openai/embeddings", "no scheme"),
        # Quotes kept by whatever read the variable's file: the value starts with one, no scheme.
        ('"https://api.deepinfra.com/v1/openai/embeddings"', "no scheme"),
        ("'https://api.deepinfra.com/v1/openai/embeddings'", "no scheme"),
    ],
)
def test_an_endpoint_that_is_not_https_is_refused_before_a_request_holds_the_key(
    monkeypatch, written, scheme
):
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_ENDPOINT", written)
    authorized, sent = recording(monkeypatch, "ingest.embed")
    with pytest.raises(RuntimeError, match=f"^EMBEDDING_ENDPOINT uses {scheme}, not https://"):
        pipeline.embedder().query("where is it?")
    assert authorized == [] and sent == []


@pytest.mark.parametrize("written", [None, "", "  ", "\n"])
def test_the_embedder_is_refused_when_its_endpoint_is_empty_or_unset(monkeypatch, written):
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    put(monkeypatch, "EMBEDDING_ENDPOINT", written)
    with pytest.raises(RuntimeError) as refused:
        pipeline.embedder()
    assert str(refused.value) == "EMBEDDING_ENDPOINT is empty or not set; see .env.example"


@pytest.mark.parametrize("written", [None, "", "  ", "\n"])
def test_the_embedder_is_refused_when_its_key_is_empty_or_unset(monkeypatch, written):
    monkeypatch.setenv("EMBEDDING_ENDPOINT", "https://embeddings.invalid/v1/openai/embeddings")
    # The key's former variable is not read in its place, so a stale environment is refused.
    monkeypatch.setenv("DEEPINFRA_API_KEY", "stale-key")
    put(monkeypatch, "EMBEDDING_API_KEY", written)
    with pytest.raises(RuntimeError) as refused:
        pipeline.embedder()
    assert str(refused.value) == "EMBEDDING_API_KEY is empty or not set; see .env.example"


@pytest.mark.parametrize("written", [None, "", "  ", "\n"])
def test_the_embedder_names_its_endpoint_and_key_in_one_refusal_when_both_are_missing(
    monkeypatch, written
):
    for name in ("EMBEDDING_ENDPOINT", "EMBEDDING_API_KEY"):
        put(monkeypatch, name, written)
    with pytest.raises(RuntimeError) as refused:
        pipeline.embedder()
    # Both at once, so setting the first does not only uncover the second.
    assert str(refused.value) == (
        "EMBEDDING_ENDPOINT and EMBEDDING_API_KEY are empty or not set; see .env.example"
    )


@pytest.mark.parametrize("written", ["test-key\n", "test-key\r\n", "  test-key\t"])
def test_the_key_goes_out_without_the_whitespace_a_file_or_a_secret_store_leaves_on_it(
    monkeypatch, written
):
    monkeypatch.setenv("EMBEDDING_API_KEY", written)
    seen = []
    with serving(answering(embedded([1.0] + [0.0] * 1023), seen=seen)) as url:
        monkeypatch.setenv("EMBEDDING_ENDPOINT", f"{url}/v1/openai/embeddings")
        pipeline.embedder().query("where is it?")
    assert [authorization for _, authorization, _ in seen] == ["Bearer test-key"]


@pytest.mark.parametrize(
    "endpoint, table, refusal",
    [
        # The service's own table, which lists no embedder at this host.
        ("https://embeddings.example/v1/embeddings", None, "no probe floor for any model at"),
        (DEEPINFRA, '["api.deepinfra.com"]\n"other/model" = 0.9\n', "lists api.deepinfra.com but"),
        # A table that is missing or does not parse approves nothing.
        (DEEPINFRA, False, "could not be read"),
        (DEEPINFRA, "[unclosed", "could not be read"),
    ],
)
def test_make_index_refuses_an_embedder_the_service_would_refuse_before_embedding_anything(
    monkeypatch, tmp_path, endpoint, table, refusal
):
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_ENDPOINT", endpoint)
    if table is not None:
        monkeypatch.setattr(pipeline, "FLOORS", tmp_path / "probe.toml")
        if table:
            pipeline.FLOORS.write_text(table)
    authorized, sent = recording(monkeypatch, "ingest.embed")
    monkeypatch.setattr(pipeline, "connect", lambda: contextlib.nullcontext(None))
    # What the build does first: embed the chunks that lack a vector, here one.
    monkeypatch.setattr(pipeline, "build_index", lambda conn, used: list(used.documents(["a"])))
    with pytest.raises(RuntimeError, match=refusal):
        pipeline.index()
    assert authorized == [] and sent == []


def test_the_build_report_prints_before_the_sample_query_can_fail(monkeypatch, capsys):
    built = Built("e-version", "i-version", 3, 30, 3, 1.0, 2.0)
    monkeypatch.setattr(pipeline, "embedder", lambda: LISTED)
    monkeypatch.setattr(pipeline, "connect", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(pipeline, "build_index", lambda conn, embedder: built)
    monkeypatch.setattr(pipeline, "on_disk", lambda conn: 1 << 20)
    monkeypatch.setattr(pipeline, "sample_query", create_autospec(pipeline.sample_query))
    pipeline.sample_query.side_effect = TimeoutError("timed out")
    with pytest.raises(TimeoutError):
        pipeline.index()
    # The build committed what it paid for, so its figures are out before the sample is asked.
    assert "embedded 3 chunks, 30 tokens as the provider counted them" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("searched", "said"),
    [
        (0, "That size excludes embeddings and search indexes, which are not built yet"),
        # 3 MiB is 3,145,728 bytes, 3.0 MiB to one place.
        (3 << 20, "That size includes 3.0 MiB of search indexes an earlier build left in place"),
    ],
    ids=["none-built", "left-by-a-build"],
)
def test_make_ingest_reports_the_tables_against_sixty_percent_of_the_512_mib_limit(
    monkeypatch, capsys, searched, said
):
    ingested = Ingested(gold_pages=1, distractor_pages=2, gold_paragraphs=1, tokens=[5, 7])
    monkeypatch.setattr(pipeline, "connect", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(pipeline, "pretrained", lambda model, revision: None)
    recorder = create_autospec(pipeline.run_ingest, return_value=ingested)
    monkeypatch.setattr(pipeline, "run_ingest", recorder)
    monkeypatch.setattr(pipeline, "on_disk", lambda conn: 256 << 20)
    monkeypatch.setattr(pipeline, "search_indexes", lambda conn: searched)
    pipeline.ingest()
    printed = capsys.readouterr().out
    # 512 MiB is 536,870,912 bytes, and 60% of it 536,870,912 × 3 // 5 = 322,122,547 bytes,
    # 307.2 MiB. 256 MiB is 268,435,456 bytes: 268,435,456 / 322,122,547 = 0.8333, so 83.3%.
    assert (
        "documents + chunks on disk: 256.0 MiB, 83.3% of the 307.2 MiB budget for the index,"
        " which is 60% of the 512 MiB storage limit"
    ) in printed
    assert said in printed


def test_make_index_reports_the_index_against_sixty_percent_of_the_512_mib_limit(
    monkeypatch, capsys
):
    built = Built("e-version", "i-version", 0, 0, 0, 0.0, 0.0)
    sample = Sample([], 1.0, 2.0)
    monkeypatch.setattr(pipeline, "embedder", lambda: LISTED)
    monkeypatch.setattr(pipeline, "connect", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(pipeline, "build_index", lambda conn, embedder: built)
    monkeypatch.setattr(pipeline, "on_disk", lambda conn: 256 << 20)
    monkeypatch.setattr(pipeline, "sample_query", lambda conn, embedder, query: sample)
    pipeline.index()
    # 512 MiB is 536,870,912 bytes, and 60% of it 536,870,912 × 3 // 5 = 322,122,547 bytes,
    # 307.2 MiB. 256 MiB is 268,435,456 bytes: 268,435,456 / 322,122,547 = 0.8333, so 83.3%.
    assert (
        "documents + chunks on disk, indexes included: 256.0 MiB, 83.3% of the 307.2 MiB budget"
        " for the index, which is 60% of the 512 MiB storage limit"
    ) in capsys.readouterr().out
