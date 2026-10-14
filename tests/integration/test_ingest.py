import hashlib
import io
import json
import re
from pathlib import Path

import pytest

from corpora.kilt import page_id
from corpora.kilt.parse import parse
from ingest.chunk import chunk_page
from ingest.fetch import SUBSET, fetch
from tests.unit.test_boundaries import DATASET_NAMES
from tests.unit.test_chunk import tokenize
from tests.unit.test_select_questions import committed

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).parent / "fixtures" / "source.jsonl"
PAGE_CAP = 5_787
STAMP = {"Last-Modified": "Wed, 01 Jan 2025 00:00:00 GMT", "ETag": '"fixture-1"'}


def pins(data):
    return {"Content-Length": str(len(data)), **STAMP}


class Response(io.BytesIO):
    def __init__(self, body, status, headers, error):
        super().__init__(body)
        self.status, self.headers, self.error = status, headers, error

    def read(self, size=-1):
        block = super().read(size)
        if not block and self.error:
            raise self.error
        return block


class Server:
    """Serves `data` as an HTTP host would, ending the response early at each byte in `drops`."""

    def __init__(self, data, headers=None, drops=None):
        self.data, self.headers, self.drops = data, headers or pins(data), drops or {}
        self.offsets = []

    def __call__(self, url, offset):
        self.offsets.append(offset)
        size = len(self.data)
        end = min((d for d in self.drops if d > offset), default=size)
        headers = dict(self.headers)
        if offset:
            headers["Content-Length"] = str(size - offset)
            headers["Content-Range"] = f"bytes {offset}-{size - 1}/{size}"
        return Response(self.data[offset:end], 206 if offset else 200, headers, self.drops.get(end))


def run(data, out, *, gold, cap, seed=0, server=None):
    return fetch(
        "https://source.invalid/pages.jsonl",
        pins(data),
        page_id,
        gold=gold,
        cap=cap,
        out=out,
        seed=seed,
        opener=server or Server(data),
    )


def kept(out):
    subset = (out / SUBSET).read_bytes()
    return subset, [page_id(line) for line in subset.splitlines()]


def test_a_record_with_nested_and_bulleted_lines_parses_at_its_source_indices():
    line = next(line for line in SOURCE.read_bytes().splitlines() if page_id(line) == "9001")
    page = parse(line)
    # One paragraph per entry of `text`, counted from 0 with nothing dropped: title 0, lead 1,
    # History header 2, its line 3, nested History.:Mills. header 4 = 3 + 1, bullets 5 = 4 + 1 and
    # 6 = 5 + 1, Geography header 7 = 6 + 1, its bullet 8, nested Geography.:Climate. header
    # 9 = 8 + 1, its line 10; 11 paragraphs. Sections are the four header lines {2, 4, 7, 9};
    # the bullets at 5, 6 and 8 start none.
    assert page == {
        "source_doc_id": "9001",
        "title": "Larkmoor",
        "paragraphs": [
            "Larkmoor\n",
            "Larkmoor is an invented hamlet on a chalk stream.\n",
            "History.\n",
            "The hamlet grew up around a ford.\n",
            "History.:Mills.\n",
            "BULLET::::- Upper mill, built of flint.\n",
            "BULLET::::- Lower mill, built of timber.\n",
            "Geography.\n",
            "BULLET::::- The stream rises two miles north.\n",
            "Geography.:Climate.\n",
            "Summers are mild.\n",
        ],
        "sections": {2, 4, 7, 9},
        "tables": set(),
    }
    # Each short section is one chunk from its header up to the next: [0, 2), [2, 4), [4, 7),
    # [7, 9), [9, 11).
    chunks = chunk_page(**page, tokenize=tokenize)
    assert [(c.paragraph_from, c.paragraph_to, c.text.split("\n")[0]) for c in chunks] == [
        (0, 2, "Larkmoor"),
        (2, 4, "Larkmoor > History."),
        (4, 7, "Larkmoor > History.:Mills."),
        (7, 9, "Larkmoor > Geography."),
        (9, 11, "Larkmoor > Geography.:Climate."),
    ]


def test_the_same_seed_and_fixture_select_the_same_distractors_twice(tmp_path):
    source = SOURCE.read_bytes()
    ids = [page_id(line) for line in source.splitlines()]
    gold = {ids[0], ids[5]}
    picks = []
    for i, seed in enumerate([0, 0, 1, 2, 3, 4]):
        manifest = run(source, tmp_path / str(i), gold=gold, cap=6, seed=seed)
        subset, pages = kept(tmp_path / str(i))
        # 6 places - 2 gold pages = 4 distractors, drawn from the other 12 - 2 = 10 pages.
        assert manifest == {
            "gold_pages": 2,
            "distractor_pages": 4,
            "sha256": hashlib.sha256(subset).hexdigest(),
        }
        assert set(subset.splitlines()) <= set(source.splitlines())
        assert pages == [i for i in ids if i in pages]
        assert gold <= set(pages)
        picks.append(frozenset(pages) - gold)
    assert picks[0] == picks[1]
    # Two seeds can draw the same 4 of 10 pages, 1 chance in C(10, 4) = 210; seeds 0 to 4 all
    # drawing the same set would mean the seed is ignored.
    assert len(set(picks[1:])) > 1


def test_every_provenance_page_of_every_selected_question_is_kept(tmp_path):
    gold = {p["page_id"] for q in committed() for p in q["provenance"]}
    assert len(gold) == 733
    template = json.loads(SOURCE.read_bytes().splitlines()[-1])
    ids = [str(10**9 + i) for i in range(6_000)]
    for k, page in enumerate(sorted(gold, key=int)):
        ids.insert(9 * k, page)
    source = b"".join(
        json.dumps({**template, "_id": i, "wikipedia_id": i}).encode() + b"\n" for i in ids
    )
    manifest = run(source, tmp_path, gold=gold, cap=PAGE_CAP)
    subset, pages = kept(tmp_path)
    assert gold <= set(pages)
    # 5,787 places - 733 gold pages = 5,054 distractors, drawn from 6,000 other pages.
    assert manifest == {
        "gold_pages": 733,
        "distractor_pages": 5_054,
        "sha256": hashlib.sha256(subset).hexdigest(),
    }


def test_fetch_names_no_dataset_or_corpus():
    corpora = [p.parent.name for p in (ROOT / "corpora").glob("*/__init__.py")]
    names = re.compile("|".join(DATASET_NAMES + corpora), re.IGNORECASE)
    assert names.findall((ROOT / "ingest" / "fetch.py").read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("header", ["Content-Length", "Last-Modified", "ETag"])
def test_a_source_whose_headers_differ_from_the_pin_is_not_streamed(tmp_path, header):
    source = SOURCE.read_bytes()
    server = Server(source, headers={**pins(source), header: "1"})
    with pytest.raises(RuntimeError, match=header):
        run(source, tmp_path, gold=set(), cap=3, server=server)
    assert server.offsets == [0]
    assert list(tmp_path.iterdir()) == []


def test_a_dropped_connection_resumes_from_the_byte_it_reached(tmp_path):
    source = SOURCE.read_bytes()
    whole = run(source, tmp_path / "whole", gold={"9003"}, cap=5)
    drops = {len(source) // 3: None, len(source) // 2: ConnectionResetError()}
    assert all(source[d - 1 : d] != b"\n" for d in drops)
    server = Server(source, drops=drops)
    resumed = run(source, tmp_path / "resumed", gold={"9003"}, cap=5, server=server)
    assert server.offsets == [0, *drops]
    assert resumed == whole
    assert kept(tmp_path / "resumed") == kept(tmp_path / "whole")
