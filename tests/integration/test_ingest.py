import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest

from corpora.kilt import page_id
from corpora.kilt.parse import parse
from ingest.chunk import CHUNKER_VERSION, chunk_page
from ingest.fetch import SUBSET, fetch
from ingest.run_ingest import connect, run_ingest
from tests.unit.test_chunk import tokenize
from tests.unit.test_select_questions import committed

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
            "- Upper mill, built of flint.\n",
            "- Lower mill, built of timber.\n",
            "Geography.\n",
            "- The stream rises two miles north.\n",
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


@pytest.fixture
def owner():
    """A connection as the owner role whose writes are all rolled back when the test ends."""
    with connect() as conn, conn.transaction(force_rollback=True):
        yield conn


def counts(conn, ids):
    query = (
        "SELECT (SELECT count(*) FROM documents WHERE source_doc_id = ANY(%(ids)s)),"
        " (SELECT count(*) FROM chunks WHERE source_doc_id = ANY(%(ids)s))"
    )
    return conn.execute(query, {"ids": list(ids)}).fetchone()


@pytest.mark.db
def test_provenance_ids_round_trip_from_source_record_to_database_row(owner):
    records = {page_id(line): line for line in SOURCE.read_bytes().splitlines()}
    run_ingest(SOURCE, parse, tokenize, gold={}, conn=owner)
    documents = owner.execute(
        "SELECT source_doc_id, title FROM documents WHERE source_doc_id = ANY(%s)"
        " ORDER BY source_doc_id",
        (list(records),),
    ).fetchall()
    assert documents == [(i, json.loads(records[i])["wikipedia_title"]) for i in sorted(records)]
    chunks = owner.execute(
        "SELECT source_doc_id, paragraph_from, paragraph_to, text, chunker_version, source_sha256,"
        " tsv = to_tsvector('english', text) FROM chunks WHERE source_doc_id = ANY(%s)"
        " ORDER BY source_doc_id, chunk_index",
        (list(records),),
    ).fetchall()
    # Larkmoor: each section is one chunk from its header up to the next header, headers in the
    # breadcrumb and bullet markers gone: [0, 2), [2, 4), [4, 7), [7, 9), [9, 11). Every other
    # page is a title line and one sentence, one lead-section chunk over [0, 2).
    ranges = {
        "9001": [
            (0, 2, "Larkmoor\nLarkmoor is an invented hamlet on a chalk stream."),
            (2, 4, "Larkmoor > History.\nThe hamlet grew up around a ford."),
            (
                4,
                7,
                "Larkmoor > History.:Mills.\n"
                "- Upper mill, built of flint.\n- Lower mill, built of timber.",
            ),
            (7, 9, "Larkmoor > Geography.\n- The stream rises two miles north."),
            (9, 11, "Larkmoor > Geography.:Climate.\nSummers are mild."),
        ],
        **{
            str(i): [(0, 2, f"Fixture page {i}\nFixture page {i} is a short synthetic page.")]
            for i in range(9002, 9013)
        },
    }
    assert chunks == [
        (i, a, b, text, CHUNKER_VERSION, hashlib.sha256(records[i]).hexdigest(), True)
        for i in sorted(ranges)
        for a, b, text in ranges[i]
    ]


@pytest.mark.db
def test_every_gold_paragraph_falls_inside_some_chunk_range(owner):
    lines = SOURCE.read_bytes().splitlines()
    gold = {page_id(line): range(len(json.loads(line)["text"])) for line in lines}
    ingested = run_ingest(SOURCE, parse, tokenize, gold=gold, conn=owner)
    # Every paragraph is gold: 11 on Larkmoor and 2 on each of the other 11 pages, 11 + 11 * 2 =
    # 33, so all 12 pages are gold pages and none is a distractor.
    assert (ingested.gold_pages, ingested.distractor_pages, ingested.gold_paragraphs) == (12, 0, 33)
    pairs = [(page, i) for page, paragraphs in gold.items() for i in paragraphs]
    uncovered = owner.execute(
        "SELECT g.page, g.paragraph FROM unnest(%s::text[], %s::int[]) AS g(page, paragraph)"
        " WHERE NOT EXISTS (SELECT FROM chunks c WHERE c.source_doc_id = g.page"
        " AND c.paragraph_from <= g.paragraph AND g.paragraph < c.paragraph_to)",
        ([page for page, _ in pairs], [i for _, i in pairs]),
    ).fetchall()
    assert uncovered == []


@pytest.mark.db
def test_a_gold_paragraph_no_chunk_covers_is_refused_before_anything_is_written(owner, tmp_path):
    template = json.loads(SOURCE.read_bytes().splitlines()[-1])
    # The History header at 2 is followed directly by the Mills header at 3, so History has no
    # text and makes no chunk: the chunks are [0, 2) and [3, 5), and paragraph 2 is in neither.
    record = {
        **template,
        "_id": "9100",
        "wikipedia_id": "9100",
        "wikipedia_title": "Mills",
        "text": [
            "Mills\n",
            "Mills grind grain.\n",
            "Section::::History.\n",
            "Section::::History.:Mills.\n",
            "The upper mill is built of flint.\n",
        ],
    }
    subset = tmp_path / SUBSET
    subset.write_bytes(json.dumps(record).encode() + b"\n")
    with pytest.raises(ValueError, match="paragraph 2 of page 9100"):
        run_ingest(subset, parse, tokenize, gold={"9100": {2, 4}}, conn=owner)
    assert counts(owner, ["9100"]) == (0, 0)


@pytest.mark.db
def test_ingesting_the_same_fixture_twice_fails_and_leaves_the_chunk_count_unchanged(owner):
    ids = [page_id(line) for line in SOURCE.read_bytes().splitlines()]
    run_ingest(SOURCE, parse, tokenize, gold={}, conn=owner)
    # 12 pages; Larkmoor makes 5 chunks and each of the other 11 pages 1: 5 + 11 = 16.
    assert counts(owner, ids) == (12, 16)
    with pytest.raises(psycopg.errors.UniqueViolation):
        run_ingest(SOURCE, parse, tokenize, gold={}, conn=owner)
    assert counts(owner, ids) == (12, 16)


@pytest.fixture
def ingested(owner):
    """`owner` with `documents` and `chunks` as temporary copies, unique keys kept, of the fixture.

    The real corpus is neither read nor changed.
    """
    for table in ("documents", "chunks"):
        owner.execute(f"CREATE TEMP TABLE {table} (LIKE public.{table} INCLUDING ALL)")
    run_ingest(SOURCE, parse, tokenize, gold={}, conn=owner)
    return owner


def totals(conn):
    return conn.execute(
        "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)"
    ).fetchone()


@pytest.mark.db
def test_a_reingest_replaces_every_page_with_the_subset(ingested, tmp_path):
    # 12 pages; Larkmoor makes 5 chunks and each of the other 11 pages 1: 5 + 11 = 16.
    assert totals(ingested) == (12, 16)
    subset = tmp_path / SUBSET
    subset.write_bytes(b"".join(line + b"\n" for line in SOURCE.read_bytes().splitlines()[1:]))
    run_ingest(subset, parse, tokenize, gold={}, conn=ingested, replace=True)
    # Without Larkmoor, the first line: 11 pages of 1 chunk each, none of them doubled.
    assert totals(ingested) == (11, 11)
    assert counts(ingested, ["9001"]) == (0, 0)


@pytest.mark.db
def test_a_subset_is_split_at_line_feeds_alone_as_fetch_split_its_source(ingested, tmp_path):
    first, second, *_ = SOURCE.read_bytes().splitlines()
    # fetch splits the source at line feeds alone, so a CR before one stays on its line, and a CR
    # that JSON allows between tokens stays inside its record.
    lines = [first + b"\r", second.replace(b"{", b"{\r", 1)]
    subset = tmp_path / SUBSET
    subset.write_bytes(b"".join(line + b"\n" for line in lines))
    run_ingest(subset, parse, tokenize, gold={}, conn=ingested, replace=True)
    stored = "SELECT DISTINCT source_doc_id, source_sha256 FROM chunks ORDER BY 1"
    read = [(page_id(line), hashlib.sha256(line).hexdigest()) for line in lines]
    assert ingested.execute(stored).fetchall() == read


@pytest.mark.db
def test_a_reingest_whose_write_fails_leaves_the_row_counts_unchanged(ingested, tmp_path):
    lines = SOURCE.read_bytes().splitlines()
    subset = tmp_path / SUBSET
    # The last page twice: the tables are emptied, then its second insert fails on
    # documents_source_doc_id_key.
    subset.write_bytes(b"".join(line + b"\n" for line in [*lines, lines[-1]]))
    with pytest.raises(psycopg.errors.UniqueViolation, match="documents_source_doc_id_key"):
        run_ingest(subset, parse, tokenize, gold={}, conn=ingested, replace=True)
    # The fixture's 12 pages and 5 + 11 = 16 chunks, not the 0 and 0 the emptying left.
    assert totals(ingested) == (12, 16)


def test_the_owner_url_is_connected_without_the_whitespace_around_it(monkeypatch):
    monkeypatch.setenv("OWNER_DATABASE_URL", "postgresql://owner@db/service\r\n")
    # A connection holding the URL it was given, which names where it reached as a real one does.
    reached = SimpleNamespace(user="owner", host="db", port=5432, dbname="service")
    monkeypatch.setattr(
        psycopg, "connect", lambda url, autocommit: SimpleNamespace(url=url, info=reached)
    )
    assert connect().url == "postgresql://owner@db/service"


# libpq's refusal of the first two quotes the password; the third, a byte the environment could not
# decode, fails to encode before libpq sees it, with the whole URL among the error's arguments.
UNPARSEABLE = [
    "postgresql://owner:hunter2@[::1:5432/service",
    "postgresql://owner:hunter2%zz@127.0.0.1:5432/service",
    "postgresql://owner:hunter2\udce9@127.0.0.1:5432/service",
]


@pytest.mark.parametrize("url", UNPARSEABLE)
def test_an_owner_url_libpq_cannot_parse_is_refused_without_showing_it(monkeypatch, url):
    monkeypatch.setenv("OWNER_DATABASE_URL", url)
    with pytest.raises(RuntimeError) as refused:
        connect()
    assert str(refused.value) == (
        "OWNER_DATABASE_URL is not a connection string libpq can parse; its value is not shown,"
        " since it can hold a password; see .env.example"
    )
    assert refused.value.__cause__ is refused.value.__context__ is None
