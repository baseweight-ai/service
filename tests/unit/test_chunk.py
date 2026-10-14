import re
from itertools import batched, pairwise

import pytest

from ingest.chunk import Chunk, chunk_page


def tokenize(text):
    return [m.span() for m in re.finditer(r"\S+", text)]


def words(n, tag="w", ends=()):
    return " ".join(f"{tag}{i}" + ("." if i in ends else "") for i in range(n)) + "\n"


def table(n):
    rows = [" ".join(f"t{i}" for i in batch) for batch in batched(range(n), 30)]
    return "\n".join(rows) + "\n"


def parse_sections(lines, marker):
    sections = {i for i, line in enumerate(lines) if line.startswith(marker)}
    return [line.removeprefix(marker) for line in lines], sections


def chunk(paragraphs, sections=(), tables=()):
    return chunk_page("42", "T", paragraphs, tokenize, sections=sections, tables=tables)


def crumb(c):
    return c.text.split("\n", 1)[0]


def body(c):
    return c.text.split("\n", 1)[1].split()


@pytest.mark.parametrize("paragraphs", [[], ["\n"], [" \n", "\t\n", "\n"]])
def test_empty_or_whitespace_only_page_yields_no_chunks(paragraphs):
    assert chunk(paragraphs) == []


def test_page_shorter_than_the_minimum_yields_one_chunk():
    paragraphs = ["T\n", words(200, "a"), words(200, "b"), words(111, "c")]  # 511 tokens
    assert chunk(paragraphs) == [Chunk("42", 0, 4, 0, "T\n" + "".join(paragraphs[1:]).strip())]


@pytest.mark.parametrize(
    ("n", "windows"),
    [
        (800, [(0, 800)]),
        (801, [(0, 434), (369, 801)]),
        (947, [(0, 512), (436, 947)]),
        (948, [(0, 512), (436, 948)]),
        (1100, [(0, 691), (588, 1100)]),
    ],
)
def test_chunk_sizes_at_both_limits(n, windows):
    chunks = chunk(["T\n", words(n)])
    assert [(int(b[0][1:]), int(b[-1][1:]) + 1) for b in map(body, chunks)] == windows


def test_consecutive_chunks_overlap_by_10_to_15_percent():
    paragraphs = ["T\n"] + [words(250, f"p{p}w", range(39, 250, 40)) for p in range(12)]
    chunks = chunk(paragraphs)
    assert len(chunks) > 2
    merged = body(chunks[0])
    for previous, current in pairwise(chunks):
        before, after = body(previous), body(current)
        overlap = len(set(before) & set(after))
        assert 10 * len(before) <= 100 * overlap <= 15 * len(before)
        assert before[-overlap:] == after[:overlap]
        merged += after[overlap:]
    assert merged == " ".join(paragraphs[1:]).split()


def test_cuts_prefer_paragraph_then_sentence_boundaries():
    first = chunk(["T\n", words(300, "a"), words(300, "b"), words(1000, "c")])[0]
    assert (first.paragraph_from, first.paragraph_to) == (0, 3)
    assert body(first) == (words(300, "a") + words(300, "b")).split()

    first, second = chunk(["T\n", words(2000, ends=(619, 699))])[:2]
    assert body(first)[-1] == "w699."
    assert body(second)[0] == "w620"


def test_a_table_is_never_split():
    chunks = chunk(["T\n", words(600, "a"), table(300)], tables={2})
    held = [[w for w in body(c) if w.startswith("t")] for c in chunks]
    assert all(h in ([], table(300).split()) for h in held)
    assert table(300).split() in held


def test_a_table_longer_than_the_maximum_is_a_chunk_of_its_own():
    chunks = chunk(["T\n", words(100, "a"), table(900)], tables={2})
    assert chunks == [
        Chunk("42", 0, 2, 0, "T\n" + words(100, "a").strip()),
        Chunk("42", 2, 3, 1, "T\n" + table(900).strip()),
    ]


def test_breadcrumb_is_prepended_to_every_chunk():
    chunks = chunk(["T\n", words(10, "a"), "History.\n", words(1200, "h")], sections={2})
    assert [crumb(c) for c in chunks] == ["T", "T > History.", "T > History."]
    assert not any("History." in body(c) for c in chunks)


def test_chunks_keep_paragraph_numbering_and_never_cross_a_section():
    paragraphs = [
        "T\n",
        "lead text\n",
        "History.\n",
        "history text\n",
        "\n",
        "Later.\n",
        "later text\n",
    ]
    assert chunk(paragraphs, sections={2, 5}) == [
        Chunk("42", 0, 2, 0, "T\nlead text"),
        Chunk("42", 2, 5, 1, "T > History.\nhistory text"),
        Chunk("42", 5, 7, 2, "T > Later.\nlater text"),
    ]


def test_a_different_section_marker_chunks_identically():
    lead, history, later = words(10, "a"), words(1200, "h"), words(5, "z")
    kilt = ["T\n", lead, "Section::::History.\n", history, "Section::::Later.\n", later]
    markdown = ["T\n", lead, "## History.\n", history, "## Later.\n", later]
    chunks = chunk(*parse_sections(kilt, "Section::::"))
    assert chunk(*parse_sections(markdown, "## ")) == chunks
    assert [(c.paragraph_from, c.paragraph_to, crumb(c)) for c in chunks] == [
        (0, 2, "T"),
        (2, 4, "T > History."),
        (3, 4, "T > History."),
        (4, 6, "T > Later."),
    ]
    for raw in (kilt, markdown):
        assert {crumb(c) for c in chunk(raw)} == {"T"}
