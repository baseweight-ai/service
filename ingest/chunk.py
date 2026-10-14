"""Structure-aware chunking of a document's paragraph list.

The caller gives the structure by paragraph index. Each index in `sections` starts a section, and
its paragraph holds the section's name with any marker already stripped; index 0 always starts the
lead section, whose breadcrumb is the title alone. Opening paragraphs add no body text. Each index
in `tables` is a table, which is never split.

A section of at most MAX_TOKENS tokens is one chunk. A longer one is cut at boundaries ranked by
the smallest chunk they lead to (capped at MIN_TOKENS), then by strength (paragraph, sentence,
token), then latest first. Each next chunk starts at the strongest boundary 10-15% of the previous
chunk back from its end, earliest first. Token counts are per paragraph and exclude the breadcrumb.
"""

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from itertools import groupby, pairwise

CHUNKER_VERSION = "1"
MIN_TOKENS = 512
MAX_TOKENS = 800
MIN_OVERLAP_PERCENT = 10
MAX_OVERLAP_PERCENT = 15

Tokenizer = Callable[[str], Sequence[tuple[int, int]]]

_NO_CUT, _TOKEN, _SENTENCE, _PARAGRAPH = range(4)
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")
_SPACE = re.compile(r"\s")


@dataclass(frozen=True)
class Chunk:
    source_doc_id: str
    paragraph_from: int
    paragraph_to: int
    chunk_index: int
    text: str


def chunk_page(
    source_doc_id: str,
    title: str,
    paragraphs: Sequence[str],
    tokenize: Tokenizer,
    *,
    sections: Collection[int] = (),
    tables: Collection[int] = (),
) -> list[Chunk]:
    """Chunk `paragraphs`; `tokenize` gives each token's (start, end) offsets in a paragraph."""
    lines = [p.strip() for p in paragraphs]
    sections, tables = frozenset(sections), frozenset(tables)
    starts = [i for i in range(len(lines)) if i == 0 or i in sections]
    chunks: list[Chunk] = []
    for first, end in pairwise(starts + [len(lines)]):
        crumb = f"{title} > {lines[first]}" if first else title
        tokens, cuts = _tokens(lines, range(first + 1, end), tokenize, tables)
        for a, b in _windows(cuts):
            paragraph_from = tokens[a][0] if a else first
            paragraph_to = tokens[b - 1][0] + 1 if b < len(tokens) else end
            text = f"{crumb}\n{_text(lines, tokens[a:b])}"
            chunks.append(Chunk(source_doc_id, paragraph_from, paragraph_to, len(chunks), text))
    return chunks


def _tokens(
    lines: Sequence[str], indices: range, tokenize: Tokenizer, tables: frozenset[int]
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """A section's tokens as (paragraph, start, end), and the strength of a cut before each."""
    tokens: list[tuple[int, int, int]] = []
    cuts: list[int] = []
    for i in indices:
        spans = tokenize(lines[i])
        tokens += [(i, start, end) for start, end in spans]
        cuts += [_strength(lines[i], spans, k, i in tables) for k in range(len(spans))]
    return tokens, cuts + [_PARAGRAPH]


def _strength(line: str, spans: Sequence[tuple[int, int]], k: int, table: bool) -> int:
    """Strength of a cut before token `k` of a paragraph."""
    if k == 0:
        return _PARAGRAPH
    if table:
        return _NO_CUT
    (start, end), (following, _) = spans[k - 1], spans[k]
    if _SENTENCE_END.search(line, start, end) and _SPACE.search(line, end, following + 1):
        return _SENTENCE
    return _TOKEN


def _text(lines: Sequence[str], tokens: Sequence[tuple[int, int, int]]) -> str:
    """The text the tokens span, one line per paragraph."""
    parts = []
    for i, run in groupby(tokens, key=lambda token: token[0]):
        spans = list(run)
        parts.append(lines[i][spans[0][1] : spans[-1][2]].strip())
    return "\n".join(parts)


def _windows(cuts: Sequence[int]) -> list[tuple[int, int]]:
    """Overlapping token windows [a, b) over a section of len(cuts) - 1 tokens."""
    n = len(cuts) - 1
    windows = []
    a = 0
    while n - a > MAX_TOKENS:
        b, next_a = _cut(cuts, a, n)
        windows.append((a, b))
        a = next_a
    if a < n:
        windows.append((a, n))
    return windows


def _cut(cuts: Sequence[int], a: int, n: int) -> tuple[int, int]:
    """End of the window that starts at `a`, and the start of the window after it."""
    ends = sorted(
        (p for p in range(a + MAX_TOKENS, a, -1) if cuts[p]), key=cuts.__getitem__, reverse=True
    ) or [_first_cut(cuts, a + 1)]
    best = (-1, 0, 0)
    for end in ends:
        if min(MIN_TOKENS, end - a) <= best[0]:
            continue
        start = _next_start(cuts, a, end, n)
        rest = n - start
        smallest = min(MIN_TOKENS, end - a, rest if rest <= MAX_TOKENS else rest // 2)
        if smallest > best[0]:
            best = (smallest, end, start)
        if smallest == MIN_TOKENS:
            break
    return best[1], best[2]


def _next_start(cuts: Sequence[int], a: int, end: int, n: int) -> int:
    """Start of the window after [a, end), or `end` if a table would keep it from passing `end`."""
    size = end - a
    lo = end - MAX_OVERLAP_PERCENT * size // 100
    band = cuts[lo : end - (MIN_OVERLAP_PERCENT * size + 99) // 100 + 1]
    strongest = max(band, default=_NO_CUT)
    start = lo + band.index(strongest) if strongest else _first_cut(cuts, lo)
    if n - start > MAX_TOKENS and not any(cuts[end + 1 : start + MAX_TOKENS + 1]):
        return end
    return start


def _first_cut(cuts: Sequence[int], p: int) -> int:
    """The first position at or after `p` where a window may end or start."""
    return next(q for q in range(p, len(cuts)) if cuts[q])
