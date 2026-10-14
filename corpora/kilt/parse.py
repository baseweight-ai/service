"""One raw knowledge source line as the arguments `ingest.chunk.chunk_page` takes.

Every entry of the page's `text` list stays a paragraph at its own index, title line and section
headers included, because gold ids index that list. A paragraph starting with SECTION starts a
section and loses the marker; the rest of the line, nested names joined as the source joins them,
is the section's name. Every other paragraph, bullets included, is passed as written. The source
marks no tables, so `tables` is always empty.
"""

import json

from .source import page_id

SECTION = "Section::::"


def parse(line: bytes) -> dict:
    """The page on `line`, as keyword arguments for `chunk_page` short of the tokenizer."""
    record = json.loads(line)
    text = record["text"]
    return {
        "source_doc_id": page_id(line),
        "title": record["wikipedia_title"],
        "paragraphs": [p.removeprefix(SECTION) for p in text],
        "sections": frozenset(i for i, p in enumerate(text) if p.startswith(SECTION)),
        "tables": frozenset(),
    }
