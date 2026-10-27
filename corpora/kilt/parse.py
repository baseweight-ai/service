"""Every `text` entry, title line and headers too, stays a paragraph at the index gold ids use.

HTML entities are left as written, and the source marks no tables, so `tables` is empty.
"""

import json

from .source import page_id

SECTION = "Section::::"
BULLET = "BULLET::::"


def parse(line: bytes) -> dict:
    record = json.loads(line)
    text = record["text"]
    return {
        "source_doc_id": page_id(line),
        "title": record["wikipedia_title"],
        "paragraphs": [p.removeprefix(SECTION).removeprefix(BULLET) for p in text],
        "sections": frozenset(i for i, p in enumerate(text) if p.startswith(SECTION)),
        "tables": frozenset(),
    }
