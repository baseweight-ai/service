"""Parse a fetched subset, chunk each page, and write the pages to `documents` and `chunks`.

The subset holds one source record per line. The caller supplies `parse`, which turns a record into
`chunk_page`'s arguments short of the tokenizer, and `tokenize`, the tokenizer chunk sizes are
counted in; `pretrained` loads a Hugging Face tokenizer in that form. Each chunk is stamped with
the chunker's version and the sha256 of the record it came from, so a changed record shows which
document to rebuild. `tsv` is the chunk's text, breadcrumb included, under the english text search
configuration.

Nothing is written unless every gold paragraph falls inside some chunk's range, because a paragraph
no chunk covers can never be retrieved. Documents and chunks are written in one transaction, as the
role in OWNER_DATABASE_URL: a page already in `documents` fails the whole write on its unique key
rather than adding its chunks a second time.
"""

import hashlib
import os
import statistics
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psycopg
import tokenizers

from .chunk import CHUNKER_VERSION, Tokenizer, chunk_page

URL_VARIABLE = "OWNER_DATABASE_URL"
MIB = 1 << 20

Parser = Callable[[bytes], Mapping[str, Any]]

INSERT_DOCUMENT = "INSERT INTO documents (source_doc_id, title) VALUES (%s, %s)"
INSERT_CHUNK = (
    "INSERT INTO chunks (source_doc_id, paragraph_from, paragraph_to, chunk_index, text, tsv,"
    " chunker_version, source_sha256) VALUES (%(source_doc_id)s, %(paragraph_from)s,"
    " %(paragraph_to)s, %(chunk_index)s, %(text)s, to_tsvector('english', %(text)s),"
    " %(chunker_version)s, %(source_sha256)s)"
)


@dataclass(frozen=True)
class Ingested:
    gold_pages: int
    distractor_pages: int
    gold_paragraphs: int
    tokens: list[int]


def connect() -> psycopg.Connection:
    """Connect as the role in OWNER_DATABASE_URL, in autocommit mode."""
    url = os.environ.get(URL_VARIABLE)
    if not url:
        raise RuntimeError(f"{URL_VARIABLE} is not set; see .env.example")
    return psycopg.connect(url, autocommit=True)


def pretrained(model: str, revision: str) -> Tokenizer:
    """The Hugging Face tokenizer of `model` at `revision`, adding no special tokens."""
    hub = tokenizers.Tokenizer.from_pretrained(model, revision=revision)
    return lambda text: hub.encode(text, add_special_tokens=False).offsets


def run_ingest(
    subset: Path,
    parse: Parser,
    tokenize: Tokenizer,
    *,
    gold: Mapping[str, Collection[int]],
    conn: psycopg.Connection,
) -> Ingested:
    """Write every page in `subset` and its chunks; `tokens` counts each chunk's whole text."""
    documents, rows = [], []
    for record in subset.read_bytes().splitlines():
        page = parse(record)
        digest = hashlib.sha256(record).hexdigest()
        documents.append((page["source_doc_id"], page["title"]))
        rows += [
            {**asdict(chunk), "chunker_version": CHUNKER_VERSION, "source_sha256": digest}
            for chunk in chunk_page(**page, tokenize=tokenize)
        ]
    wanted = {(page, i) for page, paragraphs in gold.items() for i in paragraphs}
    covered = {
        (row["source_doc_id"], i)
        for row in rows
        for i in range(row["paragraph_from"], row["paragraph_to"])
    }
    if uncovered := wanted - covered:
        page, i = min(uncovered)
        raise ValueError(
            f"{len(uncovered)} gold paragraphs fall in no chunk's range,"
            f" such as paragraph {i} of page {page}"
        )
    with conn.transaction(), conn.cursor() as cursor:
        cursor.executemany(INSERT_DOCUMENT, documents)
        cursor.executemany(INSERT_CHUNK, rows)
    pages = {source_doc_id for source_doc_id, _ in documents}
    return Ingested(
        gold_pages=len(pages & set(gold)),
        distractor_pages=len(pages - set(gold)),
        gold_paragraphs=len(wanted),
        tokens=[len(tokenize(row["text"])) for row in rows],
    )


def on_disk(conn: psycopg.Connection) -> int:
    """Bytes `documents` and `chunks` take on disk, their TOAST and indexes included."""
    query = "SELECT pg_total_relation_size('documents') + pg_total_relation_size('chunks')"
    return conn.execute(query).fetchone()[0]


def report(ingested: Ingested, size: int, *, budget: int, limit: int) -> str:
    """Page, chunk and token counts, and the size on disk against the budget for the index."""
    tokens = ingested.tokens
    pages = ingested.gold_pages + ingested.distractor_pages
    return "\n".join(
        [
            f"pages: {pages:,} ({ingested.gold_pages:,} gold, "
            f"{ingested.distractor_pages:,} distractors)",
            f"chunks: {len(tokens):,}",
            f"tokens per chunk, breadcrumb included: min {min(tokens):,},"
            f" median {statistics.median(tokens):,g}, mean {statistics.fmean(tokens):,.1f},"
            f" max {max(tokens):,}; {sum(tokens):,} in all",
            f"gold paragraphs: {ingested.gold_paragraphs:,}, each inside some chunk's range",
            f"documents + chunks on disk: {size / MIB:,.1f} MiB, {size / budget:.1%} of the"
            f" {budget / MIB:,.1f} MiB budget for the index, which is {budget / limit:.0%} of"
            f" the {limit / MIB:,.0f} MiB storage limit",
            "That size excludes embeddings and search indexes, which are not built yet and are"
            " most of what the budget protects against.",
        ]
    )
