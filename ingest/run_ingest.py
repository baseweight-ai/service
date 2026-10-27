"""Parse a fetched subset, chunk each page, and write the pages to `documents` and `chunks`."""

import hashlib
import os
import statistics
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg.conninfo import conninfo_to_dict

from .chunk import CHUNKER_VERSION, Tokenizer, chunk_page

URL_VARIABLE = "OWNER_DATABASE_URL"
MIB = 1 << 20
TEXT_SEARCH_CONFIG = "english"

Parser = Callable[[bytes], Mapping[str, Any]]

EMPTY = "TRUNCATE chunks, documents"
INSERT_DOCUMENT = "INSERT INTO documents (source_doc_id, title) VALUES (%s, %s)"
INSERT_CHUNK = (
    "INSERT INTO chunks (source_doc_id, paragraph_from, paragraph_to, chunk_index, text, tsv,"
    " chunker_version, source_sha256) VALUES (%(source_doc_id)s, %(paragraph_from)s,"
    f" %(paragraph_to)s, %(chunk_index)s, %(text)s, to_tsvector('{TEXT_SEARCH_CONFIG}', %(text)s),"
    " %(chunker_version)s, %(source_sha256)s)"
)
# Every index on the two tables but the btrees their keys need: the text and vector indexes an
# index build makes, which a truncate keeps.
SEARCH_INDEXES = (
    "SELECT coalesce(sum(pg_relation_size(x.indexrelid)), 0)::bigint FROM pg_index x"
    " JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am a ON a.oid = i.relam"
    " WHERE x.indrelid IN ('documents'::regclass, 'chunks'::regclass) AND a.amname <> 'btree'"
)


@dataclass(frozen=True)
class Ingested:
    gold_pages: int
    distractor_pages: int
    gold_paragraphs: int
    tokens: list[int]


def connect() -> psycopg.Connection:
    """Connect as the role in OWNER_DATABASE_URL, in autocommit mode, printing where it connected.

    The database is named by its user, host, port and name, never its password, so that ingest and
    index say where they are about to write.
    """
    url = os.environ.get(URL_VARIABLE, "").strip()
    if not url:
        raise RuntimeError(f"{URL_VARIABLE} is not set; see .env.example")
    conn = connected(URL_VARIABLE, url, autocommit=True)
    info = conn.info
    print(f"writing to {info.user}@{info.host}:{info.port}/{info.dbname}", flush=True)
    return conn


def connected(variable: str, url: str, **options: Any) -> psycopg.Connection:
    """A connection to `url`, which `variable` holds, refused by name alone if `url` does not parse.

    libpq's refusal of a URL quotes it, password included, and an error encoding it holds it whole,
    so the URL is parsed before connecting and either failure replaced by an error that shows none
    of it, raised outside the handler with nothing chained.
    """
    try:
        conninfo_to_dict(url)
    except (psycopg.ProgrammingError, UnicodeError):
        pass
    else:
        return psycopg.connect(url, **options)
    raise RuntimeError(
        f"{variable} is not a connection string libpq can parse; its value is not shown, since it"
        " can hold a password; see .env.example"
    )


def pretrained(model: str, revision: str) -> Tokenizer:
    """The Hugging Face tokenizer of `model` at `revision`, adding no special tokens."""
    # Imported on use, since the served API imports this module but never tokenizes.
    import tokenizers

    hub = tokenizers.Tokenizer.from_pretrained(model, revision=revision)
    return lambda text: hub.encode(text, add_special_tokens=False).offsets


def run_ingest(
    subset: Path,
    parse: Parser,
    tokenize: Tokenizer,
    *,
    gold: Mapping[str, Collection[int]],
    conn: psycopg.Connection,
    replace: bool = False,
) -> Ingested:
    """Write every page in `subset` and its chunks; `tokens` counts each chunk's whole text.

    With `replace`, both tables are emptied in the transaction that refills them, so a run that
    fails leaves them as they were rather than empty.
    """
    documents, rows = [], []
    # Split at line feeds alone, as fetch split the source, so a record is the line page_id read.
    for record in subset.read_bytes().removesuffix(b"\n").split(b"\n"):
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
        if replace:
            cursor.execute(EMPTY)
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


def search_indexes(conn: psycopg.Connection) -> int:
    """Bytes the search indexes on `documents` and `chunks` take, 0 before any index build."""
    return conn.execute(SEARCH_INDEXES).fetchone()[0]


def against_budget(size: int, *, budget: int, limit: int) -> str:
    """`size` in MiB and as a share of `budget`, and `budget` as a share of the storage `limit`."""
    return (
        f"{size / MIB:,.1f} MiB, {size / budget:.1%} of the {budget / MIB:,.1f} MiB budget for the"
        f" index, which is {budget / limit:.0%} of the {limit / MIB:,.0f} MiB storage limit"
    )


def report(ingested: Ingested, size: int, *, indexed: int, budget: int, limit: int) -> str:
    """Page, chunk and token counts, and the size on disk against the budget for the index.

    `indexed` bytes of that size are search indexes, which an earlier build leaves in place.
    """
    tokens = ingested.tokens
    pages = ingested.gold_pages + ingested.distractor_pages
    held = (
        f"That size includes {indexed / MIB:,.1f} MiB of search indexes an earlier build left in"
        " place, the text index refilled as the chunks were written and the vector index empty"
        " until they are embedded; it excludes embeddings, which are not written yet."
        if indexed
        else "That size excludes embeddings and search indexes, which are not built yet and are"
        " most of what the budget protects against."
    )
    return "\n".join(
        [
            f"pages: {pages:,} ({ingested.gold_pages:,} gold, "
            f"{ingested.distractor_pages:,} distractors)",
            f"chunks: {len(tokens):,}",
            f"tokens per chunk, breadcrumb included: min {min(tokens):,},"
            f" median {statistics.median(tokens):,g}, mean {statistics.fmean(tokens):,.1f},"
            f" max {max(tokens):,}; {sum(tokens):,} in all",
            f"gold paragraphs: {ingested.gold_paragraphs:,}, each inside some chunk's range",
            f"documents + chunks on disk: {against_budget(size, budget=budget, limit=limit)}",
            held,
        ]
    )
