"""Postgres access as the RLS-bound app role in DATABASE_URL, one tenant per transaction."""

import os
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import psycopg
from psycopg.rows import tuple_row

# One statement, so the version and both counts come from one snapshot.
INDEX = """
SELECT CASE WHEN count(index_version) = count(*) AND min(index_version) = max(index_version)
    THEN min(index_version) END,
    (SELECT count(*) FROM documents), count(*)
FROM chunks
"""
TITLES = "SELECT source_doc_id, title FROM documents WHERE source_doc_id = ANY(%s)"
SNAPSHOT = "SELECT pg_current_snapshot()::text"


@dataclass(frozen=True)
class Index:
    """The served index's version, None unless every chunk carries the same one, and its size."""

    version: str | None
    documents: int
    chunks: int


def url() -> str:
    """The database DATABASE_URL names, refused when it is not set."""
    if not (named := os.environ.get("DATABASE_URL", "").strip()):
        raise RuntimeError("DATABASE_URL is not set; see .env.example")
    return named


def connect() -> psycopg.Connection:
    """Connect as the role in DATABASE_URL, in autocommit mode with tuple rows.

    The API opens one per request rather than pooling them, so none it hands out can be stale.
    """
    return psycopg.connect(url(), autocommit=True, row_factory=tuple_row)


def index(conn: psycopg.Connection) -> Index:
    """The version every chunk carries, None unless one, and how many documents and chunks."""
    return Index(*conn.execute(INDEX).fetchone())


class IndexCache:
    """`index`, read again only once some transaction has ended since it was last read.

    The database's snapshot moves whenever a transaction that wrote anything ends, so no commit goes
    unseen, and it is read before the index, so a stored index is never older than its key. Key and
    index are stored as one pair, so two requests at once cannot pair one's key with the other's.
    """

    def __init__(self) -> None:
        self._cached: tuple[str, Index] | None = None

    def __call__(self, conn: psycopg.Connection) -> Index:
        key, cached = conn.execute(SNAPSHOT).fetchone()[0], self._cached
        if cached is None or cached[0] != key:
            cached = self._cached = (key, index(conn))
        return cached[1]


def titles(conn: psycopg.Connection, source_doc_ids: Collection[str]) -> dict[str, str]:
    """The title of each of `source_doc_ids` that `documents` holds; one it lacks is left out."""
    return dict(conn.execute(TITLES, (list(source_doc_ids),)).fetchall())


@contextmanager
def tenant_transaction(conn: psycopg.Connection, tenant_id: str) -> Iterator[None]:
    """Run one transaction that sees and writes only `tenant_id`'s rows in the tenant tables."""
    if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        raise RuntimeError("tenant_transaction needs a connection outside any transaction")
    with conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
        yield
