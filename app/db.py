import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import psycopg
from psycopg.rows import tuple_row

from ingest.run_ingest import connected

# One statement, so the version and both counts come from one snapshot.
INDEX = """
SELECT CASE WHEN count(index_version) = count(*) AND min(index_version) = max(index_version)
    THEN min(index_version) END,
    (SELECT count(*) FROM documents), count(*)
FROM chunks
"""
SNAPSHOT = "SELECT pg_current_snapshot()::text"


@dataclass(frozen=True)
class Index:
    version: str | None
    documents: int
    chunks: int


def url() -> str:
    if not (named := os.environ.get("DATABASE_URL", "").strip()):
        raise RuntimeError("DATABASE_URL is not set; see .env.example")
    return named


def connect() -> psycopg.Connection:
    """One connection per request, not pooled, so none handed out can be stale."""
    return connected("DATABASE_URL", url(), autocommit=True, row_factory=tuple_row)


def index(conn: psycopg.Connection) -> Index:
    return Index(*conn.execute(INDEX).fetchone())


class IndexCache:
    """`index`, read again only once the snapshot moves, as it does when any writer ends.

    The snapshot is read first, so a stored index is never older than its key, and the pair is
    stored as one, so two requests at once cannot pair one's key with the other's index.
    """

    def __init__(self) -> None:
        self._cached: tuple[str, Index] | None = None

    def __call__(self, conn: psycopg.Connection) -> Index:
        key, cached = conn.execute(SNAPSHOT).fetchone()[0], self._cached
        if cached is None or cached[0] != key:
            cached = self._cached = (key, index(conn))
        return cached[1]


@contextmanager
def tenant_transaction(conn: psycopg.Connection, tenant_id: str) -> Iterator[None]:
    """Run one transaction that sees and writes only `tenant_id`'s rows in the tenant tables."""
    if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        raise RuntimeError("tenant_transaction needs a connection outside any transaction")
    with conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
        yield
