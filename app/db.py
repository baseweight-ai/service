"""Postgres access as the RLS-bound app role in DATABASE_URL, one tenant per transaction."""

import os
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg


def connect() -> psycopg.Connection:
    """Connect as the role in DATABASE_URL, in autocommit mode."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set; see .env.example")
    return psycopg.connect(url, autocommit=True)


@contextmanager
def tenant_transaction(conn: psycopg.Connection, tenant_id: str) -> Iterator[None]:
    """Run one transaction that sees and writes only `tenant_id`'s rows in the tenant tables."""
    if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        raise RuntimeError("tenant_transaction needs a connection outside any transaction")
    with conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
        yield
