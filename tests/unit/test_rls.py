from contextlib import ExitStack

import psycopg
import pytest
from psycopg import sql

from app import db

pytestmark = pytest.mark.db

TENANTS = ("rls-test-tenant-a", "rls-test-tenant-b")
TENANT_TABLES = ("eval_runs", "memories")
CORPUS_TABLES = ("chunks", "documents", "corpus_statistics")


def delete_rows(sessions: dict[str, psycopg.Connection]) -> None:
    query = sql.SQL("DELETE FROM {} WHERE tenant_id = %s")
    for tenant, conn in sessions.items():
        with db.tenant_transaction(conn, tenant):
            for table in TENANT_TABLES:
                conn.execute(query.format(sql.Identifier(table)), (tenant,))


@pytest.fixture
def sessions():
    """One connection per tenant, so each tenant is its own Postgres session."""
    with ExitStack() as stack:
        yield {tenant: stack.enter_context(db.connect()) for tenant in TENANTS}


@pytest.fixture
def seeded(sessions):
    """Commit one row per tenant table for each tenant, each through its own session.

    The rows must be committed: a session never sees another session's uncommitted rows, so
    uncommitted seeds would pass the isolation test with no policy at all.
    """
    delete_rows(sessions)  # leftovers from an interrupted run
    insert = sql.SQL("INSERT INTO {} (tenant_id) VALUES (%s) RETURNING id")
    ids = {}
    for tenant, conn in sessions.items():
        with db.tenant_transaction(conn, tenant):
            ids[tenant] = {
                table: conn.execute(insert.format(sql.Identifier(table)), (tenant,)).fetchone()[0]
                for table in TENANT_TABLES
            }
    yield ids
    delete_rows(sessions)


def test_sessions_are_not_exempt_from_rls(sessions):
    query = "SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
    for conn in sessions.values():
        role, rolsuper, rolbypassrls = conn.execute(query).fetchone()
        assert not rolsuper, f"connected as {role}, a superuser"
        assert not rolbypassrls, f"connected as {role}, which has BYPASSRLS"


def test_only_tenant_tables_carry_tenant_id_and_rls(sessions):
    query = (
        "SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity,"
        " EXISTS (SELECT FROM pg_attribute a WHERE a.attrelid = c.oid AND a.attname = 'tenant_id')"
        " FROM pg_class c"
        " WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p')"
    )
    rows = sessions[TENANTS[0]].execute(query).fetchall()
    tenant = {(t, True, True, True) for t in TENANT_TABLES}
    corpus = {(t, False, False, False) for t in CORPUS_TABLES}
    assert set(rows) == tenant | corpus


def test_app_only_reads_corpus_tables(sessions):
    query = (
        "SELECT t, has_table_privilege(t, 'SELECT'),"
        " has_table_privilege(t, 'INSERT, UPDATE, DELETE')"
        " FROM unnest(%s::text[]) AS t"
    )
    rows = sessions[TENANTS[0]].execute(query, (list(CORPUS_TABLES),)).fetchall()
    assert set(rows) == {(t, True, False) for t in CORPUS_TABLES}


def test_the_toast_warm_up_runs_as_its_owner_on_a_fixed_path_and_only_named_roles_may_call_it(
    sessions,
):
    query = (
        "SELECT p.prosecdef, p.proconfig, has_function_privilege(p.oid, 'EXECUTE'),"
        " EXISTS (SELECT FROM aclexplode(p.proacl) AS a WHERE a.grantee = 0)"
        " FROM pg_proc AS p WHERE p.oid = 'public.prewarm_chunks_toast()'::regprocedure"
    )
    row = sessions[TENANTS[0]].execute(query).fetchone()
    # PUBLIC, grantee 0, may not call it; the service's role may.
    assert row == (True, ["search_path=pg_catalog, pg_temp"], True, False)


def test_chunks_name_their_document_source_doc_id(sessions):
    cursor = sessions[TENANTS[0]].execute("SELECT * FROM chunks LIMIT 0")
    columns = {column.name for column in cursor.description}
    assert "source_doc_id" in columns
    assert "kilt_page_id" not in columns


def test_tenant_transaction_refuses_a_connection_in_a_transaction(sessions):
    conn = sessions[TENANTS[0]]
    with db.tenant_transaction(conn, TENANTS[0]):
        with pytest.raises(RuntimeError):
            with db.tenant_transaction(conn, TENANTS[1]):
                pass


def test_tenants_cannot_read_each_others_rows(sessions, seeded):
    query = sql.SQL("SELECT id, tenant_id FROM {} ORDER BY id")
    for tenant, conn in sessions.items():
        with db.tenant_transaction(conn, tenant):
            for table in TENANT_TABLES:
                rows = conn.execute(query.format(sql.Identifier(table))).fetchall()
                assert rows == [(seeded[tenant][table], tenant)], f"{tenant} reads {table}: {rows}"
