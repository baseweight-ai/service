"""The live wiring: what it reports is read from what it runs, and its database stages."""

import os
import subprocess
import threading
from types import SimpleNamespace

import pytest
from psycopg.rows import tuple_row
from starlette.testclient import TestClient

from app import api, db
from app.api import Settings, configured, create_app, live, opened, revision
from app.db import Index
from ingest.run_ingest import INSERT_DOCUMENT
from tests.integration.test_index import Fake
from tests.integration.test_retrieval import restamp, temporary, write

SHA = "89abcdef0123456789abcdef0123456789abcdef"
ENVIRONMENT = {
    # A port nothing listens on: no route below reaches the provider or the database.
    "LLM_BASE_URL": "http://127.0.0.1:9",
    "LLM_API_KEY": "unused",
    "LLM_MODEL": "served/generator",
    "JUDGE_MODEL": "served/judge",
    "DATABASE_URL": "postgresql://unused@127.0.0.1:9/unused",
    "CORS_ORIGINS": "https://a.example, https://b.example",
}
# Upper bounds on a wait, so a broken lock fails the test rather than hanging it.
HELD_S = 5.0
# Ample time for a second call to get in beside the first, were nothing keeping it out.
GRACE_S = 0.2


@pytest.fixture
def environment(monkeypatch):
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def settings():
    """Settings for a fixture corpus, from the environment as the service reads it."""
    return configured("fixture-corpus", "Fixture text.", lambda source_doc_id, title: title, SHA)


class Gate:
    """An embedder or statistics call recording each entry and exit, holding "first" inside."""

    model, revision = "gated/embedder", "r1"

    def __init__(self):
        self.inside, self.released, self.order = threading.Event(), threading.Event(), []

    def __call__(self, name):
        self.order.append(f"{name} in")
        if name == "first":
            self.inside.set()
            self.released.wait(HELD_S)
        self.order.append(f"{name} out")

    query = __call__

    def race(self, call):
        """The entries and exits when `call` is made twice at once, the first held inside."""
        first = threading.Thread(target=call, args=("first",))
        first.start()
        self.inside.wait(HELD_S)
        second = threading.Thread(target=call, args=("second",))
        second.start()
        second.join(GRACE_S)
        self.released.set()
        first.join(HELD_S)
        second.join(HELD_S)
        return self.order


class Answers:
    """A connection answering the snapshot and index statements, recording each one it is sent."""

    def __init__(self, snapshot, index):
        self.snapshot, self.index, self.statements = snapshot, index, []

    def execute(self, statement):
        self.statements.append(statement)
        row = (self.snapshot,) if statement == db.SNAPSHOT else self.index
        return SimpleNamespace(fetchone=lambda: row)


def test_meta_names_each_model_by_the_object_the_live_stages_run(environment):
    app = create_app(settings(), live(lambda: Fake(model="served/embedder")))
    meta = TestClient(app).get("/v1/meta", headers={"Origin": "https://b.example"})
    assert meta.json()["models"] == {
        "generator": {"id": "served/generator", "license": None},
        "judge": {"id": "served/judge", "license": None},
        "embedding": {"id": "served/embedder", "license": None},
    }
    # Both listed origins are allowed, each with the space after its comma dropped.
    assert meta.headers["access-control-allow-origin"] == "https://b.example"


@pytest.mark.parametrize("variable", ["JUDGE_MODEL", "DATABASE_URL"])
def test_a_missing_variable_fails_before_the_embedder_is_loaded(environment, variable):
    environment.delenv(variable)
    with pytest.raises(RuntimeError, match=variable):
        live(lambda: pytest.fail("the embedder was loaded"))


def test_no_origin_configured_is_refused_as_the_settings_are_built(environment):
    environment.setenv("CORS_ORIGINS", " , ")
    with pytest.raises(ValueError, match="origin"):
        settings()


@pytest.mark.parametrize(
    "origin",
    [
        # A browser sends no path, not even "/", and lowercases the scheme and the host.
        "https://site.example/",
        "https://site.example/app",
        "HTTPS://site.example",
        "https://Site.example",
        "site.example",
        "https://site.example:port",
        # A browser leaves out the scheme's default port, so it never sends either of these.
        "https://site.example:443",
        "http://site.example:80",
        "*",
    ],
)
def test_an_origin_no_browser_sends_is_refused_as_the_settings_are_built(origin):
    with pytest.raises(ValueError, match="origin"):
        Settings(
            SHA, "fixture-corpus", "Fixture text.", lambda *_: "", ("https://a.example", origin)
        )


def test_an_origin_as_a_browser_sends_it_is_allowed():
    # 443 is not http's default, nor 80 https's, so a browser sends each port here as written.
    allowed = (
        "https://site.example",
        "http://localhost:3000",
        "http://127.0.0.1:8080",
        "http://site.example:443",
        "https://site.example:80",
    )
    assert Settings(SHA, "c", "a", lambda *_: "", allowed).origins == allowed


def test_the_settings_name_the_commit_they_are_given_and_run_no_git(environment, tmp_path):
    # No git can be found on an empty PATH, so a settings that ran it could not be built.
    environment.setenv("PATH", str(tmp_path))
    assert settings().git_sha == SHA


def test_git_sha_names_the_checked_out_commit_and_whether_the_tree_differs(tmp_path, monkeypatch):
    # The user's own git configuration plays no part, so nothing hides a file or signs a commit.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def git(*args):
        run = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t.invalid"]
        return subprocess.run([*run, *args], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-qm", "one")
    head = git("rev-parse", "HEAD").strip()
    assert revision(tmp_path) == head
    # A file the commit does not hold is code the process may be running.
    (tmp_path / "b.py").write_text("y = 1\n")
    assert revision(tmp_path) == f"{head}-dirty"
    (tmp_path / "b.py").unlink()
    (tmp_path / "a.py").write_text("x = 2\n")
    assert revision(tmp_path) == f"{head}-dirty"


def test_a_repository_git_cannot_read_stops_the_start_with_gits_own_reason(tmp_path, monkeypatch):
    # Git stops looking for a repository at tmp_path, so it finds none above it either.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    run = ["git", "-C", str(tmp_path), "rev-parse", "HEAD"]
    reason = subprocess.run(run, capture_output=True, text=True).stderr.strip()
    assert reason
    with pytest.raises(RuntimeError) as refused:
        revision(tmp_path)
    assert reason in str(refused.value)


def test_the_embedder_is_warmed_by_one_query_before_any_request(environment):
    gate = Gate()
    live(lambda: gate)
    # One query's entry and its exit.
    assert len(gate.order) == 2


def test_one_request_at_a_time_encodes_a_query(environment):
    gate = Gate()
    embedder = live(lambda: gate).embedder
    # The warm-up's entry and exit, made before any request.
    del gate.order[:2]
    assert gate.race(embedder.query) == ["first in", "first out", "second in", "second out"]


def test_one_request_at_a_time_reads_and_stores_the_corpus_statistics(environment, monkeypatch):
    gate = Gate()
    monkeypatch.setattr(api, "CorpusCache", lambda: gate)
    monkeypatch.setattr(api, "hybrid", lambda query, conn, embedder, statistics: statistics(conn))
    stages = live(Fake)
    order = gate.race(lambda name: stages.retrieve(name, "a query", stages.embedder))
    assert order == ["first in", "first out", "second in", "second out"]


def test_health_reads_the_index_again_only_once_the_snapshot_has_moved(environment):
    index = live(Fake).index
    conn = Answers("10:12:10", ("v1", 3, 4))
    assert index(conn) == index(conn) == Index("v1", 3, 4)
    # Transaction 10 ended, so the snapshot moved and the index may have changed with it.
    conn.snapshot, conn.index = "12:12:", ("v2", 3, 5)
    assert index(conn) == Index("v2", 3, 5)
    assert conn.statements == [db.SNAPSHOT, db.INDEX, db.SNAPSHOT, db.SNAPSHOT, db.INDEX]


@pytest.mark.db
def test_a_request_connection_is_autocommit_with_tuple_rows_as_the_api_requires():
    with opened(db.connect) as conn:
        assert conn.autocommit and conn.row_factory is tuple_row


@pytest.mark.db
def test_index_and_titles_read_what_health_and_chat_report():
    with db.connect() as conn, conn.transaction(force_rollback=True):
        temporary(conn, "documents", "chunks")
        pages = [("7", "Larkmoor"), ("9", "Elsewhere"), ("11", "Unchunked")]
        conn.cursor().executemany(INSERT_DOCUMENT, pages)
        write(conn, ["one", "two", "three", "four"])
        restamp(conn, "v1")
        # Three documents and four chunks, every chunk under v1.
        assert db.index(conn) == Index("v1", 3, 4)
        # Page 404 is not held, so it has no title rather than a made-up one.
        assert db.titles(conn, {"7", "404"}) == {"7": "Larkmoor"}
        write(conn, ["five"])
        # A fifth chunk awaiting its index version: no version is carried by every chunk.
        assert db.index(conn) == Index(None, 3, 5)
        conn.execute("UPDATE chunks SET index_version = 'v2' WHERE index_version IS NULL")
        # Two versions, v1 on four chunks and v2 on one: still none carried by every chunk.
        assert db.index(conn) == Index(None, 3, 5)


@pytest.mark.db
def test_a_transaction_ending_anywhere_moves_the_snapshot_so_the_index_is_read_again():
    cache = db.IndexCache()
    with db.connect() as conn, db.connect() as other, conn.transaction(force_rollback=True):
        temporary(conn, "documents", "chunks")
        conn.cursor().executemany(INSERT_DOCUMENT, [("7", "Larkmoor")])
        write(conn, ["one", "two"])
        restamp(conn, "v1")
        # One document and two chunks, both under v1.
        assert cache(conn) == Index("v1", 1, 2)
        write(conn, ["three"])
        # A transaction that takes an id and commits, writing nothing, still ends one.
        other.execute("SELECT pg_current_xact_id()")
        # The third chunk awaits its index version, so no version is carried by every chunk.
        assert cache(conn) == Index(None, 1, 3)
