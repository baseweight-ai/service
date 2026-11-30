import logging
import math
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import anyio
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI
from psycopg.rows import tuple_row
from starlette.testclient import TestClient

from app import api, db, retrieval
from app.api import Settings, configured, create_app, live, opened, revision
from app.db import Index
from app.retrieval import RERANKER_MODEL
from ingest.embed import EmbeddingFailed
from ingest.run_ingest import INSERT_DOCUMENT
from tests.contract.fakes import QUESTION, SETTINGS, Connection, Service, client
from tests.contract.test_errors import logged
from tests.integration.test_index import Fake, embedding_recipe, index_recipe, sha, temporary, unit
from tests.integration.test_ingest import UNPARSEABLE
from tests.integration.test_retrieval import read_by, restamp, write

SHA = "89abcdef0123456789abcdef0123456789abcdef"
ENVIRONMENT = {
    "LLM_BASE_URL": "http://127.0.0.1:9",
    "LLM_API_KEY": "unused",
    "LLM_MODEL": "served/generator",
    "JUDGE_MODEL": "served/judge",
    "RERANKER_BASE_URL": "http://127.0.0.1:9/v1/inference",
    "RERANKER_API_KEY": "unused",
    "DATABASE_URL": "postgresql://unused@127.0.0.1:9/unused",
    "CORS_ORIGINS": "https://a.example, https://b.example",
}
HELD_S = 5.0
# Ample time for a second call to get in beside the first, were nothing keeping it out.
GRACE_S = 0.2


@pytest.fixture
def environment(monkeypatch):
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def settings():
    return configured("fixture-corpus", "Fixture text.", lambda source_doc_id, title: title, SHA)


class Gate:
    def __init__(self):
        self.inside, self.released, self.order = threading.Event(), threading.Event(), []

    def __call__(self, name):
        self.order.append(f"{name} in")
        if name == "first":
            self.inside.set()
            self.released.wait(HELD_S)
        self.order.append(f"{name} out")

    def race(self, call):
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


class Answers(Connection):
    # The corpus statistics' key and row, which `read_by` answers for the build to read.
    key, row = ("v1", 11, 12), (2, 9.0)

    def __init__(self, snapshot, index, compute="c1"):
        super().__init__(True, tuple_row)
        self.snapshot, self.index, self.compute = snapshot, index, compute
        self.statements, self.prewarmed = [], []

    def execute(self, statement, params=None):
        self.statements.append(statement)
        if statement == api.STARTED:
            return SimpleNamespace(fetchone=lambda: (self.compute,))
        if "prewarm" in statement:
            # What it was asked to read, and a count of blocks read, which the build ignores.
            self.prewarmed.append(statement)
            return SimpleNamespace(fetchone=lambda: (1,))
        row = (self.snapshot,) if statement == db.SNAPSHOT else self.index
        return SimpleNamespace(fetchone=lambda: row)


def test_meta_names_each_model_by_the_object_the_live_stages_run(environment):
    read_by(environment, lambda conn: None)
    environment.setattr(db, "connect", lambda: Answers("1:1:", ("v1", 1, 1)))
    app = create_app(settings(), live(lambda: Fake(model="served/embedder")))
    meta = TestClient(app).get("/v1/meta", headers={"Origin": "https://b.example"})
    assert meta.json()["models"] == {
        "generator": {"id": "served/generator", "license": None},
        "judge": {"id": "served/judge", "license": None},
        "embedding": {"id": "served/embedder", "license": None},
        "reranker": {"id": RERANKER_MODEL, "license": "Apache-2.0"},
    }
    assert meta.headers["access-control-allow-origin"] == "https://b.example"


@pytest.mark.parametrize("variable", ["JUDGE_MODEL", "RERANKER_API_KEY", "DATABASE_URL"])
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
        "https://site.example/",
        "https://site.example/app",
        "HTTPS://site.example",
        "https://Site.example",
        "site.example",
        "https://site.example:port",
        "https://site.example:443",
        "http://127.0.0.1:80",
        "*",
    ],
)
def test_an_origin_no_browser_sends_is_refused_as_the_settings_are_built(origin):
    with pytest.raises(ValueError, match="origin"):
        Settings(
            SHA, "fixture-corpus", "Fixture text.", lambda *_: "", ("https://a.example", origin)
        )


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:8080",
        "http://site.example:8080",
        "http://127.0.0.1.example:8080",
        "http://10.0.0.1:8080",
        "http://0.0.0.0:8080",
    ],
)
def test_plain_http_is_refused_unless_to_a_loopback_address_written_as_an_ip(origin):
    # Whoever answers a name, or sits on the path to another address, can serve a page there.
    with pytest.raises(ValueError, match="loopback address written as an IP"):
        Settings(SHA, "c", "a", lambda *_: "", ("https://a.example", origin))


def test_an_origin_as_a_browser_sends_it_is_allowed():
    allowed = (
        "https://site.example",
        "https://localhost:3000",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:443",
        "https://site.example:80",
    )
    assert Settings(SHA, "c", "a", lambda *_: "", allowed).origins == allowed


def test_the_settings_name_the_commit_they_are_given_and_run_no_git(environment, tmp_path):
    environment.setenv("PATH", str(tmp_path))
    assert settings().git_sha == SHA


def test_git_sha_names_the_checked_out_commit_and_whether_the_tree_differs(tmp_path, monkeypatch):
    # The user's own git configuration plays no part, so nothing hides a file or signs a commit.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    # A commit baked in at build gives way to a checkout git can read.
    monkeypatch.setenv("GIT_SHA", SHA)

    def git(*args):
        run = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t.invalid"]
        return subprocess.run([*run, *args], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-qm", "one")
    head = git("rev-parse", "HEAD").strip()
    assert revision(tmp_path) == head
    (tmp_path / "b.py").write_text("y = 1\n")
    assert revision(tmp_path) == f"{head}-dirty"
    (tmp_path / "b.py").unlink()
    (tmp_path / "a.py").write_text("x = 2\n")
    assert revision(tmp_path) == f"{head}-dirty"


def test_a_repository_git_cannot_read_stops_the_start_with_gits_own_reason(tmp_path, monkeypatch):
    # Git stops looking for a repository at tmp_path, so it finds none above it either.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.delenv("GIT_SHA", raising=False)
    run = ["git", "-C", str(tmp_path), "rev-parse", "HEAD"]
    reason = subprocess.run(run, capture_output=True, text=True).stderr.strip()
    assert reason
    with pytest.raises(RuntimeError) as refused:
        revision(tmp_path)
    assert reason in str(refused.value)


@pytest.mark.parametrize("baked", [SHA, f"{SHA}-dirty"])
def test_where_git_reads_no_checkout_the_commit_is_the_one_baked_in(tmp_path, monkeypatch, baked):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.setenv("GIT_SHA", baked)
    assert revision(tmp_path) == baked


def test_without_git_the_baked_commit_is_read_and_without_either_the_start_stops(
    tmp_path, monkeypatch
):
    # An image holds neither git nor a checkout.
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("GIT_SHA", SHA)
    assert revision(tmp_path) == SHA
    monkeypatch.delenv("GIT_SHA")
    with pytest.raises(RuntimeError, match="GIT_SHA is not set"):
        revision(tmp_path)


@pytest.mark.parametrize("baked", ["main", SHA[:12], SHA.upper(), f"{SHA}-clean", f"{SHA}x"])
def test_a_baked_commit_that_is_no_commit_id_stops_the_start(tmp_path, monkeypatch, baked):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("GIT_SHA", baked)
    with pytest.raises(RuntimeError, match="GIT_SHA"):
        revision(tmp_path)


def test_the_live_stages_carry_the_index_version_their_embedder_implies(environment):
    names = {"provider": "api.example.com", "model": "served/embedder", "dimensions": 8}
    embedder = Fake(**names)
    stages = live(lambda: embedder)
    vectors = sha(embedding_recipe(**names))
    assert stages.embedder is embedder
    assert stages.index_version == sha(index_recipe(vectors))


def test_the_live_stages_read_the_corpus_statistics_with_no_lock_of_their_own(
    environment, monkeypatch
):
    gate = Gate()
    monkeypatch.setattr(api, "CorpusCache", lambda: gate)
    monkeypatch.setattr(api, "retrieve", lambda query, statistics, **stages: statistics(query))
    stages = live(Fake)
    order = gate.race(
        lambda name: stages.retrieve(name, (), stages.embedder, stages.scorer, lambda hits: None)
    )
    # The cache locks only to read a new key's row, so the second goes in and out while the first
    # is held.
    assert order == ["first in", "second in", "second out", "first out"]


def test_the_live_build_reads_the_stored_corpus_statistics_so_the_first_searches_read_none(
    environment, monkeypatch
):
    read = []
    read_by(monkeypatch, read.append)
    conn = Answers("1:1:", ("v1", 1, 1))
    environment.setattr(db, "connect", lambda: conn)
    for search in ("retrieve", "lexical", "hybrid"):
        monkeypatch.setattr(api, search, lambda query, *, statistics, **_: statistics(conn))
    stages = live(Fake)
    create_app(settings(), stages)
    # One read, made as the app is built, before any request.
    assert read == [conn]
    query = QUESTION["query"]
    stages.retrieve(query, (), stages.embedder, stages.scorer, lambda hits: None)
    stages.lexical(query)
    stages.fused(query, stages.embedder)
    # The first search of each kind finds them cached under the key it reads.
    assert read == [conn]


def test_a_live_build_over_a_corpus_with_no_statistics_stored_refuses_to_start(environment):
    def keyed(conn, query, params=None):
        # The key is read, and no row is stored under it.
        return [conn.key] if query == retrieval.CORPUS_KEY else []

    environment.setattr(retrieval, "_rows", keyed)
    environment.setattr(db, "connect", lambda: Answers("1:1:", ("v1", 1, 1)))
    with pytest.raises(api.Unservable, match="no corpus statistics are stored"):
        create_app(settings(), live(Fake))


def test_the_build_reads_the_corpus_statistics_once_on_its_one_connection_while_it_is_open():
    service = Service()
    client(service)
    [built] = service.connections
    assert service.statistics_read == [(built, True)]


def test_an_index_under_no_one_version_is_refused_before_its_statistics_are_read():
    service = Service(index=Index(None, 2, 10))
    with pytest.raises(api.Unservable, match="not built under one version"):
        client(service)
    assert service.statistics_read == []


def test_the_live_build_prewarms_every_relation_a_search_reads_on_its_connection(environment):
    read_by(environment, lambda conn: None)
    conn = Answers("1:1:", ("v1", 1, 1))
    environment.setattr(db, "connect", lambda: conn)
    create_app(settings(), live(Fake))
    # Once: both tables with their indexes, then the chunks' TOAST table through its owner.
    assert conn.prewarmed == [retrieval.PREWARM, retrieval.PREWARM_TOAST]


def test_the_build_prewarms_the_dense_index_once_on_its_one_connection_while_it_is_open():
    service = Service()
    client(service)
    [built] = service.connections
    assert service.prewarmed == [(built, True)]


def test_an_index_under_no_one_version_is_refused_before_it_is_prewarmed():
    service = Service(index=Index(None, 2, 10))
    with pytest.raises(api.Unservable, match="not built under one version"):
        client(service)
    assert service.prewarmed == []


class Compute(Connection):
    """A connection to a database compute that started at `started`."""

    def __init__(self, started):
        super().__init__(True, tuple_row)
        self.started = started

    def execute(self, statement, params=None):
        assert statement == api.STARTED
        return SimpleNamespace(fetchone=lambda: (self.started,))


class Waking:
    """A warmer on a fake clock and fake connections, whose warm-ups run when `run` is called."""

    def __init__(self):
        self.now, self.started, self.fails = 1000.0, "c1", None
        self.prewarmed, self.pending = [], []
        self.warmer = api.Warmer(
            lambda: Compute(self.started),
            self.prewarm,
            clock=lambda: self.now,
            start=self.pending.append,
        )
        with opened(self.warmer.connect) as conn:
            self.warmer.warm(conn)

    def prewarm(self, conn):
        if self.fails:
            raise self.fails
        self.prewarmed.append(conn.started)
        return 1

    def woken(self, after_s=0.0):
        self.now += after_s
        self.warmer.woken()
        while self.pending:
            self.pending.pop(0)()


def test_a_wake_after_five_idle_database_minutes_warms_a_compute_that_has_restarted():
    waking = Waking()
    waking.started = "c2"
    waking.woken(after_s=api.IDLE_S)
    assert waking.prewarmed == ["c1", "c2"]


def test_a_wake_inside_five_idle_database_minutes_starts_no_warm_up():
    waking = Waking()
    waking.started = "c2"
    waking.woken(after_s=api.IDLE_S - 1)
    assert waking.prewarmed == ["c1"]


def test_each_use_of_the_database_starts_the_five_idle_minutes_again():
    waking = Waking()
    waking.started, waking.now = "c2", waking.now + 200
    waking.warmer.connect().close()
    waking.woken(after_s=api.IDLE_S - 1)
    assert waking.prewarmed == ["c1"]


def test_a_wake_on_a_compute_that_has_not_restarted_reads_nothing_again():
    waking = Waking()
    waking.woken(after_s=api.IDLE_S)
    assert waking.prewarmed == ["c1"]


def test_a_wake_while_a_warm_up_runs_starts_no_other():
    waking = Waking()
    waking.now += api.IDLE_S
    waking.warmer.woken()
    waking.warmer.woken()
    assert len(waking.pending) == 1


def test_a_failed_warm_up_is_logged_by_type_and_frames_and_a_later_wake_tries_again(caplog):
    waking = Waking()
    waking.started, waking.fails = "c2", OSError("the compute refused")
    waking.woken(after_s=api.IDLE_S)
    [failed] = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert "OSError" in failed and "refused" not in failed
    waking.fails = None
    waking.woken(after_s=api.IDLE_S)
    assert waking.prewarmed == ["c1", "c2"]


def test_a_request_through_the_proxy_is_a_possible_wake_and_one_sent_direct_is_not():
    service = Service()
    app = client(service)
    # A check sent straight to the service names no client: only the proxy names one.
    app.get("/v1/health")
    assert service.wakes == 0
    for path in ("/v1/health", "/v1/meta"):
        app.get(path, headers={api.CLIENT_HEADER: "203.0.113.9"})
    assert service.wakes == 2


def test_every_live_search_connects_as_the_build_does_so_the_warmer_notes_each_use(
    environment, monkeypatch
):
    handed = []
    for search in ("retrieve", "lexical", "hybrid"):
        monkeypatch.setattr(api, search, lambda query, *, connect, **_: handed.append(connect))
    stages = live(Fake)
    stages.retrieve(QUESTION["query"], (), stages.embedder, stages.scorer, lambda hits: None)
    stages.lexical(QUESTION["query"])
    stages.fused(QUESTION["query"], stages.embedder)
    assert handed == [stages.connect] * 3


def test_the_live_stages_warm_a_restarted_compute_after_a_wake(environment, monkeypatch):
    read_by(environment, lambda conn: None)
    computes = iter(("c1", "c2"))
    opened_by_stages = []

    def connect():
        opened_by_stages.append(Answers("1:1:", ("v1", 1, 1), next(computes)))
        return opened_by_stages[-1]

    environment.setattr(db, "connect", connect)
    monkeypatch.setattr(api, "IDLE_S", 0.0)
    monkeypatch.setattr(api, "background", lambda run: run())
    stages = live(Fake)
    create_app(settings(), stages)
    stages.woken()
    built, woke = opened_by_stages
    assert built.prewarmed == woke.prewarmed == [retrieval.PREWARM, retrieval.PREWARM_TOAST]


def test_health_reads_the_index_again_only_once_the_snapshot_has_moved(environment):
    index = live(Fake).index
    conn = Answers("10:12:10", ("v1", 3, 4))
    assert index(conn) == index(conn) == Index("v1", 3, 4)
    conn.snapshot, conn.index = "12:12:", ("v2", 3, 5)
    assert index(conn) == Index("v2", 3, 5)
    assert conn.statements == [db.SNAPSHOT, db.INDEX, db.SNAPSHOT, db.SNAPSHOT, db.INDEX]


def one_default_thread():
    """Leave the running event loop one default thread, the kind every turn runs on."""
    anyio.to_thread.current_default_thread_limiter().total_tokens = 1


def test_health_answers_while_the_one_thread_turns_share_is_held_by_a_turn():
    held, released, probed = threading.Event(), threading.Event(), []

    def rewrite(query, generator):
        held.set()
        released.wait(HELD_S)
        return Service.rewritten

    with client(Service(rewrite=rewrite)) as app:
        app.portal.call(one_default_thread)
        chat = threading.Thread(target=app.post, args=("/v1/chat",), kwargs={"json": QUESTION})
        probe = threading.Thread(target=lambda: probed.append(app.get("/v1/health").status_code))
        chat.start()
        try:
            held.wait(HELD_S)
            probe.start()
            probe.join(GRACE_S)
            while_held = list(probed)
        finally:
            released.set()
            chat.join(HELD_S)
            probe.join(HELD_S)
    # The probe was answered while the turn held the only thread turns may take.
    assert while_held == [200]


def test_health_answers_from_the_index_the_app_read_as_it_was_built_and_opens_no_connection():
    service = Service()
    app = client(service)
    # The index changes beneath the running app, and no probe reads it again.
    service.index = Index("v2", 3, 11)
    probes = [app.get("/v1/health").json() for _ in range(20)]
    read = {(probe["index_version"], probe["doc_count"], probe["chunk_count"]) for probe in probes}
    assert read == {("v1", 2, 10)}
    # The one connection is the build's, closed before any request.
    assert [conn.closed for conn in service.connections] == [True]


def test_probes_sent_at_once_are_all_answered_while_the_database_has_stopped_answering():
    opened, released, answered = [], threading.Event(), []

    def connect():
        # Each connection after the build's waits, as on a database that no longer answers.
        if opened:
            released.wait(HELD_S)
        opened.append(Connection(True, tuple_row))
        return opened[-1]

    app = create_app(SETTINGS, replace(Service().stages(), connect=connect))
    with TestClient(app) as client:
        probes = [
            threading.Thread(target=lambda: answered.append(client.get("/v1/health").status_code))
            for _ in range(21)
        ]
        for probe in probes:
            probe.start()
        # Ample time for 21 answers from memory, and far short of what a held connection waits.
        deadline = time.monotonic() + 1.0
        for probe in probes:
            probe.join(max(0.0, deadline - time.monotonic()))
        in_time = list(answered)
        released.set()
        for probe in probes:
            probe.join(HELD_S)
    assert in_time == [200] * 21


def test_health_answers_without_touching_the_database_or_any_provider():
    refused = []

    def unreachable(name):
        def refuse(*args, **kwargs):
            refused.append(name)
            raise OSError(f"{name} is unreachable")

        return refuse

    built = []

    def connect():
        # The build's connection reads the index; any after it finds the database gone.
        if built:
            return unreachable("database")()
        built.append(Connection(True, tuple_row))
        return built[-1]

    # Every stage that calls a provider, and the hook through which a wake reads the database.
    stages = ("rewrite", "retrieve", "lexical", "fused", "generate", "closed_book", "verify")
    cut_off = {name: unreachable(name) for name in (*stages, "woken")}
    app = create_app(SETTINGS, replace(Service().stages(), connect=connect, **cut_off))
    # The proxy in front asks health every 2 s, naming no client, so each probe must cost nothing.
    with TestClient(app) as client:
        probes = [client.get("/v1/health") for _ in range(20)]
    assert [probe.status_code for probe in probes] == [200] * 20
    assert refused == []


def test_the_access_log_drops_answered_health_probes_and_keeps_every_other_request(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.access")
    listening = socket.create_server(("127.0.0.1", 0))
    base = f"http://127.0.0.1:{listening.getsockname()[1]}"
    # Served by uvicorn itself, which writes the access lines, with logging left to pytest.
    app = create_app(SETTINGS, Service().stages())
    server = uvicorn.Server(uvicorn.Config(app, log_config=None))
    serving = threading.Thread(target=server.run, kwargs={"sockets": [listening]})
    serving.start()
    try:
        deadline = time.monotonic() + HELD_S
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        sent = [
            ("GET", "/v1/health"),
            ("GET", "/v1/health?from=proxy"),
            ("POST", "/v1/health"),
            ("GET", "/v1/meta"),
            ("GET", "/v1/nowhere"),
        ]
        for method, path in sent:
            request = urllib.request.Request(base + path, method=method)
            try:
                urllib.request.urlopen(request, timeout=HELD_S).read()
            except urllib.error.HTTPError:
                pass
    finally:
        server.should_exit = True
        serving.join(HELD_S)
    lines = [record.getMessage() for record in caplog.records if record.name == "uvicorn.access"]
    # The two answered probes leave no line; the refused one and every other request keep theirs.
    assert [line.split('"')[1] for line in lines] == [
        "POST /v1/health HTTP/1.1",
        "GET /v1/meta HTTP/1.1",
        "GET /v1/nowhere HTTP/1.1",
    ]


@pytest.mark.db
def test_a_request_connection_is_autocommit_with_tuple_rows_as_the_api_requires():
    with opened(db.connect) as conn:
        assert conn.autocommit and conn.row_factory is tuple_row


@pytest.mark.db
def test_index_reads_what_health_reports():
    with db.connect() as conn, conn.transaction(force_rollback=True):
        temporary(conn, "documents", "chunks")
        pages = [("7", "Larkmoor"), ("9", "Elsewhere"), ("11", "Unchunked")]
        conn.cursor().executemany(INSERT_DOCUMENT, pages)
        write(conn, ["one", "two", "three", "four"])
        restamp(conn, "v1")
        assert db.index(conn) == Index("v1", 3, 4)
        write(conn, ["five"])
        # A fifth chunk awaiting its index version: no version is carried by every chunk.
        assert db.index(conn) == Index(None, 3, 5)
        conn.execute("UPDATE chunks SET index_version = 'v2' WHERE index_version IS NULL")
        assert db.index(conn) == Index(None, 3, 5)


@pytest.mark.db
def test_a_transaction_ending_anywhere_moves_the_snapshot_so_the_index_is_read_again():
    cache = db.IndexCache()
    with db.connect() as conn, db.connect() as other, conn.transaction(force_rollback=True):
        temporary(conn, "documents", "chunks")
        conn.cursor().executemany(INSERT_DOCUMENT, [("7", "Larkmoor")])
        write(conn, ["one", "two"])
        restamp(conn, "v1")
        assert cache(conn) == Index("v1", 1, 2)
        write(conn, ["three"])
        # A transaction that takes an id and commits, writing nothing, still ends one.
        other.execute("SELECT pg_current_xact_id()")
        # The third chunk awaits its index version, so no version is carried by every chunk.
        assert cache(conn) == Index(None, 1, 3)


class Probes:
    """Tokens of None stand for a reply that counted none."""

    provider, model, dimensions = "api.example.com", "served/embedder", 2

    def __init__(self, vector, failing, closed, tokens):
        self.vector, self.failing, self.closed, self.tokens = vector, list(failing), closed, tokens
        self.embedded, self.closed_at = [], []

    def document(self, text):
        self.embedded.append(text)
        self.closed_at.append(self.closed())
        if self.failing:
            raise self.failing.pop(0)
        return np.array(self.vector, np.float32), self.tokens


class Stored(Connection):
    def __init__(self, row):
        super().__init__(True, tuple_row)
        self.row = row

    def execute(self, statement):
        return SimpleNamespace(fetchone=lambda: self.row if statement == api.PROBE else None)


TEXT = "Larkmoor > History.\nThe hamlet grew up around a ford."


def checks(
    tmp_path,
    built="v1",
    stored="[6, 8]",
    floor="0.97",
    fresh=(4, 3),
    failing=(),
    tokens=7,
    waited=None,
):
    """The embedder implies v1; each wait between its calls goes to `waited`."""
    floors = tmp_path / "probe.toml"
    floors.write_text(f'["api.example.com"]\n"served/embedder" = {floor}\n')
    conn = Stored((TEXT, stored))
    embedder = Probes(list(fresh), failing, lambda: conn.closed, tokens)
    service = Service(index=Index(built, 1, 1), embedder=embedder)
    stages = replace(service.stages(), connect=lambda: conn)
    waits = [] if waited is None else waited
    return partial(api.ready, stages, floors, waits.append), embedder, conn


@pytest.mark.parametrize(
    ("built", "refusal"),
    [
        ("v2", r"\['v2'\], but the embedder implies v1"),
        (None, r"\['None'\], but the embedder implies v1"),
    ],
)
def test_startup_refuses_an_index_its_embedder_does_not_imply_before_any_paid_call(
    tmp_path, built, refusal
):
    check, embedder, conn = checks(tmp_path, built=built)
    with pytest.raises(api.Unservable, match=refusal):
        check()
    assert (embedder.embedded, conn.closed) == ([], True)


def test_startup_refuses_a_probe_below_its_floor_and_starts_at_the_floor(tmp_path):
    # [4, 3] . [6, 8] = 24 + 24 = 48 over |[4, 3]| |[6, 8]| = 5 x 10 = 50: a cosine of 0.96. The
    # stored side is ten units long, so only a cosine that normalises both sides reads 0.96.
    waited = []
    check, embedder, _ = checks(tmp_path, floor="0.97", waited=waited)
    with pytest.raises(RuntimeError, match="0.960000"):
        check()
    # A cosine below the floor is a finding, so it refuses after one call, with no wait.
    assert (embedder.embedded, waited) == ([TEXT], [])
    check, _, _ = checks(tmp_path, floor="0.96")
    assert check() == pytest.approx(0.96)


@pytest.mark.parametrize(("tokens", "warned"), [(7, False), (None, True)], ids=["counted", "not"])
def test_a_probe_at_its_floor_starts_whether_or_not_its_tokens_were_counted(
    tmp_path, caplog, tokens, warned
):
    waited = []
    check, embedder, _ = checks(tmp_path, floor="0.96", tokens=tokens, waited=waited)
    # The vector is what the probe judges, and its cosine of 0.96 is at the floor, so the start
    # goes on after one call with no wait; a reply that counted nothing is not a failed call.
    assert check() == pytest.approx(0.96)
    assert (embedder.embedded, waited) == ([TEXT], [])
    # Only the cost is unknown then, and the log says so once, with what the probe found.
    found = [(record.levelname, record.getMessage()) for record in logged(caplog)]
    assert found == (
        [
            (
                "WARNING",
                "the embedder gave the startup probe no token count; its cosine of 0.960000 is at"
                " or above the floor of 0.96, so the service starts, but a turn whose embedding"
                " goes uncounted reports cost_usd as null",
            )
        ]
        if warned
        else []
    )


def test_a_probe_below_its_floor_refuses_the_start_whether_or_not_its_tokens_were_counted(
    tmp_path, caplog
):
    # [4, 3] against [6, 8] reads 0.96, below a floor of 0.97: the vectors are wrong, which no
    # missing count excuses, so the start is refused after the one call and nothing is warned.
    check, embedder, _ = checks(tmp_path, floor="0.97", tokens=None)
    with pytest.raises(RuntimeError, match="0.960000"):
        check()
    assert (embedder.embedded, logged(caplog)) == ([TEXT], [])


def test_a_failed_probe_call_is_made_again_after_each_wait_until_one_completes(tmp_path):
    waited = []
    failing = [TimeoutError("timed out"), EmbeddingFailed("answered 503", status=503)]
    check, embedder, _ = checks(tmp_path, floor="0.96", failing=failing, waited=waited)
    assert check() == pytest.approx(0.96)
    # Two failed calls, then one that completes: the first two waits of 2, 4, 8 and 16 s, and
    # every call made with the request's connection already closed.
    assert (embedder.embedded, waited, embedder.closed_at) == ([TEXT] * 3, [2.0, 4.0], [True] * 3)


@pytest.mark.parametrize(
    ("failure", "named"),
    [
        (lambda: EmbeddingFailed("answered 503", status=503), "EmbeddingFailed, status 503$"),
        (lambda: TimeoutError("timed out"), "with TimeoutError$"),
    ],
    ids=["error-status", "timeout"],
)
def test_a_probe_call_that_never_completes_refuses_the_start_as_unverified(
    tmp_path, failure, named
):
    waited = []
    check, embedder, _ = checks(tmp_path, failing=[failure() for _ in range(5)], waited=waited)
    with pytest.raises(api.Unverified, match=f"unverified, not found wrong.*{named}"):
        check()
    # Five calls, the four waits between them, and then the refusal, which names no fidelity fault.
    assert (len(embedder.embedded), waited) == (5, [2.0, 4.0, 8.0, 16.0])


def test_startup_refuses_a_probe_whose_cosine_is_not_a_number(tmp_path):
    # NaN is neither below the floor nor at it, so only a test for at or above it refuses NaN.
    check, embedder, _ = checks(tmp_path, fresh=(math.nan, 3))
    with pytest.raises(RuntimeError, match="cosine of nan"):
        check()
    assert embedder.embedded == [TEXT]


def test_startup_refuses_an_embedder_with_no_floor_before_it_reads_or_embeds(tmp_path):
    check, embedder, conn = checks(tmp_path)
    (tmp_path / "probe.toml").write_text('["api.example.com"]\n"another/model" = 0.999\n')
    with pytest.raises(RuntimeError, match="no probe floor"):
        check()
    assert (embedder.embedded, conn.closed) == ([], False)


def test_startup_refuses_a_lowest_id_chunk_with_no_stored_vector(tmp_path):
    check, embedder, _ = checks(tmp_path, stored=None)
    with pytest.raises(RuntimeError, match="no stored vector"):
        check()
    assert embedder.embedded == []


def test_the_probe_floor_is_0_999_for_the_pinned_model_at_deepinfra():
    assert api.floor("api.deepinfra.com", "Qwen/Qwen3-Embedding-0.6B", api.FLOORS) == 0.999


@pytest.mark.parametrize("written", ['"0.999"', "1", "1.5", "-0.1"])
def test_a_floor_that_is_not_a_float_in_0_to_1_is_refused(tmp_path, written):
    floors = tmp_path / "probe.toml"
    floors.write_text(f'["api.example.com"]\n"served/embedder" = {written}\n')
    with pytest.raises(RuntimeError, match="no probe floor"):
        api.floor("api.example.com", "served/embedder", floors)


def launching(monkeypatch, stages, ready):
    monkeypatch.setattr(api, "revision", lambda: SHA)
    monkeypatch.setattr(api.telemetry, "install", lambda git_sha: None)
    monkeypatch.setattr(api, "live", lambda load: stages)
    monkeypatch.setattr(api, "ready", ready)
    return partial(api.launched, "fixture-corpus", "Fixture text.", lambda *_: "", Fake)


def test_the_service_starts_only_once_its_checks_pass(environment, monkeypatch):
    stages, checked = Service().stages(), []
    launch = launching(monkeypatch, stages, checked.append)
    assert isinstance(launch(), FastAPI) and checked == [stages]

    def refusing(stages):
        raise api.Unservable("the index is built under another version")

    monkeypatch.setattr(api, "ready", refusing)
    with pytest.raises(api.Unservable):
        launch()


@pytest.mark.db
def test_the_probe_compares_the_lowest_id_chunk_with_its_own_stored_vector():
    with db.connect() as conn, conn.transaction(force_rollback=True):
        temporary(conn, "chunks")
        write(conn, ["first", "second"])
        # c2 stores another text's vector, which nothing embedding "second" comes near.
        for page, text in (("c1", "first"), ("c2", "other")):
            conn.execute(
                "UPDATE chunks SET embedding = %s::halfvec WHERE source_doc_id = %s",
                (unit(text).tolist(), page),
            )
        assert api.probed(Fake(), *api.lowest(conn), 0.999, [].append) == pytest.approx(
            1.0, abs=1e-6
        )


def test_the_database_url_is_read_without_the_whitespace_around_it(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", " postgresql://app@db/service\n")
    assert db.url() == "postgresql://app@db/service"


@pytest.mark.parametrize("url", UNPARSEABLE)
def test_a_database_url_libpq_cannot_parse_is_refused_without_showing_it(monkeypatch, url):
    monkeypatch.setenv("DATABASE_URL", url)
    with pytest.raises(RuntimeError) as refused:
        db.connect()
    assert str(refused.value) == (
        "DATABASE_URL is not a connection string libpq can parse; its value is not shown, since"
        " it can hold a password; see .env.example"
    )
    assert refused.value.__cause__ is refused.value.__context__ is None
