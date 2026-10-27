"""What the Makefile's targets reach and record, the secrets they need, and the tests they run."""

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from ingest.run_ingest import connect

# Every case needs the local server, and a migration run sets app's password, to the value .env
# already holds.
pytestmark = pytest.mark.db

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = "baseweight_make"
# No server listens on port 1, so a target that connects where this points reaches nothing.
NOWHERE = "postgresql://owner:{}@127.0.0.1:1/nowhere"
FAKE = "FAKEPASSWORD99"
# URLs whose refusal by libpq quotes the password: an IPv6 bracket left open, a character after
# one, and a percent-escape that decodes to nothing.
UNPARSED = [
    f"postgresql://owner:{FAKE}@[::1/db",
    f"postgresql://owner:{FAKE}@[::1]x/db",
    f"postgresql://owner:{FAKE}%zz@127.0.0.1/db",
]
WRITERS = ["migrate", "psql", "ingest", "reingest", "index"]
# docker as the Makefile calls it. The real compose first interpolates the file as each command
# would; up logs the password postgres would be given, up, down and volumes then do nothing, and
# exec runs in the stack's container, each -e variable taken from the shell or else the env file,
# as compose takes it.
DOCKER = """
import json, os, subprocess, sys

args, flags, dotenv = sys.argv[2:], [], {}
while args[0].startswith("-"):
    flags += [args.pop(0), args.pop(0)]
    if flags[-2] == "--env-file":
        dotenv = dict(line.split("=", 1) for line in open(flags[-1]).read().splitlines())
docker = os.environ["REAL_DOCKER"]
interpolated = [docker, "compose", *flags, "config", "--format", "json"]
config = subprocess.run(interpolated, capture_output=True, text=True)
if config.returncode:
    sys.exit(config.stderr)
command = args.pop(0)
if command == "up":
    postgres = json.loads(config.stdout)["services"]["postgres"]["environment"]
    with open(os.environ["UP_LOG"], "a") as log:
        log.write(postgres["POSTGRES_PASSWORD"] + "\\n")
if command != "exec":
    sys.exit(0)
names = []
while args[0].startswith("-"):
    if args.pop(0) == "-e":
        names.append(args.pop(0))
service = args.pop(0)
labels = ["com.docker.compose.project=baseweight-service", f"com.docker.compose.service={service}"]
listed = [docker, "ps", "-q", *(f"--filter=label={label}" for label in labels)]
container = subprocess.run(listed, capture_output=True, text=True, check=True).stdout.split()[0]
env = {**os.environ, **{name: os.environ.get(name, dotenv.get(name, "")) for name in names}}
run = [docker, "exec", "-i", *(f"--env={name}" for name in names), container, *args]
sys.exit(subprocess.run(run, env=env).returncode)
"""


def named(url):
    """The user, host, port and database `url` connects to, as the targets name them."""
    params = conninfo_to_dict(url)
    return f"{params['user']}@{params['host']}:{params['port']}/{params['dbname']}"


@pytest.fixture
def project(tmp_path):
    """A project with the stack's compose file, no migration yet, and a docker standing in.

    The .env a case writes can hold the owner's password, so it is removed once the case ends.
    """
    (tmp_path / "ops" / "migrations").mkdir(parents=True)
    shutil.copy(ROOT / "ops" / "compose.yaml", tmp_path / "ops")
    (tmp_path / "bin").mkdir()
    docker = tmp_path / "bin" / "docker"
    docker.write_text(f"#!{sys.executable}\n{DOCKER}")
    docker.chmod(0o755)
    yield tmp_path
    (tmp_path / ".env").unlink(missing_ok=True)


@pytest.fixture
def database():
    """An owner URL for a database of its own on the local server, dropped once the case ends."""
    owner = os.environ["OWNER_DATABASE_URL"]
    params = conninfo_to_dict(owner)
    dropped = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(SCRATCH))
    with psycopg.connect(owner, autocommit=True) as conn:
        conn.execute(dropped)
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(SCRATCH)))
    user, password = (quote(params[key], safe="") for key in ("user", "password"))
    yield f"postgresql://{user}:{password}@{params['host']}:{params['port']}/{SCRATCH}"
    with psycopg.connect(owner, autocommit=True) as conn:
        conn.execute(dropped)


def shell(first, exported=None):
    """A shell's environment: `first` and uv's directory ahead on PATH, HOME, and `exported`.

    It holds nothing else of the owner's or the app's, whatever this process holds.
    """
    uv = Path(os.environ.get("UV") or shutil.which("uv")).parent
    held = {name: value for name, value in os.environ.items() if name.startswith("DOCKER_")}
    return held | {
        "PATH": os.pathsep.join([str(first), str(uv), os.environ["PATH"]]),
        "HOME": os.environ["HOME"],
        "REAL_DOCKER": shutil.which("docker"),
        **(exported or {}),
    }


def made(project, target, exported=None, **dotenv):
    """The status and output of `make target` in `project`, given `dotenv` and `exported`.

    .env holds a POSTGRES_PASSWORD unless a case sets its own, since compose will not interpolate
    the postgres that migrate and psql start without one.
    """
    dotenv = {"POSTGRES_PASSWORD": "x", **dotenv}
    (project / ".env").write_text("".join(f"{name}={value}\n" for name, value in dotenv.items()))
    run = ["make", "-s", "--no-print-directory", "-f", ROOT / "Makefile", "-C", project, target]
    done = subprocess.run(
        run,
        env=shell(project / "bin", exported) | {"UP_LOG": str(project / "up.log")},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return done.returncode, done.stdout + done.stderr


@pytest.mark.parametrize("target", WRITERS)
def test_each_write_target_refuses_an_owner_url_the_shell_exports_other_than_dotenvs(
    project, target
):
    exported = {"OWNER_DATABASE_URL": NOWHERE.format("SHELLSIDE")}
    url = NOWHERE.format("DOTENVSIDE")
    status, output = made(project, target, exported, OWNER_DATABASE_URL=url, APP_DB_PASSWORD="x")
    assert status != 0
    assert f"make {target}: OWNER_DATABASE_URL in the shell differs from .env" in output
    assert "SHELLSIDE" not in output and "DOTENVSIDE" not in output


def test_make_migrate_refuses_an_app_password_the_shell_exports_other_than_dotenvs(project):
    exported = {"APP_DB_PASSWORD": "SHELLSIDE"}
    url = NOWHERE.format("x")
    status, output = made(
        project, "migrate", exported, OWNER_DATABASE_URL=url, APP_DB_PASSWORD="DOTENVSIDE"
    )
    assert status != 0
    assert "make migrate: APP_DB_PASSWORD in the shell differs from .env" in output
    assert "SHELLSIDE" not in output and "DOTENVSIDE" not in output


def test_make_migrate_takes_a_shell_export_that_agrees_and_names_the_database_it_writes(
    project, database
):
    (project / "ops" / "migrations" / "0001_made.sql").write_text("CREATE TABLE made (id int);\n")
    app = os.environ["APP_DB_PASSWORD"]
    exported = {"OWNER_DATABASE_URL": database}
    status, output = made(
        project, "migrate", exported, OWNER_DATABASE_URL=database, APP_DB_PASSWORD=app
    )
    assert status == 0, output
    assert f"make migrate: writing to {named(database)}" in output
    shown = conninfo_to_dict(database)["password"] in output
    assert not shown, "the owner's password was printed"
    with psycopg.connect(database) as conn:
        applied = conn.execute("SELECT name FROM migrations.applied").fetchall()
    assert applied == [("0001_made.sql",)]


def test_a_write_target_refuses_when_dotenv_cannot_be_read_to_compare_with_the_shell(project):
    # A uv that fails as uv does on an error, so .env's value cannot be read.
    uv = project / "bin" / "uv"
    uv.write_text("#!/bin/sh\nexit 2\n")
    uv.chmod(0o755)
    url = NOWHERE.format("x")
    status, output = made(project, "ingest", {"OWNER_DATABASE_URL": url}, OWNER_DATABASE_URL=url)
    assert status != 0
    assert "make ingest: could not read OWNER_DATABASE_URL from .env" in output


# Where the owner URL comes from: .env alone, or the shell where .env's value is empty or missing.
SOURCES = {
    "from .env": lambda url: (None, {"OWNER_DATABASE_URL": url}),
    "from the shell over an empty value": lambda url: (
        {"OWNER_DATABASE_URL": url},
        {"OWNER_DATABASE_URL": ""},
    ),
    "from the shell alone": lambda url: ({"OWNER_DATABASE_URL": url}, {}),
}


@pytest.mark.parametrize("source", SOURCES.values(), ids=SOURCES)
def test_make_psql_names_the_database_it_connects_to(project, database, source):
    exported, dotenv = source(database)
    status, output = made(project, "psql", exported, **dotenv)
    assert status == 0, output
    assert f"make psql: connecting to {named(database)}" in output


def test_make_psql_refuses_an_empty_owner_url_by_name(project):
    status, output = made(project, "psql", OWNER_DATABASE_URL="")
    assert status != 0
    assert "make psql: set OWNER_DATABASE_URL in .env (see .env.example)" in output


@pytest.mark.parametrize("target", ["migrate", "psql"])
@pytest.mark.parametrize("url", UNPARSED)
def test_an_owner_url_libpq_cannot_parse_is_refused_by_name_and_its_password_never_shown(
    project, target, url
):
    status, output = made(project, target, OWNER_DATABASE_URL=url, APP_DB_PASSWORD="x")
    assert status != 0
    assert f"make {target}: libpq cannot parse OWNER_DATABASE_URL" in output
    assert FAKE not in output


def test_the_owner_connection_ingest_and_index_write_through_names_its_database(capsys):
    with connect():
        pass
    assert capsys.readouterr().out == f"writing to {named(os.environ['OWNER_DATABASE_URL'])}\n"


def migrated(project, database):
    """make migrate's status and output in `project`, writing to `database`."""
    app = os.environ["APP_DB_PASSWORD"]
    return made(project, "migrate", OWNER_DATABASE_URL=database, APP_DB_PASSWORD=app)


def recorded(database):
    """Each migration `database` records as applied, by name and sha256."""
    with psycopg.connect(database) as conn:
        return conn.execute("SELECT name, sha256 FROM migrations.applied ORDER BY name").fetchall()


def test_a_migration_ending_in_a_comment_without_a_newline_is_recorded_with_its_sha256(
    project, database
):
    # A bookkeeping INSERT sent straight after these bytes would sit inside the comment.
    applied = b"CREATE TABLE made (id int); -- the last line, unended"
    (project / "ops" / "migrations" / "0001_made.sql").write_bytes(applied)
    status, output = migrated(project, database)
    assert status == 0, output
    assert recorded(database) == [("0001_made.sql", hashlib.sha256(applied).hexdigest())]


def test_a_migration_that_cannot_be_read_is_refused_and_nothing_recorded(project, database):
    (project / "ops" / "migrations" / "0001_gone.sql").symlink_to(project / "missing.sql")
    status, output = migrated(project, database)
    assert status != 0
    assert "make migrate: could not read 0001_gone.sql" in output
    assert recorded(database) == []


def test_migrate_starts_postgres_with_the_password_dotenv_holds_not_a_stand_in(project, database):
    (project / "ops" / "migrations" / "0001_made.sql").write_text("CREATE TABLE made (id int);\n")
    status, output = migrated(project, database)
    assert status == 0, output
    # The shell's value beats .env's, so a stand-in for this one would replace the real password.
    assert (project / "up.log").read_text() == "x\n"


@pytest.mark.parametrize("target", ["down", "clean"])
def test_stopping_or_clearing_the_stack_needs_none_of_its_secrets(project, target):
    status, output = made(project, target, POSTGRES_PASSWORD="")
    assert status == 0, output


def test_make_test_refuses_a_marker_expression_naming_a_marker_pytest_does_not_register():
    run = ["make", "-s", "--no-print-directory", "-C", ROOT, "test", "MARKERS=not db and not piad"]
    done = subprocess.run(run, env=shell(ROOT), capture_output=True, text=True, timeout=120)
    assert done.returncode != 0
    assert "make test: -m names piad, which no marker in pyproject.toml registers" in done.stderr


# A test free of every marker, and one for each marker whose tests need a service or spend money.
PROBES = """
import pytest


def test_free():
    pass


@pytest.mark.db
def test_db():
    pass


@pytest.mark.network
def test_network():
    pass


@pytest.mark.paid
def test_paid():
    pass
"""


def collected(directory, source, *options):
    """pytest collecting `source` as a test file in `directory`, as this project configures it."""
    probe = directory / "test_probe.py"
    probe.write_text(source)
    run = [sys.executable, "-m", "pytest", "-c", ROOT / "pyproject.toml", "--rootdir", directory]
    run += ["-p", "no:cacheprovider", "--collect-only", "-q", *options, probe]
    return subprocess.run(run, capture_output=True, text=True, timeout=60)


def test_make_test_selects_no_test_that_needs_a_service_or_spends_money(tmp_path):
    run = ["make", "-n", "--no-print-directory", "-C", ROOT, "test"]
    printed = subprocess.run(run, capture_output=True, text=True, check=True).stdout
    expression = re.search(r"pytest -m '([^']*)'", printed)[1]
    done = collected(tmp_path, PROBES, "-m", expression)
    assert [line for line in done.stdout.splitlines() if "::" in line] == [
        "test_probe.py::test_free"
    ]


def test_a_test_carrying_a_marker_pytest_does_not_register_fails_collection(tmp_path):
    done = collected(tmp_path, "import pytest\n\n\n@pytest.mark.piad\ndef test_piad():\n    pass\n")
    assert done.returncode != 0
    assert "'piad' not found in `markers` configuration option" in done.stdout
