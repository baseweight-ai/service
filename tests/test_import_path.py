import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_repo_root_is_on_sys_path():
    # pyproject.toml [tool.pytest.ini_options] pythonpath = ["."] puts the repo root on
    # sys.path, so later tests can `import app`, `import ingest` and `import evals`.
    entries = {Path(p).resolve() for p in sys.path if p}
    assert REPO_ROOT in entries
