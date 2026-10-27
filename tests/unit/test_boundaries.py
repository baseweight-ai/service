import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_NAMES = ["kilt", "wiki", "hotpot", "triviaqa", "(?<![a-z])nq(?![a-z])"]


def modules(package):
    directory = ROOT / package
    assert directory.is_dir(), directory
    return sorted(directory.rglob("*.py"))


def imported(path):
    """Top-level package of every absolute import in a module."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.partition(".")[0]


def forbidden_imports(package, forbidden):
    return [
        (path.relative_to(ROOT).as_posix(), name)
        for path in modules(package)
        for name in imported(path)
        if name in forbidden
    ]


def test_no_ingest_module_names_a_dataset():
    corpora = [p.parent.name for p in (ROOT / "corpora").glob("*/__init__.py")]
    names = re.compile("|".join(DATASET_NAMES + corpora), re.IGNORECASE)
    found = [
        (path.relative_to(ROOT).as_posix(), match.group())
        for path in modules("ingest")
        for match in names.finditer(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_no_ingest_module_imports_corpora_or_app():
    assert forbidden_imports("ingest", {"corpora", "app"}) == []


def test_no_evals_module_imports_corpora_ingest_or_app():
    assert forbidden_imports("evals", {"corpora", "ingest", "app"}) == []


def test_importing_the_served_api_loads_no_tokenizer():
    # A fresh interpreter, since this one holds whatever the other tests imported. It is isolated
    # from the environment and given this tree's root first, so no variable decides which tree it
    # imports, and it says which file it imported.
    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); import corpora.kilt.service as served;"
        " print(served.__file__); print(*sys.modules)"
    )
    run = [sys.executable, "-I", "-c", script]
    child = subprocess.run(run, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
    served, loaded = child.stdout.split("\n", 1)
    assert Path(served).is_relative_to(ROOT)
    assert [name for name in loaded.split() if name.partition(".")[0] == "tokenizers"] == []
