# Run Python tooling through uv (`uv sync`, `uv run ...`), never bare `python`: that resolves
# to whatever is first on PATH, not the project's pinned 3.12.

STUBS := up up-gpu down migrate ingest index serve smoke eval eval-nightly report handoff demo

.PHONY: setup lint test $(STUBS)

setup:
	uv sync

lint:
	uv run ruff check .

test:
	uv run pytest

# Remove a target from STUBS when giving it a real recipe.
$(STUBS):
	@echo "make $@: not implemented" >&2; exit 1
