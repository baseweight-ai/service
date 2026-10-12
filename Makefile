# Run Python tooling through uv (`uv sync`, `uv run ...`), never bare `python`: that resolves
# to whatever is first on PATH, not the project's pinned 3.12.

STUBS := up up-gpu down migrate ingest index serve test smoke eval eval-nightly report handoff demo

.PHONY: setup $(STUBS)

setup:
	uv sync

# Remove a target from STUBS when giving it a real recipe.
$(STUBS):
	@echo "make $@: not implemented" >&2; exit 1
