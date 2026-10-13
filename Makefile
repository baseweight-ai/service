STUBS := up-gpu migrate ingest index serve smoke eval eval-nightly report handoff demo

COMPOSE := docker compose -f ops/compose.yaml $(if $(wildcard .env),--env-file .env)

.PHONY: setup lint test up down clean $(STUBS)

setup:
	uv sync

lint:
	uv run ruff check .

test:
	uv run pytest

up:
	chmod a+r ops/otel-collector.yaml
	$(COMPOSE) up --wait
	@$(COMPOSE) ps --format 'table {{.Service}}\t{{.Status}}'

down:
	$(COMPOSE) --profile '*' down --remove-orphans

clean:
	@echo "make clean: deleting the containers, the network and these volumes:"
	@$(COMPOSE) --profile '*' volumes
	$(COMPOSE) --profile '*' down --volumes --remove-orphans

$(STUBS):
	@echo "make $@: not implemented" >&2; exit 1
