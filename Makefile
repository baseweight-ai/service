STUBS := up-gpu eval eval-nightly report handoff demo

ENV_FILE := $(if $(wildcard .env),--env-file .env)
COMPOSE := docker compose -f ops/compose.yaml $(ENV_FILE)
PG_EXEC := $(COMPOSE) exec -T -e APP_DB_PASSWORD -e OWNER_DATABASE_URL postgres
PSQL := $(PG_EXEC) sh -c 'exec psql -d "$$OWNER_DATABASE_URL" "$$@"' psql -X -q -v ON_ERROR_STOP=1

CORPUS ?= kilt
HOST ?= 127.0.0.1
PORT ?= 8000
API ?= http://$(HOST):$(PORT)
QUESTIONS ?= evals/golden_$(CORPUS)_questions.jsonl
SMOKE_CAP_USD ?= 10.25

.PHONY: setup lint test up down clean psql migrate questions fetch ingest reingest index serve smoke openapi $(STUBS)

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest -m 'not db and not network and not models'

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

psql:
	$(COMPOSE) up --wait postgres
	@$(COMPOSE) exec -e OWNER_DATABASE_URL postgres \
		sh -c 'exec psql -d "$$OWNER_DATABASE_URL"'

migrate:
	$(COMPOSE) up --wait postgres
	@$(PG_EXEC) sh -c 'test -n "$$APP_DB_PASSWORD"' \
		|| { echo 'make migrate: set APP_DB_PASSWORD in .env (see .env.example)' >&2; exit 1; }
	@$(PG_EXEC) sh -c 'test -n "$$OWNER_DATABASE_URL"' \
		|| { echo 'make migrate: set OWNER_DATABASE_URL in .env (see .env.example)' >&2; exit 1; }
	@echo 'SET client_min_messages = warning; CREATE SCHEMA IF NOT EXISTS migrations; CREATE TABLE IF NOT EXISTS migrations.applied (name text PRIMARY KEY, sha256 text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now());' \
		| $(PSQL)
	@for f in ops/migrations/*.sql; do \
		name=$$(basename "$$f"); sum=$$(sha256sum "$$f" | cut -d ' ' -f 1); \
		ran=$$(echo "SELECT sha256 FROM migrations.applied WHERE name = :'migration_name'" \
			| $(PSQL) -tA -v migration_name="$$name") || exit 1; \
		if [ -z "$$ran" ]; then \
			echo "make migrate: applying $$name"; \
			{ cat "$$f"; echo "INSERT INTO migrations.applied (name, sha256) VALUES (:'migration_name', :'migration_sha256');"; } \
				| $(PSQL) -1 -f - -v migration_name="$$name" -v migration_sha256="$$sum" || exit 1; \
		elif [ "$$ran" != "$$sum" ]; then \
			echo "make migrate: $$name changed after it was applied; put the change in a new migration" >&2; exit 1; \
		fi; \
	done
	@printf '%s\n' '\getenv app_password APP_DB_PASSWORD' "ALTER ROLE app PASSWORD :'app_password';" \
		| $(PSQL)

questions:
	uv run python -m corpora.$(CORPUS).select

fetch:
	uv run python -m corpora.$(CORPUS).pipeline

ingest reingest index:
	uv run $(ENV_FILE) python -m corpora.$(CORPUS).pipeline $@

serve:
	uv run $(ENV_FILE) python -u -m uvicorn --factory corpora.$(CORPUS).service:create \
		--host $(HOST) --port $(PORT)

smoke:
	uv run python -u -m tests.contract.smoke $(API) $(QUESTIONS) $(SMOKE_CAP_USD)

openapi:
	curl -fsS $(API)/openapi.json | uv run python -m json.tool --indent 2 - openapi.json

$(STUBS):
	@echo "make $@: not implemented" >&2; exit 1
