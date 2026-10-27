STUBS := up-gpu eval eval-nightly report handoff demo

ENV_FILE := $(if $(wildcard .env),--env-file .env)
COMPOSE := docker compose -f ops/compose.yaml $(ENV_FILE)
# The secrets ops/compose.yaml will not interpolate without. compose reads the whole file for any
# command, so one reading none of $(1) gives each the shell leaves unset a stand-in, and a missing
# key cannot keep the stack from stopping. migrate and psql start postgres, so read its alone.
SECRETS := $(shell sed -n 's/.*[^$$]$${\([A-Z_]*\):?.*/\1/p' ops/compose.yaml | sort -u)
UNREAD = env $(foreach name,$(1),$(name)="$${$(name):-unread}") $(COMPOSE)
STOP := $(call UNREAD,$(SECRETS))
POSTGRES := $(call UNREAD,$(filter-out POSTGRES_PASSWORD,$(SECRETS)))
PG_EXEC := $(POSTGRES) exec -T -e APP_DB_PASSWORD -e OWNER_DATABASE_URL postgres
PSQL := $(PG_EXEC) sh -c 'exec psql -d "$$OWNER_DATABASE_URL" "$$@"' psql -X -q -v ON_ERROR_STOP=1
# Run in the postgres container before psql is handed OWNER_DATABASE_URL. psql's refusal of a URL
# it cannot parse quotes it, password and all, so pg_isready parses it first with its message
# thrown away: status 3 is libpq refusing it, and only the variable is named.
OWNER_CHECK = test -n "$$OWNER_DATABASE_URL" || { echo "make $@: set OWNER_DATABASE_URL in .env (see .env.example)" >&2; exit 1; }; \
	pg_isready -q -d "$$OWNER_DATABASE_URL" >/dev/null 2>&1; \
	test $$? -ne 3 || { echo "make $@: libpq cannot parse OWNER_DATABASE_URL; its value is not shown, since it can hold a password" >&2; exit 1; }
# Run in langfuse-web once the stack is up. Langfuse's init leaves the secret of a public key it
# already holds unchanged, so a secret rotated alone is refused, and the Collector drops every batch
# while the API answers as before. wget's status 6 is Langfuse refusing the pair the Collector sends.
LANGFUSE_KEYS := pair=$$(printf "%s:%s" "$$LANGFUSE_INIT_PROJECT_PUBLIC_KEY" "$$LANGFUSE_INIT_PROJECT_SECRET_KEY" | base64 | tr -d "\n"); \
	wget -q -O /dev/null --header="Authorization: Basic $$pair" http://127.0.0.1:3000/api/public/projects

# Refuses when the shell exports one of $(1) and .env sets it to a different, non-empty value:
# compose and uv would each take the shell's without a word, and write wherever it points. .env's
# own value is read by uv with the shell's unset, a comparison that cannot be made refuses too, and
# no value is shown.
define agreed
@for name in $(1); do \
	value=$$(printenv "$$name") || continue; \
	dotenv=$$(env -u "$$name" uv run --no-project $(ENV_FILE) printenv "$$name"); \
	case $$? in \
		0) [ -z "$$dotenv" ] || [ "$$dotenv" = "$$value" ] || { \
			echo "make $@: $$name in the shell differs from .env; unset it or make the two agree" >&2; \
			exit 1; } ;; \
		1) ;; \
		*) echo "make $@: could not read $$name from .env to compare it with the shell's" >&2; exit 1 ;; \
	esac; \
done
endef

CORPUS ?= kilt
HOST ?= 127.0.0.1
PORT ?= 8000
API ?= http://$(HOST):$(PORT)
QUESTIONS ?= evals/golden_$(CORPUS)_questions.jsonl
SMOKE_CAP_USD ?= 10.25
# The -m make test runs under. A name pytest does not register would deselect nothing, so each is
# checked against the markers pytest lists before the run.
MARKERS := not db and not network and not paid

.PHONY: setup lint test up down clean psql migrate questions fetch ingest reingest index serve smoke openapi $(STUBS)

setup:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	@registered=$$(uv run pytest --markers) || exit 1; \
	for name in $(MARKERS); do \
		case $$name in and|or|not) continue ;; esac; \
		printf '%s\n' "$$registered" | grep -q "^@pytest.mark.$$name:" || { \
			echo "make test: -m names $$name, which no marker in pyproject.toml registers" >&2; exit 1; }; \
	done
	uv run pytest -m '$(MARKERS)'

up:
	chmod a+r ops/otel-collector.yaml
	$(COMPOSE) up --wait
	@$(COMPOSE) exec -T langfuse-web sh -c '$(LANGFUSE_KEYS)'; status=$$?; \
		[ $$status -ne 6 ] || { echo "make up: Langfuse refuses the keys the Collector sends, so it would drop every trace; rotate LANGFUSE_INIT_PROJECT_PUBLIC_KEY and LANGFUSE_INIT_PROJECT_SECRET_KEY together" >&2; exit 1; }; \
		[ $$status -eq 0 ] || { echo "make up: could not ask Langfuse whether it accepts the keys the Collector sends" >&2; exit 1; }
	@$(COMPOSE) ps --format 'table {{.Service}}\t{{.Status}}'

down:
	@$(STOP) --profile '*' down --remove-orphans

clean:
	@echo "make clean: deleting the containers, the network and these volumes:"
	@$(STOP) --profile '*' volumes
	@$(STOP) --profile '*' down --volumes --remove-orphans

psql:
	$(call agreed,OWNER_DATABASE_URL)
	@$(POSTGRES) up --wait postgres
	@$(POSTGRES) exec -e OWNER_DATABASE_URL postgres sh -c '$(OWNER_CHECK); \
		psql -X -d "$$OWNER_DATABASE_URL" -c "\\echo make psql: connecting to :USER@:HOST::PORT/:DBNAME" \
		&& exec psql -d "$$OWNER_DATABASE_URL"'

# Each migration is read once, the read checked, and hashed as read, and its bookkeeping INSERT
# starts a line of its own, so a file ending in a comment and no newline cannot swallow it.
migrate:
	$(call agreed,OWNER_DATABASE_URL APP_DB_PASSWORD)
	@$(POSTGRES) up --wait postgres
	@$(PG_EXEC) sh -c 'test -n "$$APP_DB_PASSWORD" || { echo "make migrate: set APP_DB_PASSWORD in .env (see .env.example)" >&2; exit 1; }; \
		$(OWNER_CHECK)'
	@printf '%s\n' '\echo make migrate: writing to :USER@:HOST::PORT/:DBNAME' \
		'SET client_min_messages = warning; CREATE SCHEMA IF NOT EXISTS migrations; CREATE TABLE IF NOT EXISTS migrations.applied (name text PRIMARY KEY, sha256 text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now());' \
		| $(PSQL)
	@for f in ops/migrations/*.sql; do \
		name=$$(basename "$$f"); \
		sql=$$(cat "$$f" && echo .) || { echo "make migrate: could not read $$name" >&2; exit 1; }; \
		sql=$${sql%.}; sum=$$(printf %s "$$sql" | sha256sum); sum=$${sum%% *}; \
		ran=$$(echo "SELECT sha256 FROM migrations.applied WHERE name = :'migration_name'" \
			| $(PSQL) -tA -v migration_name="$$name") || exit 1; \
		if [ -z "$$ran" ]; then \
			echo "make migrate: applying $$name"; \
			printf '%s\n%s\n' "$$sql" "INSERT INTO migrations.applied (name, sha256) VALUES (:'migration_name', :'migration_sha256');" \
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
	$(call agreed,OWNER_DATABASE_URL)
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
