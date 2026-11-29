#!/bin/sh
# Sends the nine values the service reads as secrets, from this checkout's env file, to the host's
# /etc/baseweight/service.env, readable by root alone. They travel on SSH's standard input, never
# in an argument, and the host keeps its old file unless the new one names all nine. Safe to run
# again; a container reads the file only when a deploy starts it. DATABASE_URL is the direct
# endpoint in NEON_DATABASE_URL, signed in as the app role with APP_DB_PASSWORD.
#   ops/push_secrets.sh ubuntu@<host> [env file, .env by default]
set -eu

target=${1:?usage: ops/push_secrets.sh user@host [env file]}
env_file=${2:-.env}
cd "$(dirname "$0")/.."
keys="DATABASE_URL LLM_BASE_URL LLM_API_KEY EMBEDDING_ENDPOINT EMBEDDING_API_KEY RERANKER_BASE_URL RERANKER_API_KEY LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY"

# Run on the host as root, reading the values from standard input. Its dollar signs are the host's.
# shellcheck disable=SC2016
store='set -eu
umask 077
mkdir -p /etc/baseweight
new=/etc/baseweight/service.env.new
cat > "$new"
for key in '"$keys"'; do
    if ! grep -q "^$key=." "$new"; then
        rm -f "$new"
        echo "push_secrets: the host received no $key" >&2
        exit 1
    fi
done
chmod 600 "$new"
mv "$new" /etc/baseweight/service.env'

# The values are parsed as uv parses an env file, and an error names a variable, never its value.
# The store script is spliced into the SSH command here on purpose; it holds no value.
# shellcheck disable=SC2029
PUSHED_KEYS=$keys uv run --quiet --no-project --env-file "$env_file" python -I - <<'PY' |
import os
import sys
from urllib.parse import quote, urlsplit, urlunsplit


def fail(message):
    sys.exit(f"push_secrets: {message}")


try:
    owner = urlsplit(os.environ.get("NEON_DATABASE_URL", "").strip())
    password = os.environ.get("APP_DB_PASSWORD", "").strip()
    if not (owner.hostname and password):
        fail("NEON_DATABASE_URL and APP_DB_PASSWORD must both be set")
    if "-pooler." in owner.hostname:
        fail("NEON_DATABASE_URL names a pooled endpoint; the service connects direct")
    port = f":{owner.port}" if owner.port else ""
    netloc = f"app:{quote(password, safe='')}@{owner.hostname}{port}"
    values = {"DATABASE_URL": urlunsplit((owner.scheme, netloc, owner.path, owner.query, ""))}
except ValueError as error:
    fail(f"NEON_DATABASE_URL does not parse ({type(error).__name__})")
for key in os.environ["PUSHED_KEYS"].split():
    values.setdefault(key, os.environ.get(key, "").strip())
for key, value in values.items():
    if not value:
        fail(f"{key} is empty or not set")
    if any(character in value for character in "\r\n\0"):
        fail(f"{key} holds a line break or NUL, which an env file cannot carry")
sys.stdout.write("".join(f"{key}={value}\n" for key, value in values.items()))
PY
    ssh "$target" "sudo sh -c '$store'"
echo "push_secrets: $target holds the nine values; the next deploy starts the service with them"
