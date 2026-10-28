# The served API with an OpenTelemetry Collector beside it in one Machine. The image holds no git
# checkout, so build it with GIT_SHA read from git, as the service would read it:
#   --build-arg GIT_SHA=$(git rev-parse HEAD)$(git status --porcelain --untracked-files=normal | grep -q . && echo -dirty)
FROM ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc AS uv
FROM otel/opentelemetry-collector-contrib:0.162.0@sha256:39923a8e431bd1f57be82411999d389fcfe40857492e4365456d97a4c1f74be6 AS collector

FROM python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e
COPY --from=collector /otelcol-contrib /usr/local/bin/otelcol-contrib
# The image's own Python, the release uv manages locally, so the build downloads no interpreter.
ENV UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv uv sync --locked --no-dev --no-cache
COPY app app
COPY corpora corpora
COPY ingest ingest
COPY ops/otel-collector.yaml ops/otel-collector.fly.yaml ops/
# Compiled here, since the service's user cannot write beside the code it imports at each start.
RUN python -m compileall -q app corpora ingest \
    && LANGFUSE_PUBLIC_KEY=build LANGFUSE_SECRET_KEY=build otelcol-contrib validate \
        --config=ops/otel-collector.yaml --config=ops/otel-collector.fly.yaml \
    && useradd --system --uid 10001 --no-create-home service

COPY --chmod=755 <<'EOF' /app/start.sh
#!/bin/sh
# Without the pair Langfuse refuses every trace while the API answers as usual, so nothing starts.
# A fresh Machine took 12 s to first run the Collector's binary, so the API starts beside it rather
# than after it; the exporter retries a batch that finds it not yet listening for up to 10 s.
set -eu
test -n "${LANGFUSE_PUBLIC_KEY:-}" && test -n "${LANGFUSE_SECRET_KEY:-}" || {
    echo "start: LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are empty or not set" >&2; exit 1; }
otelcol-contrib --config=ops/otel-collector.yaml --config=ops/otel-collector.fly.yaml &
exec python -m uvicorn --factory corpora.kilt.service:create --host 0.0.0.0 --port 8080
EOF

USER service
ARG GIT_SHA=
ENV GIT_SHA=$GIT_SHA
EXPOSE 8080
CMD ["/app/start.sh"]
