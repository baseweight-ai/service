#!/bin/sh
# Builds the image on the host from this checkout, through the host's own Docker over SSH, then
# starts it there in place of the running one: on the host's loopback alone, behind Caddy, and
# restarted by Docker after a crash or a reboot. The secrets stay on the host, readable by root
# alone, in /etc/baseweight/service.env; the settings that are no secret are set here.
#   ops/deploy.sh ubuntu@<host>
set -eu

target=${1:?usage: ops/deploy.sh user@host}
cd "$(dirname "$0")/.."

# The commit health reports, with -dirty when the tree holds any change, as the service adds it.
sha=$(git rev-parse HEAD)
if git status --porcelain --untracked-files=normal | grep -q .; then
    sha="$sha-dirty"
fi
image="baseweight-service:$sha"
docker --host "ssh://$target" build --build-arg GIT_SHA="$sha" --tag "$image" .

# CORS_ORIGINS is comma-separated, each origin as a browser sends it; the loopback one is a
# developer's own copy of the site, which no other machine can serve. The service listens only
# once its start has read the corpus, so health is asked until it answers, for up to two minutes.
ssh "$target" sudo sh -s "$image" <<'EOF'
set -eu
docker rm --force baseweight-service >/dev/null 2>&1 || true
# Docker rotates no container's log unless told to, and Caddy's health check adds a line to this
# one every 2 s, so it is kept to three files of 10 MB.
docker run --detach --name baseweight-service --restart unless-stopped \
    --publish 127.0.0.1:8080:8080 --env-file /etc/baseweight/service.env \
    --log-driver json-file --log-opt max-size=10m --log-opt max-file=3 \
    --env CORS_ORIGINS=https://www.baseweight.co,http://127.0.0.1:8080 \
    --env LLM_MODEL=openai/gpt-oss-120b --env JUDGE_MODEL=qwen/qwen3.8-27b \
    "$1" >/dev/null
tries=0
until curl --silent --fail --output /dev/null http://127.0.0.1:8080/v1/health; do
    tries=$((tries + 1))
    if [ "$tries" -ge 60 ]; then
        docker logs --tail 50 baseweight-service
        exit 1
    fi
    sleep 2
done
docker image prune --all --force >/dev/null
EOF
echo "deployed $image"
