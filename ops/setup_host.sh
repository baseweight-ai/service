#!/bin/sh
# Readies an Ubuntu host to run the service, and is safe to run again: Docker and Caddy from their
# own apt repositories, each key checked against its fingerprint before apt trusts it; a 2 GB
# swapfile as a cushion under 1 GB of memory; the SSH user in the docker group, since the deploy
# builds through the host's Docker; and ops/Caddyfile, which Caddy serves only once it validates.
#   ops/setup_host.sh ubuntu@<host>
set -eu

target=${1:?usage: ops/setup_host.sh user@host}
cd "$(dirname "$0")/.."

ssh "$target" sudo sh -s <<'EOF'
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-upgrade ca-certificates curl gnupg

# Docker's fingerprint is the one its install guide has long printed. Caddy's guide prints none,
# so its is the one the key its repository served carried when this script was written.
trust() {
    curl -fsSL "$2" -o "/etc/apt/keyrings/$1.asc.new"
    found=$(gpg --show-keys --with-colons "/etc/apt/keyrings/$1.asc.new" | awk -F: '$1 == "fpr" {print $10; exit}')
    if [ "$found" != "$3" ]; then
        echo "setup: the key for $1 has fingerprint $found, not $3" >&2
        exit 1
    fi
    mv "/etc/apt/keyrings/$1.asc.new" "/etc/apt/keyrings/$1.asc"
    chmod a+r "/etc/apt/keyrings/$1.asc"
}
install -m 0755 -d /etc/apt/keyrings
trust docker https://download.docker.com/linux/ubuntu/gpg 9DC858229FC7DD38854AE2D88D81803C0EBFCD88
trust caddy https://dl.cloudsmith.io/public/caddy/stable/gpg.key 65760C51EDEA2017CEA2CA15155B6D79CA56EA34
cat > /etc/apt/sources.list.d/docker.sources <<SOURCES
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
SOURCES
cat > /etc/apt/sources.list.d/caddy.sources <<SOURCES
Types: deb
URIs: https://dl.cloudsmith.io/public/caddy/stable/deb/debian
Suites: any-version
Components: main
Signed-By: /etc/apt/keyrings/caddy.asc
SOURCES
apt-get update -qq
# A package already installed keeps its version, so a second run upgrades nothing.
apt-get install -y -qq --no-upgrade docker-ce docker-ce-cli containerd.io docker-buildx-plugin caddy
usermod -aG docker "${SUDO_USER:?run through sudo}"

if [ ! -f /swapfile ]; then
    fallocate -l 2G /swapfile
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
fi
swapon --show=NAME --noheadings | grep -qx /swapfile || swapon /swapfile
grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
EOF

# A Caddyfile that fails validation stays beside the one Caddy serves, which keeps serving.
ssh "$target" 'sudo tee /etc/caddy/Caddyfile.new >/dev/null' < ops/Caddyfile
ssh "$target" sudo caddy validate --adapter caddyfile --config /etc/caddy/Caddyfile.new
ssh "$target" 'sudo mv /etc/caddy/Caddyfile.new /etc/caddy/Caddyfile && sudo systemctl reload-or-restart caddy'
echo "setup: $target is ready"
