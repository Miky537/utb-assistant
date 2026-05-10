#!/usr/bin/env bash
# One-shot bootstrap for a fresh GCP T4 VM. Idempotent — safe to re-run.
# Usage:   sudo bash deploy/vm_bootstrap.sh
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/REPLACE_ME/fai-chatbot.git}"
APP_DIR="/opt/fai-chat/app"
VENV_DIR="/opt/fai-chat/.venv"
FRONTEND_DIST="/opt/fai-chat/frontend/dist"

echo "[1/12] system packages"
apt-get update
apt-get install -y python3.11 python3.11-venv git docker.io curl \
    debian-keyring debian-archive-keyring apt-transport-https ca-certificates

echo "[2/12] node + yarn"
if ! command -v node >/dev/null; then
    curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
    apt-get install -y nodejs
    npm install -g yarn
fi

echo "[3/12] caddy"
if ! command -v caddy >/dev/null; then
    curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | \
        gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt | \
        tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
    apt-get update && apt-get install -y caddy
fi

echo "[4/12] ollama"
if ! command -v ollama >/dev/null; then
    curl -fsSL https://ollama.com/install.sh | sh
fi
systemctl enable --now ollama
ollama pull qwen3.5:4b || true

echo "[5/12] docker + qdrant image"
systemctl enable --now docker
mkdir -p /var/lib/qdrant
docker pull qdrant/qdrant:v1.13.6

echo "[6/12] service user + repo"
id -u fai-chat >/dev/null 2>&1 || useradd -r -m -d /opt/fai-chat fai-chat
if [ ! -d "$APP_DIR/.git" ]; then
    sudo -u fai-chat git clone "$REPO_URL" "$APP_DIR"
else
    sudo -u fai-chat git -C "$APP_DIR" pull --ff-only
fi

echo "[7/12] python venv + deps"
if [ ! -d "$VENV_DIR" ]; then
    sudo -u fai-chat python3.11 -m venv "$VENV_DIR"
fi
sudo -u fai-chat "$VENV_DIR/bin/pip" install --upgrade pip
# Install CUDA torch wheel first so the generic torch entry in requirements.txt
# is satisfied (avoids CPU wheel pull). T4 VM ships with CUDA 12.x driver.
sudo -u fai-chat "$VENV_DIR/bin/pip" install \
    torch --index-url https://download.pytorch.org/whl/cu121
sudo -u fai-chat "$VENV_DIR/bin/pip" install -r "$APP_DIR/backend/requirements.txt"

echo "[8/12] frontend build"
pushd "$APP_DIR/frontend" >/dev/null
sudo -u fai-chat yarn install --frozen-lockfile --ignore-engines
sudo -u fai-chat VITE_USE_MOCK=false yarn build
mkdir -p "$(dirname "$FRONTEND_DIST")"
rm -rf "$FRONTEND_DIST"
cp -r dist "$FRONTEND_DIST"
chown -R fai-chat:fai-chat "$FRONTEND_DIST"
popd >/dev/null

echo "[9/12] secrets"
mkdir -p /etc/fai-chat
if [ ! -f /etc/fai-chat/env ]; then
    cp "$APP_DIR/deploy/env/.env.example" /etc/fai-chat/env
    echo "   → edit /etc/fai-chat/env and fill in FAI_CHAT_API_KEY / BGE_API_KEY"
fi
chmod 600 /etc/fai-chat/env
chown fai-chat:fai-chat /etc/fai-chat/env

echo "[10/12] systemd units"
cp "$APP_DIR/deploy/systemd/"*.service /etc/systemd/system/
mkdir -p /etc/systemd/system/caddy.service.d
cp "$APP_DIR/deploy/caddy/override.conf" /etc/systemd/system/caddy.service.d/
mkdir -p /etc/systemd/system/ollama.service.d
cp "$APP_DIR/deploy/systemd/ollama-override.conf" /etc/systemd/system/ollama.service.d/override.conf
systemctl daemon-reload
systemctl restart ollama   # pick up OLLAMA_KEEP_ALIVE drop-in
systemctl enable --now qdrant-docker
systemctl enable --now bge-m3   # embedding server, listens on 127.0.0.1:8000
systemctl enable fai-chat-api   # start after secrets are filled in

echo "[11/12] caddy config"
cp "$APP_DIR/deploy/caddy/Caddyfile" /etc/caddy/Caddyfile
echo "   → edit /etc/caddy/Caddyfile and replace <HOST> with <ip-with-dashes>.nip.io"

echo "[12/12] done"
cat <<EOF

Next:
  1. vim /etc/fai-chat/env              # fill keys
  2. vim /etc/caddy/Caddyfile           # replace <HOST>
  3. systemctl restart fai-chat-api caddy
  4. curl https://<HOST>/healthz
EOF
