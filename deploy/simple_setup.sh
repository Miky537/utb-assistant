#!/usr/bin/env bash
# deploy/simple_setup.sh
#
# One-shot setup for a clean GCP Deep Learning VM (Ubuntu, CUDA preinstalled).
# Runs everything under the invoking user — no systemd, no fai-chat user.
# All services live in tmux sessions: qdrant, bge, api, caddy.
#
# Assumes:
#   - repo already cloned at $HOME/utb-assistant   (override with REPO_DIR=…)
#   - ES export (utb-fai-*.json) already in backend/data/scraped/
#
# Usage:
#   bash deploy/simple_setup.sh                 # full setup + index
#   bash deploy/simple_setup.sh --skip-index    # skip the (slow) reindex
#   bash deploy/simple_setup.sh --reindex       # force --reset on update_pipeline.py
#
# Idempotent: safe to re-run. Re-running restarts tmux sessions cleanly.

set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────────
# Config (override via env)
# ─────────────────────────────────────────────────────────────────────────────
REPO_DIR="${REPO_DIR:-$HOME/utb-assistant}"
VENV_DIR="$REPO_DIR/.venv"
LOG_DIR="$HOME/.fai-chat-logs"

FRONTEND_PORT="${FRONTEND_PORT:-8888}"   # Caddy (non-privileged, no TLS)
BACKEND_PORT="${BACKEND_PORT:-8080}"
BGE_PORT="${BGE_PORT:-8000}"
QDRANT_PORT="${QDRANT_PORT:-6333}"

OLLAMA_URL_DEFAULT="http://10.5.32.17:11434/api/generate"
OLLAMA_MODEL_DEFAULT="llama3.1:latest"

# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────
SKIP_INDEX=false
RESET_INDEX=false
for arg in "$@"; do
    case "$arg" in
        --skip-index) SKIP_INDEX=true ;;
        --reindex)    RESET_INDEX=true ;;
        -h|--help)
            sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "Unknown arg: $arg"; exit 2 ;;
    esac
done

# ─────────────────────────────────────────────────────────────────────────────
# Pre-flight
# ─────────────────────────────────────────────────────────────────────────────
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "simple_setup.sh only runs on Linux (this is $(uname -s))." >&2; exit 1
fi
if [[ ! -d "$REPO_DIR/backend" ]]; then
    echo "Repo not found at $REPO_DIR (set REPO_DIR=… if cloned elsewhere)." >&2; exit 1
fi
if [[ "$(id -u)" == "0" ]]; then
    echo "Run as your normal user, not root. The script uses sudo where needed." >&2; exit 1
fi

mkdir -p "$LOG_DIR"
cd "$REPO_DIR"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()  { printf '    \033[1;32m✓\033[0m %s\n' "$*"; }
warn(){ printf '    \033[1;33m⚠\033[0m %s\n' "$*"; }

# ─────────────────────────────────────────────────────────────────────────────
# 1. System packages
# ─────────────────────────────────────────────────────────────────────────────
say "[1/8] System packages (apt)"
sudo -n true 2>/dev/null || sudo -v    # prompt once if sudo needs a password
# Keep sudo credential fresh for the whole run (long pip install + frontend build
# between the last apt step and the first 'sudo docker' call in the qdrant tmux).
( while true; do sudo -n true 2>/dev/null; sleep 50; kill -0 "$$" 2>/dev/null || exit; done ) &
SUDO_KEEPALIVE_PID=$!
trap 'kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true' EXIT

sudo apt-get update -y >/dev/null
# Fresh GCP DL VMs miss most of these. Pull everything needed for:
#   - bootstrap (curl, git, tmux, jq, openssl)
#   - repo signing / apt over https (ca-certificates, apt-transport-https, gnupg,
#     debian-keyring, debian-archive-keyring)
#   - pip C-extension fallback compile (build-essential, python3-dev)
#   - pdfplumber's poppler helpers (poppler-utils)
sudo apt-get install -y \
    python3 python3-venv python3-pip python3-dev \
    tmux curl git jq openssl gnupg \
    build-essential poppler-utils \
    ca-certificates apt-transport-https \
    debian-keyring debian-archive-keyring >/dev/null
ok "base packages installed"

# Node 20 + yarn (frontend build)
if ! command -v node >/dev/null 2>&1 || [[ "$(node -v 2>/dev/null | sed 's/v//; s/\..*//')" -lt 20 ]]; then
    curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash - >/dev/null
    sudo apt-get install -y nodejs >/dev/null
fi
if ! command -v yarn >/dev/null 2>&1; then
    sudo npm install -g yarn >/dev/null
fi
ok "node $(node -v), yarn $(yarn -v)"

# Docker (runs Qdrant). Fresh DL VMs may or may not have it; install if missing.
if ! command -v docker >/dev/null 2>&1; then
    curl -fsSL https://get.docker.com | sudo sh >/dev/null
fi
sudo systemctl enable --now docker >/dev/null 2>&1 || true
# docker-compose-plugin (v2) ships with get.docker.com, but GCP VMs often have
# Ubuntu's docker.io pre-installed, which skips our install guard above and
# doesn't include the plugin. docker-compose-plugin is NOT in Ubuntu's repos —
# it lives in docker.com's official repo, which we add here on demand.
if ! sudo docker compose version >/dev/null 2>&1; then
    UBUNTU_CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-jammy}")"
    ARCH="$(dpkg --print-architecture)"
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | \
        sudo gpg --dearmor --yes -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg
    echo "deb [arch=$ARCH signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $UBUNTU_CODENAME stable" | \
        sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
    sudo apt-get update -y >/dev/null
    sudo apt-get install -y docker-compose-plugin >/dev/null
fi
sudo docker compose version >/dev/null 2>&1 || { echo "docker compose v2 still unavailable"; exit 1; }
ok "docker $(docker --version | awk '{print $3}' | tr -d ,) + compose v2"

# Caddy (serves built frontend + injects X-API-Key into /chat)
if ! command -v caddy >/dev/null 2>&1; then
    curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | \
        sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt | \
        sudo tee /etc/apt/sources.list.d/caddy-stable.list >/dev/null
    sudo apt-get update -y >/dev/null
    sudo apt-get install -y caddy >/dev/null
    # Disable the distro-shipped caddy.service so it doesn't hog :80/:443.
    sudo systemctl disable --now caddy >/dev/null 2>&1 || true
fi
ok "caddy $(caddy version | awk '{print $1}')"

# ─────────────────────────────────────────────────────────────────────────────
# 2. Python venv + deps (CUDA torch wheel first)
# ─────────────────────────────────────────────────────────────────────────────
say "[2/8] Python venv + deps"
if [[ ! -d "$VENV_DIR" ]]; then
    python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --quiet --upgrade pip

if ! python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    say "    installing torch CUDA 12.1 wheel (~2 GB)"
    pip install --quiet torch --index-url https://download.pytorch.org/whl/cu121
fi
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; \
           print(f'    torch {torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name(0)}')"

pip install --quiet -r backend/requirements.txt
ok "python deps installed"

# ─────────────────────────────────────────────────────────────────────────────
# 3. .env  (repo-root — this is the first path backend/_env.py looks at)
# ─────────────────────────────────────────────────────────────────────────────
say "[3/8] .env"
ENV_FILE="$REPO_DIR/.env"
if [[ ! -f "$ENV_FILE" ]]; then
    FAI_KEY=$(openssl rand -hex 32)
    BGE_KEY=$(openssl rand -hex 32)
    cat > "$ENV_FILE" <<EOF
# Generated by deploy/simple_setup.sh — edit freely.
FAI_CHAT_API_KEY=$FAI_KEY
BGE_M3_API_URL=http://127.0.0.1:$BGE_PORT/embed
BGE_API_KEY=$BGE_KEY
QDRANT_URL=http://127.0.0.1:$QDRANT_PORT
COLLECTION_NAME=fai_utb_bge
OLLAMA_URL=$OLLAMA_URL_DEFAULT
OLLAMA_MODEL=$OLLAMA_MODEL_DEFAULT
CHAT_TIMEOUT_S=75
RATE_LIMIT_CHAT=30/minute
LOG_QUERIES=false
API_VERSION=0.1.0
EOF
    chmod 600 "$ENV_FILE"
    ok "wrote $ENV_FILE (FAI_CHAT_API_KEY + BGE_API_KEY auto-generated)"
else
    ok "$ENV_FILE already exists — keeping your values"
fi
# Export into current shell so subsequent commands (index, caddy) see them.
set -a; source "$ENV_FILE"; set +a

# ─────────────────────────────────────────────────────────────────────────────
# 4. Frontend build (served by Caddy — no vite dev server)
# ─────────────────────────────────────────────────────────────────────────────
say "[4/8] Frontend build"
pushd "$REPO_DIR/frontend" >/dev/null
yarn install --frozen-lockfile --ignore-engines
VITE_USE_MOCK=false yarn build
popd >/dev/null
ok "built to $REPO_DIR/frontend/dist"

# ─────────────────────────────────────────────────────────────────────────────
# 5. Local Caddyfile  (no TLS, port $FRONTEND_PORT, X-API-Key injection)
# ─────────────────────────────────────────────────────────────────────────────
say "[5/8] Local Caddyfile"
LOCAL_CADDYFILE="$REPO_DIR/deploy/caddy/Caddyfile.local"
cat > "$LOCAL_CADDYFILE" <<EOF
# Generated by deploy/simple_setup.sh — local dev reverse proxy + SPA host.
# No TLS (plain HTTP on a non-privileged port). For production, see Caddyfile.
{
    auto_https off
    admin off
}

:$FRONTEND_PORT {
    root * $REPO_DIR/frontend/dist
    encode gzip zstd

    @api path /chat /healthz /readyz
    handle @api {
        reverse_proxy 127.0.0.1:$BACKEND_PORT {
            header_up X-API-Key {env.FAI_CHAT_API_KEY}
            # NDJSON streaming — don't buffer upstream chunks.
            flush_interval -1
            transport http {
                dial_timeout 5s
                response_header_timeout 80s
            }
        }
    }

    handle {
        try_files {path} /index.html
        file_server
    }
}
EOF
ok "wrote $LOCAL_CADDYFILE"

# ─────────────────────────────────────────────────────────────────────────────
# tmux helpers
# ─────────────────────────────────────────────────────────────────────────────
tmux_start() {
    local name=$1 cmd=$2 logfile="$LOG_DIR/$1.log"
    tmux kill-session -t "$name" 2>/dev/null || true
    # bash -c (NOT -lc): GCP DL VMs auto-activate conda 'base' via
    # /etc/profile.d/conda.sh, which prepends /opt/conda/bin to PATH and can
    # shadow the venv's python/pip or clash on libstdc++. docker/caddy/node are
    # on system PATH anyway, no login files needed.
    tmux new-session -d -s "$name" \
        "bash -c 'set -o pipefail; ($cmd) 2>&1 | tee -a \"$logfile\"'"
    ok "tmux session '$name' started (logs: $logfile)"
}

wait_for() {
    local label=$1 url=$2 max=${3:-60}
    local i=0
    printf '    waiting for %s' "$label"
    until curl -sf -o /dev/null "$url" 2>/dev/null; do
        ((i+=1))
        if [[ $i -ge $max ]]; then
            echo; warn "$label did not become ready at $url within ${max}s"
            return 1
        fi
        printf '.'; sleep 1
    done
    echo
    ok "$label ready"
}

# ─────────────────────────────────────────────────────────────────────────────
# 6. Qdrant + BGE-M3
# ─────────────────────────────────────────────────────────────────────────────
say "[6/8] tmux: qdrant + bge"

# Pre-pull the image in the foreground so the user sees progress and the tmux
# session can come up immediately (otherwise 'docker compose up' inside tmux
# blocks on pull for minutes and the wait_for timeout is hard to tune).
sudo docker pull qdrant/qdrant:v1.13.6

# Qdrant via docker-compose.yml at repo root. 'sudo docker' works even without
# docker-group membership — relies on the sudo-keepalive loop from step 1.
tmux_start qdrant "cd '$REPO_DIR' && sudo docker compose up qdrant"
wait_for "Qdrant /collections" "http://127.0.0.1:$QDRANT_PORT/collections" 120

# BGE-M3 embedding server. First launch downloads BAAI/bge-m3 (~2.2 GB) —
# allow up to 10 min before giving up.
tmux_start bge \
    "cd '$REPO_DIR' && source '$VENV_DIR/bin/activate' && set -a && source '$ENV_FILE' && set +a && \
     uvicorn backend.archive.deploy_bge_api_server:app \
       --host 127.0.0.1 --port $BGE_PORT --workers 1"
wait_for "BGE-M3 /health" "http://127.0.0.1:$BGE_PORT/health" 600

# ─────────────────────────────────────────────────────────────────────────────
# 7. Indexing (blocks inline — must complete before API serves real queries)
# ─────────────────────────────────────────────────────────────────────────────
if [[ "$SKIP_INDEX" == "true" ]]; then
    say "[7/8] Indexing — skipped (--skip-index)"
else
    say "[7/8] Indexing (may take 20–40 min on first run)"
    ES_EXPORT=$(ls -1t "$REPO_DIR/backend/data/scraped/"utb-fai-*.json 2>/dev/null | head -1 || true)
    if [[ -z "$ES_EXPORT" ]]; then
        warn "No utb-fai-*.json found in backend/data/scraped/ — skipping index."
        warn "Place the ES export there and re-run, or use --skip-index to silence this."
    else
        EXISTING=$(curl -sf "http://127.0.0.1:$QDRANT_PORT/collections/fai_utb_bge" 2>/dev/null \
                   | jq -r '.result.points_count // 0' 2>/dev/null || echo 0)
        RESET_FLAG=""
        if [[ "$EXISTING" == "0" || "$RESET_INDEX" == "true" ]]; then
            RESET_FLAG="--reset"
            echo "    collection empty or --reindex: running with --reset"
        else
            echo "    collection already has $EXISTING points: incremental update"
        fi
        python -u backend/ingest/update_pipeline.py $RESET_FLAG --input-export "$ES_EXPORT"
        ok "indexing done"
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# 8. FastAPI + Caddy
# ─────────────────────────────────────────────────────────────────────────────
say "[8/8] tmux: api + caddy"

tmux_start api \
    "cd '$REPO_DIR' && source '$VENV_DIR/bin/activate' && set -a && source '$ENV_FILE' && set +a && \
     uvicorn backend.api.main:app \
       --host 127.0.0.1 --port $BACKEND_PORT --workers 1"
wait_for "FastAPI /healthz"            "http://127.0.0.1:$BACKEND_PORT/healthz" 120
wait_for "FastAPI /readyz (200 = all deps up)" "http://127.0.0.1:$BACKEND_PORT/readyz" 120 || \
    warn "/readyz still 503 — check logs: tmux attach -t api  (and check Ollama at $OLLAMA_URL)"

# Caddyfile uses `{env.FAI_CHAT_API_KEY}` — Caddy reads it from its own process
# env. Source the .env inside the tmux command so we don't depend on tmux-server
# env inheritance (stale across re-runs if the server is already up).
tmux_start caddy \
    "set -a && source '$ENV_FILE' && set +a && \
     caddy run --config '$LOCAL_CADDYFILE'"
wait_for "Caddy (SPA on :$FRONTEND_PORT)" "http://127.0.0.1:$FRONTEND_PORT/" 30

# ─────────────────────────────────────────────────────────────────────────────
# Done — print readyz + access info
# ─────────────────────────────────────────────────────────────────────────────
VM_EXT_IP=$(curl -sf -H 'Metadata-Flavor: Google' \
              http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip \
              2>/dev/null || hostname -I | awk '{print $1}')

printf '\n\033[1;32m════════════════════════════════════════════════════════════════\033[0m\n'
printf '\033[1;32m Ready.\033[0m\n\n'
printf '  Frontend (Caddy, SPA): http://%s:%s/\n'        "$VM_EXT_IP" "$FRONTEND_PORT"
printf '  /readyz via Caddy    : http://%s:%s/readyz\n'  "$VM_EXT_IP" "$FRONTEND_PORT"
printf '  /readyz direct       : http://127.0.0.1:%s/readyz\n'     "$BACKEND_PORT"
printf '\n  tmux sessions (attach with: tmux attach -t <name>):\n'
tmux list-sessions 2>/dev/null | sed 's/^/    /' || true
printf '\n  Log files           : %s/\n' "$LOG_DIR"
printf '\033[1;32m════════════════════════════════════════════════════════════════\033[0m\n\n'

echo '→ /readyz response:'
curl -sS "http://127.0.0.1:$BACKEND_PORT/readyz" | jq . 2>/dev/null || \
    curl -sS "http://127.0.0.1:$BACKEND_PORT/readyz"
echo
