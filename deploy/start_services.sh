#!/usr/bin/env bash
# deploy/start_services.sh
#
# Brings up the 4 tmux sessions (qdrant, bge, api, caddy) after a reboot.
# Runs via `@reboot` crontab registered by simple_setup.sh.
# Assumes the full setup already happened (venv, .env, built frontend, docker
# image pulled, ollama installed). If any of that is missing, fail loudly so
# the reboot.log shows why — re-running simple_setup.sh is the right fix.
#
# Usage:
#   bash deploy/start_services.sh           # idempotent: kills+restarts sessions

set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/utb-assistant}"
VENV_DIR="$REPO_DIR/.venv"
LOG_DIR="$HOME/.fai-chat-logs"
ENV_FILE="$REPO_DIR/.env"
LOCAL_CADDYFILE="$REPO_DIR/deploy/caddy/Caddyfile.local"

FRONTEND_PORT="${FRONTEND_PORT:-8888}"
BACKEND_PORT="${BACKEND_PORT:-8080}"
BGE_PORT="${BGE_PORT:-8000}"
QDRANT_PORT="${QDRANT_PORT:-6333}"

mkdir -p "$LOG_DIR"
cd "$REPO_DIR"

ts()   { date '+%Y-%m-%d %H:%M:%S'; }
say()  { printf '[%s] ==> %s\n' "$(ts)" "$*"; }
ok()   { printf '[%s]     ok: %s\n' "$(ts)" "$*"; }
warn() { printf '[%s]     warn: %s\n' "$(ts)" "$*"; }
die()  { printf '[%s]     FAIL: %s\n' "$(ts)" "$*" >&2; exit 1; }

# Fail loudly — reboot.log will show why we bailed.
[[ -d "$REPO_DIR/backend" ]] || die "repo not at $REPO_DIR"
[[ -f "$ENV_FILE" ]]         || die ".env missing (run simple_setup.sh first)"
[[ -d "$VENV_DIR" ]]         || die "venv missing at $VENV_DIR (run simple_setup.sh first)"
[[ -f "$LOCAL_CADDYFILE" ]]  || die "Caddyfile.local missing (run simple_setup.sh first)"
[[ -d "$REPO_DIR/frontend/dist" ]] || die "frontend/dist missing (run simple_setup.sh first)"
command -v tmux   >/dev/null || die "tmux not installed"
command -v docker >/dev/null || die "docker not installed"
command -v caddy  >/dev/null || die "caddy not installed"

set -a; source "$ENV_FILE"; set +a

tmux_start() {
    local name=$1 cmd=$2 logfile="$LOG_DIR/$1.log"
    tmux kill-session -t "$name" 2>/dev/null || true
    tmux new-session -d -s "$name" \
        "bash -c 'set -o pipefail; unset PYTHONPATH CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_PYTHON_EXE; ($cmd) 2>&1 | tee -a \"$logfile\"'"
    ok "tmux '$name' up (logs: $logfile)"
}

wait_for() {
    local label=$1 url=$2 max=${3:-60} session=${4:-}
    local i=0
    until curl -sf -o /dev/null "$url" 2>/dev/null; do
        ((i+=1))
        if [[ $i -ge $max ]]; then
            warn "$label not ready at $url within ${max}s"
            local sess="${session:-${label%% *}}"
            sess="${sess,,}"
            local lf="$LOG_DIR/${sess}.log"
            if [[ -f "$lf" ]]; then
                echo "    last 20 lines of $lf:"
                tail -20 "$lf" | sed 's/^/      /'
            fi
            return 1
        fi
        sleep 1
    done
    ok "$label ready"
}

say "starting services after reboot"

# 1. Qdrant — docker-compose container. restart: unless-stopped policy should
#    have brought it back already after dockerd started; `up` just attaches.
tmux_start qdrant "cd '$REPO_DIR' && sudo docker compose up qdrant"
wait_for "Qdrant /collections" "http://127.0.0.1:$QDRANT_PORT/collections" 120 qdrant || die "qdrant failed to start"

# 2. BGE-M3 embedding server. Model already cached to disk, load is ~30s.
tmux_start bge \
    "cd '$REPO_DIR' && source '$VENV_DIR/bin/activate' && set -a && source '$ENV_FILE' && set +a && \
     uvicorn backend.archive.deploy_bge_api_server:app \
       --host 127.0.0.1 --port $BGE_PORT --workers 1"
wait_for "BGE-M3 /health" "http://127.0.0.1:$BGE_PORT/health" 180 bge || die "bge failed to start"

# 3. FastAPI backend.
tmux_start api \
    "cd '$REPO_DIR' && source '$VENV_DIR/bin/activate' && set -a && source '$ENV_FILE' && set +a && \
     uvicorn backend.api.main:app \
       --host 127.0.0.1 --port $BACKEND_PORT --workers 1"
wait_for "FastAPI /healthz" "http://127.0.0.1:$BACKEND_PORT/healthz" 120 api || die "api failed to start"
wait_for "FastAPI /readyz"  "http://127.0.0.1:$BACKEND_PORT/readyz"  120 api || \
    warn "/readyz not 200 — check api log (ollama may be starting still)"

# 4. Caddy — SPA + reverse proxy with X-API-Key injection.
tmux_start caddy \
    "set -a && source '$ENV_FILE' && set +a && caddy run --config '$LOCAL_CADDYFILE'"
wait_for "Caddy :$FRONTEND_PORT" "http://127.0.0.1:$FRONTEND_PORT/" 30 caddy || die "caddy failed to start"

say "all services up"
curl -s "http://127.0.0.1:$BACKEND_PORT/readyz" || true
echo
