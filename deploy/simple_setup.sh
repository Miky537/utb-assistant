#!/usr/bin/env bash
# deploy/simple_setup.sh
#
# One-shot setup for a clean GCP VM (Debian 12 or Ubuntu, NVIDIA GPU + driver).
# Runs everything under the invoking user — no systemd, no fai-chat user.
# All services live in tmux sessions: qdrant, bge, api, caddy.
#
# Assumes:
#   - repo already cloned at $HOME/utb-assistant   (override with REPO_DIR=…)
#   - ES export (utb-fai-*.json) already in backend/data/scraped/
#
# Usage:
#   bash deploy/simple_setup.sh                 # full setup + index
#   bash deploy/simple_setup.sh --skip-index    # skip the (slow) reindex entirely
#   bash deploy/simple_setup.sh --skip-download # index, but don't download PDFs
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

OLLAMA_URL_DEFAULT="http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL_DEFAULT="qwen3:14b"       # eval winner; fallback to qwen3.5:4b if pull fails
OLLAMA_MODEL_FALLBACK="qwen3.5:4b"

# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────
SKIP_INDEX=false
SKIP_DOWNLOAD=false
RESET_INDEX=false
for arg in "$@"; do
    case "$arg" in
        --skip-index)    SKIP_INDEX=true ;;
        --skip-download) SKIP_DOWNLOAD=true ;;
        --reindex)       RESET_INDEX=true ;;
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
die() { printf '\n\033[1;31m✖ %s\033[0m\n' "$*" >&2; exit 1; }

# ─────────────────────────────────────────────────────────────────────────────
# Pre-flight: detect distro + verify prerequisites (GPU driver, ES export)
# Fail fast here so the user doesn't wait 10 min for apt + pip before hitting
# the real blocker.
# ─────────────────────────────────────────────────────────────────────────────
if [[ -r /etc/os-release ]]; then
    . /etc/os-release
    DISTRO_ID="${ID:-unknown}"
    DISTRO_CODENAME="${VERSION_CODENAME:-unknown}"
    DISTRO_VERSION="${VERSION_ID:-?}"
else
    die "Can't read /etc/os-release — unsupported OS."
fi
case "$DISTRO_ID" in
    debian|ubuntu) : ;;
    *) die "Unsupported distro: $DISTRO_ID. This script targets Debian/Ubuntu." ;;
esac

# GPU driver check — BGE-M3 server requires CUDA (use_fp16=True in FlagEmbedding).
if ! command -v nvidia-smi >/dev/null 2>&1; then
    cat >&2 <<'EOF'

✖ nvidia-smi not found — NVIDIA GPU driver is not installed.

The BGE-M3 embedding server needs a GPU (indexing takes 3-5h on CPU vs. 20 min on GPU).

Install the driver first:

  curl -fsSL https://raw.githubusercontent.com/GoogleCloudPlatform/compute-gpu-installation/main/linux/install_gpu_driver.py \
       -o /tmp/install_gpu_driver.py
  sudo python3 /tmp/install_gpu_driver.py
  sudo reboot

After reboot re-SSH and verify with:  nvidia-smi
Then re-run this script.

EOF
    exit 1
fi
CUDA_DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo '?')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo '?')"

# ES export check — only required when indexing will run (SKIP_INDEX is parsed above).
ES_EXPORT_FOUND=""
for f in "$REPO_DIR/backend/data/scraped/"utb-fai-*.json; do
    [[ -f "$f" ]] && { ES_EXPORT_FOUND="$f"; break; }
done
if [[ -z "$ES_EXPORT_FOUND" && "$SKIP_INDEX" != "true" ]]; then
    cat >&2 <<EOF

✖ No ES export found at $REPO_DIR/backend/data/scraped/utb-fai-*.json

Drop the export there before running. Example:
  gcloud compute scp utb-fai-2025-05-12.json <VM>:$REPO_DIR/backend/data/scraped/
  # or scp, rsync, gsutil — whichever you prefer.

Or pass --skip-index to set up services without indexing (collection stays empty
until you run backend/ingest/update_pipeline.py yourself).

EOF
    exit 1
fi

say "Stack detected"
printf '    distro:    %s %s (%s)\n'  "$DISTRO_ID" "$DISTRO_VERSION" "$DISTRO_CODENAME"
printf '    python:    %s — %s\n'      "$(command -v python3)" "$(python3 --version 2>&1)"
if [[ -n "${CONDA_PREFIX:-}" ]] || command -v conda >/dev/null 2>&1; then
    printf '    conda:     %s (will deactivate before venv)\n' "${CONDA_PREFIX:-in PATH}"
else
    printf '    conda:     not active\n'
fi
printf '    docker:    %s\n'           "$(docker --version 2>&1 | head -1)"
printf '    nvidia:    driver %s / %s\n' "$CUDA_DRV" "$GPU_NAME"
if [[ -n "$ES_EXPORT_FOUND" ]]; then
    printf '    es export: %s\n'       "$(basename "$ES_EXPORT_FOUND")"
else
    printf '    es export: (--skip-index, none required)\n'
fi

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

# Scrub leftovers from previous broken runs (wrong Ubuntu-URL docker.list would
# poison apt-get update before we reach the fix below). Safe — regenerated with
# the correct distro below.
sudo rm -f /etc/apt/sources.list.d/docker.list /etc/apt/keyrings/docker.gpg

sudo apt-get update -y >/dev/null
# Fresh GCP VMs miss most of these. Pull everything needed for:
#   - bootstrap (curl, git, tmux, jq, openssl)
#   - repo signing / apt over https (ca-certificates, apt-transport-https, gnupg,
#     debian-keyring, debian-archive-keyring)
#   - pip C-extension fallback compile (build-essential, python3-dev)
#   - pdfplumber's poppler helpers (poppler-utils)
sudo apt-get install -y \
    python3 python3-venv python3-pip python3-dev \
    tmux curl git jq openssl gnupg \
    build-essential cmake poppler-utils \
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

# Docker (runs Qdrant). Fresh VMs may or may not have it; install if missing.
if ! command -v docker >/dev/null 2>&1; then
    curl -fsSL https://get.docker.com | sudo sh >/dev/null
fi
sudo systemctl enable --now docker >/dev/null 2>&1 || true
# docker-compose-plugin (v2) is NOT in Debian/Ubuntu repos — it lives in
# docker.com's official repo, which we add here on demand. Key subtleties:
# - The URL path is /linux/${DISTRO_ID} (debian or ubuntu) — the earlier
#   hardcoded /linux/ubuntu failed on Debian bookworm with "does not have a
#   Release file".
# - If Debian's docker.io is pre-installed (common on GCP VMs), the plugin's
#   "Depends: docker-ce-cli" would be unsatisfiable. We install the full
#   docker-ce stack together so apt replaces docker.io in place.
if ! sudo docker compose version >/dev/null 2>&1; then
    ARCH="$(dpkg --print-architecture)"
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL "https://download.docker.com/linux/${DISTRO_ID}/gpg" | \
        sudo gpg --dearmor --yes -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg
    echo "deb [arch=$ARCH signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/${DISTRO_ID} ${DISTRO_CODENAME} stable" | \
        sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
    sudo apt-get update -y >/dev/null
    if dpkg -l docker.io 2>/dev/null | grep -q '^ii'; then
        warn "replacing docker.io with docker-ce (required for compose v2 plugin)"
    fi
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
fi
sudo docker compose version >/dev/null 2>&1 || die "docker compose v2 still unavailable after install"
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

# Ollama — OS-level LLM daemon. install.sh wires its own systemd unit
# (the only systemd service we rely on, since it's infrastructure not app).
# Daemon listens on 127.0.0.1:11434 by default.
if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sh
fi
sudo systemctl enable --now ollama >/dev/null 2>&1 || true
# Wait for daemon to respond before pulling (fresh install takes a few seconds).
for _ in $(seq 1 20); do
    curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
done
ok "ollama $(ollama --version 2>&1 | head -1)"

# Pull the preferred model; fall back to a smaller one if that fails (OOM,
# registry 404, transient net). Idempotent — `ollama pull` is no-op on exact
# tag match, fast on partial.
if ! ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$OLLAMA_MODEL_DEFAULT"; then
    say "    pulling $OLLAMA_MODEL_DEFAULT (several GB, takes a few min)"
    if ! ollama pull "$OLLAMA_MODEL_DEFAULT"; then
        warn "$OLLAMA_MODEL_DEFAULT pull failed — falling back to $OLLAMA_MODEL_FALLBACK"
        ollama pull "$OLLAMA_MODEL_FALLBACK"
        OLLAMA_MODEL_DEFAULT="$OLLAMA_MODEL_FALLBACK"
    fi
fi
ok "ollama model: $OLLAMA_MODEL_DEFAULT"

# ─────────────────────────────────────────────────────────────────────────────
# 2. Python venv + deps (CUDA torch wheel first)
# ─────────────────────────────────────────────────────────────────────────────
say "[2/8] Python venv + deps"
# Some GCP Ubuntu/Debian images auto-activate conda 'base' via the SSH login
# shell. If so, python3 resolves to conda's interpreter and the venv inherits
# conda libstdc++ → FlagEmbedding/torch have been seen to segfault on C-ext
# load. Deactivate conda and pin venv to the system python.
if command -v conda >/dev/null 2>&1; then
    conda deactivate 2>/dev/null || true
    conda deactivate 2>/dev/null || true    # base is sticky, needs two calls
fi
PYTHON_BIN="/usr/bin/python3"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="$(command -v python3)"
if [[ ! -d "$VENV_DIR" ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
# Belt-and-braces: strip any conda leakage that survived the deactivate.
unset PYTHONPATH CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_PYTHON_EXE
# Smoke test: venv must own site-packages (no conda leakage into interpreter).
venv_sp=$(python -c 'import site; print(site.getsitepackages()[0])')
[[ "$venv_sp" == "$VENV_DIR"* ]] || die "venv site-packages leaked to $venv_sp — conda still interfering"
pip install --quiet --upgrade pip

# Torch must be >= 2.6 — newer transformers refuses to load .bin checkpoints
# (CVE-2025-32434) unless the model ships safetensors. BAAI/bge-m3 has only
# pytorch_model.bin, so the check fires on every BGE server cold-start.
# cu124 is the oldest CUDA index that has torch 2.6+ wheels.
if ! python -c "import sys, torch; v=tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])); sys.exit(0 if v>=(2,6) and torch.cuda.is_available() else 1)" 2>/dev/null; then
    say "    installing/upgrading torch >=2.6 on cu124 wheel (~2.5 GB)"
    pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu124
fi
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; \
           print(f'    torch {torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name(0)}')"

# No --quiet: FlagEmbedding/sentencepiece build errors must surface, not hide in logs.
pip install -r backend/requirements.txt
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
# 14B model cold-load into fresh VRAM is ~45 s; set generous first-token
# timeout so the initial /chat after API restart doesn't blow through it.
CHAT_FIRST_TOKEN_TIMEOUT_S=180
CHAT_INACTIVITY_TIMEOUT_S=60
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
# Defensive world-read — harmless on single-user VM, fixes 403 if Caddy ever
# runs as a separate system user.
chmod -R o+rX "$REPO_DIR/frontend/dist"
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
    # bash -c (NOT -lc): avoid sourcing /etc/profile / ~/.bashrc which re-activate
    # conda on GCP Ubuntu DL VMs and would shadow our venv. Also unset conda env
    # that the tmux server inherits from the launching shell.
    tmux new-session -d -s "$name" \
        "bash -c 'set -o pipefail; unset PYTHONPATH CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_PYTHON_EXE; ($cmd) 2>&1 | tee -a \"$logfile\"'"
    ok "tmux session '$name' started (logs: $logfile)"
}

wait_for() {
    local label=$1 url=$2 max=${3:-60} session=${4:-}
    local i=0
    printf '    waiting for %s' "$label"
    until curl -sf -o /dev/null "$url" 2>/dev/null; do
        ((i+=1))
        if [[ $i -ge $max ]]; then
            echo; warn "$label did not become ready at $url within ${max}s"
            # Tail the matching tmux-session log so the user sees the error
            # without having to `tmux attach` to a detached pane.
            local sess="${session:-${label%% *}}"
            sess="${sess,,}"   # lowercase just the session name, not the path
            local logfile="$LOG_DIR/${sess}.log"
            if [[ -f "$logfile" ]]; then
                echo "    --- last 20 lines of $logfile ---"
                tail -20 "$logfile" | sed 's/^/      /'
                echo "    --- end of log ---"
            fi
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
wait_for "Qdrant /collections" "http://127.0.0.1:$QDRANT_PORT/collections" 120 qdrant

# BGE-M3 embedding server. First launch downloads BAAI/bge-m3 (~2.2 GB) —
# allow up to 10 min before giving up.
tmux_start bge \
    "cd '$REPO_DIR' && source '$VENV_DIR/bin/activate' && set -a && source '$ENV_FILE' && set +a && \
     uvicorn backend.archive.deploy_bge_api_server:app \
       --host 127.0.0.1 --port $BGE_PORT --workers 1"
wait_for "BGE-M3 /health" "http://127.0.0.1:$BGE_PORT/health" 600 bge

# ─────────────────────────────────────────────────────────────────────────────
# 7. Indexing (blocks inline — must complete before API serves real queries)
# ─────────────────────────────────────────────────────────────────────────────
if [[ "$SKIP_INDEX" == "true" ]]; then
    say "[7/8] Indexing — skipped (--skip-index)"
else
    say "[7/8] Indexing (may take 20–40 min on first run)"
    # Pre-flight guaranteed ES_EXPORT_FOUND is set; pick newest matching file.
    ES_EXPORT=$(ls -1t "$REPO_DIR/backend/data/scraped/"utb-fai-*.json | head -1)
    EXISTING=$(curl -sf "http://127.0.0.1:$QDRANT_PORT/collections/fai_utb_bge" 2>/dev/null \
               | jq -r '.result.points_count // 0' 2>/dev/null || echo 0)
    RESET_FLAG=""
    if [[ "$EXISTING" == "0" || "$RESET_INDEX" == "true" ]]; then
        RESET_FLAG="--reset"
        echo "    collection empty or --reindex: running with --reset"
    else
        echo "    collection already has $EXISTING points: incremental update"
    fi
    # PDF download skip decision, in priority order:
    #   1. explicit --skip-download flag → always skip
    #   2. directory has ≥1 pdf (likely scp'd cache — many URLs are auth-gated
    #      so a strict ≥90% threshold misses legitimate caches). Any populated
    #      cache is a signal we shouldn't re-attempt the auth-gated ones.
    #   3. otherwise let update_pipeline download missing (fresh VM).
    NO_DOWNLOAD_FLAG=""
    PDF_DIR="$REPO_DIR/backend/data/downloaded_pdfs"
    if [[ "$SKIP_DOWNLOAD" == "true" ]]; then
        NO_DOWNLOAD_FLAG="--no-download-pdfs"
        echo "    --skip-download: passing --no-download-pdfs to pipeline"
    elif [[ -d "$PDF_DIR" ]]; then
        pdf_count=$(find "$PDF_DIR" -maxdepth 1 -name '*.pdf' -type f | wc -l)
        if (( pdf_count > 0 )); then
            NO_DOWNLOAD_FLAG="--no-download-pdfs"
            echo "    pdf cache: $pdf_count files present — skipping download (use --reindex to force)"
        fi
    fi
    python -u backend/ingest/update_pipeline.py $RESET_FLAG $NO_DOWNLOAD_FLAG --input-export "$ES_EXPORT"
    ok "indexing done"
fi

# ─────────────────────────────────────────────────────────────────────────────
# 8. FastAPI + Caddy
# ─────────────────────────────────────────────────────────────────────────────
say "[8/8] tmux: api + caddy"

tmux_start api \
    "cd '$REPO_DIR' && source '$VENV_DIR/bin/activate' && set -a && source '$ENV_FILE' && set +a && \
     uvicorn backend.api.main:app \
       --host 127.0.0.1 --port $BACKEND_PORT --workers 1"
wait_for "FastAPI /healthz"            "http://127.0.0.1:$BACKEND_PORT/healthz" 120 api
wait_for "FastAPI /readyz (200 = all deps up)" "http://127.0.0.1:$BACKEND_PORT/readyz" 120 api || \
    warn "/readyz still 503 — check logs: tmux attach -t api  (and check Ollama at $OLLAMA_URL)"

# Caddyfile uses `{env.FAI_CHAT_API_KEY}` — Caddy reads it from its own process
# env. Source the .env inside the tmux command so we don't depend on tmux-server
# env inheritance (stale across re-runs if the server is already up).
tmux_start caddy \
    "set -a && source '$ENV_FILE' && set +a && \
     caddy run --config '$LOCAL_CADDYFILE'"
wait_for "Caddy (SPA on :$FRONTEND_PORT)" "http://127.0.0.1:$FRONTEND_PORT/" 30 caddy

# ─────────────────────────────────────────────────────────────────────────────
# @reboot crontab — bring services back up after `gcloud compute instances
# stop/start`. Idempotent: strip any previous entry, add fresh one.
# ─────────────────────────────────────────────────────────────────────────────
START_SERVICES="$REPO_DIR/deploy/start_services.sh"
if [[ -x "$START_SERVICES" ]]; then
    CRON_LINE="@reboot $START_SERVICES >> $LOG_DIR/reboot.log 2>&1"
    (crontab -l 2>/dev/null | grep -v 'deploy/start_services.sh' ; echo "$CRON_LINE") | crontab -
    ok "registered @reboot crontab: $START_SERVICES"
else
    warn "deploy/start_services.sh missing or not executable — reboot persistence skipped"
fi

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
