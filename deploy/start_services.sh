#!/usr/bin/env bash
# deploy/start_services.sh
#
# Manual re-kick for the user services. Reboot persistence is handled by
# systemd --user + `loginctl enable-linger` (set up in simple_setup.sh) and
# by the Qdrant docker container's `restart: unless-stopped` — you do NOT
# need to run this after a reboot.
#
# Use it when:
#   - you edited .env and want every service to pick up the change
#   - a unit is wedged and you want a clean cycle
#   - you stopped services manually and want them back
#
# Usage:
#   bash deploy/start_services.sh

set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/utb-assistant}"

ts()   { date '+%Y-%m-%d %H:%M:%S'; }
say()  { printf '[%s] ==> %s\n' "$(ts)" "$*"; }
ok()   { printf '[%s]     ok: %s\n' "$(ts)" "$*"; }
warn() { printf '[%s]     warn: %s\n' "$(ts)" "$*"; }

say "Qdrant (docker)"
( cd "$REPO_DIR" && sudo docker compose up -d qdrant )
ok "qdrant container up"

say "bge-m3, fai-chat-api, caddy (systemd --user)"
systemctl --user daemon-reload
systemctl --user restart bge-m3.service fai-chat-api.service caddy.service

for svc in bge-m3 fai-chat-api caddy; do
    if systemctl --user is-active --quiet "$svc.service"; then
        ok "$svc active"
    else
        warn "$svc not active — journalctl --user -u $svc -n 30"
    fi
done

say "probes"
curl -sS -m 3 -o /dev/null -w "  Qdrant  /collections  HTTP %{http_code}\n" http://127.0.0.1:6333/collections || true
curl -sS -m 3 -o /dev/null -w "  BGE     /health       HTTP %{http_code}\n" http://127.0.0.1:8000/health      || true
curl -sS -m 3 -o /dev/null -w "  API     /healthz      HTTP %{http_code}\n" http://127.0.0.1:8080/healthz     || true
curl -sS -m 3 -o /dev/null -w "  API     /readyz       HTTP %{http_code}\n" http://127.0.0.1:8080/readyz      || true
curl -sS -m 3 -o /dev/null -w "  Caddy   :8888         HTTP %{http_code}\n" http://127.0.0.1:8888/            || true
