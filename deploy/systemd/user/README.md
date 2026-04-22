# User systemd units — reboot persistence

Installed by `deploy/simple_setup.sh` into `~/.config/systemd/user/`. Run as
the invoking user; survive reboot via `loginctl enable-linger $USER`.

Manage with:

```bash
systemctl --user status   fai-chat-api bge-m3 caddy
systemctl --user restart  fai-chat-api
journalctl  --user -u     fai-chat-api -f
systemctl --user enable --now  bge-m3 fai-chat-api caddy
```

## Why not Qdrant here?

Qdrant runs as a docker container with `restart: unless-stopped` in
`docker-compose.yml`. Docker daemon is a system service (`enable --now
docker`) and brings Qdrant back on boot without any systemd user unit.

## Why `TimeoutStartSec=300` on the API?

The API lifespan no longer blocks on LLM warmup (see `backend/api/main.py`),
so startup is fast. The 300 s budget covers first-ever cold boot where venv
imports + model indexes still load before uvicorn binds.
