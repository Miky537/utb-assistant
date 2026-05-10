# FAI Chat — single-VM deploy

Co-hosted frontend + backend on one GCP T4 VM. Caddy terminates TLS, serves
the Vite build from `/opt/fai-chat/frontend/dist/`, and reverse-proxies `/chat`
to the FastAPI wrapper on `127.0.0.1:8080`. No Vercel, no separate proxy, no CORS.

## Topology

```
Browser ──HTTPS──▶ Caddy :443 ──────▶ file_server  (SPA)
                       │
                       └──▶ :8080   FastAPI (fai-chat-api.service)
                                     │
                                     ├──▶ :6333   Qdrant (qdrant-docker.service)
                                     ├──▶ :8000   BGE-M3 (bge-m3.service)
                                     └──▶ :11434  Ollama (ollama.service)
```

Only ports 80/443 are exposed on the GCP VPC. Every other service binds
`127.0.0.1`.

## Bootstrap

```bash
git clone <repo> /tmp/fai-chat
sudo bash /tmp/fai-chat/deploy/vm_bootstrap.sh
sudo vim /etc/fai-chat/env          # fill FAI_CHAT_API_KEY, BGE_API_KEY
sudo vim /etc/caddy/Caddyfile       # replace <HOST> with e.g. 35-224-12-34.nip.io
sudo systemctl restart fai-chat-api caddy
```

Generate a 32-byte API key:

```bash
openssl rand -hex 32
```

## Fresh VM — full data pipeline (one-command index)

After bootstrap + secrets are filled in, populate Qdrant from a single ES export:

```bash
# 1) clone, 2) bootstrap, 3) edit /etc/fai-chat/env (above)
# 4) drop the Elasticsearch export onto the VM
scp utb-fai-2025-05-12.json vm:/opt/fai-chat/app/backend/data/scraped/

# 5) ONE COMMAND: generates usable_content.json + downloads PDFs + indexes everything
sudo -u fai-chat /opt/fai-chat/.venv/bin/python /opt/fai-chat/app/backend/ingest/update_pipeline.py \
    --reset \
    --input-export /opt/fai-chat/app/backend/data/scraped/utb-fai-2025-05-12.json
```

`--input-export` triggers `json_statistics.py` if `usable_content.json` is missing.
`pdf_urls.txt` ships in the repo, so the auto-downloader knows what to fetch.

## Verification

```bash
curl https://<HOST>/healthz
curl https://<HOST>/readyz
curl -X POST https://<HOST>/chat \
    -H 'content-type: application/json' \
    -d '{"query":"Jak funguje přijímací řízení?","history":[]}'
```

Caddy injects `X-API-Key` via `header_up`, so browser requests reach the origin
with no visible key. Direct FastAPI calls that bypass Caddy (e.g. over an SSH
tunnel) still must supply the key.

## Ops

- Logs:   `journalctl -u fai-chat-api -f` (structured, one line per request)
- Status: `systemctl status fai-chat-api caddy qdrant-docker ollama`
- Secret rotation: edit `/etc/fai-chat/env` → `systemctl restart fai-chat-api caddy`
- Qdrant data: bind mount `/var/lib/qdrant` → survives container restarts.
- VM stop to save cost: `gcloud compute instances stop fai-vm` — all services
  come up automatically on next boot.

## Ollama keep_alive

The production code path (`backend/intent.py`, `backend/rag_chatbot.py` —
5 call sites) sends `keep_alive=-1` with every Ollama request, so the
model never unloads while the FastAPI service is alive. Sprint-6 latency
report measured a +47 s TTFT delta when the model has to cold-load from
disk — never observed in production end-to-end traces.

`deploy/systemd/ollama-override.conf` adds a server-side default
(`OLLAMA_KEEP_ALIVE=24h`) as belt-and-suspenders against external callers
(curl probes, ad-hoc scripts) that omit the per-request override.
`vm_bootstrap.sh` installs it as `/etc/systemd/system/ollama.service.d/override.conf`
and restarts the unit. Verify after deploy:

```bash
systemctl show ollama -p Environment | grep OLLAMA_KEEP_ALIVE
# Environment=OLLAMA_KEEP_ALIVE=24h
```

To verify the production code path itself stays warm, restart Ollama,
issue two end-to-end `/chat` calls back-to-back, and compare TTFT —
query 2 should be warm even without an explicit keep_alive header,
because query 1's `-1` already pinned the model.

## Files

| Path | Purpose |
|---|---|
| `systemd/fai-chat-api.service` | uvicorn → FastAPI on `127.0.0.1:8080` |
| `systemd/qdrant-docker.service` | Qdrant in docker with bind mount |
| `systemd/bge-m3.service` | Reference unit for the embedding server |
| `systemd/ollama-override.conf` | systemd drop-in, sets `OLLAMA_KEEP_ALIVE=24h` |
| `caddy/Caddyfile` | TLS + SPA + reverse proxy + header injection |
| `caddy/override.conf` | systemd drop-in so Caddy reads `/etc/fai-chat/env` |
| `env/.env.example` | Template for `/etc/fai-chat/env` |
| `vm_bootstrap.sh` | Idempotent full-VM bootstrap |
