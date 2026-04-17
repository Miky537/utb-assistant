# backend/archive/

Replika artefaktů z revertovaných / ukončených experimentů. **Nic odtud
neimportuje produkční kód.** Ponecháno pro thesis kontext a reprodukovatelnost.

## Soubory

- **contextual_index.py** — standalone contextual retrieval indexer (chunk-prefix
  popis generovaný LLM), verze se checkpointováním. Revert commit `cb28cbb`
  (2026-04-14) zrušil integraci; experiment byl neutrální na para/synth eval.
- **experiment_contextual.py** — první verze contextual indexeru (bez checkpointu),
  předchůdce `contextual_index.py`.
- **experiment_manifest.json** — manifest pro experiment_contextual.py.
- **contextual_descriptions.json.bak** — 10 MB backup LLM-generated descriptions
  pro contextual retrieval pilot. Pro reindex.
- **contextual_pilot_sources.json** — pilot subset zdrojů pro contextual experiment.
- **.contextual_checkpoint.json** — checkpoint z běhu contextual_index.py
  (resume po přerušení).
- **deploy_bge_api_server.py** — historický snapshot BGE-M3 FastAPI serveru.
  Produkční verze žije na VM (GCP, 34.122.31.175:8000), viz `constants.py`
  `BGE_M3_API_URL_DEFAULT`. Lokální soubor je referenční kopie pro thesis.
- **utb-fai-2025-05-12.json** — 51 MB snapshot starého Elasticsearch exportu z UTB;
  nahrazen aktuálním web scrape pipeline v `backend/ingest/` a daty v
  `backend/data/scraped/`.
- **faithfulness_results.json.backup_original** — backup judge výsledků před
  refresh testů (2026-04-17), zachovávaný pro audit trail faithfulness evalu.
