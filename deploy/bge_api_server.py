"""
BGE-M3 embedding API server (FastAPI) — deploy on the GCP VM.

Deploy:
    1. Copy this file to the VM (e.g. ~/bge_api_server.py).
    2. Set a strong secret in the service environment:
           export BGE_API_KEY="<long-random-string>"
       Put the same value in the local .env used by bge_client.py / contextual_index.py.
    3. Install deps: pip install fastapi uvicorn FlagEmbedding
    4. Run:
           uvicorn bge_api_server:app --host 0.0.0.0 --port 8000
       (or restart whichever systemd/tmux service already hosts it)

Auth: every request must carry the header `X-API-Key: <key>`. If BGE_API_KEY is
unset server-side, auth is disabled (useful for local dev) — set it in prod.
"""
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from FlagEmbedding import BGEM3FlagModel
from pydantic import BaseModel

EXPECTED_KEY = os.environ.get("BGE_API_KEY", "")

app = FastAPI(title="BGE-M3 Embedding API")
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)


def require_api_key(x_api_key: str = Header(default="")):
    if not EXPECTED_KEY:
        return
    if x_api_key != EXPECTED_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


class EmbedRequest(BaseModel):
    texts: list[str]
    return_sparse: bool = False


@app.post("/embed")
def embed(req: EmbedRequest, _: None = Depends(require_api_key)):
    out = model.encode(
        req.texts,
        return_dense=True,
        return_sparse=req.return_sparse,
        return_colbert_vecs=False,
    )
    response = {
        "embeddings": [vec.tolist() for vec in out["dense_vecs"]],
        "dim": 1024,
    }
    if req.return_sparse:
        response["sparse"] = [
            {str(k): float(v) for k, v in weights.items()}
            for weights in out["lexical_weights"]
        ]
    return response


@app.get("/health")
def health():
    return {"status": "ok", "auth_enabled": bool(EXPECTED_KEY)}
