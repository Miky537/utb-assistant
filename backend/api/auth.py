"""X-API-Key dependency. Caddy injects the header via `header_up`; frontend never sees it."""
import hmac
import os

from fastapi import Header, HTTPException


def _expected_key() -> str:
    return os.environ.get("FAI_CHAT_API_KEY", "")


def require_api_key(x_api_key: str = Header(default="")) -> None:
    expected = _expected_key()
    if not expected:
        raise HTTPException(status_code=500, detail="Server not configured.")
    if not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
