"""Error → HTTP mapping with localized Czech messages for end users."""
from fastapi import HTTPException


def bad_request(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def upstream_timeout() -> HTTPException:
    return HTTPException(status_code=504, detail="Chatbot neodpověděl včas.")


def upstream_failure() -> HTTPException:
    return HTTPException(status_code=502, detail="Interní chyba chatbota.")


def rate_limited() -> HTTPException:
    return HTTPException(status_code=429, detail="Příliš mnoho dotazů, zkuste to za chvíli.")
