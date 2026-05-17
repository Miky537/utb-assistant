"""YAML loader and payload validator for the FAQ cache."""
from pathlib import Path

import yaml

_REQUIRED = ("canonical_id", "canonical_question", "canonical_answer",
             "category", "variants", "source_urls", "last_validated_at", "version")
_ALLOWED = set(_REQUIRED) | {"status"}
_ALLOWED_CATEGORIES = frozenset({"kontakty", "studium", "stipendia", "prvaci"})


def load_faq_yaml(path: Path) -> dict:
    """Parse a FAQ YAML file. Returns the raw mapping."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level must be a mapping")
    return raw


def validate_payload(data: dict) -> dict:
    """Validate a FAQ payload dict; raise ValueError on first issue."""
    for key in _REQUIRED:
        if key not in data:
            raise ValueError(f"missing required field: {key}")
    extra = set(data) - _ALLOWED
    if extra:
        raise ValueError(f"unknown field(s): {sorted(extra)}")
    if data["category"] not in _ALLOWED_CATEGORIES:
        raise ValueError(f"category must be one of {sorted(_ALLOWED_CATEGORIES)}")
    if not isinstance(data["variants"], list) or not data["variants"]:
        raise ValueError("variants must be a non-empty list")
    if not isinstance(data["source_urls"], list):
        raise ValueError("source_urls must be a list")
    return data
