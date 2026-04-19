"""Centralized .env loader for CLI scripts and config.py.

Tries (in order):
1. repo_root/.env       — developer override (local dev, custom secrets)
2. /etc/fai-chat/env    — production secrets on single-VM Caddy deploy

Uses os.environ.setdefault, so first-loaded wins. Already-set environment
variables (e.g., from systemd EnvironmentFile or manual export) are never
overwritten.
"""
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PROD_ENV = Path('/etc/fai-chat/env')

_ENV_PATHS = (_REPO_ROOT / '.env', _PROD_ENV)


def load_env() -> None:
    """Populate os.environ from known .env files. Idempotent, no-op if files missing."""
    for path in _ENV_PATHS:
        if not path.exists():
            continue
        try:
            for line in path.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    os.environ.setdefault(k.strip(), v.strip())
        except PermissionError as e:
            print(f"⚠️  {path} existuje, ale není čitelný ({e}). "
                  f"Spusť skript jako fai-chat user (`sudo -u fai-chat ...`) "
                  f"nebo `sudo chmod 640 {path} && sudo chgrp fai-chat {path}`.")
            continue
        except (OSError, UnicodeDecodeError):
            continue
