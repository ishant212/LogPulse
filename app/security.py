"""Shared API security helpers."""
from __future__ import annotations

import secrets
from typing import Optional

from fastapi import Header, HTTPException

from core import config as cfg


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce optional X-API-Key authentication when LOGPULSE_API_KEY is configured."""
    if not cfg.API_KEY:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, cfg.API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
