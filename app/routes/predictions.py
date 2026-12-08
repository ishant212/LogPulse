"""Read-only access to the prediction agent's saved results."""
from __future__ import annotations

import json
from collections import Counter

from fastapi import APIRouter

from core import config as cfg

router = APIRouter(prefix="/api", tags=["predictions"])


@router.get("/predictions")
def predictions() -> dict:
    path = cfg.PROCESSED_DIR / "predictions.json"
    if not path.exists():
        return {"available": False, "predictions": [], "datasets": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    items = sorted(data.get("predictions", []), key=lambda p: p.get("risk_score") or 0, reverse=True)
    return {
        "available": True,
        "generated_at": data.get("generated_at"),
        "horizon_minutes": data.get("horizon_minutes"),
        "score_interpretation": data.get("score_interpretation"),
        "datasets": sorted(Counter(p.get("dataset_id") for p in items)),
        "predictions": items,
    }
