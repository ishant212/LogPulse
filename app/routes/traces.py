"""Agent traceback and model settings for the Settings page."""
from __future__ import annotations

import json

from fastapi import APIRouter, Query

from core import agent_trace
from core import config as cfg

router = APIRouter(prefix="/api", tags=["traces"])


@router.get("/traces")
def traces(limit: int = Query(100, ge=1, le=500)) -> dict:
    settings = cfg.load_settings()
    path = cfg.PROCESSED_DIR / "predictions.json"
    predictions = json.loads(path.read_text(encoding="utf-8")).get("predictions", []) if path.exists() else []
    return {
        "models": {
            key: settings.get(key)
            for key in ("triage_model", "reasoning_model", "advisor_model", "embedding_model", "ollama_base_url")
        },
        "events": agent_trace.recent(limit),
        "predictions": [
            {
                **{k: p.get(k) for k in ("prediction_id", "service", "risk_level", "risk_score", "analyzed_at")},
                "decision_trace": p["decision_trace"],
            }
            for p in predictions
            if p.get("decision_trace")
        ],
    }
