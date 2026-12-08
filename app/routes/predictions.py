"""Incident prediction read and on-demand LangGraph + Ollama analysis endpoints."""
from __future__ import annotations

import json
import threading
from collections import Counter

from fastapi import APIRouter, Depends, HTTPException

from agents.prediction_agent import analyze_prediction_with_langgraph
from app.security import require_api_key
from core import config as cfg

router = APIRouter(prefix="/api", tags=["predictions"])
_PREDICTION_SEMAPHORE = threading.Semaphore(2)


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


@router.post("/predictions/{prediction_id}/analyze", dependencies=[Depends(require_api_key)])
def analyze_prediction(prediction_id: str, use_llm: bool = True) -> dict:
    path = cfg.PROCESSED_DIR / "predictions.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="predictions.json not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    items = list(data.get("predictions", []))
    target_idx = next(
        (i for i, p in enumerate(items) if p.get("prediction_id") == prediction_id),
        None,
    )
    if target_idx is None:
        raise HTTPException(status_code=404, detail="prediction not found")

    settings = cfg.load_settings()
    model = str(settings.get("reasoning_model", "qwen3:8b"))
    base_url = str(settings.get("ollama_base_url", "http://localhost:11434"))
    with _PREDICTION_SEMAPHORE:
        updated = analyze_prediction_with_langgraph(
            items[target_idx],
            model=model,
            base_url=base_url,
            use_llm=use_llm,
        )
    items[target_idx] = updated
    data["predictions"] = items
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return updated
