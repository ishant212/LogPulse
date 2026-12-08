"""Advisor chat and project progress endpoints."""
from __future__ import annotations

import json
import threading
from typing import Any, Iterator, Literal

import pandas as pd
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agents.advisor_agent import next_actions, project_status, stream_answer
from agents.correlation_agent import run_correlation
from agents.forecast import rank_risks
from app import store
from app.security import require_api_key
from core import config as cfg

router = APIRouter(prefix="/api", tags=["advisor"])
_LLM_SLOTS = threading.Semaphore(2)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    use_llm: bool = True


def _live_context() -> dict[str, Any]:
    """Read-only snapshot of the loaded data for the advisor."""
    anomalies = store.load_anomalies()
    features = (
        pd.read_parquet(cfg.WINDOW_FEATURES_PATH) if cfg.WINDOW_FEATURES_PATH.exists() else pd.DataFrame()
    )
    risks: list[dict[str, Any]] = []
    times = [pd.to_datetime(a.get("timestamp"), utc=True, errors="coerce") for a in anomalies]
    times = [t for t in times if pd.notna(t)]
    if times and not features.empty:
        features["window_start"] = pd.to_datetime(features["window_start"], utc=True)
        risks = rank_risks(features, max(times))

    overview = store.query_overview_stats(top_templates=5)
    log_stats: dict[str, Any] = {
        "sample_data": store.is_mock(),
        "total_lines": overview.get("total_logs"),
        "time_range": overview.get("time_range"),
        "levels": overview.get("levels"),
        "services": dict(overview.get("services", [])[:8]),
    }
    if cfg.BASELINE_PATH.exists():
        evaluation = json.loads(cfg.BASELINE_PATH.read_text(encoding="utf-8")).get("ground_truth_eval")
        if evaluation:
            log_stats["ground_truth_eval"] = evaluation
    # Written by the prediction agent (Part 2); read only.
    predictions_path = cfg.PROCESSED_DIR / "predictions.json"
    predictions = (
        json.loads(predictions_path.read_text(encoding="utf-8")).get("predictions", [])
        if predictions_path.exists()
        else []
    )
    return {
        "predictions": predictions,
        "anomalies": anomalies,
        "correlations": run_correlation(anomalies, output_path=None),
        "risks": risks,
        "log_stats": log_stats,
    }


@router.get("/advisor/status")
def advisor_status() -> dict:
    items = project_status()
    return {"items": items, "next_actions": next_actions(items)}


@router.post("/advisor/chat", dependencies=[Depends(require_api_key)])
def advisor_chat(request: ChatRequest) -> StreamingResponse:
    history = [turn.model_dump() for turn in request.history]

    def events() -> Iterator[str]:
        try:
            with _LLM_SLOTS:
                for event in stream_answer(
                    request.message, history, use_llm=request.use_llm, **_live_context()
                ):
                    yield json.dumps(event) + "\n"
        except Exception as exc:  # the response has started, so report errors in-band
            yield json.dumps({"type": "error", "error": str(exc)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")
