"""Advisor chat over the ingested log file."""
from __future__ import annotations

import json
import threading
import urllib.request
from typing import Any, Iterator, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agents.advisor_agent import stream_answer, summarize_logs
from agents.correlation_agent import run_correlation
from app import store
from app.security import require_api_key
from core import agent_trace
from core import config as cfg
from core.llm_usage import get_usage_summary

router = APIRouter(prefix="/api", tags=["advisor"])
_LLM_SLOTS = threading.Semaphore(2)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class Progress(BaseModel):
    """Which problem the conversation is on; kept by the browser."""

    current: str | None = Field(default=None, max_length=300)
    done: list[str] = Field(default_factory=list, max_length=50)
    skipped: list[str] = Field(default_factory=list, max_length=50)
    stuck: int = Field(default=0, ge=0, le=100)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    use_llm: bool = True
    progress: Progress = Field(default_factory=Progress)


def _dataset() -> dict[str, Any]:
    # Sample (mock) data is not an ingested file, so it is never reported.
    if store.is_mock():
        return summarize_logs(store.load_logs().iloc[0:0])
    return summarize_logs(store.load_logs())


def _live_context() -> dict[str, Any]:
    """Read-only snapshot of the ingested data."""
    dataset = _dataset()
    anomalies = store.load_anomalies() if dataset["total_lines"] else []
    path = cfg.PROCESSED_DIR / "predictions.json"
    predictions = json.loads(path.read_text(encoding="utf-8")).get("predictions", []) if path.exists() else []
    return {
        "dataset": dataset,
        "anomalies": anomalies,
        "correlations": run_correlation(anomalies, output_path=None),
        "predictions": predictions,
    }


@router.get("/advisor/dataset")
def advisor_dataset() -> dict:
    return _dataset()


@router.get("/advisor/status")
def advisor_status() -> dict:
    settings = cfg.load_settings()
    model = str(settings.get("advisor_model") or settings.get("reasoning_model", "qwen3:8b"))
    base_url = str(settings.get("ollama_base_url", "http://localhost:11434")).rstrip("/")
    online = False
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=1.5) as resp:
            online = resp.status == 200
    except Exception:
        online = False
    return {"online": online, "model": model, "base_url": base_url}


@router.get("/llm/usage")
def llm_usage(limit: int = 25) -> dict:
    return get_usage_summary(limit=limit)


@router.post("/advisor/chat", dependencies=[Depends(require_api_key)])
def advisor_chat(request: ChatRequest) -> StreamingResponse:
    history = [turn.model_dump() for turn in request.history]

    def events() -> Iterator[str]:
        try:
            with _LLM_SLOTS:
                for event in stream_answer(
                    request.message, history, use_llm=request.use_llm,
                    progress=request.progress.model_dump(), **_live_context()
                ):
                    if event.get("type") == "meta" and event.get("decision_trace"):
                        trace = event["decision_trace"]
                        agent_trace.record(
                            "advisor", kind="chat", target=request.message[:120], status="ok",
                            route=trace.get("route"), detail=trace.get("why_chosen"),
                        )
                    yield json.dumps(event) + "\n"
        except Exception as exc:  # the response has started, so report errors in-band
            yield json.dumps({"type": "error", "error": str(exc)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")
