"""Structured logging and aggregation for local LLM token utilization."""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from core import config as cfg

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SESSION_START: str = datetime.now(timezone.utc).isoformat()
LLM_USAGE_LOG_PATH: Path = cfg.OUTPUTS_DIR / "llm_usage.jsonl"


def _marker(log_path: Path) -> Path:
    return log_path.with_name("llm_session_start.txt")


def start_new_session(log_path: Optional[Path] = None) -> None:
    """Restart the session counter (called on each ingest). History is kept."""
    marker = _marker(log_path or LLM_USAGE_LOG_PATH)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")


def _session_start(log_path: Path) -> str:
    """The later of server start and last ingest."""
    marker = _marker(log_path)
    ingested = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
    return max(_SESSION_START, ingested)


def _period_totals(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Calls and tokens for today and for the last 7 days, by local calendar date."""
    today = datetime.now().astimezone().date()
    first = {"today": today, "week": today - timedelta(days=6)}
    totals = {name: {"calls": 0, "total_tokens": 0} for name in first}
    for rec in records:
        try:
            day = datetime.fromisoformat(str(rec.get("timestamp"))).astimezone().date()
        except ValueError:
            continue
        tokens = int(rec.get("total_tokens") or 0)
        for name, start in first.items():
            if day >= start:
                totals[name]["calls"] += 1
                totals[name]["total_tokens"] += tokens
    return totals


def extract_token_usage(message: Any) -> dict[str, Any]:
    """Extract input/output/total token counts and duration from a LangChain message/chunk."""
    usage_meta = getattr(message, "usage_metadata", None) or {}
    resp_meta = getattr(message, "response_metadata", None) or {}

    input_tokens = int(
        usage_meta.get("input_tokens")
        or resp_meta.get("prompt_eval_count")
        or 0
    )
    output_tokens = int(
        usage_meta.get("output_tokens")
        or resp_meta.get("eval_count")
        or 0
    )
    total_tokens = int(
        usage_meta.get("total_tokens")
        or (input_tokens + output_tokens)
    )
    total_ns = resp_meta.get("total_duration")
    duration_ms = round(float(total_ns) / 1_000_000.0, 1) if total_ns else None

    out: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    if duration_ms is not None:
        out["duration_ms"] = duration_ms
    return out


def record_llm_usage(
    agent: str,
    model: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    duration_ms: Optional[float] = None,
    target_id: Optional[str] = None,
    source: Optional[str] = None,
    log_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Log one LLM invocation's token utilization to Python logging and JSONL."""
    resolved_total = int(total_tokens or (int(input_tokens) + int(output_tokens)))
    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent": agent,
        "model": model,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": resolved_total,
    }
    if duration_ms is not None:
        entry["duration_ms"] = float(duration_ms)
    if target_id:
        entry["target_id"] = str(target_id)
    if source:
        entry["source"] = str(source)

    logger.info(
        "LLM token usage | agent=%s model=%s target=%s in=%d out=%d total=%d duration_ms=%s",
        agent,
        model,
        target_id or "-",
        entry["input_tokens"],
        entry["output_tokens"],
        resolved_total,
        duration_ms if duration_ms is not None else "-",
    )

    dest = log_path or LLM_USAGE_LOG_PATH
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, separators=(",", ":")) + "\n"
        with _LOCK:
            with dest.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Failed to append LLM usage log to %s: %s", dest, exc)

    return entry


def get_usage_summary(
    limit: int = 25,
    log_path: Optional[Path] = None,
    *,
    session_only: bool = True,
) -> dict[str, Any]:
    """Aggregate token utilization from the JSONL usage log (scoped to current session by default)."""
    dest = log_path or LLM_USAGE_LOG_PATH
    if not dest.exists():
        return {
            "total_calls": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "by_agent": {},
            "by_model": {},
            "recent": [],
            **_period_totals([]),
        }

    records: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    since = _session_start(dest)
    with _LOCK:
        for raw_line in dest.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                history.append(rec)
                if session_only and str(rec.get("timestamp") or "") < since:
                    continue
                records.append(rec)
            except json.JSONDecodeError:
                continue

    by_agent: dict[str, dict[str, int]] = {}
    by_model: dict[str, dict[str, int]] = {}
    total_in = 0
    total_out = 0
    total_all = 0

    for rec in records:
        inp = int(rec.get("input_tokens") or 0)
        out = int(rec.get("output_tokens") or 0)
        tot = int(rec.get("total_tokens") or (inp + out))
        total_in += inp
        total_out += out
        total_all += tot

        ag = str(rec.get("agent") or "unknown")
        ag_bucket = by_agent.setdefault(
            ag, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        )
        ag_bucket["calls"] += 1
        ag_bucket["input_tokens"] += inp
        ag_bucket["output_tokens"] += out
        ag_bucket["total_tokens"] += tot

        md = str(rec.get("model") or "unknown")
        md_bucket = by_model.setdefault(
            md, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        )
        md_bucket["calls"] += 1
        md_bucket["input_tokens"] += inp
        md_bucket["output_tokens"] += out
        md_bucket["total_tokens"] += tot

    recent = list(reversed(records[-max(1, limit):]))
    return {
        "total_calls": len(records),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_tokens": total_all,
        "by_agent": by_agent,
        "by_model": by_model,
        "recent": recent,
        **_period_totals(history),
    }
