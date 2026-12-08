"""Append-only record of what each agent actually did, shown on the Settings page."""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from core import config as cfg

logger = logging.getLogger(__name__)
_LOCK = threading.Lock()
FILE_NAME = "agent_trace.jsonl"


def record(agent: str, *, directory: Optional[Path] = None, **fields: Any) -> None:
    """Save one step. Tracing must never break the agent it is observing."""
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "agent": agent, **fields}
    try:
        path = Path(directory or cfg.PROCESSED_DIR) / FILE_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
    except Exception as exc:
        logger.warning("Could not record agent trace: %s", exc)


def recent(limit: int = 100) -> list[dict[str, Any]]:
    """Newest steps first."""
    path = cfg.PROCESSED_DIR / FILE_NAME
    if not path.exists():
        return []
    entries = []
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(entries) >= limit:
            break
    return entries
