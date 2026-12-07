"""Log ingestion and pipeline execution API endpoints."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from core import config as cfg

router = APIRouter(prefix="/api", tags=["pipeline"])


@router.post("/upload")
def upload(file: UploadFile = File(...)) -> dict:
    name = Path(file.filename or "").name
    if not name.lower().endswith((".log", ".txt")):
        raise HTTPException(status_code=400, detail="Only .log files are accepted")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = cfg.RAW_DIR / name
    with dest.open("wb") as fh:
        while chunk := file.file.read(1024 * 1024):
            fh.write(chunk)

    result = {"saved_as": str(dest.relative_to(cfg.ROOT_DIR)), "pipeline": "skipped", "log": ""}
    if not cfg.PIPELINE_SCRIPT.exists():
        result["log"] = "run_day1.py not found; file saved only."
        return result
    try:
        proc = subprocess.run(
            [sys.executable, str(cfg.PIPELINE_SCRIPT), "--input", str(dest)],
            cwd=cfg.ROOT_DIR, capture_output=True, text=True, timeout=cfg.PIPELINE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Pipeline timed out")
    result["pipeline"] = "ok" if proc.returncode == 0 else "failed"
    result["log"] = (proc.stdout + proc.stderr)[-4000:]
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=result)
    return result