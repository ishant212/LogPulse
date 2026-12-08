"""Log ingestion and pipeline execution API endpoints."""
from __future__ import annotations

import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile

from app.security import require_api_key
from core import config as cfg

router = APIRouter(prefix="/api", tags=["pipeline"])

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _run_pipeline_job(job_id: str, dest: Path, saved_as: str) -> None:
    try:
        proc = subprocess.run(
            [sys.executable, str(cfg.PIPELINE_SCRIPT), "--input", str(dest)],
            cwd=cfg.ROOT_DIR,
            capture_output=True,
            text=True,
            timeout=cfg.PIPELINE_TIMEOUT_S,
        )
        status = "ok" if proc.returncode == 0 else "failed"
        log_tail = (proc.stdout + proc.stderr)[-4000:]
    except subprocess.TimeoutExpired:
        status = "timeout"
        log_tail = "Pipeline timed out"
    except Exception as exc:  # pragma: no cover - defensive
        status = "failed"
        log_tail = str(exc)

    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "saved_as": saved_as,
            "pipeline": status,
            "log": log_tail,
        }


@router.get("/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.post("/upload", dependencies=[Depends(require_api_key)])
def upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    async_job: bool = Query(False),
) -> dict:
    name = Path(file.filename or "").name
    if not name.lower().endswith((".log", ".txt")):
        raise HTTPException(status_code=400, detail="Only .log or .txt files are accepted")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = cfg.RAW_DIR / name

    written = 0
    try:
        with dest.open("wb") as fh:
            while chunk := file.file.read(1024 * 1024):
                written += len(chunk)
                if written > cfg.MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds limit of {cfg.MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
                    )
                fh.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise

    saved_as = str(dest.relative_to(cfg.ROOT_DIR))
    result: dict[str, Any] = {"saved_as": saved_as, "pipeline": "skipped", "log": ""}
    if not cfg.PIPELINE_SCRIPT.exists():
        result["log"] = "run_day1.py not found; file saved only."
        return result

    if async_job:
        job_id = uuid.uuid4().hex[:12]
        with _JOBS_LOCK:
            _JOBS[job_id] = {
                "job_id": job_id,
                "saved_as": saved_as,
                "pipeline": "running",
                "log": "",
            }
        background_tasks.add_task(_run_pipeline_job, job_id, dest, saved_as)
        return {"job_id": job_id, "saved_as": saved_as, "pipeline": "running"}

    try:
        proc = subprocess.run(
            [sys.executable, str(cfg.PIPELINE_SCRIPT), "--input", str(dest)],
            cwd=cfg.ROOT_DIR,
            capture_output=True,
            text=True,
            timeout=cfg.PIPELINE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Pipeline timed out")
    result["pipeline"] = "ok" if proc.returncode == 0 else "failed"
    result["log"] = (proc.stdout + proc.stderr)[-4000:]
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=result)
    return result