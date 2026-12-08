"""Log ingestion and pipeline execution API endpoints."""
from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile

from app import store
from app.security import require_api_key
from core import config as cfg
from core.llm_usage import start_new_session

router = APIRouter(prefix="/api", tags=["pipeline"])

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _execute_pipeline(dest: Path, *, triage_llm: bool = False) -> tuple[str, str, dict[str, Any]]:
    """Run the Day 1 pipeline in-process when using the default script, avoiding cold-start imports."""
    default_script = (cfg.ROOT_DIR / "run_day1.py").resolve()
    if cfg.PIPELINE_SCRIPT.resolve() == default_script:
        from run_day1 import run_pipeline

        res = run_pipeline(
            dest,
            enable_triage=triage_llm,
        )
        store.clear_cache()
        status = "ok" if not res.validation_errors else "failed"
        summary = {
            "total_events": res.total_events,
            "total_windows": res.total_windows,
            "total_anomalies": res.total_anomalies,
            "datasets": res.dataset_ids,
        }
        log_tail = (
            f"LogPulse pipeline complete: datasets={res.dataset_ids}, "
            f"events={res.total_events}, windows={res.total_windows}, "
            f"anomalies={res.total_anomalies}"
        )
        if res.validation_errors:
            log_tail += "\n" + "\n".join(res.validation_errors)
        return status, log_tail, summary

    cmd = [sys.executable, str(cfg.PIPELINE_SCRIPT), "--input", str(dest)]
    if not triage_llm:
        cmd.append("--no-triage")
    proc = subprocess.run(
        cmd,
        cwd=cfg.ROOT_DIR,
        capture_output=True,
        text=True,
        timeout=cfg.PIPELINE_TIMEOUT_S,
    )
    store.clear_cache()
    status = "ok" if proc.returncode == 0 else "failed"
    log_tail = (proc.stdout + proc.stderr)[-4000:]
    return status, log_tail, {}


def _run_pipeline_job(job_id: str, dest: Path, saved_as: str, *, triage_llm: bool = False) -> None:
    started = time.perf_counter()
    summary: dict[str, Any] = {}
    try:
        status, log_tail, summary = _execute_pipeline(dest, triage_llm=triage_llm)
    except subprocess.TimeoutExpired:
        status = "timeout"
        log_tail = "Pipeline timed out"
    except Exception as exc:  # pragma: no cover - defensive
        status = "failed"
        log_tail = str(exc)

    elapsed_s = round(time.perf_counter() - started, 2)
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "saved_as": saved_as,
            "pipeline": status,
            "log": log_tail,
            "elapsed_s": elapsed_s,
            **summary,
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
    triage_llm: bool = Query(False),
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

    start_new_session()
    if async_job:
        job_id = uuid.uuid4().hex[:12]
        with _JOBS_LOCK:
            _JOBS[job_id] = {
                "job_id": job_id,
                "saved_as": saved_as,
                "pipeline": "running",
                "log": "",
            }
        background_tasks.add_task(_run_pipeline_job, job_id, dest, saved_as, triage_llm=triage_llm)
        return {"job_id": job_id, "saved_as": saved_as, "pipeline": "running"}

    try:
        status, log_tail, summary = _execute_pipeline(dest, triage_llm=triage_llm)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Pipeline timed out")
    result["pipeline"] = status
    result["log"] = log_tail
    result.update(summary)
    if status != "ok":
        raise HTTPException(status_code=500, detail=result)
    return result