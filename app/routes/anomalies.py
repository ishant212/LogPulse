"""Anomaly feed, baselines, ensemble consensus, and triage API endpoints."""
from __future__ import annotations

import threading
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from agents.novelty_consensus import evaluate_ensemble_consensus
from agents.triage_agent import DEFAULT_OLLAMA_BASE_URL, DEFAULT_TRIAGE_MODEL, triage_anomaly
from app import store
from app.security import require_api_key
from core import agent_trace
from core import config as cfg

router = APIRouter(prefix="/api", tags=["anomalies"])
Profile = Literal["raw", "bosch"]
_TRIAGE_SEMAPHORE = threading.Semaphore(2)


def _apply_profile(rec: dict, profile: Profile) -> dict:
    if profile != "bosch":
        return rec
    out = {**rec, "service": store.alias(rec.get("service"), profile)}
    out["evidence_logs"] = [
        {**e, "service": store.alias(e.get("service"), profile)} for e in rec.get("evidence_logs", [])
    ]
    return out


@router.get("/anomalies")
def anomalies(
    severity: Optional[str] = None,
    service: Optional[str] = None,
    q: Optional[str] = None,
    dataset_id: Optional[str] = None,
    profile: Profile = "raw",
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict:
    items = store.load_anomalies(dataset_id=dataset_id)
    if severity:
        items = [a for a in items if str(a.get("severity_tag", "")).upper() == severity.upper()]
    if service:
        rev = {v: k for k, v in store.load_aliases().items()}
        raw_svc = rev.get(service, service)
        items = [a for a in items if a.get("service") == raw_svc]
    if q:
        ql = q.lower()
        items = [
            a
            for a in items
            if ql in str(a.get("trigger_reason", "")).lower()
            or ql in str(a.get("incident_id", "")).lower()
        ]
    items = sorted(items, key=lambda a: a.get("anomaly_score", 0), reverse=True)
    total = len(items)
    page = items[offset: offset + limit]
    if page and any("ensemble" not in a for a in page):
        logs = store.load_logs(columns=["timestamp", "service", "template_id", "level"])
        page = evaluate_ensemble_consensus(page, logs)
    return {
        "total": total,
        "mock": store.is_mock(),
        "anomalies": [_apply_profile(a, profile) for a in page],
    }


@router.get("/anomalies/{incident_id}")
def anomaly_detail(incident_id: str, profile: Profile = "raw") -> dict:
    for a in store.load_anomalies():
        if a.get("incident_id") == incident_id:
            if "ensemble" not in a:
                logs = store.load_logs(columns=["timestamp", "service", "template_id", "level"])
                a = evaluate_ensemble_consensus([a], logs)[0]
            return _apply_profile(a, profile)
    raise HTTPException(status_code=404, detail="incident not found")


@router.post("/anomalies/{incident_id}/triage", dependencies=[Depends(require_api_key)])
def triage_incident(
    incident_id: str,
    profile: Profile = "raw",
    use_llm: bool = True,
) -> dict:
    settings = cfg.load_settings()
    model = str(settings.get("triage_model", DEFAULT_TRIAGE_MODEL))
    base_url = str(settings.get("ollama_base_url", DEFAULT_OLLAMA_BASE_URL))
    for a in store.load_anomalies():
        if a.get("incident_id") == incident_id:
            if "ensemble" not in a:
                logs = store.load_logs(columns=["timestamp", "service", "template_id", "level"])
                a = evaluate_ensemble_consensus([a], logs)[0]
            with _TRIAGE_SEMAPHORE:
                triaged = triage_anomaly(
                    a,
                    model=model,
                    base_url=base_url,
                    use_llm=use_llm,
                )
            result = triaged.get("triage") or {}
            trace = result.get("decision_trace") or {}
            agent_trace.record(
                "triage", kind="explain", target=incident_id, model=result.get("source"),
                route=trace.get("route"), detail=trace.get("why_chosen"), evidence=trace.get("evidence_refs"),
                status="fallback" if result.get("fallback_reason") else "ok", error=result.get("fallback_reason"),
            )
            return _apply_profile(triaged, profile)
    raise HTTPException(status_code=404, detail="incident not found")


@router.get("/baselines")
def baselines(profile: Profile = "raw", dataset_id: Optional[str] = None) -> dict:
    windows = store.load_windows(dataset_id=dataset_id)
    baseline = store.load_baseline(windows)
    return {
        **baseline,
        "available_metrics": baseline.get("available_metrics", []),
        "baseline": baseline.get("baseline", baseline.get("metric_stats", {})),
        "windows": store.to_records(windows),
    }
