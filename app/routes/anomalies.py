"""Anomaly feed, baselines, ensemble consensus, and triage API endpoints."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException

from agents.novelty_consensus import evaluate_ensemble_consensus
from agents.triage_agent import DEFAULT_OLLAMA_BASE_URL, DEFAULT_TRIAGE_MODEL, triage_anomaly
from app import store
from core import config as cfg

router = APIRouter(prefix="/api", tags=["anomalies"])
Profile = Literal["raw", "bosch"]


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
    profile: Profile = "raw",
) -> dict:
    logs = store.load_logs()
    items = store.load_anomalies(logs)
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
    enriched = evaluate_ensemble_consensus(items, logs) if items else []
    return {
        "total": len(enriched),
        "mock": store.is_mock(),
        "anomalies": [_apply_profile(a, profile) for a in enriched],
    }


@router.get("/anomalies/{incident_id}")
def anomaly_detail(incident_id: str, profile: Profile = "raw") -> dict:
    logs = store.load_logs()
    for a in store.load_anomalies(logs):
        if a.get("incident_id") == incident_id:
            enriched = evaluate_ensemble_consensus([a], logs)[0]
            return _apply_profile(enriched, profile)
    raise HTTPException(status_code=404, detail="incident not found")


@router.post("/anomalies/{incident_id}/triage")
def triage_incident(
    incident_id: str,
    profile: Profile = "raw",
    use_llm: bool = True,
) -> dict:
    logs = store.load_logs()
    settings = cfg.load_settings()
    model = str(settings.get("triage_model", DEFAULT_TRIAGE_MODEL))
    base_url = str(settings.get("ollama_base_url", DEFAULT_OLLAMA_BASE_URL))
    for a in store.load_anomalies(logs):
        if a.get("incident_id") == incident_id:
            enriched = evaluate_ensemble_consensus([a], logs)[0]
            triaged = triage_anomaly(
                enriched,
                model=model,
                base_url=base_url,
                use_llm=use_llm,
            )
            return _apply_profile(triaged, profile)
    raise HTTPException(status_code=404, detail="incident not found")


@router.get("/baselines")
def baselines(profile: Profile = "raw") -> dict:
    logs = store.load_logs()
    windows = store.load_windows(logs)
    baseline = store.load_baseline(windows)
    return {
        **baseline,
        "available_metrics": baseline.get("available_metrics", []),
        "baseline": baseline.get("baseline", baseline.get("metric_stats", {})),
        "windows": store.to_records(windows),
    }
