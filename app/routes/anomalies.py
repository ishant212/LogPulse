"""Anomaly feed, baselines, and evidence API endpoints."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException

from app import store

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
    items = store.load_anomalies(store.load_logs())
    if severity:
        items = [a for a in items if str(a.get("severity_tag", "")).upper() == severity.upper()]
    if service:
        rev = {v: k for k, v in store.load_aliases().items()}
        raw = rev.get(service, service)
        items = [a for a in items if a.get("service") == raw]
    if q:
        ql = q.lower()
        items = [a for a in items if ql in str(a.get("trigger_reason", "")).lower()
                 or ql in str(a.get("incident_id", "")).lower()]
    items = sorted(items, key=lambda a: a.get("anomaly_score", 0), reverse=True)
    return {"total": len(items), "mock": store.is_mock(), "anomalies": [_apply_profile(a, profile) for a in items]}


@router.get("/anomalies/{incident_id}")
def anomaly_detail(incident_id: str, profile: Profile = "raw") -> dict:
    for a in store.load_anomalies(store.load_logs()):
        if a.get("incident_id") == incident_id:
            return _apply_profile(a, profile)
    raise HTTPException(status_code=404, detail="incident not found")


@router.get("/baselines")
def baselines() -> dict:
    logs = store.load_logs()
    return store.load_baseline(store.load_windows(logs))