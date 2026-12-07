"""Anomaly feed, baselines, and ensemble consensus API endpoints."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException

from agents.novelty_consensus import evaluate_ensemble_consensus
from app import store

router = APIRouter(prefix="/api", tags=["anomalies"])
Profile = Literal["raw", "bosch"]


def _get_consensus_anomalies(profile: Profile) -> list[dict]:
    logs = store.load_logs()
    raw = store.load_anomalies(logs)
    enriched = evaluate_ensemble_consensus(raw, logs)
    if profile == "bosch":
        for item in enriched:
            item["service"] = store.alias(item.get("service"), profile)
    return enriched


@router.get("/anomalies")
def list_anomalies(profile: Profile = "raw") -> list[dict]:
    return _get_consensus_anomalies(profile)


@router.get("/anomalies/{incident_id}")
def get_anomaly(incident_id: str, profile: Profile = "raw") -> dict:
    for item in _get_consensus_anomalies(profile):
        if item.get("incident_id") == incident_id:
            return item
    raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")


@router.get("/baselines")
def get_baselines(profile: Profile = "raw") -> dict:
    logs = store.load_logs()
    windows = store.load_windows(logs)
    baseline = store.load_baseline(windows)
    return {
        "available_metrics": baseline.get("available_metrics", []),
        "baseline": baseline.get("baseline", {}),
        "windows": store.to_records(windows),
    }
