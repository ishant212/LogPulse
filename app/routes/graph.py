"""Causal graph and forecast API endpoints."""
from __future__ import annotations

import threading
from typing import Any, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from agents.anomaly_agent import run_anomaly_detection
from agents.correlation_agent import run_correlation
from agents.feature_engine import run_feature_engineering
from agents.forecast import METRICS, forecast_metric, rank_risks
from app import store
from core import config as cfg

router = APIRouter(prefix="/api", tags=["graph"])

_ANALYSIS_LOCK = threading.Lock()
_ANALYSES: dict[str, tuple[float, list[dict[str, Any]], pd.DataFrame]] = {}


def _analysis(dataset_id: Optional[str]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Anomalies and window features for the loaded data, or for one parsed dataset.

    Parsed datasets are analysed on first request and kept in memory; nothing is
    written to data/processed.
    """
    if not dataset_id:
        anomalies = store.load_anomalies()
        features = (
            pd.read_parquet(cfg.WINDOW_FEATURES_PATH) if cfg.WINDOW_FEATURES_PATH.exists() else pd.DataFrame()
        )
    else:
        if dataset_id not in store.list_processed_datasets():
            raise HTTPException(status_code=404, detail="dataset not found")
        path = cfg.PARSED_PARQUET_DIR / f"{dataset_id}_clean.parquet"
        with _ANALYSIS_LOCK:
            cached = _ANALYSES.get(dataset_id)
            if not cached or cached[0] != path.stat().st_mtime:
                logs = pd.read_parquet(path)
                features, _ = run_feature_engineering(logs, parquet_path=None, summary_path=None)
                report = run_anomaly_detection(features_df=features, logs_df=logs, output_path=None)
                cached = (path.stat().st_mtime, list(report.get("anomalies") or []), features)
                _ANALYSES[dataset_id] = cached
        anomalies, features = cached[1], cached[2]

    if not features.empty:
        features = features.assign(window_start=pd.to_datetime(features["window_start"], utc=True))
    return anomalies, features


@router.get("/graph")
def graph(dataset_id: Optional[str] = None, group_id: Optional[str] = None) -> dict:
    anomalies, features = _analysis(dataset_id)
    result = run_correlation(anomalies, features, output_path=None)
    groups = result["correlated_groups"]
    shown = anomalies
    if group_id:
        group = next((g for g in groups if g["group_id"] == group_id), None)
        if group is None:
            raise HTTPException(status_code=404, detail="group not found")
        wanted = set(group["incident_ids"])
        subset = [a for a in anomalies if str(a.get("incident_id") or a.get("anomaly_id")) in wanted]
        result = run_correlation(subset, features, output_path=None)
        shown = subset
    strongest = sorted(
        (a for a in shown if a.get("evidence_logs")), key=lambda a: a.get("anomaly_score") or 0, reverse=True
    )[:8]
    evidence = [
        {
            **{k: a.get(k) for k in ("incident_id", "service", "severity_tag", "anomaly_score", "trigger_reason", "timestamp")},
            "logs": [
                {k: log.get(k) for k in ("line_id", "level", "raw_msg", "template")}
                for log in a["evidence_logs"][:3]
            ],
        }
        for a in strongest
    ]
    return {
        "evidence": evidence,
        "datasets": store.list_processed_datasets(),
        "summary": result["summary"],
        "nodes": result["nodes"],
        "edges": result["edges"],
        "groups": groups,
        "timeline": result["timeline"][:300],
        "timeline_total": len(result["timeline"]),
    }


@router.get("/forecast")
def forecast(
    dataset_id: Optional[str] = None,
    as_of: Optional[str] = None,
    service: Optional[str] = None,
    metric: Optional[str] = None,
    horizon: int = Query(15, ge=5, le=60),
) -> dict:
    anomalies, features = _analysis(dataset_id)
    if features.empty:
        return {"as_of": None, "risks": [], "series": None, "metrics": list(METRICS)}
    if metric and metric not in METRICS:
        raise HTTPException(status_code=400, detail="unknown metric")

    when = pd.to_datetime(as_of, utc=True, errors="coerce") if as_of else pd.NaT
    if pd.isna(when):
        times = [pd.to_datetime(a.get("timestamp"), utc=True, errors="coerce") for a in anomalies]
        times = [t for t in times if pd.notna(t)]
        when = max(times) if times else features["window_start"].max()

    risks = rank_risks(features, when, horizon=horizon)
    service = service or (risks[0]["service"] if risks else str(features["service"].iloc[0]))
    if not metric:
        metric = next((r["metric"] for r in risks if r["service"] == service), METRICS[0])
    return {
        "as_of": when.floor("min").isoformat(),
        "risks": risks,
        "series": forecast_metric(features, service, metric, when, horizon=horizon),
        "metrics": [m for m in METRICS if m in features.columns and features[m].notna().any()],
    }
