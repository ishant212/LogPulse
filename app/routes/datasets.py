"""Dataset discovery and log explorer API endpoints."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Query

from app import store
from core import config as cfg

router = APIRouter(prefix="/api", tags=["datasets"])
Profile = Literal["raw", "bosch"]


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "mock": store.is_mock()}


@router.get("/aliases")
def aliases() -> dict:
    return {"services": store.load_aliases()}


@router.get("/datasets")
def datasets() -> dict:
    files = sorted(p.name for p in cfg.RAW_DIR.glob("*.log")) if cfg.RAW_DIR.exists() else []
    return {"datasets": files, "processed": not store.is_mock()}


@router.get("/overview")
def overview(profile: Profile = "raw", top_templates: int = 10) -> dict:
    logs = store.load_logs()
    if logs.empty:
        return {"empty": True, "mock": True, "available_metrics": [], "series": [], "templates": []}
    windows = store.load_windows(logs)
    baseline = store.load_baseline(windows)
    anomalies = store.load_anomalies(logs)

    ts = logs["timestamp"].dropna()
    tmpl = (logs.groupby(["template_id", "template"]).size().sort_values(ascending=False)
            .head(top_templates).reset_index(name="count"))
    tmpl["share"] = tmpl["count"] / len(logs)
    svc = logs["service"].value_counts()
    levels = logs["level"].value_counts()

    return {
        "mock": store.is_mock(),
        "total_logs": int(len(logs)),
        "time_range": {"start": ts.min().isoformat() if len(ts) else None,
                       "end": ts.max().isoformat() if len(ts) else None},
        "services": [{"service": store.alias(k, profile), "raw": k, "count": int(v)} for k, v in svc.items()],
        "levels": {k: int(v) for k, v in levels.items()},
        "error_count": int(levels.reindex(["ERROR", "CRITICAL", "FATAL"]).fillna(0).sum()),
        "anomaly_count": len(anomalies),
        "critical_count": sum(1 for a in anomalies if a.get("severity_tag") == "CRITICAL"),
        "available_metrics": baseline.get("available_metrics", []),
        "baseline": baseline,
        "series": store.to_records(windows),
        "templates": store.to_records(tmpl),
    }


@router.get("/logs")
def logs(
    q: Optional[str] = None,
    level: Optional[str] = None,
    service: Optional[str] = None,
    template_id: Optional[str] = None,
    profile: Profile = "raw",
    limit: int = Query(200, ge=1, le=2000),
    offset: int = Query(0, ge=0),
) -> dict:
    df = store.load_logs()
    if df.empty:
        return {"total": 0, "rows": []}
    if profile == "bosch" and service:
        rev = {v: k for k, v in store.load_aliases().items()}
        service = rev.get(service, service)
    if q:
        df = df[df["raw_msg"].str.contains(q, case=False, regex=False, na=False)]
    if level:
        df = df[df["level"].str.upper() == level.upper()]
    if service:
        df = df[df["service"] == service]
    if template_id:
        df = df[df["template_id"].astype(str) == template_id]
    total = int(len(df))
    page = df.iloc[offset: offset + limit].copy()
    if profile == "bosch":
        page["service"] = page["service"].map(lambda s: store.alias(s, profile))
    return {"total": total, "rows": store.to_records(page)}