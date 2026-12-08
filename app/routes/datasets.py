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
    return {
        "datasets": files,
        "dataset_ids": store.list_processed_datasets(),
        "processed": not store.is_mock(),
    }


@router.get("/overview")
def overview(
    profile: Profile = "raw",
    top_templates: int = 10,
    dataset_id: Optional[str] = None,
) -> dict:
    stats = store.query_overview_stats(dataset_id=dataset_id, top_templates=top_templates)
    if stats.get("empty"):
        return {"empty": True, "mock": True, "available_metrics": [], "series": [], "templates": []}
    windows = store.load_windows(dataset_id=dataset_id)
    baseline = store.load_baseline(windows)
    anomalies = store.load_anomalies(dataset_id=dataset_id)

    return {
        "mock": store.is_mock(),
        "total_logs": stats["total_logs"],
        "time_range": stats["time_range"],
        "services": [
            {
                "service": store.alias(k, profile),
                "raw": k,
                "count": int(v),
                "errors": stats["service_health"].get(k, (0, 0))[0],
                "warnings": stats["service_health"].get(k, (0, 0))[1],
            }
            for k, v in stats["services"]
        ],
        "levels": stats["levels"],
        "error_count": stats["error_count"],
        "anomaly_count": len(anomalies),
        "critical_count": sum(1 for a in anomalies if a.get("severity_tag") == "CRITICAL"),
        "available_metrics": baseline.get("available_metrics", []),
        "baseline": baseline,
        "series": store.to_records(windows),
        "templates": stats["templates"],
    }


@router.get("/logs")
def logs(
    q: Optional[str] = None,
    level: Optional[str] = None,
    service: Optional[str] = None,
    template_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    profile: Profile = "raw",
    limit: int = Query(200, ge=1, le=2000),
    offset: int = Query(0, ge=0),
) -> dict:
    if profile == "bosch" and service:
        rev = {v: k for k, v in store.load_aliases().items()}
        service = rev.get(service, service)
    total, page = store.query_logs(
        q=q,
        level=level,
        service=service,
        template_id=template_id,
        dataset_id=dataset_id,
        limit=limit,
        offset=offset,
    )
    if page.empty:
        return {"total": 0, "rows": []}
    if profile == "bosch" and "service" in page.columns:
        page["service"] = page["service"].map(lambda s: store.alias(s, profile))
    return {"total": total, "rows": store.to_records(page)}