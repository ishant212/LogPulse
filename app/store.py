"""Data access for processed pipeline artifacts, with in-memory mock fallback."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Optional

import duckdb
import numpy as np
import pandas as pd

from core import config as cfg

DEFAULT_ALIASES = {
    "nova-api": "IoT-Ingestion-Gateway",
    "nova-compute": "Digital-Twin-Compute-Node",
    "nova-scheduler": "Telemetry-Queue-Broker",
}

_cache: dict[str, tuple[float, Any]] = {}


def clear_cache() -> None:
    """Clear in-memory artifact cache so subsequent reads reflect fresh pipeline outputs."""
    _cache.clear()


def _cached(path: Path, loader: Callable[[Path], Any]) -> Any:
    mtime = path.stat().st_mtime
    hit = _cache.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    value = loader(path)
    _cache[str(path)] = (mtime, value)
    return value


def to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


# ---------------------------------------------------------------- mock data
def _mock_logs() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    services = ["nova-api", "nova-compute", "nova-scheduler"]
    templates = {
        "T1": ("INFO", "GET /v2/<*>/servers/detail HTTP/1.1 status: 200 len: <*> time: <*>"),
        "T2": ("INFO", "[instance: <*>] VM Started (Lifecycle Event)"),
        "T3": ("INFO", "Attempting claim: memory <*> MB, disk <*> GB, vcpus <*>"),
        "T4": ("WARNING", "Reconnecting to AMQP server on <*>:5672"),
        "T5": ("ERROR", "[instance: <*>] Instance failed to spawn: libvirtError <*>"),
        "T6": ("ERROR", "MessagingTimeout: Timed out waiting for a reply to message ID <*>"),
    }
    start = pd.Timestamp("2017-05-16 00:00:00", tz="UTC")
    rows, line_id = [], 1
    for minute in range(45):
        incident = 28 <= minute <= 33
        n = int(rng.integers(18, 30)) + (60 if incident else 0)
        for _ in range(n):
            svc = services[int(rng.integers(0, 3))]
            if incident and rng.random() < 0.55:
                svc, tid = "nova-compute", ("T5" if rng.random() < 0.6 else "T6")
            elif rng.random() < 0.04:
                tid = "T4"
            else:
                tid = ["T1", "T2", "T3"][int(rng.integers(0, 3))]
            level, tpl = templates[tid]
            ts = start + pd.Timedelta(minutes=minute, seconds=float(rng.uniform(0, 59.9)))
            lat = float(rng.gamma(2.0, 45.0 if not incident else 160.0)) if tid == "T1" else math.nan
            raw = f"{ts:%Y-%m-%d %H:%M:%S.%f}"[:-3] + f" {level} {svc} {tpl.replace('<*>', str(int(rng.integers(100, 9999))))}"
            rows.append((line_id, ts, svc, "ctl-01", level, tid, tpl, lat, "{}", raw))
            line_id += 1
    df = pd.DataFrame(rows, columns=["line_id", "timestamp", "service", "host", "level",
                                     "template_id", "template", "latency", "metadata_json", "raw_msg"])
    return df.sort_values("timestamp").reset_index(drop=True)


def _mock_anomalies(logs: pd.DataFrame) -> list[dict[str, Any]]:
    bad = logs[(logs["level"] == "ERROR")].head(12)
    ev = lambda d: [
        {"line_id": int(r.line_id), "timestamp": r.timestamp.isoformat(), "service": r.service,
         "level": r.level, "template": r.template, "raw_msg": r.raw_msg}
        for r in d.itertuples()
    ]
    return [
        {"incident_id": "INC-0001", "timestamp": "2017-05-16T00:29:00+00:00", "service": "nova-compute",
         "anomaly_score": 0.94, "severity_tag": "CRITICAL",
         "trigger_reason": "error_rate z=6.8 (baseline 0.03); log_volume z=5.1; IsolationForest score 0.94",
         "z_scores": {"error_rate": 6.8, "log_volume": 5.1, "avg_latency": 3.9, "template_rarity": 2.2},
         "evidence_logs": ev(bad.iloc[0:4])},
        {"incident_id": "INC-0002", "timestamp": "2017-05-16T00:31:00+00:00", "service": "nova-api",
         "anomaly_score": 0.81, "severity_tag": "HIGH",
         "trigger_reason": "avg_latency z=4.4; MessagingTimeout burst",
         "z_scores": {"error_rate": 3.1, "log_volume": 4.0, "avg_latency": 4.4, "template_rarity": 1.7},
         "evidence_logs": ev(bad.iloc[4:7])},
        {"incident_id": "INC-0003", "timestamp": "2017-05-16T00:12:00+00:00", "service": "nova-scheduler",
         "anomaly_score": 0.58, "severity_tag": "MEDIUM",
         "trigger_reason": "template_rarity z=2.9; AMQP reconnect pattern",
         "z_scores": {"error_rate": 0.8, "log_volume": 1.2, "avg_latency": 0.5, "template_rarity": 2.9},
         "evidence_logs": ev(bad.iloc[7:9])},
        {"incident_id": "INC-0004", "timestamp": "2017-05-16T00:05:00+00:00", "service": "nova-api",
         "anomaly_score": 0.31, "severity_tag": "LOW",
         "trigger_reason": "log_volume z=2.1 (benign traffic spike)",
         "z_scores": {"error_rate": 0.2, "log_volume": 2.1, "avg_latency": 0.9, "template_rarity": 0.4},
         "evidence_logs": ev(bad.iloc[9:10])},
    ]


# ------------------------------------------------------------------ loaders
def _sanitize_dataset_id(dataset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", dataset_id.strip())


def _parquet_sources(dataset_id: Optional[str] = None) -> list[str]:
    """Return Parquet file paths matching an optional dataset_id."""
    if dataset_id:
        safe_id = _sanitize_dataset_id(dataset_id)
        ds_file = cfg.PARSED_PARQUET_DIR / f"{safe_id}_clean.parquet"
        if ds_file.exists():
            return [str(ds_file)]
    if cfg.CLEAN_LOGS_PATH.exists():
        return [str(cfg.CLEAN_LOGS_PATH)]
    if cfg.PARSED_PARQUET_DIR.exists():
        files = sorted(str(p) for p in cfg.PARSED_PARQUET_DIR.glob("*.parquet"))
        if files:
            return files
    return []


def list_processed_datasets() -> list[str]:
    """List available dataset IDs from partitioned Parquet files."""
    if not cfg.PARSED_PARQUET_DIR.exists():
        return []
    return sorted(p.stem.removesuffix("_clean") for p in cfg.PARSED_PARQUET_DIR.glob("*_clean.parquet"))


def is_mock() -> bool:
    return len(_parquet_sources()) == 0


def _open_logs_relation(con: duckdb.DuckDBPyConnection, dataset_id: Optional[str] = None) -> tuple[str, list[Any]]:
    """Register or reference the log table in DuckDB without loading full logs into pandas."""
    sources = _parquet_sources(dataset_id)
    if sources:
        # DuckDB read_parquet with list of paths & union_by_name=true for schema resilience
        placeholders = ", ".join("?" for _ in sources)
        return f"read_parquet([{placeholders}], union_by_name=true)", list(sources)
    if cfg.USE_MOCK_FALLBACK:
        if "mock_logs" not in _cache:
            _cache["mock_logs"] = (0, _mock_logs())
        con.register("mock_logs_tbl", _cache["mock_logs"][1])
        return "mock_logs_tbl", []
    return "", []


def query_logs(
    *,
    q: Optional[str] = None,
    level: Optional[str] = None,
    service: Optional[str] = None,
    template_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    limit: int = 200,
    offset: int = 0,
) -> tuple[int, pd.DataFrame]:
    """Query logs via DuckDB column-pruned SQL with predicate pushdown and pagination."""
    con = duckdb.connect(database=":memory:")
    try:
        rel_sql, rel_params = _open_logs_relation(con, dataset_id=dataset_id)
        if not rel_sql:
            return 0, pd.DataFrame()

        cols_info = con.execute(f"DESCRIBE SELECT * FROM {rel_sql}", rel_params).fetchall()
        available_cols = {row[0] for row in cols_info}

        where_clauses: list[str] = []
        where_params: list[Any] = []
        if dataset_id and "dataset_id" in available_cols:
            where_clauses.append("CAST(dataset_id AS VARCHAR) = ?")
            where_params.append(dataset_id)
        if q and "raw_msg" in available_cols:
            where_clauses.append("CONTAINS(LOWER(COALESCE(CAST(raw_msg AS VARCHAR), '')), ?)")
            where_params.append(q.lower())
        if level and "level" in available_cols:
            where_clauses.append("UPPER(COALESCE(CAST(level AS VARCHAR), '')) = ?")
            where_params.append(level.upper())
        if service and "service" in available_cols:
            where_clauses.append("CAST(service AS VARCHAR) = ?")
            where_params.append(service)
        if template_id and "template_id" in available_cols:
            where_clauses.append("CAST(template_id AS VARCHAR) = ?")
            where_params.append(str(template_id))

        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        total_row = con.execute(
            f"SELECT COUNT(*) FROM {rel_sql}{where_sql}",
            rel_params + where_params,
        ).fetchone()
        total = int(total_row[0]) if total_row else 0
        if total == 0:
            return 0, pd.DataFrame()

        wanted = [
            c
            for c in ("line_id", "timestamp", "service", "host", "level", "template_id", "template", "latency", "raw_msg", "dataset_id")
            if c in available_cols
        ]
        select_cols = ", ".join(wanted) if wanted else "*"
        order_sql = " ORDER BY timestamp" if "timestamp" in available_cols else ""
        page_df = con.execute(
            f"SELECT {select_cols} FROM {rel_sql}{where_sql}{order_sql} LIMIT ? OFFSET ?",
            rel_params + where_params + [int(limit), int(offset)],
        ).df()
        if "timestamp" in page_df.columns:
            page_df["timestamp"] = pd.to_datetime(page_df["timestamp"], utc=True, errors="coerce")
        return total, page_df
    finally:
        con.close()


def query_overview_stats(
    *,
    dataset_id: Optional[str] = None,
    top_templates: int = 10,
) -> dict[str, Any]:
    """Compute overview aggregations in DuckDB without loading raw logs into pandas RAM."""
    con = duckdb.connect(database=":memory:")
    try:
        rel_sql, rel_params = _open_logs_relation(con, dataset_id=dataset_id)
        if not rel_sql:
            return {"empty": True}

        cols_info = con.execute(f"DESCRIBE SELECT * FROM {rel_sql}", rel_params).fetchall()
        available_cols = {row[0] for row in cols_info}

        where_sql = ""
        where_params: list[Any] = []
        if dataset_id and "dataset_id" in available_cols:
            where_sql = " WHERE CAST(dataset_id AS VARCHAR) = ?"
            where_params.append(dataset_id)

        summary = con.execute(
            f"SELECT COUNT(*) AS total, MIN(timestamp) AS ts_min, MAX(timestamp) AS ts_max FROM {rel_sql}{where_sql}",
            rel_params + where_params,
        ).fetchone()
        total_logs = int(summary[0]) if summary else 0
        if total_logs == 0:
            return {"empty": True}

        ts_min = pd.to_datetime(summary[1], utc=True, errors="coerce") if summary[1] is not None else None
        ts_max = pd.to_datetime(summary[2], utc=True, errors="coerce") if summary[2] is not None else None

        svc_rows = con.execute(
            f"SELECT COALESCE(CAST(service AS VARCHAR), 'unknown') AS svc, COUNT(*) AS cnt FROM {rel_sql}{where_sql} GROUP BY 1 ORDER BY cnt DESC",
            rel_params + where_params,
        ).fetchall()
        health_rows = con.execute(
            f"SELECT COALESCE(CAST(service AS VARCHAR), 'unknown') AS svc, "
            "COUNT(*) FILTER (WHERE UPPER(CAST(level AS VARCHAR)) IN ('ERROR', 'CRITICAL', 'FATAL')), "
            "COUNT(*) FILTER (WHERE UPPER(CAST(level AS VARCHAR)) IN ('WARN', 'WARNING')) "
            f"FROM {rel_sql}{where_sql} GROUP BY 1",
            rel_params + where_params,
        ).fetchall()
        lvl_rows = con.execute(
            f"SELECT COALESCE(CAST(level AS VARCHAR), 'INFO') AS lvl, COUNT(*) AS cnt FROM {rel_sql}{where_sql} GROUP BY 1 ORDER BY cnt DESC",
            rel_params + where_params,
        ).fetchall()
        tmpl_df = con.execute(
            f"SELECT CAST(template_id AS VARCHAR) AS template_id, CAST(template AS VARCHAR) AS template, COUNT(*) AS count "
            f"FROM {rel_sql}{where_sql} GROUP BY 1, 2 ORDER BY count DESC LIMIT ?",
            rel_params + where_params + [int(top_templates)],
        ).df()
        if not tmpl_df.empty:
            tmpl_df["share"] = tmpl_df["count"] / float(total_logs)

        levels = {str(r[0]): int(r[1]) for r in lvl_rows}
        error_count = sum(levels.get(k, 0) for k in ("ERROR", "CRITICAL", "FATAL"))
        return {
            "empty": False,
            "total_logs": total_logs,
            "time_range": {
                "start": ts_min.isoformat() if ts_min is not None and pd.notna(ts_min) else None,
                "end": ts_max.isoformat() if ts_max is not None and pd.notna(ts_max) else None,
            },
            "services": [(str(r[0]), int(r[1])) for r in svc_rows],
            "service_health": {str(r[0]): (int(r[1]), int(r[2])) for r in health_rows},
            "levels": levels,
            "error_count": error_count,
            "templates": to_records(tmpl_df) if not tmpl_df.empty else [],
        }
    finally:
        con.close()


def load_logs(columns: Optional[list[str]] = None) -> pd.DataFrame:
    if cfg.CLEAN_LOGS_PATH.exists():
        if columns:
            df = pd.read_parquet(cfg.CLEAN_LOGS_PATH, columns=columns)
        else:
            df = _cached(cfg.CLEAN_LOGS_PATH, pd.read_parquet)
    elif cfg.USE_MOCK_FALLBACK:
        if "mock_logs" not in _cache:
            _cache["mock_logs"] = (0, _mock_logs())
        df = _cache["mock_logs"][1]
    else:
        return pd.DataFrame()
    df = df.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return df


def load_windows(logs: Optional[pd.DataFrame] = None, dataset_id: Optional[str] = None) -> pd.DataFrame:
    if cfg.WINDOW_FEATURES_PATH.exists():
        w = _cached(cfg.WINDOW_FEATURES_PATH, pd.read_parquet).copy()
        if dataset_id and "dataset_id" in w.columns:
            w = w[w["dataset_id"].astype(str) == dataset_id]
        tcol = next((c for c in ("window_start", "timestamp") if c in w.columns), None)
        if tcol:
            w = w.rename(columns={tcol: "timestamp"})
            w["timestamp"] = pd.to_datetime(w["timestamp"], utc=True, errors="coerce")
            return w
    if logs is None:
        logs = load_logs(columns=["timestamp", "level", "template_id", "latency"])
    if logs.empty:
        return pd.DataFrame()
    df = logs.dropna(subset=["timestamp"]).copy()
    df["bucket"] = df["timestamp"].dt.floor("min")
    share = df["template_id"].map(df["template_id"].value_counts(normalize=True))
    df["rarity"] = 1.0 - share
    g = df.groupby("bucket")
    w = pd.DataFrame({
        "log_volume": g.size(),
        "error_rate": g["level"].apply(lambda s: s.isin(["ERROR", "CRITICAL", "FATAL"]).mean()),
        "warn_count": g["level"].apply(lambda s: s.isin(["WARN", "WARNING"]).sum()),
        "template_rarity": g["rarity"].mean(),
        "avg_latency": g["latency"].mean(),
    }).reset_index().rename(columns={"bucket": "timestamp"})
    return w


def load_baseline(windows: pd.DataFrame) -> dict[str, Any]:
    if cfg.BASELINE_PATH.exists():
        return json.loads(cfg.BASELINE_PATH.read_text())
    metrics = [m for m in ("log_volume", "error_rate", "warn_count", "template_rarity", "avg_latency")
               if m in windows.columns and windows[m].notna().any()]
    stats = {m: {"mean": float(windows[m].mean()), "std": float(windows[m].std() or 0.0),
                 "p95": float(windows[m].quantile(0.95))} for m in metrics}
    return {"available_metrics": metrics, "baseline": stats}


def load_anomalies(logs: Optional[pd.DataFrame] = None, dataset_id: Optional[str] = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if cfg.ANOMALIES_PATH.exists():
        data = _cached(cfg.ANOMALIES_PATH, lambda p: json.loads(p.read_text(encoding="utf-8")))
        items = data["anomalies"] if isinstance(data, dict) and "anomalies" in data else data
    elif cfg.USE_MOCK_FALLBACK:
        mock_src = logs if logs is not None else load_logs()
        if not mock_src.empty:
            items = _mock_anomalies(mock_src)
    if dataset_id:
        items = [a for a in items if (a.get("dataset_id") or a.get("dataset")) == dataset_id]
    return items


def load_aliases() -> dict[str, str]:
    if cfg.ALIASES_PATH.exists():
        data = json.loads(cfg.ALIASES_PATH.read_text())
        return data.get("services", data) if isinstance(data, dict) else DEFAULT_ALIASES
    return DEFAULT_ALIASES


def alias(value: Any, profile: str) -> Any:
    if profile == "bosch" and isinstance(value, str):
        return load_aliases().get(value, value)
    return value