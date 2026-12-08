"""Incident prediction, causal trend forecasting, and remediation agent for LogPulse (Day 2).

Extends the Day 1 parsing, feature-engineering, and anomaly-detection pipeline
with causal time-series forecasting, dependency risk propagation, heuristic
risk scoring, threshold-breach estimation, and deterministic (optionally
LLM-refined) remediation recommendations.

Key Guarantees:
- **Causal & Leakage-Free:** All rolling OLS slopes, EWMA trends, and
  accelerations for a target timestamp ``t`` use strictly observations at or
  before ``t`` within each isolated ``(dataset_id, service)`` stream.
- **No Fabricated Metrics:** Missing metrics (e.g., ``avg_latency`` outside
  OpenStack, absent resource metrics, or missing ``warning_count``) remain
  ``NaN`` / ``None`` and are never zero-filled.
- **Offline-First:** Deterministic rules run with zero external dependencies
  (``use_llm=False`` by default); optional Ollama ``qwen3:8b`` refinement falls
  back cleanly if unreachable or invalid.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence, TypedDict

import numpy as np
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, field_validator

from core.llm_usage import extract_token_usage, record_llm_usage

# Allow running directly via `python agents/prediction_agent.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)

SCHEMA_VERSION: str = "1.0"
MODEL_OR_RULE_VERSION: str = "causal_ols_ewma_rules_v1"
PREDICTION_METHOD_DETERMINISTIC: str = "deterministic_causal_ols_ewma_dependency"
PREDICTION_METHOD_LLM: str = "deterministic_plus_llm_refinement"

DEFAULT_HORIZON_MINUTES: int = 15
SUPPORTED_HORIZONS: tuple[int, ...] = (15, 30)

RISK_PATTERN_NAMES: tuple[str, ...] = (
    "increasing_latency",
    "error_spike",
    "warning_escalation",
    "resource_saturation",
    "cascading_dependency_risk",
)

CORE_TREND_METRICS: tuple[str, ...] = (
    "warning_rate",
    "error_rate",
    "avg_latency",
    "log_volume",
    "template_rarity",
)

RESOURCE_METRIC_NAMES: tuple[str, ...] = (
    "cpu_usage",
    "cpu_percent",
    "cpu_util",
    "cpu_utilization",
    "memory_usage",
    "memory_percent",
    "mem_usage",
    "mem_percent",
    "memory_utilization",
    "ram_usage",
    "disk_usage",
    "disk_percent",
    "disk_utilization",
    "io_wait",
    "queue_depth",
    "thread_pool_utilization",
    "connection_pool_utilization",
)

METRIC_UNITS: dict[str, str] = {
    "warning_rate": "fraction",
    "error_rate": "fraction",
    "avg_latency": "ms",
    "log_volume": "events/window",
    "template_rarity": "nats",
    "cpu_usage": "ratio_or_pct",
    "cpu_percent": "pct",
    "cpu_util": "ratio_or_pct",
    "cpu_utilization": "ratio_or_pct",
    "memory_usage": "ratio_or_pct",
    "memory_percent": "pct",
    "mem_usage": "ratio_or_pct",
    "mem_percent": "pct",
    "memory_utilization": "ratio_or_pct",
    "ram_usage": "ratio_or_pct",
    "disk_usage": "ratio_or_pct",
    "disk_percent": "pct",
    "disk_utilization": "ratio_or_pct",
    "io_wait": "ratio_or_pct",
    "queue_depth": "items",
    "thread_pool_utilization": "ratio_or_pct",
    "connection_pool_utilization": "ratio_or_pct",
}

DEFAULT_BREACH_THRESHOLDS: dict[str, Optional[float]] = {
    "avg_latency": 700.0,       # ms
    "error_rate": 0.25,         # fraction [0, 1]
    "warning_rate": 0.35,       # fraction [0, 1]
    "log_volume": None,         # scale-dependent across services unless configured
    "template_rarity": None,    # relative log-prob metric unless configured
    "cpu_usage": 0.90,
    "cpu_percent": 90.0,
    "cpu_util": 0.90,
    "cpu_utilization": 0.90,
    "memory_usage": 0.90,
    "memory_percent": 90.0,
    "mem_usage": 0.90,
    "mem_percent": 90.0,
    "memory_utilization": 0.90,
    "ram_usage": 0.90,
    "disk_usage": 0.90,
    "disk_percent": 90.0,
    "disk_utilization": 0.90,
    "io_wait": 0.50,
    "queue_depth": 1000.0,
    "thread_pool_utilization": 0.90,
    "connection_pool_utilization": 0.90,
}

DEFAULT_SCORING_WEIGHTS: dict[str, float] = {
    "error_signal": 0.30,
    "warning_signal": 0.14,
    "latency_signal": 0.24,
    "resource_signal": 0.20,
    "volume_rarity_signal": 0.10,
    "anomaly_signal": 0.22,
}

DEFAULT_PROPAGATION_CONFIG: dict[str, Any] = {
    "upstream_risk_threshold": 0.40,
    "upstream_anomaly_threshold": 0.55,
    "base_propagation_weight": 0.50,
    "hop_decay": 0.60,
    "max_hops": 3,
    "max_dependency_boost": 0.35,
}

DEFAULT_RECOVERY_ESTIMATES_MIN: dict[str, float] = {
    "resource_saturation": 10.0,
    "increasing_latency": 12.0,
    "warning_escalation": 12.0,
    "error_spike": 15.0,
    "cascading_dependency_risk": 20.0,
    "default_medium": 10.0,
    "default_high": 20.0,
}

# Small relative/absolute slope deadbands to distinguish genuine trends from flat noise.
SLOPE_DEADBAND: dict[str, float] = {
    "warning_rate": 0.002,     # 0.2% per min
    "error_rate": 0.002,       # 0.2% per min
    "avg_latency": 1.5,        # 1.5 ms per min
    "log_volume": 0.25,        # 0.25 events/window per min
    "template_rarity": 0.01,   # 0.01 nats per min
}


def _json_safe(val: Any) -> Any:
    """Convert numpy/pandas scalars and NaNs into RFC-8259 JSON-safe Python values."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val.isoformat()
    if pd.isna(val):
        return None
    return val


def _load_tabular_features(source: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Load window features from a DataFrame, Parquet file, or JSON file."""
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Features file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            rows = raw.get("rows") or raw.get("window_features") or raw.get("data") or []
        elif isinstance(raw, list):
            rows = raw
        else:
            raise ValueError(f"Unsupported JSON features structure in {path}")
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported features file format '{path.suffix}'. Expected .parquet or .json.")


def _load_anomalies_input(
    anomalies: Optional[Sequence[Mapping[str, Any]] | Mapping[str, Any] | pd.DataFrame | str | Path],
) -> list[dict[str, Any]]:
    """Normalize optional anomaly detections from list, dict report, DataFrame, JSON, or Parquet."""
    if anomalies is None:
        return []
    if isinstance(anomalies, (str, Path)):
        path = Path(anomalies)
        if not path.exists():
            logger.warning("Anomalies file not found (%s); continuing without prior anomalies.", path)
            return []
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path).to_dict(orient="records")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return [dict(item) for item in raw.get("anomalies", [])]
        if isinstance(raw, list):
            return [dict(item) for item in raw]
        raise ValueError(f"Unsupported anomalies JSON structure in {path}")
    if isinstance(anomalies, pd.DataFrame):
        return anomalies.to_dict(orient="records")
    if isinstance(anomalies, Mapping):
        return [dict(item) for item in anomalies.get("anomalies", [])]
    return [dict(item) for item in anomalies]


def _normalize_window_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, normalize, and chronologically sort window features without fabricating NaNs."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        return df.copy()

    work = df.copy()
    if "window_start" not in work.columns:
        if "timestamp" in work.columns:
            work["window_start"] = work["timestamp"]
        else:
            raise ValueError("window_features_df must contain 'window_start' (or 'timestamp').")

    work["window_start"] = pd.to_datetime(work["window_start"], utc=True, errors="coerce")
    invalid_ts = work["window_start"].isna()
    if invalid_ts.any():
        logger.warning("Dropping %d window row(s) with unparseable timestamps.", int(invalid_ts.sum()))
        work = work.loc[~invalid_ts].copy()

    if "dataset_id" not in work.columns:
        work["dataset_id"] = "default"
    work["dataset_id"] = (
        work["dataset_id"].astype("string").str.strip().replace({"": "default", "nan": "default"}).fillna("default")
    )

    if "service" not in work.columns:
        work["service"] = "unknown"
    work["service"] = (
        work["service"].astype("string").str.strip().replace({"": "unknown", "nan": "unknown"}).fillna("unknown")
    )

    # Derive warning_rate only when warning_count is genuinely non-null and log_volume > 0.
    if "warning_rate" not in work.columns and "warning_count" in work.columns and "log_volume" in work.columns:
        wc = pd.to_numeric(work["warning_count"], errors="coerce").astype("float64")
        lv = pd.to_numeric(work["log_volume"], errors="coerce").astype("float64")
        valid_wr = wc.notna() & lv.notna() & (lv > 0.0)
        wr = pd.Series(np.nan, index=work.index, dtype="float64")
        wr.loc[valid_wr] = np.clip(wc.loc[valid_wr] / lv.loc[valid_wr], 0.0, 1.0)
        work["warning_rate"] = wr

    # Coerce known metric columns to float64 safely without zero-imputation.
    candidate_numeric = set(CORE_TREND_METRICS) | set(RESOURCE_METRIC_NAMES) | {
        "error_count",
        "warning_count",
        "unique_templates",
        "max_latency",
        "p95_latency",
    }
    for col in candidate_numeric:
        if col in work.columns:
            s = pd.to_numeric(work[col], errors="coerce").astype("float64")
            work[col] = s.replace([np.inf, -np.inf], np.nan)

    work = work.sort_values(
        ["dataset_id", "service", "window_start"],
        kind="mergesort",
    ).reset_index(drop=True)
    return work


# ---------------------------------------------------------------------------
# Phase 1.2 & 1.3: Causal Rolling OLS & EWMA Trend / Acceleration
# ---------------------------------------------------------------------------


def calculate_causal_ols_slope(
    timestamps: Sequence[pd.Timestamp] | pd.Series,
    values: Sequence[float] | pd.Series,
    *,
    target_time: Optional[pd.Timestamp] = None,
    lookback_minutes: Optional[float] = 60.0,
    min_observations: int = 3,
    slope_deadband: float = 1e-4,
    metric_name: str = "metric",
) -> dict[str, Any]:
    """Compute causal ordinary least-squares slope strictly over ``t <= target_time``.

    Slope units are strictly ``<metric_unit> / minute``, computed against elapsed
    minutes ``x = (t - t_0) / 60s``.
    """
    ts_series = pd.to_datetime(pd.Series(timestamps), utc=True, errors="coerce")
    val_series = pd.to_numeric(pd.Series(values), errors="coerce").astype("float64")

    valid_mask = ts_series.notna() & val_series.notna() & np.isfinite(val_series)
    if target_time is not None:
        t_ref = pd.Timestamp(target_time)
        if t_ref.tzinfo is None:
            t_ref = t_ref.tz_localize("UTC")
        valid_mask &= ts_series <= t_ref
        if lookback_minutes is not None and lookback_minutes > 0:
            t_min = t_ref - pd.Timedelta(minutes=float(lookback_minutes))
            valid_mask &= ts_series >= t_min

    ts_valid = ts_series.loc[valid_mask]
    y_valid = val_series.loc[valid_mask]

    if len(y_valid) == 0:
        return {
            "status": "insufficient_observations",
            "n_obs": 0,
            "slope": None,
            "slope_unit": f"{METRIC_UNITS.get(metric_name, 'unit')}/min",
            "r_squared": None,
            "trend": "insufficient_history",
            "current_value": None,
            "mean_value": None,
        }

    # Ensure strictly chronological order without assuming caller pre-sorted.
    order = np.argsort(ts_valid.astype("int64").to_numpy())
    ts_sorted = ts_valid.iloc[order]
    y_arr = y_valid.iloc[order].to_numpy(dtype="float64")
    curr_val = float(y_arr[-1])
    mean_y = float(np.mean(y_arr))

    if len(y_arr) < min_observations:
        return {
            "status": "insufficient_observations",
            "n_obs": int(len(y_arr)),
            "slope": None,
            "slope_unit": f"{METRIC_UNITS.get(metric_name, 'unit')}/min",
            "r_squared": None,
            "trend": "insufficient_history",
            "current_value": round(curr_val, 6),
            "mean_value": round(mean_y, 6),
        }

    ts_ns = ts_sorted.astype("int64").to_numpy(dtype="float64")
    x_min = (ts_ns - ts_ns[0]) / 60_000_000_000.0
    x_centered = x_min - np.mean(x_min)
    ss_xx = float(np.sum(x_centered ** 2))
    if ss_xx <= 1e-12:
        return {
            "status": "degenerate_time_axis",
            "n_obs": int(len(y_arr)),
            "slope": None,
            "slope_unit": f"{METRIC_UNITS.get(metric_name, 'unit')}/min",
            "r_squared": None,
            "trend": "insufficient_history",
            "current_value": round(curr_val, 6),
            "mean_value": round(mean_y, 6),
        }

    y_centered = y_arr - mean_y
    ss_yy = float(np.sum(y_centered ** 2))
    if ss_yy <= 1e-15:
        return {
            "status": "evaluated",
            "n_obs": int(len(y_arr)),
            "slope": 0.0,
            "slope_unit": f"{METRIC_UNITS.get(metric_name, 'unit')}/min",
            "r_squared": 1.0,
            "trend": "stable",
            "current_value": round(curr_val, 6),
            "mean_value": round(mean_y, 6),
        }

    slope = float(np.sum(x_centered * y_centered) / ss_xx)
    y_pred = mean_y + slope * x_centered
    ss_res = float(np.sum((y_arr - y_pred) ** 2))
    r_squared = max(0.0, min(1.0, 1.0 - (ss_res / ss_yy)))

    if slope > slope_deadband:
        trend = "increasing"
    elif slope < -slope_deadband:
        trend = "decreasing"
    else:
        slope = 0.0 if abs(slope) <= 1e-12 else slope
        trend = "stable"

    return {
        "status": "evaluated",
        "n_obs": int(len(y_arr)),
        "slope": round(slope, 6),
        "slope_unit": f"{METRIC_UNITS.get(metric_name, 'unit')}/min",
        "r_squared": round(r_squared, 4),
        "trend": trend,
        "current_value": round(curr_val, 6),
        "mean_value": round(mean_y, 6),
    }


def calculate_causal_ewma_and_acceleration(
    timestamps: Sequence[pd.Timestamp] | pd.Series,
    values: Sequence[float] | pd.Series,
    *,
    target_time: Optional[pd.Timestamp] = None,
    alpha: float = 0.35,
    slow_alpha: float = 0.15,
    velocity_deadband: float = 1e-4,
    accel_deadband: float = 1e-4,
) -> dict[str, Any]:
    """Compute causal fast/slow EWMA, velocity, and second-order acceleration.

    Strictly processes observations at or before ``target_time`` in chronological
    order, skipping missing/non-finite observations without zero-filling.
    """
    if not (0.0 < alpha <= 1.0) or not (0.0 < slow_alpha <= 1.0):
        raise ValueError("EWMA alphas must lie in (0.0, 1.0].")

    ts_series = pd.to_datetime(pd.Series(timestamps), utc=True, errors="coerce")
    val_series = pd.to_numeric(pd.Series(values), errors="coerce").astype("float64")
    valid_mask = ts_series.notna() & val_series.notna() & np.isfinite(val_series)

    if target_time is not None:
        t_ref = pd.Timestamp(target_time)
        if t_ref.tzinfo is None:
            t_ref = t_ref.tz_localize("UTC")
        valid_mask &= ts_series <= t_ref

    ts_valid = ts_series.loc[valid_mask]
    y_valid = val_series.loc[valid_mask]

    if len(y_valid) == 0:
        return {
            "status": "insufficient_observations",
            "n_obs": 0,
            "ewma": None,
            "ewma_slow": None,
            "velocity": None,
            "acceleration": None,
            "trend_state": "insufficient_history",
            "accelerating_deterioration": False,
        }

    order = np.argsort(ts_valid.astype("int64").to_numpy())
    ts_sorted = ts_valid.iloc[order].astype("int64").to_numpy(dtype="float64")
    y_arr = y_valid.iloc[order].to_numpy(dtype="float64")

    ewma_fast = np.empty(len(y_arr), dtype="float64")
    ewma_slow = np.empty(len(y_arr), dtype="float64")
    ewma_fast[0] = y_arr[0]
    ewma_slow[0] = y_arr[0]
    for i in range(1, len(y_arr)):
        ewma_fast[i] = alpha * y_arr[i] + (1.0 - alpha) * ewma_fast[i - 1]
        ewma_slow[i] = slow_alpha * y_arr[i] + (1.0 - slow_alpha) * ewma_slow[i - 1]

    if len(y_arr) < 2:
        return {
            "status": "insufficient_observations",
            "n_obs": 1,
            "ewma": round(float(ewma_fast[-1]), 6),
            "ewma_slow": round(float(ewma_slow[-1]), 6),
            "velocity": None,
            "acceleration": None,
            "trend_state": "insufficient_history",
            "accelerating_deterioration": False,
        }

    dt_last = max((ts_sorted[-1] - ts_sorted[-2]) / 60_000_000_000.0, 1.0)
    vel_last = float((ewma_fast[-1] - ewma_fast[-2]) / dt_last)

    if len(y_arr) < 3:
        if vel_last > velocity_deadband:
            state = "increasing"
        elif vel_last < -velocity_deadband:
            state = "decreasing"
        else:
            state = "stable"
        return {
            "status": "evaluated",
            "n_obs": 2,
            "ewma": round(float(ewma_fast[-1]), 6),
            "ewma_slow": round(float(ewma_slow[-1]), 6),
            "velocity": round(vel_last, 6),
            "acceleration": None,
            "trend_state": state,
            "accelerating_deterioration": False,
        }

    dt_prev = max((ts_sorted[-2] - ts_sorted[-3]) / 60_000_000_000.0, 1.0)
    vel_prev = float((ewma_fast[-2] - ewma_fast[-3]) / dt_prev)
    dt_mid = max(0.5 * (dt_last + dt_prev), 1.0)
    accel = float((vel_last - vel_prev) / dt_mid)
    spread = float(ewma_fast[-1] - ewma_slow[-1])

    is_accel_det = bool(
        vel_last > velocity_deadband
        and accel > accel_deadband
        and spread > 0.0
    )

    if is_accel_det:
        state = "accelerating_deterioration"
    elif vel_last > velocity_deadband:
        state = "increasing"
    elif vel_last < -velocity_deadband:
        state = "decreasing"
    else:
        state = "stable"

    return {
        "status": "evaluated",
        "n_obs": int(len(y_arr)),
        "ewma": round(float(ewma_fast[-1]), 6),
        "ewma_slow": round(float(ewma_slow[-1]), 6),
        "velocity": round(vel_last, 6),
        "acceleration": round(accel, 6),
        "trend_state": state,
        "accelerating_deterioration": is_accel_det,
    }


def _detect_available_resource_metrics(df_service: pd.DataFrame) -> list[str]:
    """Return resource metric columns that genuinely exist and have finite values."""
    present: list[str] = []
    for col in RESOURCE_METRIC_NAMES:
        if col in df_service.columns:
            vals = pd.to_numeric(df_service[col], errors="coerce")
            if vals.notna().any() and np.isfinite(vals.dropna()).any():
                present.append(col)
    return present


def _effective_threshold(metric: str, values: pd.Series, thresholds: Mapping[str, Optional[float]]) -> Optional[float]:
    """Resolve breach threshold, scaling [0, 1] vs [0, 100] safely for resource ratios."""
    if metric not in thresholds:
        return None
    base = thresholds[metric]
    if base is None:
        return None
    if metric in RESOURCE_METRIC_NAMES:
        finite = pd.to_numeric(values, errors="coerce").dropna()
        if not finite.empty:
            vmax = float(finite.max())
            if base > 1.0 and vmax <= 1.05:
                return base / 100.0
            if base <= 1.0 and vmax > 1.5:
                return base * 100.0
    return float(base)


# ---------------------------------------------------------------------------
# Phase 2.3: Time-to-Breach Estimation
# ---------------------------------------------------------------------------


def estimate_time_to_breach(
    current_value: Optional[float],
    slope_per_min: Optional[float],
    breach_threshold: Optional[float],
    *,
    trend: str = "unknown",
    n_obs: int = 0,
    min_observations: int = 3,
    min_positive_slope: float = 1e-6,
    max_reliable_minutes: float = 1440.0,
) -> Optional[float]:
    """Estimate minutes until ``current_value`` reaches ``breach_threshold`` linearly.

    Returns ``None`` when threshold is missing, observations are insufficient,
    trend is stable/non-increasing, slope <= 0, or estimate exceeds reliability bounds.
    """
    if (
        current_value is None
        or slope_per_min is None
        or breach_threshold is None
        or not math.isfinite(current_value)
        or not math.isfinite(slope_per_min)
        or not math.isfinite(breach_threshold)
    ):
        return None
    if n_obs < min_observations:
        return None
    if trend in ("stable", "decreasing", "insufficient_history"):
        return None
    if slope_per_min <= min_positive_slope:
        return None
    if current_value >= breach_threshold:
        return 0.0

    ttb = (breach_threshold - current_value) / slope_per_min
    if not math.isfinite(ttb) or ttb < 0.0 or ttb > max_reliable_minutes:
        return None
    return round(float(ttb), 2)


# ---------------------------------------------------------------------------
# Phase 1.4 & Phase 2: Service Trend Analysis, Pattern Classification, Scoring
# ---------------------------------------------------------------------------


def _normalize_anomaly_lookup(
    anomalies_list: list[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Group and sanitize anomaly records per ``(dataset_id, service)`` for causal lookup."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for item in anomalies_list:
        ds = str(item.get("dataset_id") or "default").strip() or "default"
        svc = str(item.get("service") or "unknown").strip() or "unknown"
        try:
            score = float(item.get("anomaly_score") if item.get("anomaly_score") is not None else 0.0)
        except (TypeError, ValueError):
            score = 0.0
        if not math.isfinite(score):
            score = 0.0
        sev = str(item.get("severity_tag") or "LOW").upper()
        ts_raw = item.get("window_start") or item.get("timestamp")
        ts = pd.to_datetime(ts_raw, utc=True, errors="coerce")
        z_scores = item.get("z_scores") or {}
        if not isinstance(z_scores, dict):
            z_scores = {}

        grouped.setdefault((ds, svc), []).append(
            {
                "incident_id": item.get("incident_id"),
                "anomaly_score": round(score, 4),
                "severity_tag": sev,
                "timestamp": ts,
                "detection_type": item.get("detection_type"),
                "trigger_reason": item.get("trigger_reason"),
                "z_scores": z_scores,
                "statistical_trigger_features": list(item.get("statistical_trigger_features") or []),
            }
        )
    return grouped


def _select_causal_anomaly(
    records: Sequence[Mapping[str, Any]],
    target_time: pd.Timestamp,
    *,
    half_life_minutes: float = 120.0,
    max_age_minutes: float = 1440.0,
) -> Optional[dict[str, Any]]:
    """Select the strongest recent anomaly at or before ``target_time`` (no future leakage).

    Applies exponential recency decay so stale historical anomalies (>24h old)
    cannot falsely inflate current risk predictions.
    """
    sev_mult = {"LOW": 1.0, "MEDIUM": 1.05, "HIGH": 1.12, "CRITICAL": 1.20}
    causal_items: list[dict[str, Any]] = []
    for item in records:
        ts = item.get("timestamp")
        age_min = 0.0
        if ts is not None and pd.notna(ts):
            ts_utc = pd.Timestamp(ts)
            if ts_utc > target_time:
                continue
            age_min = max(0.0, float((target_time - ts_utc).total_seconds() / 60.0))
            if age_min > max_age_minutes:
                continue
        recency_w = math.exp(-age_min * math.log(2.0) / max(half_life_minutes, 1.0))
        entry = dict(item)
        entry["age_minutes"] = round(age_min, 2)
        entry["recency_weight"] = round(recency_w, 4)
        base = float(entry.get("anomaly_score") or 0.0) * sev_mult.get(
            str(entry.get("severity_tag", "LOW")).upper(), 1.0
        )
        entry["_effective_rank"] = base * recency_w
        causal_items.append(entry)
    if not causal_items:
        return None

    best = max(causal_items, key=lambda c: float(c.get("_effective_rank") or 0.0))
    best.pop("_effective_rank", None)
    best["count"] = len(causal_items)
    return best


def _compute_metric_signal(
    current: Optional[float],
    slope: Optional[float],
    ewma_info: Mapping[str, Any],
    threshold: Optional[float],
    *,
    nominal_scale: float,
    nominal_slope: float,
    horizon_minutes: int,
    ttb_min: Optional[float],
) -> float:
    """Compute a single bounded [0.0, 1.0] risk sub-signal for one metric without double counting."""
    if current is None or not math.isfinite(current):
        return 0.0

    # Level component relative to breach threshold (or nominal scale).
    if threshold is not None and threshold > 0:
        level_score = min(1.0, max(0.0, current / threshold))
    else:
        level_score = min(1.0, max(0.0, current / max(nominal_scale, 1e-6)))

    # Trend + projected horizon component.
    trend_score = 0.0
    if slope is not None and math.isfinite(slope) and slope > 0:
        slope_norm = min(1.0, slope / max(nominal_slope, 1e-6))
        projected_score = 0.0
        if threshold is not None and threshold > 0:
            projected = current + slope * float(horizon_minutes)
            projected_score = min(1.0, max(0.0, projected / threshold))
        trend_score = max(0.65 * slope_norm, projected_score)

    accel_bonus = 0.15 if ewma_info.get("accelerating_deterioration") else 0.0
    ttb_bonus = 0.0
    if ttb_min is not None and horizon_minutes > 0:
        if ttb_min <= horizon_minutes:
            ttb_bonus = 0.20 * (1.0 - (ttb_min / max(float(horizon_minutes), 1.0)) * 0.5)
        elif ttb_min <= horizon_minutes * 2:
            ttb_bonus = 0.08

    # Use max(level, trend) rather than summing both so level & slope don't double-count.
    base = max(level_score, trend_score)
    return round(min(1.0, base + accel_bonus + ttb_bonus), 4)


def _analyze_single_service(
    ds_id: str,
    service: str,
    grp: pd.DataFrame,
    anomaly_ctx: Optional[dict[str, Any]],
    *,
    horizon_minutes: int,
    lookback_minutes: float,
    min_observations: int,
    ewma_alpha: float,
    ewma_slow_alpha: float,
    thresholds: Mapping[str, Optional[float]],
    scoring_weights: Mapping[str, float],
) -> dict[str, Any]:
    """Run causal OLS, EWMA, pattern detection, TTB, and intrinsic risk scoring for one service."""
    target_time = pd.Timestamp(grp["window_start"].iloc[-1])
    timestamps = grp["window_start"]

    available_resources = _detect_available_resource_metrics(grp)
    metrics_to_analyze = list(CORE_TREND_METRICS) + available_resources

    metric_details: dict[str, dict[str, Any]] = {}
    evidence_metrics: dict[str, Any] = {
        "window_timestamp": target_time.isoformat(),
        "observation_count": int(len(grp)),
        "horizon_minutes": int(horizon_minutes),
        "metrics": {},
    }
    ttb_candidates: list[tuple[float, str]] = []

    for metric in metrics_to_analyze:
        if metric not in grp.columns:
            continue
        series = grp[metric]
        finite_cnt = int(pd.to_numeric(series, errors="coerce").dropna().shape[0])
        if finite_cnt == 0:
            continue

        deadband = SLOPE_DEADBAND.get(metric, 1e-3)
        # Scale velocity/accel deadband cleanly with metric magnitude
        vel_deadband = deadband * 0.5
        acc_deadband = deadband * 0.15

        ols = calculate_causal_ols_slope(
            timestamps,
            series,
            target_time=target_time,
            lookback_minutes=lookback_minutes,
            min_observations=min_observations,
            slope_deadband=deadband,
            metric_name=metric,
        )
        ewma = calculate_causal_ewma_and_acceleration(
            timestamps,
            series,
            target_time=target_time,
            alpha=ewma_alpha,
            slow_alpha=ewma_slow_alpha,
            velocity_deadband=vel_deadband,
            accel_deadband=acc_deadband,
        )
        thresh = _effective_threshold(metric, series, thresholds)
        ttb = estimate_time_to_breach(
            ols["current_value"],
            ols["slope"],
            thresh,
            trend=ols["trend"],
            n_obs=ols["n_obs"],
            min_observations=min_observations,
        )
        if ttb is not None:
            ttb_candidates.append((ttb, metric))

        detail = {
            "current": ols["current_value"],
            "mean_trailing": ols["mean_value"],
            "n_obs": ols["n_obs"],
            "ols_slope": ols["slope"],
            "slope_unit": ols["slope_unit"],
            "r_squared": ols["r_squared"],
            "ols_trend": ols["trend"],
            "ewma": ewma["ewma"],
            "ewma_slow": ewma["ewma_slow"],
            "ewma_velocity": ewma["velocity"],
            "ewma_acceleration": ewma["acceleration"],
            "ewma_trend_state": ewma["trend_state"],
            "accelerating_deterioration": ewma["accelerating_deterioration"],
            "breach_threshold": thresh,
            "time_to_breach_min": ttb,
            "unit": METRIC_UNITS.get(metric, "unit"),
        }
        metric_details[metric] = detail
        evidence_metrics["metrics"][metric] = detail

    # --- Risk Pattern Classification (deterministic) ---
    patterns: list[str] = []

    lat_d = metric_details.get("avg_latency")
    if lat_d is not None:
        lat_curr = lat_d["current"] or 0.0
        lat_mean = lat_d["mean_trailing"] or lat_curr
        lat_slope = lat_d["ols_slope"]
        lat_ttb = lat_d["time_to_breach_min"]
        lat_thresh = lat_d["breach_threshold"] or 700.0
        if (
            (lat_slope is not None and lat_slope >= 3.0 and (lat_curr >= 0.35 * lat_thresh or lat_d["accelerating_deterioration"] or (lat_ttb is not None and lat_ttb <= horizon_minutes * 2)))
            or (lat_d["ewma_trend_state"] in ("increasing", "accelerating_deterioration") and lat_curr >= max(250.0, 1.2 * lat_mean))
            or lat_curr >= lat_thresh
        ):
            patterns.append("increasing_latency")

    err_d = metric_details.get("error_rate")
    err_anom_trigger = bool(
        anomaly_ctx
        and (
            "error_rate" in anomaly_ctx.get("statistical_trigger_features", [])
            or float((anomaly_ctx.get("z_scores") or {}).get("error_rate", 0.0)) >= 3.0
        )
    )
    if err_d is not None:
        err_curr = err_d["current"] or 0.0
        err_slope = err_d["ols_slope"]
        if (
            err_curr >= 0.15
            or (err_slope is not None and err_slope >= 0.005 and err_curr >= 0.04)
            or (err_d["accelerating_deterioration"] and err_curr >= 0.05)
            or (err_anom_trigger and err_curr >= 0.05)
        ):
            patterns.append("error_spike")

    warn_d = metric_details.get("warning_rate")
    if warn_d is not None:
        warn_curr = warn_d["current"] or 0.0
        warn_slope = warn_d["ols_slope"]
        if (
            (warn_slope is not None and warn_slope >= 0.005 and warn_curr >= 0.05)
            or (warn_d["accelerating_deterioration"] and warn_curr >= 0.05)
            or (warn_curr >= 0.20 and warn_d["ewma_trend_state"] in ("increasing", "accelerating_deterioration"))
        ):
            patterns.append("warning_escalation")

    res_signals: list[float] = []
    for res_col in available_resources:
        rd = metric_details.get(res_col)
        if rd is None or rd["current"] is None:
            continue
        thresh = rd["breach_threshold"] or (90.0 if rd["current"] > 1.5 else 0.90)
        ratio = rd["current"] / max(thresh, 1e-6)
        slope = rd["ols_slope"] or 0.0
        if (
            ratio >= 0.85
            or (ratio >= 0.65 and rd["ewma_trend_state"] in ("increasing", "accelerating_deterioration") and slope > 0)
            or (rd["time_to_breach_min"] is not None and rd["time_to_breach_min"] <= horizon_minutes * 2)
        ):
            if "resource_saturation" not in patterns:
                patterns.append("resource_saturation")
        res_sig = _compute_metric_signal(
            rd["current"],
            rd["ols_slope"],
            rd,
            thresh,
            nominal_scale=thresh,
            nominal_slope=thresh * 0.03,
            horizon_minutes=horizon_minutes,
            ttb_min=rd["time_to_breach_min"],
        )
        res_signals.append(res_sig)

    # --- Sub-signals for Risk Score ---
    err_sig = (
        _compute_metric_signal(
            err_d["current"],
            err_d["ols_slope"],
            err_d,
            err_d["breach_threshold"],
            nominal_scale=0.25,
            nominal_slope=0.02,
            horizon_minutes=horizon_minutes,
            ttb_min=err_d["time_to_breach_min"],
        )
        if err_d is not None
        else 0.0
    )

    warn_sig = (
        _compute_metric_signal(
            warn_d["current"],
            warn_d["ols_slope"],
            warn_d,
            warn_d["breach_threshold"],
            nominal_scale=0.35,
            nominal_slope=0.02,
            horizon_minutes=horizon_minutes,
            ttb_min=warn_d["time_to_breach_min"],
        )
        if warn_d is not None
        else 0.0
    )

    lat_sig = (
        _compute_metric_signal(
            lat_d["current"],
            lat_d["ols_slope"],
            lat_d,
            lat_d["breach_threshold"],
            nominal_scale=700.0,
            nominal_slope=25.0,
            horizon_minutes=horizon_minutes,
            ttb_min=lat_d["time_to_breach_min"],
        )
        if lat_d is not None
        else 0.0
    )

    res_sig_max = max(res_signals) if res_signals else 0.0

    # Volume & rarity provide gentle supporting context (capped so traffic bursts alone never trigger HIGH)
    vol_d = metric_details.get("log_volume")
    rar_d = metric_details.get("template_rarity")
    vol_sig = 0.0
    if vol_d is not None and vol_d["ols_slope"] is not None and vol_d["ols_slope"] > 0 and vol_d["mean_trailing"]:
        rel_slope = vol_d["ols_slope"] / max(abs(vol_d["mean_trailing"]), 1.0)
        vol_sig = min(0.7, max(0.0, rel_slope * 3.0))
        if vol_d["accelerating_deterioration"]:
            vol_sig = min(0.85, vol_sig + 0.15)
    rar_sig = 0.0
    if rar_d is not None and rar_d["ols_slope"] is not None and rar_d["ols_slope"] > 0:
        rar_sig = min(0.8, max(0.0, rar_d["ols_slope"] / 0.15))
    vol_rarity_sig = round(min(1.0, max(vol_sig, rar_sig)), 4)

    anom_sig = 0.0
    if anomaly_ctx is not None:
        raw_anom_score = float(anomaly_ctx.get("anomaly_score") or 0.0)
        sev_bonus = {"LOW": 0.0, "MEDIUM": 0.05, "HIGH": 0.12, "CRITICAL": 0.20}.get(
            str(anomaly_ctx.get("severity_tag", "LOW")).upper(), 0.0
        )
        recency_w = float(anomaly_ctx.get("recency_weight", 1.0))
        anom_sig = round(min(1.0, max(0.0, (raw_anom_score + sev_bonus) * recency_w)), 4)
        evidence_metrics["anomaly_context"] = {
            "incident_id": anomaly_ctx.get("incident_id"),
            "anomaly_score": anomaly_ctx.get("anomaly_score"),
            "severity_tag": anomaly_ctx.get("severity_tag"),
            "detection_type": anomaly_ctx.get("detection_type"),
            "window_anomaly_count": anomaly_ctx.get("count"),
            "timestamp": _json_safe(anomaly_ctx.get("timestamp")),
            "age_minutes": anomaly_ctx.get("age_minutes"),
            "recency_weight": anomaly_ctx.get("recency_weight"),
        }

    # Combine available weighted average + dominant primary risk signal (excluding volume-only)
    weighted_terms: list[tuple[str, float, float]] = []
    if err_d is not None:
        weighted_terms.append(("error_signal", err_sig, float(scoring_weights.get("error_signal", 0.30))))
    if warn_d is not None:
        weighted_terms.append(("warning_signal", warn_sig, float(scoring_weights.get("warning_signal", 0.14))))
    if lat_d is not None:
        weighted_terms.append(("latency_signal", lat_sig, float(scoring_weights.get("latency_signal", 0.24))))
    if available_resources:
        weighted_terms.append(("resource_signal", res_sig_max, float(scoring_weights.get("resource_signal", 0.20))))
    weighted_terms.append(("volume_rarity_signal", vol_rarity_sig, float(scoring_weights.get("volume_rarity_signal", 0.10))))
    if anomaly_ctx is not None:
        weighted_terms.append(("anomaly_signal", anom_sig, float(scoring_weights.get("anomaly_signal", 0.22))))

    weight_sum = sum(w for _, _, w in weighted_terms)
    weighted_avg = (sum(s * w for _, s, w in weighted_terms) / weight_sum) if weight_sum > 0 else 0.0

    # Primary failure-oriented signal (do not let volume/rarity alone push score to HIGH)
    primary_candidates = [err_sig, lat_sig, res_sig_max, anom_sig, 0.85 * warn_sig]
    max_primary = max(primary_candidates)

    # Blend peak deterioration with multi-signal corroboration
    intrinsic_risk = min(1.0, max(0.0, 0.68 * max_primary + 0.32 * weighted_avg))
    if not patterns and anomaly_ctx is None:
        # Cap purely background noise when no risk pattern or anomaly is active
        intrinsic_risk = min(intrinsic_risk, 0.35)

    min_ttb: Optional[float] = None
    ttb_driver: Optional[str] = None
    if ttb_candidates:
        ttb_candidates.sort(key=lambda pair: pair[0])
        min_ttb, ttb_driver = ttb_candidates[0]
        evidence_metrics["time_to_breach_driver"] = ttb_driver

    evidence_metrics["sub_signals"] = {
        "error_signal": err_sig,
        "warning_signal": warn_sig,
        "latency_signal": lat_sig,
        "resource_signal": res_sig_max,
        "volume_rarity_signal": vol_rarity_sig,
        "anomaly_signal": anom_sig,
        "intrinsic_risk": round(intrinsic_risk, 4),
    }

    return {
        "dataset_id": ds_id,
        "service": service,
        "prediction_timestamp": target_time.isoformat(),
        "horizon_minutes": int(horizon_minutes),
        "intrinsic_risk": round(float(intrinsic_risk), 4),
        "risk_score": round(float(intrinsic_risk), 4),
        "risk_patterns": patterns,
        "time_to_breach_min": min_ttb,
        "ttb_driver": ttb_driver,
        "evidence_metrics": evidence_metrics,
        "metric_details": metric_details,
        "anomaly_ctx": anomaly_ctx,
        "dependency_contributions": [],
    }


# ---------------------------------------------------------------------------
# Phase 1.5: Dependency Graph Parsing & Cycle-Safe Risk Propagation
# ---------------------------------------------------------------------------


def parse_dependency_graph(
    correlations: Optional[Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path],
) -> list[dict[str, Any]]:
    """Parse ``correlations.json`` (or dict/list) into normalized directed edges.

    Each normalized edge dict has:
    ``dataset_id`` (optional scope or ``"*"``), ``upstream``, ``downstream``,
    ``weight`` in ``[0.0, 1.0]``, and ``relationship``.
    """
    if correlations is None:
        return []

    raw: Any = correlations
    if isinstance(correlations, (str, Path)):
        path = Path(correlations)
        if not path.exists():
            logger.warning("Correlations file not found (%s); continuing without dependency graph.", path)
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))

    edges: list[dict[str, Any]] = []

    def _add_edge(
        upstream: Any,
        downstream: Any,
        *,
        weight: Any = 0.5,
        relationship: Any = "depends_on",
        dataset_id: Any = "*",
        bidirectional: bool = False,
    ) -> None:
        u = str(upstream or "").strip()
        v = str(downstream or "").strip()
        if not u or not v or u == v:
            return
        try:
            w = float(weight if weight is not None else 0.5)
        except (TypeError, ValueError):
            w = 0.5
        w = max(0.0, min(1.0, abs(w)))
        ds = str(dataset_id or "*").strip() or "*"
        rel = str(relationship or "depends_on").strip() or "depends_on"
        edges.append({"dataset_id": ds, "upstream": u, "downstream": v, "weight": w, "relationship": rel})
        if bidirectional:
            edges.append({"dataset_id": ds, "upstream": v, "downstream": u, "weight": w, "relationship": rel})

    if isinstance(raw, list):
        edge_list = raw
    elif isinstance(raw, Mapping):
        if any(k in raw for k in ("edges", "dependencies", "correlations", "links")):
            edge_list = (
                raw.get("edges")
                or raw.get("dependencies")
                or raw.get("correlations")
                or raw.get("links")
                or []
            )
        else:
            # Adjacency mapping: {service: [downstream...]} or {service: {"downstream": [...], "upstream": [...]}}
            edge_list = []
            for svc, target in raw.items():
                if isinstance(target, list):
                    for dst in target:
                        if isinstance(dst, Mapping):
                            _add_edge(
                                svc,
                                dst.get("service") or dst.get("target") or dst.get("downstream"),
                                weight=dst.get("weight", dst.get("correlation", 0.5)),
                                relationship=dst.get("relationship", "depends_on"),
                                dataset_id=dst.get("dataset_id", "*"),
                            )
                        else:
                            _add_edge(svc, dst)
                elif isinstance(target, Mapping):
                    for dst in target.get("downstream", []):
                        _add_edge(svc, dst, weight=target.get("weight", 0.5))
                    for src in target.get("upstream", []):
                        _add_edge(src, svc, weight=target.get("weight", 0.5))
    else:
        raise ValueError(f"Unsupported correlations format: {type(raw).__name__}")

    for item in edge_list:
        if not isinstance(item, Mapping):
            continue
        ds = item.get("dataset_id", "*")
        rel = item.get("relationship") or item.get("type") or "depends_on"
        weight = item.get("weight", item.get("strength", item.get("correlation", 0.5)))
        bidir = bool(item.get("bidirectional", False)) or str(item.get("direction", "")).lower() == "bidirectional"

        if "upstream" in item or "downstream" in item:
            up = item.get("upstream")
            dn = item.get("downstream")
        elif "source" in item or "target" in item:
            up = item.get("source")
            dn = item.get("target")
        else:
            up = item.get("from") or item.get("parent")
            dn = item.get("to") or item.get("child")
        _add_edge(up, dn, weight=weight, relationship=rel, dataset_id=ds, bidirectional=bidir)

    # Deduplicate identical directed edges keeping max weight
    dedup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for e in edges:
        k = (e["dataset_id"], e["upstream"], e["downstream"], e["relationship"])
        if k not in dedup or e["weight"] > dedup[k]["weight"]:
            dedup[k] = e
    return list(dedup.values())


def propagate_dependency_risk(
    service_records: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    propagation_config: Optional[Mapping[str, Any]] = None,
) -> None:
    """Propagate upstream risk to downstream services safely without circular amplification.

    Propagates strictly from intrinsic (local) service risks across simple paths up to
    ``max_hops``, preventing circular feedback and duplicate ancestor double-counting.
    """
    if not edges or not service_records:
        return

    cfg_prop = {**DEFAULT_PROPAGATION_CONFIG, **(propagation_config or {})}
    risk_thresh = float(cfg_prop["upstream_risk_threshold"])
    anom_thresh = float(cfg_prop["upstream_anomaly_threshold"])
    base_w = float(cfg_prop["base_propagation_weight"])
    hop_decay = float(cfg_prop["hop_decay"])
    max_hops = int(cfg_prop["max_hops"])
    max_boost = float(cfg_prop["max_dependency_boost"])

    by_key: dict[tuple[str, str], dict[str, Any]] = {
        (rec["dataset_id"], rec["service"]): rec for rec in service_records
    }

    # Build adjacency per dataset_id (supporting wildcard "*" edges across datasets)
    adj: dict[tuple[str, str], list[tuple[tuple[str, str], dict[str, Any]]]] = {}
    all_datasets = sorted({rec["dataset_id"] for rec in service_records})

    for edge in edges:
        target_datasets = all_datasets if edge["dataset_id"] == "*" else [edge["dataset_id"]]
        for ds in target_datasets:
            u_key = (ds, edge["upstream"])
            v_key = (ds, edge["downstream"])
            if u_key in by_key and v_key in by_key:
                adj.setdefault(u_key, []).append((v_key, edge))

    # For each downstream node, keep best contribution per unique upstream ancestor
    contributions_by_target: dict[tuple[str, str], dict[tuple[str, str], dict[str, Any]]] = {}

    for u_key, u_rec in by_key.items():
        u_intrinsic = float(u_rec["intrinsic_risk"])
        u_anom = float((u_rec.get("anomaly_ctx") or {}).get("anomaly_score") or 0.0)
        u_has_deteriorating_trend = any(
            d.get("ols_trend") == "increasing" or d.get("accelerating_deterioration")
            for d in u_rec.get("metric_details", {}).values()
        )
        # Only propagate from genuinely elevated or anomalous upstream services
        effective_upstream = max(u_intrinsic, 0.85 * u_anom)
        if effective_upstream < risk_thresh and u_anom < anom_thresh:
            continue

        # Bounded simple-path DFS (prevents circular amplification A -> B -> A)
        stack: list[tuple[tuple[str, str], float, int, list[str], set[tuple[str, str]]]] = [
            (u_key, 1.0, 0, [u_rec["service"]], {u_key})
        ]
        while stack:
            curr_key, path_weight, hop, path_names, visited = stack.pop()
            if hop >= max_hops:
                continue
            for v_key, edge in adj.get(curr_key, []):
                if v_key in visited:
                    # Circular dependency blocked safely
                    continue
                next_hop = hop + 1
                next_weight = path_weight * float(edge["weight"]) * (hop_decay ** (next_hop - 1))
                trend_factor = 1.10 if u_has_deteriorating_trend else 1.0
                contrib = min(max_boost, effective_upstream * next_weight * base_w * trend_factor)

                if contrib > 0.01:
                    target_map = contributions_by_target.setdefault(v_key, {})
                    prev = target_map.get(u_key)
                    if prev is None or contrib > prev["risk_contribution"]:
                        target_map[u_key] = {
                            "upstream_dataset_id": u_rec["dataset_id"],
                            "upstream_service": u_rec["service"],
                            "relationship": edge["relationship"],
                            "edge_weight": round(float(edge["weight"]), 4),
                            "hop": next_hop,
                            "path": path_names + [by_key[v_key]["service"]],
                            "upstream_intrinsic_risk": round(u_intrinsic, 4),
                            "upstream_anomaly_score": round(u_anom, 4) if u_anom > 0 else None,
                            "risk_contribution": round(float(contrib), 4),
                        }

                stack.append((v_key, next_weight, next_hop, path_names + [by_key[v_key]["service"]], visited | {v_key}))

    for v_key, target_map in contributions_by_target.items():
        v_rec = by_key[v_key]
        contrib_list = sorted(target_map.values(), key=lambda c: c["risk_contribution"], reverse=True)
        # Combine independent upstream contributions smoothly without exceeding max_boost
        remaining = 1.0
        for c in contrib_list:
            remaining *= (1.0 - min(0.95, c["risk_contribution"] / max(max_boost, 1e-6)))
        total_boost = min(max_boost, max_boost * (1.0 - remaining) + 0.15 * sum(c["risk_contribution"] for c in contrib_list[:1]))
        # Ensure at least the single strongest contribution is respected up to max_boost
        total_boost = min(max_boost, max(contrib_list[0]["risk_contribution"], total_boost))

        v_rec["dependency_contributions"] = contrib_list
        v_rec["risk_score"] = round(min(1.0, float(v_rec["intrinsic_risk"]) + total_boost), 4)
        v_rec["evidence_metrics"]["upstream_dependency_risk"] = round(float(total_boost), 4)
        if "cascading_dependency_risk" not in v_rec["risk_patterns"]:
            v_rec["risk_patterns"].append("cascading_dependency_risk")


def classify_risk_level(risk_score: float) -> Literal["LOW", "MEDIUM", "HIGH"]:
    """Map risk_score in [0.0, 1.0] to HIGH (>=0.70), MEDIUM (>=0.40), or LOW (<0.40)."""
    if risk_score >= 0.70:
        return "HIGH"
    if risk_score >= 0.40:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------
# Phase 3: Deterministic Actionable Recommendations & Confidence
# ---------------------------------------------------------------------------


def _compute_confidence(rec: Mapping[str, Any]) -> float:
    """Compute evidence-grounded confidence in [0.0, 1.0] from data quality and signal strength."""
    details = rec.get("metric_details", {})
    obs_counts = [int(d.get("n_obs", 0)) for d in details.values() if d.get("n_obs")]
    max_obs = max(obs_counts) if obs_counts else int(rec.get("evidence_metrics", {}).get("observation_count", 0))
    obs_factor = min(1.0, max_obs / 6.0)

    r2_vals = [float(d["r_squared"]) for d in details.values() if d.get("r_squared") is not None and d.get("ols_trend") == "increasing"]
    trend_consistency = max(r2_vals) if r2_vals else 0.40

    n_patterns = len(rec.get("risk_patterns", []))
    has_anomaly = rec.get("anomaly_ctx") is not None
    corroboration = min(1.0, 0.35 + 0.20 * n_patterns + (0.25 if has_anomaly else 0.0))

    raw_conf = 0.35 * obs_factor + 0.30 * trend_consistency + 0.35 * corroboration
    return round(max(0.15, min(0.98, raw_conf)), 4)


def _generate_deterministic_recommendations(
    rec: dict[str, Any],
    downstream_map: Mapping[tuple[str, str], list[str]],
    recovery_estimates: Mapping[str, float],
) -> dict[str, Any]:
    """Build ranked evidence-backed remediation actions, impact, and recovery estimate."""
    risk_level = rec["risk_level"]
    patterns = list(rec["risk_patterns"])
    details = rec["metric_details"]
    anom_ctx = rec.get("anomaly_ctx")
    deps = rec.get("dependency_contributions", [])
    service = rec["service"]
    ds_id = rec["dataset_id"]

    actions: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    def _add_action(
        action: str,
        category: str,
        priority: str,
        rationale: str,
        supporting_metrics: list[str],
    ) -> None:
        if action in seen_titles:
            return
        seen_titles.add(action)
        actions.append(
            {
                "action": action,
                "category": category,
                "priority": priority,
                "target_service": service,
                "rationale": rationale,
                "supporting_metrics": supporting_metrics,
            }
        )

    if "cascading_dependency_risk" in patterns and deps:
        top_dep = deps[0]
        _add_action(
            f"Inspect upstream dependency '{top_dep['upstream_service']}' before restarting '{service}'",
            "dependency_triage",
            "HIGH",
            (
                f"Upstream '{top_dep['upstream_service']}' contributed +{top_dep['risk_contribution']:.2f} risk "
                f"(intrinsic={top_dep['upstream_intrinsic_risk']:.2f}, weight={top_dep['edge_weight']:.2f})."
            ),
            ["upstream_dependency_risk"],
        )

    if "error_spike" in patterns:
        ed = details.get("error_rate", {})
        curr_e = ed.get("current")
        slope_e = ed.get("ols_slope")
        _add_action(
            "Investigate error templates, recent changes, and failing downstream requests",
            "error_investigation",
            "HIGH" if (curr_e or 0) >= 0.25 else "MEDIUM",
            f"error_rate={curr_e} (OLS slope={slope_e}/min).",
            ["error_rate"],
        )
        if (curr_e or 0) >= 0.30 or (anom_ctx and str(anom_ctx.get("severity_tag")) == "CRITICAL"):
            _add_action(
                "Inspect connection timeouts and database/RPC connection pool utilization",
                "connection_pool",
                "HIGH",
                "Elevated error ratio frequently indicates exhausted pools or timed-out upstream calls.",
                ["error_rate"],
            )
        # Only suggest restart with strict justification (severe error rate + not purely downstream cascade)
        if (
            (curr_e is not None and curr_e >= 0.50)
            and risk_level == "HIGH"
            and "cascading_dependency_risk" not in patterns
        ):
            _add_action(
                f"Evaluate controlled rolling restart of '{service}' if authorized and healthchecks continue failing",
                "service_recovery",
                "MEDIUM",
                f"Severe local error_rate={curr_e:.2f} without upstream cascade; verify authorization before restart.",
                ["error_rate"],
            )

    if "increasing_latency" in patterns:
        ld = details.get("avg_latency", {})
        _add_action(
            "Investigate rising latency and profile slow endpoints or lock contention",
            "latency_investigation",
            "HIGH" if risk_level == "HIGH" else "MEDIUM",
            f"avg_latency={ld.get('current')} ms (OLS slope={ld.get('ols_slope')} ms/min).",
            ["avg_latency"],
        )
        _add_action(
            "Inspect database connection pool utilization and upstream query timeouts",
            "connection_pool",
            "MEDIUM",
            "Sustained positive latency slope suggests queuing or pool saturation.",
            ["avg_latency"],
        )

    if "resource_saturation" in patterns:
        res_keys = [k for k in details if k in RESOURCE_METRIC_NAMES]
        res_summary = ", ".join(f"{k}={details[k].get('current')}" for k in res_keys[:2])
        _add_action(
            f"Scale workers horizontally or rebalance workload for '{service}'",
            "capacity_scaling",
            "HIGH",
            f"Resource saturation trend observed ({res_summary}).",
            res_keys,
        )
        _add_action(
            "Inspect worker CPU, memory, and queue depth saturation",
            "resource_inspection",
            "HIGH",
            f"Check host/container limits and drain or throttle queued backlog ({res_summary}).",
            res_keys,
        )

    if "warning_escalation" in patterns:
        wd = details.get("warning_rate", {})
        _add_action(
            "Inspect escalating warning logs (retries, reconnects, queue backpressure) and worker utilization",
            "warning_triage",
            "MEDIUM",
            f"warning_rate={wd.get('current')} (OLS slope={wd.get('ols_slope')}/min, EWMA={wd.get('ewma')}).",
            ["warning_rate"],
        )
        _add_action(
            "Drain or clear stalled message queues if retry backlog continues growing",
            "queue_management",
            "MEDIUM",
            "Proactive queue relief prevents warning escalation from tipping into hard errors.",
            ["warning_rate"],
        )

    if not actions and anom_ctx is not None:
        _add_action(
            f"Inspect active anomaly {anom_ctx.get('incident_id')} evidence logs for '{service}'",
            "anomaly_triage",
            "HIGH" if risk_level == "HIGH" else "MEDIUM",
            str(anom_ctx.get("trigger_reason") or "Active Day 1 anomaly detected."),
            list(anom_ctx.get("statistical_trigger_features") or ["anomaly_score"]),
        )

    if not actions and risk_level == "LOW":
        _add_action(
            "Continue passive monitoring; no immediate remediation required",
            "monitoring",
            "LOW",
            "All observed metrics remain stable or below warning thresholds.",
            list(details.keys())[:3],
        )

    # Rank actions deterministically by priority then evidence specificity
    prio_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    actions.sort(key=lambda a: (prio_order.get(a["priority"], 9), len(a["supporting_metrics"]) * -1))
    for idx, act in enumerate(actions, start=1):
        act["rank"] = idx

    downstream = downstream_map.get((ds_id, service), [])
    if downstream:
        blast = f"Blast radius includes downstream service(s): {', '.join(downstream[:5])}."
    else:
        blast = "Blast radius appears localized to this service based on available correlation topology."

    if risk_level == "HIGH":
        impact = f"HIGH SLA risk for {ds_id}/{service}. {blast}"
    elif risk_level == "MEDIUM":
        impact = f"MODERATE degradation risk for {ds_id}/{service}. {blast}"
    else:
        impact = f"LOW operational risk for {ds_id}/{service}; within baseline behavior."

    # Expected recovery time (operational estimate, clearly tagged as non-observed estimate)
    if risk_level == "LOW":
        est_recovery = None
    else:
        pattern_estimates = [float(recovery_estimates[p]) for p in patterns if p in recovery_estimates]
        if pattern_estimates:
            est_recovery = round(max(pattern_estimates), 1)
        else:
            est_recovery = float(
                recovery_estimates.get("default_high", 20.0)
                if risk_level == "HIGH"
                else recovery_estimates.get("default_medium", 10.0)
            )

    confidence = _compute_confidence(rec)
    return {
        "recommended_actions": actions,
        "confidence": confidence,
        "impact": impact,
        "expected_recovery_time_min": est_recovery,
        "recovery_time_basis": "configurable_operational_estimate (not observed historical MTTR)",
    }


# ---------------------------------------------------------------------------
# Phase 4: Optional Ollama (qwen3:8b) Refinement
# ---------------------------------------------------------------------------


def _load_ollama_settings(settings_path: Path | str = _PROJECT_ROOT / "config" / "settings.json") -> dict[str, str]:
    """Read optional Ollama configuration from ``config/settings.json`` safely."""
    defaults = {
        "ollama_url": "http://localhost:11434",
        "reasoning_model": "qwen3:8b",
    }
    path = Path(settings_path)
    if not path.exists():
        return defaults
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return defaults
        ollama_block = data.get("ollama") if isinstance(data.get("ollama"), dict) else {}
        url = (
            data.get("ollama_url")
            or data.get("ollama_base_url")
            or ollama_block.get("base_url")
            or ollama_block.get("url")
            or defaults["ollama_url"]
        )
        model = (
            data.get("reasoning_model")
            or data.get("llm_model")
            or ollama_block.get("reasoning_model")
            or ollama_block.get("model")
            or defaults["reasoning_model"]
        )
        return {"ollama_url": str(url).rstrip("/"), "reasoning_model": str(model)}
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Failed reading %s (%s); using Ollama defaults.", path, exc)
        return defaults


def _strip_thinking(text: str) -> str:
    """Remove any <think>...</think> blocks emitted by reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class ServiceRiskAssessment(BaseModel):
    """Structured risk prediction assessment produced by the LangGraph Qwen agent."""

    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = Field(..., description="Risk level.")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Risk score 0..1.")
    risk_patterns: list[str] = Field(default_factory=list, description="Pattern names.")
    impact: str = Field(..., min_length=1, description="1-sentence operational impact.")
    recommended_actions: list[str] = Field(..., min_length=1, max_length=3, description="2-3 concrete actions.")
    confidence: float = Field(default=0.75, ge=0.0, le=1.0, description="Confidence 0..1.")

    @field_validator("risk_score", "confidence", mode="before")
    @classmethod
    def _normalize_unit_interval(cls, value: Any) -> float:
        num = float(value)
        if 1.0 < num <= 100.0:
            num = num / 100.0
        return max(0.0, min(1.0, num))


class PredictionState(TypedDict, total=False):
    """LangGraph state for evaluating a single service prediction."""

    prediction: dict[str, Any]
    context_text: str
    use_llm: bool
    model: str
    base_url: str
    assessment: dict[str, Any]
    token_usage: dict[str, Any]
    source: str
    error: Optional[str]


_PREDICTION_SYSTEM_PROMPT = (
    "SRE prediction agent. Given service metrics, slopes, TTB, and upstream dependencies, "
    "return risk_level, risk_score, risk_patterns, 1-sentence impact, and 2-3 concrete actions. Never invent numbers."
)


def _format_prediction_context(pred: dict[str, Any]) -> str:
    metrics_raw = (pred.get("evidence_metrics") or {}).get("metrics") or {}
    compact_metrics = {
        k: {
            "cur": round(float(v["current"]), 3),
            **(
                {"slope": round(float(v["ols_slope"]), 4)}
                if v.get("ols_slope") not in (None, 0, 0.0)
                else {}
            ),
            **(
                {"ttb": round(float(v["time_to_breach_min"]), 1)}
                if v.get("time_to_breach_min") is not None
                else {}
            ),
        }
        for k, v in metrics_raw.items()
        if isinstance(v, dict) and v.get("current") is not None
    }
    deps = [
        f"{d.get('upstream_service')}(+{round(float(d.get('risk_contribution') or 0), 3)})"
        for d in (pred.get("dependency_contributions") or [])[:4]
        if isinstance(d, dict)
    ]
    payload = {
        "svc": pred.get("service"),
        "h": pred.get("horizon_minutes"),
        "base": [pred.get("risk_level"), pred.get("risk_score")],
        "pat": pred.get("risk_patterns") or None,
        "ttb": pred.get("time_to_breach_min"),
        "up": deps or None,
        "m": compact_metrics or None,
    }
    compact = {k: v for k, v in payload.items() if v is not None}
    return f"Telemetry:{json.dumps(compact, separators=(',', ':'), default=str)}"


def _create_prediction_llm(model: str, base_url: str) -> ChatOllama:
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0.0,
        reasoning=False,
        num_ctx=1536,
        num_predict=220,
    )


def _coerce_prediction_response(raw_response: Any) -> ServiceRiskAssessment:
    if isinstance(raw_response, ServiceRiskAssessment):
        return raw_response
    if isinstance(raw_response, dict):
        return ServiceRiskAssessment.model_validate(raw_response)
    content = getattr(raw_response, "content", raw_response)
    cleaned = _strip_thinking(str(content))
    json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if json_match:
        return ServiceRiskAssessment.model_validate_json(json_match.group(0))
    raise ValueError(f"Unparseable LLM prediction response: {cleaned[:200]}")


def build_prediction_graph(*, llm: Any = None):
    """Build and compile the LangGraph incident prediction workflow."""

    def prepare_context(state: PredictionState) -> dict[str, Any]:
        return {
            "context_text": _format_prediction_context(state["prediction"]),
            "error": None,
        }

    def route_mode(state: PredictionState) -> Literal["llm_predict", "deterministic_predict"]:
        return "llm_predict" if state.get("use_llm", True) else "deterministic_predict"

    def _deterministic_payload(pred: dict[str, Any]) -> dict[str, Any]:
        return {
            "risk_level": pred.get("risk_level", "LOW"),
            "risk_score": float(pred.get("risk_score") or 0.0),
            "risk_patterns": list(pred.get("risk_patterns") or []),
            "impact": str(pred.get("impact") or ""),
            "recommended_actions": [
                a["action"] if isinstance(a, dict) else str(a)
                for a in (pred.get("recommended_actions") or [])
            ],
            "confidence": float(pred.get("confidence") or 0.5),
        }

    def llm_predict(state: PredictionState) -> dict[str, Any]:
        pred = state["prediction"]
        model = state.get("model") or "qwen3:8b"
        base_url = state.get("base_url") or "http://localhost:11434"
        messages = [
            SystemMessage(content=_PREDICTION_SYSTEM_PROMPT),
            HumanMessage(content=state["context_text"]),
        ]
        try:
            active_llm = llm if llm is not None else _create_prediction_llm(model, base_url)
            if hasattr(active_llm, "with_structured_output"):
                try:
                    envelope = active_llm.with_structured_output(
                        ServiceRiskAssessment, include_raw=True
                    ).invoke(messages)
                except TypeError:
                    envelope = active_llm.with_structured_output(ServiceRiskAssessment).invoke(messages)
                if isinstance(envelope, dict) and "raw" in envelope:
                    raw_msg = envelope["raw"]
                    raw = envelope.get("parsed") if envelope.get("parsed") is not None else raw_msg
                else:
                    raw_msg = envelope
                    raw = envelope
            else:
                raw_msg = active_llm.invoke(messages)
                raw = raw_msg
            parsed = _coerce_prediction_response(raw)
            usage = extract_token_usage(raw_msg)
            if usage.get("total_tokens", 0) > 0:
                record_llm_usage(
                    "prediction",
                    model,
                    target_id=pred.get("prediction_id"),
                    source=f"ollama:{model}",
                    **usage,
                )
            return {
                "assessment": parsed.model_dump(),
                "token_usage": usage,
                "source": f"ollama:{model}",
                "error": None,
            }
        except Exception as exc:
            logger.warning(
                "Ollama prediction failed for %s (%s); falling back to deterministic output.",
                pred.get("service"),
                exc,
            )
            return {
                "assessment": _deterministic_payload(pred),
                "source": "deterministic_fallback",
                "error": str(exc),
            }

    def deterministic_predict(state: PredictionState) -> dict[str, Any]:
        return {
            "assessment": _deterministic_payload(state["prediction"]),
            "source": "deterministic",
        }

    def finalize_prediction(state: PredictionState) -> dict[str, Any]:
        pred = dict(state["prediction"])
        source = state.get("source") or "deterministic"
        assessment = dict(state.get("assessment") or {})
        drivers: list[str] = []
        for d in (pred.get("dependency_contributions") or [])[:3]:
            if isinstance(d, dict) and d.get("upstream_service"):
                drivers.append(f"upstream {d['upstream_service']} (+{round(float(d.get('risk_contribution') or 0), 3)})")
        for mname, mvals in ((pred.get("evidence_metrics") or {}).get("metrics") or {}).items():
            if isinstance(mvals, dict) and mvals.get("ols_slope") not in (None, 0, 0.0):
                drivers.append(f"{mname} slope={round(float(mvals['ols_slope']), 4)}/min")
        if pred.get("time_to_breach_min") is not None:
            drivers.append(f"ttb={pred['time_to_breach_min']}min")
        driver_summary = ", ".join(drivers[:4]) or "baseline metric levels"

        if source.startswith("ollama:"):
            pred["risk_level"] = assessment.get("risk_level") or pred.get("risk_level")
            pred["risk_score"] = round(float(assessment.get("risk_score", pred.get("risk_score", 0.0))), 4)
            if assessment.get("risk_patterns"):
                pred["risk_patterns"] = list(assessment["risk_patterns"])
            if assessment.get("impact"):
                pred["impact"] = str(assessment["impact"]).strip()
            if assessment.get("confidence") is not None:
                pred["confidence"] = round(float(assessment["confidence"]), 2)
            actions_raw = assessment.get("recommended_actions") or []
            if actions_raw:
                pred["recommended_actions"] = [
                    {
                        "rank": idx + 1,
                        "action": str(act).strip(),
                        "priority": "HIGH" if pred["risk_level"] == "HIGH" else "MEDIUM",
                        "rationale": f"Driven by {driver_summary} ({source})",
                    }
                    for idx, act in enumerate(actions_raw)
                    if str(act).strip()
                ]
            pred["prediction_method"] = PREDICTION_METHOD_LLM
        else:
            pred["prediction_method"] = PREDICTION_METHOD_DETERMINISTIC

        node_used = "llm_predict" if source.startswith("ollama:") else "deterministic_predict"
        pred["decision_trace"] = {
            "route": ["prepare_context", node_used, "finalize_prediction"],
            "drivers": drivers[:5],
            "why_chosen": (
                f"Rated {pred.get('risk_level')} ({pred.get('risk_score')}) via {source} "
                f"driven by {driver_summary}."
            ),
        }
        pred["agent_framework"] = "langgraph"
        pred["llm_source"] = source
        pred["analyzed_at"] = datetime.now(timezone.utc).isoformat()
        if state.get("token_usage") and state["token_usage"].get("total_tokens", 0) > 0:
            pred["token_usage"] = state["token_usage"]
        if state.get("error"):
            pred["fallback_reason"] = state["error"]
        return {"prediction": pred}

    graph = StateGraph(PredictionState)
    graph.add_node("prepare_context", prepare_context)
    graph.add_node("llm_predict", llm_predict)
    graph.add_node("deterministic_predict", deterministic_predict)
    graph.add_node("finalize_prediction", finalize_prediction)

    graph.add_edge(START, "prepare_context")
    graph.add_conditional_edges(
        "prepare_context",
        route_mode,
        {
            "llm_predict": "llm_predict",
            "deterministic_predict": "deterministic_predict",
        },
    )
    graph.add_edge("llm_predict", "finalize_prediction")
    graph.add_edge("deterministic_predict", "finalize_prediction")
    graph.add_edge("finalize_prediction", END)
    return graph.compile()


def analyze_prediction_with_langgraph(
    prediction: dict[str, Any],
    *,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    use_llm: bool = True,
    llm: Any = None,
    compiled_graph: Any = None,
    settings_path: Path | str = _PROJECT_ROOT / "config" / "settings.json",
) -> dict[str, Any]:
    """Run the LangGraph + Ollama prediction agent on a single service prediction record."""
    cfg_ollama = _load_ollama_settings(settings_path)
    resolved_model = model or cfg_ollama["reasoning_model"]
    resolved_url = base_url or cfg_ollama["ollama_url"]
    app_graph = compiled_graph or build_prediction_graph(llm=llm)
    final_state = app_graph.invoke(
        {
            "prediction": prediction,
            "use_llm": use_llm,
            "model": resolved_model,
            "base_url": resolved_url,
        }
    )
    return final_state["prediction"]


def _refine_with_ollama(
    predictions: list[dict[str, Any]],
    *,
    settings_path: Path | str = _PROJECT_ROOT / "config" / "settings.json",
    timeout_s: float = 12.0,
) -> tuple[bool, str, str]:
    """Run LangGraph + Ollama over MEDIUM/HIGH predictions, falling back if offline."""
    cfg_ollama = _load_ollama_settings(settings_path)
    model_name = cfg_ollama["reasoning_model"]
    target_indices = [
        i for i, p in enumerate(predictions) if p["risk_level"] in ("HIGH", "MEDIUM")
    ][:10]
    if not target_indices:
        return False, model_name, "skipped_no_medium_or_high_risks"

    shared_llm = _create_prediction_llm(model_name, cfg_ollama["ollama_url"])
    compiled = build_prediction_graph(llm=shared_llm)
    applied_any = False
    last_err = ""
    for idx in target_indices:
        updated = analyze_prediction_with_langgraph(
            predictions[idx],
            model=model_name,
            base_url=cfg_ollama["ollama_url"],
            use_llm=True,
            compiled_graph=compiled,
            settings_path=settings_path,
        )
        predictions[idx] = updated
        if str(updated.get("llm_source", "")).startswith("ollama:"):
            applied_any = True
        else:
            last_err = str(updated.get("fallback_reason") or "unavailable")
            break
    if applied_any:
        return True, model_name, "applied"
    return False, model_name, f"fallback_deterministic ({last_err})"


# ---------------------------------------------------------------------------
# Phase 1–6 Main Entrypoint: run_prediction & CLI
# ---------------------------------------------------------------------------


def run_prediction(
    window_features_df: pd.DataFrame | str | Path,
    anomalies: Optional[Sequence[Mapping[str, Any]] | Mapping[str, Any] | pd.DataFrame | str | Path] = None,
    correlations: Optional[Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path] = None,
    *,
    horizon_minutes: int = DEFAULT_HORIZON_MINUTES,
    use_llm: bool = False,
    output_path: Optional[str | Path] = _PROJECT_ROOT / "data" / "processed" / "predictions.json",
    lookback_minutes: float = 60.0,
    min_observations: int = 3,
    ewma_alpha: float = 0.35,
    ewma_slow_alpha: float = 0.15,
    thresholds: Optional[Mapping[str, Optional[float]]] = None,
    scoring_weights: Optional[Mapping[str, float]] = None,
    propagation_config: Optional[Mapping[str, Any]] = None,
    recovery_estimates_min: Optional[Mapping[str, float]] = None,
    settings_path: str | Path = _PROJECT_ROOT / "config" / "settings.json",
) -> dict[str, Any]:
    """Run causal incident prediction, risk scoring, dependency propagation, and recommendations."""
    if horizon_minutes <= 0:
        raise ValueError(f"horizon_minutes must be > 0, got {horizon_minutes}.")

    raw_df = _load_tabular_features(window_features_df)
    norm_df = _normalize_window_features(raw_df)
    anomalies_list = _load_anomalies_input(anomalies)
    anomaly_lookup = _normalize_anomaly_lookup(anomalies_list)
    edges = parse_dependency_graph(correlations)

    eff_thresholds = {**DEFAULT_BREACH_THRESHOLDS, **(thresholds or {})}
    eff_weights = {**DEFAULT_SCORING_WEIGHTS, **(scoring_weights or {})}
    eff_recovery = {**DEFAULT_RECOVERY_ESTIMATES_MIN, **(recovery_estimates_min or {})}

    service_records: list[dict[str, Any]] = []
    if not norm_df.empty:
        for (ds_id, svc), grp in norm_df.groupby(["dataset_id", "service"], sort=True, observed=False):
            ds_str = str(ds_id)
            svc_str = str(svc)
            target_ts = pd.Timestamp(grp["window_start"].iloc[-1])
            causal_anom = _select_causal_anomaly(
                anomaly_lookup.get((ds_str, svc_str), []),
                target_ts,
            )
            rec = _analyze_single_service(
                ds_str,
                svc_str,
                grp,
                causal_anom,
                horizon_minutes=horizon_minutes,
                lookback_minutes=lookback_minutes,
                min_observations=min_observations,
                ewma_alpha=ewma_alpha,
                ewma_slow_alpha=ewma_slow_alpha,
                thresholds=eff_thresholds,
                scoring_weights=eff_weights,
            )
            service_records.append(rec)

    propagate_dependency_risk(service_records, edges, propagation_config=propagation_config)

    # Build downstream lookup for impact blast-radius descriptions
    downstream_map: dict[tuple[str, str], list[str]] = {}
    all_datasets = sorted({r["dataset_id"] for r in service_records})
    for edge in edges:
        ds_targets = all_datasets if edge["dataset_id"] == "*" else [edge["dataset_id"]]
        for ds in ds_targets:
            downstream_map.setdefault((ds, edge["upstream"]), []).append(edge["downstream"])
    for k in downstream_map:
        downstream_map[k] = sorted(set(downstream_map[k]))

    # Finalize risk_level, recommendations, and sort by risk_score descending
    for rec in service_records:
        rec["risk_level"] = classify_risk_level(rec["risk_score"])
        rem = _generate_deterministic_recommendations(rec, downstream_map, eff_recovery)
        rec.update(rem)

    service_records.sort(
        key=lambda r: (-float(r["risk_score"]), str(r["dataset_id"]), str(r["service"]))
    )

    predictions_out: list[dict[str, Any]] = []
    by_risk_level: dict[str, int] = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    by_pattern: dict[str, int] = {p: 0 for p in RISK_PATTERN_NAMES}
    by_dataset: dict[str, int] = {}
    ttb_count = 0

    for idx, rec in enumerate(service_records, start=1):
        pred_id = f"PRED-{idx:04d}"
        rl = rec["risk_level"]
        by_risk_level[rl] = by_risk_level.get(rl, 0) + 1
        by_dataset[rec["dataset_id"]] = by_dataset.get(rec["dataset_id"], 0) + 1
        for pat in rec["risk_patterns"]:
            by_pattern[pat] = by_pattern.get(pat, 0) + 1
        if rec["time_to_breach_min"] is not None:
            ttb_count += 1

        predictions_out.append(
            {
                "prediction_id": pred_id,
                "prediction_timestamp": rec["prediction_timestamp"],
                "dataset_id": rec["dataset_id"],
                "service": rec["service"],
                "horizon_minutes": rec["horizon_minutes"],
                "risk_score": rec["risk_score"],
                "risk_level": rl,
                "risk_patterns": rec["risk_patterns"],
                "time_to_breach_min": rec["time_to_breach_min"],
                "evidence_metrics": rec["evidence_metrics"],
                "dependency_contributions": rec["dependency_contributions"],
                "recommended_actions": rec["recommended_actions"],
                "confidence": rec["confidence"],
                "impact": rec["impact"],
                "expected_recovery_time_min": rec["expected_recovery_time_min"],
                "recovery_time_basis": rec["recovery_time_basis"],
                "prediction_method": PREDICTION_METHOD_DETERMINISTIC,
                "model_or_rule_version": MODEL_OR_RULE_VERSION,
            }
        )

    llm_applied = False
    llm_model = _load_ollama_settings(settings_path)["reasoning_model"] if use_llm else None
    llm_status = "disabled"
    if use_llm:
        llm_applied, llm_model, llm_status = _refine_with_ollama(
            predictions_out, settings_path=settings_path
        )

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "horizon_minutes": int(horizon_minutes),
        "prediction_method": PREDICTION_METHOD_LLM if llm_applied else PREDICTION_METHOD_DETERMINISTIC,
        "model_or_rule_version": MODEL_OR_RULE_VERSION,
        "score_interpretation": (
            "Heuristic operational risk score in [0.0, 1.0] derived from causal OLS slopes, "
            "EWMA acceleration, threshold proximity, active anomalies, and dependency propagation; "
            "NOT a calibrated failure probability."
        ),
        "llm_used": llm_applied,
        "llm_model": llm_model,
        "llm_status": llm_status,
        "summary": {
            "total_services_evaluated": len(predictions_out),
            "by_risk_level": by_risk_level,
            "by_risk_pattern": by_pattern,
            "by_dataset": by_dataset,
            "services_with_time_to_breach": ttb_count,
            "dependency_edges_loaded": len(edges),
            "prior_anomalies_loaded": len(anomalies_list),
        },
        "predictions": predictions_out,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        logger.info("Saved %d predictions to %s.", len(predictions_out), out_file)

    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for LogPulse Day 2 Incident Prediction & Recommendations."""
    parser = argparse.ArgumentParser(
        description="Run LogPulse causal incident prediction, risk scoring, and recommendations."
    )
    parser.add_argument(
        "--features",
        default=str(_PROJECT_ROOT / "outputs" / "window_features.parquet"),
        help="Path to window_features.parquet or .json.",
    )
    parser.add_argument(
        "--anomalies",
        default=str(_PROJECT_ROOT / "data" / "processed" / "anomalies.json"),
        help="Optional path to anomalies.json or .parquet.",
    )
    parser.add_argument(
        "--correlations",
        default=None,
        help="Optional path to correlations.json dependency graph.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON_MINUTES,
        help="Prediction horizon in minutes (default: 15; supports 15, 30).",
    )
    parser.add_argument(
        "--output",
        default=str(_PROJECT_ROOT / "data" / "processed" / "predictions.json"),
        help="Output JSON path (default: data/processed/predictions.json).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable optional Ollama LLM refinement and run deterministically offline.",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Enable optional local Ollama (qwen3:8b) explanation refinement (falls back if offline).",
    )

    args = parser.parse_args(argv)
    use_llm = bool(args.use_llm and not args.no_llm)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report = run_prediction(
        args.features,
        anomalies=args.anomalies,
        correlations=args.correlations,
        horizon_minutes=args.horizon,
        use_llm=use_llm,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": args.output,
                "summary": report["summary"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
