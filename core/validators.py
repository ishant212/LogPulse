"""Automated schema and contract validators for LogPulse pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from agents.feature_engine import MODEL_ID_COLUMNS, WINDOW_ID_COLUMNS
from core.schema import (
    CANONICAL_COLUMNS,
    CANONICAL_PANDAS_DTYPES,
    VALID_LEVELS,
    AnomalyRecord,
)

_PROTECTED_LEAK_COLUMNS: frozenset[str] = frozenset(
    set(WINDOW_ID_COLUMNS) | {"label", "anomaly_event_count"}
)


@dataclass
class ValidationResult:
    """Structured outcome returned by pipeline stage validators."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def validate_canonical_logs(
    df: pd.DataFrame, *, strict_dtypes: bool = False
) -> ValidationResult:
    """Validate a canonical parsed log DataFrame against ``core.schema``."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(df, pd.DataFrame):
        return ValidationResult(
            valid=False, errors=[f"Expected pandas DataFrame, got {type(df).__name__}."]
        )

    missing_cols = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing canonical columns: {missing_cols}")
        return ValidationResult(valid=False, errors=errors)

    if strict_dtypes:
        for col, expected in CANONICAL_PANDAS_DTYPES.items():
            if expected != "object" and str(df[col].dtype) != expected:
                errors.append(
                    f"Column '{col}' has dtype '{df[col].dtype}', expected '{expected}'."
                )

    if df.empty:
        warnings.append("Canonical logs DataFrame is empty.")
        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings, stats={"rows": 0})

    for non_null_col in ("line_id", "raw_msg", "dataset_id", "source_file", "parse_confidence"):
        null_cnt = int(df[non_null_col].isna().sum())
        if null_cnt > 0:
            errors.append(f"Column '{non_null_col}' contains {null_cnt} null value(s).")

    line_ids = pd.to_numeric(df["line_id"], errors="coerce")
    if (line_ids < 1).any() or line_ids.isna().any():
        errors.append("Column 'line_id' must contain integers >= 1.")

    valid_levels = df["level"].dropna().astype(str).str.upper()
    bad_levels = set(valid_levels.unique()) - set(VALID_LEVELS)
    if bad_levels:
        errors.append(f"Invalid normalized level values: {sorted(bad_levels)}")

    valid_http = pd.to_numeric(df["http_status"].dropna(), errors="coerce")
    if valid_http.isna().any() or ((valid_http < 100) | (valid_http > 599)).any():
        errors.append("Column 'http_status' contains values outside [100, 599].")

    valid_lat = pd.to_numeric(df["latency"].dropna(), errors="coerce")
    if valid_lat.isna().any() or (~np.isfinite(valid_lat)).any() or (valid_lat < 0).any():
        errors.append("Column 'latency' contains negative or non-finite values.")

    valid_lbl = pd.to_numeric(df["label"].dropna(), errors="coerce")
    if valid_lbl.isna().any() or (~valid_lbl.isin([0, 1])).any():
        errors.append("Column 'label' must only contain 0, 1, or null.")

    conf = pd.to_numeric(df["parse_confidence"], errors="coerce")
    if conf.isna().any() or ((conf < 0.0) | (conf > 1.0)).any():
        errors.append("Column 'parse_confidence' must be within [0.0, 1.0].")

    missing_ts_pct = round(float(df["timestamp"].isna().mean() * 100), 2)
    if missing_ts_pct > 0:
        warnings.append(f"{missing_ts_pct}% of rows have null timestamps.")

    stats = {
        "rows": int(len(df)),
        "datasets": int(df["dataset_id"].nunique(dropna=True)),
        "services": int(df["service"].nunique(dropna=True)),
        "missing_timestamp_pct": missing_ts_pct,
    }
    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings, stats=stats)


def validate_window_features(df: pd.DataFrame) -> ValidationResult:
    """Validate aggregated time-window features produced by ``feature_engine``."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(df, pd.DataFrame):
        return ValidationResult(
            valid=False, errors=[f"Expected pandas DataFrame, got {type(df).__name__}."]
        )

    missing_ids = [c for c in MODEL_ID_COLUMNS if c not in df.columns]
    if missing_ids:
        errors.append(f"Missing window identifier columns: {missing_ids}")
        return ValidationResult(valid=False, errors=errors)

    if df.empty:
        warnings.append("Window features DataFrame is empty.")
        return ValidationResult(valid=True, warnings=warnings, stats={"windows": 0})

    if "log_volume" in df.columns:
        vol = pd.to_numeric(df["log_volume"], errors="coerce")
        if vol.isna().any() or (vol < 1).any():
            errors.append("Column 'log_volume' must be >= 1 for every window.")

    if "error_rate" in df.columns:
        err_rate = pd.to_numeric(df["error_rate"].dropna(), errors="coerce")
        if err_rate.isna().any() or ((err_rate < 0.0) | (err_rate > 1.0)).any():
            errors.append("Column 'error_rate' contains values outside [0.0, 1.0].")

    if "avg_latency" in df.columns:
        lat = pd.to_numeric(df["avg_latency"].dropna(), errors="coerce")
        if lat.isna().any() or (~np.isfinite(lat)).any() or (lat < 0.0).any():
            errors.append("Column 'avg_latency' contains negative or non-finite values.")

    if "window_end" in df.columns:
        ws = pd.to_datetime(df["window_start"], utc=True, errors="coerce")
        we = pd.to_datetime(df["window_end"], utc=True, errors="coerce")
        if ws.isna().any() or we.isna().any() or (we <= ws).any():
            errors.append("Each window must satisfy window_end > window_start.")

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        stats={
            "windows": int(len(df)),
            "datasets": int(df["dataset_id"].nunique(dropna=True)),
            "services": int(df["service"].nunique(dropna=True)),
        },
    )


def validate_baseline_summary(summary: dict[str, Any]) -> ValidationResult:
    """Validate ``baseline_summary.json`` structure and check against label leakage."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(summary, dict):
        return ValidationResult(
            valid=False, errors=[f"Expected dict, got {type(summary).__name__}."]
        )

    required_keys = (
        "dataset_ids",
        "window_size",
        "available_metrics",
        "services",
        "total_events",
        "total_windows",
    )
    missing = [k for k in required_keys if k not in summary]
    if missing:
        errors.append(f"Baseline summary missing required keys: {missing}")

    metrics = summary.get("available_metrics", [])
    leaked = sorted(set(metrics) & _PROTECTED_LEAK_COLUMNS)
    if leaked:
        errors.append(f"Protected or label columns leaked into available_metrics: {leaked}")

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_anomalies(anomalies: list[dict[str, Any]]) -> ValidationResult:
    """Validate anomaly output records against ``core.schema.AnomalyRecord``."""
    errors: list[str] = []
    if not isinstance(anomalies, list):
        return ValidationResult(
            valid=False, errors=[f"Expected list of anomaly dicts, got {type(anomalies).__name__}."]
        )

    for idx, item in enumerate(anomalies):
        try:
            AnomalyRecord.model_validate(item)
        except ValidationError as exc:
            errors.append(f"Anomaly index {idx}: {exc.errors()[0]['msg']}")

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        stats={"anomalies": len(anomalies)},
    )
