"""Dataset-agnostic feature engineering and dynamic capability detection for LogPulse.

Transforms canonical log event DataFrames (conforming to ``core.schema``) into
time-windowed numerical features, writes ``outputs/window_features.parquet``,
and generates ``outputs/baseline_summary.json`` with dynamically discovered
``available_metrics`` for downstream anomaly detection and dashboard rendering.

Grouping & Window-Boundary Conventions
--------------------------------------
* All timestamps are normalized to UTC (``datetime64[ns, UTC]``).
* Rows with missing or unparseable timestamps are excluded prior to windowing.
* Time windows are fixed tumbling buckets aligned to the UTC epoch using
  ``timestamp.dt.floor(window_size)``, representing left-closed, right-open
  intervals ``[window_start, window_end)``.
* Events are grouped strictly by ``(dataset_id, service, window_start)`` so
  unrelated datasets are never mixed.
* Missing or blank ``service`` values are normalized to ``"unknown"``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from core.schema import VALID_LEVELS

logger = logging.getLogger(__name__)

SCHEMA_VERSION: str = "1.0"
DEFAULT_WINDOW_SIZE: str = "1min"
SUPPORTED_WINDOW_SIZES: tuple[str, ...] = ("30s", "1min", "5min", "10min")

DEFAULT_MISSING_SERVICE: str = "unknown"
DEFAULT_MISSING_DATASET: str = "unknown"

# Centralized initial agreed metric vocabulary consumed by Member 3 & Member 4.
CORE_METRIC_VOCABULARY: tuple[str, ...] = (
    "log_volume",
    "error_rate",
    "template_rarity",
    "avg_latency",
)

MODEL_ID_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "service",
    "window_start",
)

COMPACT_MODEL_FEATURES: tuple[str, ...] = (
    "log_volume",
    "error_rate",
    "warning_rate",
    "unique_templates",
    "template_rarity",
    "avg_latency",
)

EXCLUDED_FEATURE_REASONS: dict[str, str] = {
    "error_count": "Redundant unnormalized count already captured by log_volume and error_rate.",
    "warning_count": "Zero-inflated raw count (91.0% zeros across valid windows) that scales with log_volume.",
    "max_latency": "Ultra-sparse (0.19% corpus coverage, OpenStack only) and collinear with avg_latency/p95_latency.",
    "p95_latency": "Ultra-sparse (0.19% corpus coverage, OpenStack only) and strongly correlated with avg_latency (r=0.661).",
    "http_5xx_count": "Ultra-sparse (0.19% corpus coverage) with zero variance (all 15 valid observations equal 0.0).",
    "http_failure_rate": "Ultra-sparse (0.19% corpus coverage, OpenStack only; 99.81% missing across corpus).",
}

FEATURE_COLUMNS: tuple[str, ...] = (
    "log_volume",
    "error_count",
    "error_rate",
    "warning_count",
    "warning_rate",
    "unique_templates",
    "template_rarity",
    "avg_latency",
    "max_latency",
    "p95_latency",
    "http_5xx_count",
    "http_failure_rate",
)

WINDOW_ID_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "window_start",
    "window_end",
    "service",
    "primary_host",
    "primary_component",
    "host_count",
    "component_count",
)

GROUND_TRUTH_COLUMNS: tuple[str, ...] = (
    "label",
    "anomaly_event_count",
)

ALL_WINDOW_COLUMNS: tuple[str, ...] = (
    WINDOW_ID_COLUMNS + FEATURE_COLUMNS + GROUND_TRUTH_COLUMNS
)

# Severity normalization aligned with core.schema.CanonicalLogEvent._normalize_level.
_LEVEL_ALIASES: dict[str, str] = {
    "D": "DEBUG",
    "I": "INFO",
    "N": "NOTICE",
    "W": "WARN",
    "WARNING": "WARN",
    "E": "ERROR",
    "ERR": "ERROR",
    "C": "CRITICAL",
    "CRIT": "CRITICAL",
    "F": "FATAL",
    "SEVERE": "CRITICAL",
    "ALERT": "CRITICAL",
    "EMERG": "FATAL",
}

# Severity levels counted toward error_count and error_rate (all error-class severities).
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL", "FATAL"})
WARN_LEVELS: frozenset[str] = frozenset({"WARN"})

# Columns that must never appear in anomaly-detection metric lists.
_PROTECTED_NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    WINDOW_ID_COLUMNS + GROUND_TRUTH_COLUMNS
)


def validate_window_size(window_size: str) -> pd.DateOffset:
    """Validate and parse a pandas time-window frequency string.

    Args:
        window_size: Pandas frequency string (e.g. ``"30s"``, ``"1min"``,
            ``"5min"``, ``"10min"``).

    Returns:
        Parsed positive ``pd.DateOffset``.

    Raises:
        ValueError: If ``window_size`` is empty, unparseable, or non-positive.
    """
    if not isinstance(window_size, str) or not window_size.strip():
        raise ValueError("window_size must be a non-empty frequency string (e.g. '1min').")

    cleaned = window_size.strip()
    try:
        offset = pd.tseries.frequencies.to_offset(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid window_size '{window_size}'. "
            f"Recommended values: {', '.join(SUPPORTED_WINDOW_SIZES)}."
        ) from exc

    if offset is None:
        raise ValueError(f"Could not parse window_size '{window_size}'.")

    try:
        delta = pd.Timedelta(offset)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"window_size '{window_size}' must be a fixed duration (e.g. '30s', '1min', '5min')."
        ) from exc

    if delta <= pd.Timedelta(0):
        raise ValueError(f"window_size '{window_size}' must be strictly positive.")

    return offset


def _normalize_optional_text(series: pd.Series, default: Optional[str] = None) -> pd.Series:
    """Normalize string series by stripping whitespace and turning blanks into NA/default."""
    as_str = series.astype("string").str.strip()
    invalid_tokens = {"", "none", "null", "nan", "<na>", "nat"}
    is_blank = as_str.isna() | as_str.str.lower().isin(invalid_tokens)
    if default is None:
        return as_str.mask(is_blank, pd.NA)
    return as_str.mask(is_blank, default)


def _normalize_severity_series(series: pd.Series) -> pd.Series:
    """Normalize log severity levels against ``core.schema.VALID_LEVELS``."""
    cleaned = _normalize_optional_text(series)
    upper = cleaned.str.upper()
    mapped = upper.replace(_LEVEL_ALIASES)
    return mapped.where(mapped.isin(VALID_LEVELS), pd.NA).astype("string")


def _sanitize_numeric_series(
    series: pd.Series,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> pd.Series:
    """Coerce a series to float64, converting infinities and out-of-bounds values to NaN."""
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    if min_value is not None:
        numeric = numeric.where(numeric >= min_value, np.nan)
    if max_value is not None:
        numeric = numeric.where(numeric <= max_value, np.nan)
    return numeric


def _sanitize_http_status_series(series: pd.Series) -> pd.Series:
    """Accept only integer HTTP status codes in [100, 599]; convert decimals/invalid to NaN."""
    numeric = _sanitize_numeric_series(series, min_value=100.0, max_value=599.0)
    is_integer = numeric.notna() & (np.floor(numeric) == numeric)
    return numeric.where(is_integer, np.nan)


def prepare_canonical_events(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and sanitize a canonical log DataFrame without mutating the input.

    Handles missing optional columns, invalid/missing timestamps, null services/hosts,
    invalid severity values, missing template IDs, negative/infinite latencies,
    invalid HTTP status codes, and preserves legitimate duplicate ``line_id`` rows.

    Args:
        df: Input DataFrame conforming (fully or partially) to ``core.schema``.

    Returns:
        Tuple of ``(cleaned_events_df, preparation_stats)``.

    Raises:
        TypeError: If ``df`` is not a ``pd.DataFrame``.
        ValueError: If a non-empty DataFrame lacks a ``timestamp`` column.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    stats: dict[str, Any] = {
        "input_events": int(len(df)),
        "valid_timestamp_events": 0,
        "dropped_invalid_timestamp_events": 0,
    }

    if df.empty:
        return df.copy(), stats

    if "timestamp" not in df.columns:
        raise ValueError(
            "Input DataFrame is missing required 'timestamp' column for time-window aggregation."
        )

    work = df.copy()

    # Ensure optional canonical columns exist cleanly without mutating caller's DataFrame.
    optional_defaults: tuple[str, ...] = (
        "dataset_id",
        "service",
        "host",
        "component",
        "level",
        "template_id",
        "latency",
        "http_status",
        "label",
    )
    for col in optional_defaults:
        if col not in work.columns:
            work[col] = pd.NA

    # Parse timestamps as UTC; unparseable/missing values become NaT and are dropped.
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    invalid_ts_mask = work["timestamp"].isna()
    dropped_ts = int(invalid_ts_mask.sum())
    if dropped_ts > 0:
        logger.warning(
            "Dropping %d event(s) with missing or invalid timestamps.", dropped_ts
        )
        work = work.loc[~invalid_ts_mask].copy()

    stats["valid_timestamp_events"] = int(len(work))
    stats["dropped_invalid_timestamp_events"] = dropped_ts

    work["dataset_id"] = _normalize_optional_text(
        work["dataset_id"], default=DEFAULT_MISSING_DATASET
    )
    work["service"] = _normalize_optional_text(
        work["service"], default=DEFAULT_MISSING_SERVICE
    )
    work["host"] = _normalize_optional_text(work["host"], default=None)
    work["component"] = _normalize_optional_text(work["component"], default=None)
    work["template_id"] = _normalize_optional_text(work["template_id"], default=None)
    work["level"] = _normalize_severity_series(work["level"])
    work["latency"] = _sanitize_numeric_series(work["latency"], min_value=0.0)
    work["http_status"] = _sanitize_http_status_series(work["http_status"])

    # Preserve ground-truth labels (0 or 1) separately; never used as detection features.
    label_num = _sanitize_numeric_series(work["label"], min_value=0.0, max_value=1.0)
    work["label"] = label_num.where(label_num.isin([0.0, 1.0]), np.nan)

    return work, stats


def discover_entities(df: pd.DataFrame) -> dict[str, list[str]]:
    """Dynamically discover datasets, services, hosts, and components from events.

    Args:
        df: Prepared canonical events DataFrame.

    Returns:
        Dictionary with sorted lists for ``dataset_ids``, ``services``, ``hosts``,
        and ``components``.
    """
    if df.empty:
        return {
            "dataset_ids": [],
            "services": [],
            "hosts": [],
            "components": [],
        }

    def _unique_sorted(col: str) -> list[str]:
        if col not in df.columns:
            return []
        vals = _normalize_optional_text(df[col], default=None).dropna().unique().tolist()
        return sorted(str(v) for v in vals)

    return {
        "dataset_ids": _unique_sorted("dataset_id"),
        "services": _unique_sorted("service"),
        "hosts": _unique_sorted("host"),
        "components": _unique_sorted("component"),
    }


def _smoothed_rarity(
    template_id: Any,
    counts: Counter[str],
    total_n: int,
    alpha: float,
) -> float:
    """Compute R(e) = -log((count(e) + alpha) / (N + alpha * K)) safely."""
    if pd.isna(template_id) or total_n <= 0:
        return np.nan
    k_unique = max(len(counts), 1)
    denom = total_n + alpha * k_unique
    if denom <= 0.0:
        return np.nan
    count_e = counts.get(str(template_id), 0)
    prob = (count_e + alpha) / denom
    if prob <= 0.0:
        return np.nan
    return float(-math.log(prob))


def _build_reference_counts(
    ref_df: pd.DataFrame,
) -> tuple[dict[str, Counter[str]], dict[str, int], dict[tuple[str, str], Counter[str]], dict[tuple[str, str], int]]:
    """Build dataset-level and (dataset_id, service)-level template frequency maps."""
    ds_counts: dict[str, Counter[str]] = {}
    ds_totals: dict[str, int] = {}
    svc_counts: dict[tuple[str, str], Counter[str]] = {}
    svc_totals: dict[tuple[str, str], int] = {}

    valid = ref_df.dropna(subset=["template_id"])
    for ds_id, svc, tid in zip(
        valid["dataset_id"], valid["service"], valid["template_id"]
    ):
        ds_key = str(ds_id)
        svc_key = (ds_key, str(svc))
        t_str = str(tid)

        if ds_key not in ds_counts:
            ds_counts[ds_key] = Counter()
            ds_totals[ds_key] = 0
        ds_counts[ds_key][t_str] += 1
        ds_totals[ds_key] += 1

        if svc_key not in svc_counts:
            svc_counts[svc_key] = Counter()
            svc_totals[svc_key] = 0
        svc_counts[svc_key][t_str] += 1
        svc_totals[svc_key] += 1

    return ds_counts, ds_totals, svc_counts, svc_totals


def compute_template_rarity(
    df: pd.DataFrame,
    *,
    window_col: str = "window_start",
    alpha: float = 1.0,
    min_service_events: int = 10,
    causal: bool = True,
    reference_df: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """Compute smoothed information-content template rarity for each log event.

    Uses ``R(e) = -log((count(e) + alpha) / (N + alpha * K))``.

    Reference population rules:
    * Unrelated datasets are strictly isolated by ``dataset_id``.
    * When a ``(dataset_id, service)`` pair has at least ``min_service_events``
      reference template observations, the service-specific distribution is used;
      otherwise the dataset-level distribution is used.
    * When ``causal=True`` and ``reference_df`` is ``None``, distributions are
      accumulated chronologically window-by-window so future windows never leak into
      earlier windows. For a dataset's very first window (when no prior history
      exists yet), that initial window serves as its own baseline so single-window
      inputs remain computable.

    Args:
        df: Prepared events DataFrame containing ``dataset_id``, ``service``,
            ``template_id``, and ``window_col``.
        window_col: Window timestamp column name.
        alpha: Additive Laplace smoothing constant (must be > 0).
        min_service_events: Minimum template events required before preferring a
            service-specific reference distribution over the dataset distribution.
        causal: Whether to compute rarity chronologically without future leakage.
        reference_df: Optional pre-prepared historical reference events DataFrame.

    Returns:
        ``pd.Series`` of float64 rarity values aligned to ``df.index``.

    Raises:
        ValueError: If ``alpha <= 0`` or ``min_service_events < 1``.
    """
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}.")
    if min_service_events < 1:
        raise ValueError(f"min_service_events must be >= 1, got {min_service_events}.")

    result = pd.Series(np.nan, index=df.index, dtype="float64")
    if df.empty or "template_id" not in df.columns:
        return result

    valid_mask = df["template_id"].notna()
    if not valid_mask.any():
        return result

    if causal and reference_df is None and window_col not in df.columns:
        raise ValueError(
            f"Column '{window_col}' is required when causal=True without reference_df."
        )

    if reference_df is not None or not causal:
        ref_source = reference_df if reference_df is not None else df
        ds_counts, ds_totals, svc_counts, svc_totals = _build_reference_counts(ref_source)
        ds_vals = df.loc[valid_mask, "dataset_id"].astype(str)
        svc_vals = df.loc[valid_mask, "service"].astype(str)
        tid_vals = df.loc[valid_mask, "template_id"].astype(str)
        out_vals = [
            _smoothed_rarity(tid, svc_counts[(ds_k, sv_k)], svc_totals[(ds_k, sv_k)], alpha)
            if svc_totals.get((ds_k, sv_k), 0) >= min_service_events
            else (
                _smoothed_rarity(tid, ds_counts[ds_k], ds_totals[ds_k], alpha)
                if ds_totals.get(ds_k, 0) > 0
                else np.nan
            )
            for ds_k, sv_k, tid in zip(ds_vals, svc_vals, tid_vals)
        ]
        result.loc[valid_mask] = out_vals
        return result

    # Causal chronological evaluation: isolated per dataset_id, advancing window-by-window.
    for _, ds_group in df.groupby("dataset_id", sort=False):
        prior_ds_counts: Counter[str] = Counter()
        prior_ds_total = 0
        prior_svc_counts: dict[str, Counter[str]] = {}
        prior_svc_totals: dict[str, int] = {}

        for _, win_group in ds_group.groupby(window_col, sort=True):
            win_valid = win_group[win_group["template_id"].notna()]
            if win_valid.empty:
                continue

            svcs_arr = win_valid["service"].astype(str).tolist()
            tids_arr = win_valid["template_id"].astype(str).tolist()

            if prior_ds_total == 0:
                init_ds_counts = Counter(tids_arr)
                init_ds_total = len(tids_arr)
                init_svc_counts: dict[str, Counter[str]] = {}
                init_svc_totals: dict[str, int] = {}
                for s_str, t_str in zip(svcs_arr, tids_arr):
                    init_svc_counts.setdefault(s_str, Counter())[t_str] += 1
                    init_svc_totals[s_str] = init_svc_totals.get(s_str, 0) + 1

                scored = [
                    _smoothed_rarity(t_str, init_svc_counts[s_str], init_svc_totals[s_str], alpha)
                    if init_svc_totals.get(s_str, 0) >= min_service_events
                    else _smoothed_rarity(t_str, init_ds_counts, init_ds_total, alpha)
                    for s_str, t_str in zip(svcs_arr, tids_arr)
                ]
            else:
                scored = [
                    _smoothed_rarity(t_str, prior_svc_counts[s_str], prior_svc_totals[s_str], alpha)
                    if prior_svc_totals.get(s_str, 0) >= min_service_events
                    else _smoothed_rarity(t_str, prior_ds_counts, prior_ds_total, alpha)
                    for s_str, t_str in zip(svcs_arr, tids_arr)
                ]

            result.loc[win_valid.index] = scored

            # Update prior counts after scoring this window.
            prior_ds_counts.update(tids_arr)
            prior_ds_total += len(tids_arr)
            for s_str, t_str in zip(svcs_arr, tids_arr):
                prior_svc_counts.setdefault(s_str, Counter())[t_str] += 1
                prior_svc_totals[s_str] = prior_svc_totals.get(s_str, 0) + 1

    return result


def _empty_window_features_dataframe() -> pd.DataFrame:
    """Create an empty window-features DataFrame with the canonical output schema."""
    dtypes: dict[str, str] = {
        "dataset_id": "string",
        "window_start": "datetime64[ns, UTC]",
        "window_end": "datetime64[ns, UTC]",
        "service": "string",
        "primary_host": "string",
        "primary_component": "string",
        "host_count": "int64",
        "component_count": "int64",
        "log_volume": "int64",
        "error_count": "float64",
        "error_rate": "float64",
        "warning_count": "float64",
        "warning_rate": "float64",
        "unique_templates": "float64",
        "template_rarity": "float64",
        "avg_latency": "float64",
        "max_latency": "float64",
        "p95_latency": "float64",
        "http_5xx_count": "float64",
        "http_failure_rate": "float64",
        "label": "float64",
        "anomaly_event_count": "float64",
    }
    series_map = {col: pd.Series(dtype=dtype) for col, dtype in dtypes.items()}
    return pd.DataFrame(series_map, columns=list(ALL_WINDOW_COLUMNS))


def _first_mode(series: pd.Series) -> Any:
    """Return the most common non-null string value, or pd.NA if none exist."""
    non_null = series.dropna()
    if non_null.empty:
        return pd.NA
    counts = non_null.value_counts()
    return str(counts.index[0])


def _aggregate_single_window(group: pd.DataFrame) -> dict[str, Any]:
    """Compute all numerical features for a single (dataset_id, service, window) slice.

    Note:
        ``error_count`` counts events whose normalized severity is in
        ``ERROR_LEVELS`` (``ERROR``, ``CRITICAL``, ``FATAL``), and ``error_rate``
        is ``error_count / n_valid_severity`` rather than ``error_count / log_volume``
        so windows with partially missing severity are not artificially diluted.
    """
    log_volume = int(len(group))

    # Severity metrics: missing severity is NOT zero errors.
    # error_count includes ERROR, CRITICAL, and FATAL; denominator is valid severity count.
    valid_levels = group["level"].dropna()
    n_valid_levels = len(valid_levels)
    if n_valid_levels > 0:
        err_cnt = float(valid_levels.isin(ERROR_LEVELS).sum())
        warn_cnt = float(valid_levels.isin(WARN_LEVELS).sum())
        err_rate = float(err_cnt / n_valid_levels)
        warn_rate = float(warn_cnt / n_valid_levels)
    else:
        err_cnt = np.nan
        warn_cnt = np.nan
        err_rate = np.nan
        warn_rate = np.nan

    # Template metrics
    valid_templates = group["template_id"].dropna()
    if len(valid_templates) > 0:
        unique_templates = float(valid_templates.nunique())
        valid_rarities = group["_event_rarity"].dropna()
        template_rarity = (
            float(valid_rarities.mean()) if len(valid_rarities) > 0 else np.nan
        )
    else:
        unique_templates = np.nan
        template_rarity = np.nan

    # Latency metrics: missing/invalid latency is NOT zero latency.
    valid_latency = group["latency"].dropna()
    if len(valid_latency) > 0:
        avg_latency = float(valid_latency.mean())
        max_latency = float(valid_latency.max())
        p95_latency = float(valid_latency.quantile(0.95))
    else:
        avg_latency = np.nan
        max_latency = np.nan
        p95_latency = np.nan

    # HTTP metrics: missing HTTP status is NOT zero HTTP failures.
    valid_http = group["http_status"].dropna()
    n_http = len(valid_http)
    if n_http > 0:
        http_5xx = float(((valid_http >= 500) & (valid_http <= 599)).sum())
        http_fail = float(((valid_http >= 400) & (valid_http <= 599)).sum())
        http_failure_rate = float(http_fail / n_http)
    else:
        http_5xx = np.nan
        http_failure_rate = np.nan

    # Ground-truth evaluation metadata (never exposed in available_metrics).
    valid_labels = group["label"].dropna()
    if len(valid_labels) > 0:
        anom_events = float((valid_labels == 1.0).sum())
        window_label = 1.0 if anom_events > 0 else 0.0
    else:
        anom_events = np.nan
        window_label = np.nan

    valid_hosts = group["host"].dropna()
    valid_components = group["component"].dropna()

    return {
        "primary_host": _first_mode(valid_hosts),
        "primary_component": _first_mode(valid_components),
        "host_count": int(valid_hosts.nunique()),
        "component_count": int(valid_components.nunique()),
        "log_volume": log_volume,
        "error_count": err_cnt,
        "error_rate": err_rate,
        "warning_count": warn_cnt,
        "warning_rate": warn_rate,
        "unique_templates": unique_templates,
        "template_rarity": template_rarity,
        "avg_latency": avg_latency,
        "max_latency": max_latency,
        "p95_latency": p95_latency,
        "http_5xx_count": http_5xx,
        "http_failure_rate": http_failure_rate,
        "label": window_label,
        "anomaly_event_count": anom_events,
    }


def _compute_window_features_from_prepared(
    prepared: pd.DataFrame,
    offset: pd.DateOffset,
    *,
    alpha: float = 1.0,
    min_service_events: int = 10,
    causal_rarity: bool = True,
    reference_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute window features from an already-prepared canonical events DataFrame (vectorized)."""
    if prepared.empty:
        return _empty_window_features_dataframe()

    work = prepared.copy()
    work["window_start"] = work["timestamp"].dt.floor(offset)

    prep_ref: Optional[pd.DataFrame] = None
    if reference_df is not None:
        prep_ref, _ = prepare_canonical_events(reference_df)

    work["_event_rarity"] = compute_template_rarity(
        work,
        window_col="window_start",
        alpha=alpha,
        min_service_events=min_service_events,
        causal=causal_rarity,
        reference_df=prep_ref,
    )

    # Vectorized indicator columns
    work["_valid_lvl"] = work["level"].notna().astype("int64")
    work["_is_err"] = work["level"].isin(ERROR_LEVELS).astype("int64")
    work["_is_warn"] = work["level"].isin(WARN_LEVELS).astype("int64")
    work["_valid_http"] = work["http_status"].notna().astype("int64")
    work["_http_5xx"] = ((work["http_status"] >= 500) & (work["http_status"] <= 599)).fillna(False).astype("int64")
    work["_http_fail"] = ((work["http_status"] >= 400) & (work["http_status"] <= 599)).fillna(False).astype("int64")
    work["_valid_lbl"] = work["label"].notna().astype("int64")
    work["_anom_lbl"] = (work["label"] == 1.0).fillna(False).astype("int64")

    key_cols = ["dataset_id", "service", "window_start"]
    grouped = work.groupby(key_cols, sort=True, observed=True)

    agg = grouped.agg(
        log_volume=("timestamp", "size"),
        _n_lvl=("_valid_lvl", "sum"),
        _n_err=("_is_err", "sum"),
        _n_warn=("_is_warn", "sum"),
        unique_templates=("template_id", "nunique"),
        template_rarity=("_event_rarity", "mean"),
        avg_latency=("latency", "mean"),
        max_latency=("latency", "max"),
        p95_latency=("latency", lambda s: float(s.dropna().quantile(0.95)) if s.notna().any() else np.nan),
        _n_http=("_valid_http", "sum"),
        _n_5xx=("_http_5xx", "sum"),
        _n_http_fail=("_http_fail", "sum"),
        _n_lbl=("_valid_lbl", "sum"),
        _n_anom=("_anom_lbl", "sum"),
        host_count=("host", "nunique"),
        component_count=("component", "nunique"),
        primary_host=("host", _first_mode),
        primary_component=("component", _first_mode),
    ).reset_index()

    has_lvl = agg["_n_lvl"] > 0
    agg["error_count"] = np.where(has_lvl, agg["_n_err"].astype("float64"), np.nan)
    agg["warning_count"] = np.where(has_lvl, agg["_n_warn"].astype("float64"), np.nan)
    agg["error_rate"] = np.where(has_lvl, agg["_n_err"] / agg["_n_lvl"].where(has_lvl, 1), np.nan)
    agg["warning_rate"] = np.where(has_lvl, agg["_n_warn"] / agg["_n_lvl"].where(has_lvl, 1), np.nan)

    has_tpl = agg["unique_templates"] > 0
    agg["unique_templates"] = np.where(has_tpl, agg["unique_templates"].astype("float64"), np.nan)

    has_http = agg["_n_http"] > 0
    agg["http_5xx_count"] = np.where(has_http, agg["_n_5xx"].astype("float64"), np.nan)
    agg["http_failure_rate"] = np.where(
        has_http, agg["_n_http_fail"] / agg["_n_http"].where(has_http, 1), np.nan
    )

    has_lbl = agg["_n_lbl"] > 0
    agg["anomaly_event_count"] = np.where(has_lbl, agg["_n_anom"].astype("float64"), np.nan)
    agg["label"] = np.where(has_lbl, np.where(agg["_n_anom"] > 0, 1.0, 0.0), np.nan)

    agg["window_start"] = pd.to_datetime(agg["window_start"], utc=True)
    agg["window_end"] = agg["window_start"] + offset

    out = agg[list(ALL_WINDOW_COLUMNS)].copy()
    out["dataset_id"] = out["dataset_id"].astype("string")
    out["service"] = out["service"].astype("string")
    out["primary_host"] = out["primary_host"].astype("string")
    out["primary_component"] = out["primary_component"].astype("string")
    out = out.sort_values(
        by=["dataset_id", "window_start", "service"], kind="mergesort"
    ).reset_index(drop=True)
    return out


def compute_window_features(
    df: pd.DataFrame,
    window_size: str = DEFAULT_WINDOW_SIZE,
    *,
    alpha: float = 1.0,
    min_service_events: int = 10,
    causal_rarity: bool = True,
    reference_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Transform canonical log events into time-windowed numerical features.

    Args:
        df: Canonical log event DataFrame.
        window_size: Pandas time window size (default ``"1min"``).
        alpha: Smoothing constant for template rarity.
        min_service_events: Minimum template events required for service-specific
            rarity reference distribution.
        causal_rarity: If True, compute template rarity chronologically without
            future-data leakage.
        reference_df: Optional prepared historical reference DataFrame for rarity.

    Returns:
        Window-aggregated feature DataFrame sorted by
        ``["dataset_id", "window_start", "service"]``.
    """
    offset = validate_window_size(window_size)
    prepared, _ = prepare_canonical_events(df)
    return _compute_window_features_from_prepared(
        prepared,
        offset,
        alpha=alpha,
        min_service_events=min_service_events,
        causal_rarity=causal_rarity,
        reference_df=reference_df,
    )


def discover_available_metrics(
    window_features: pd.DataFrame,
    candidate_metrics: Sequence[str] = CORE_METRIC_VOCABULARY,
) -> list[str]:
    """Dynamically determine which metrics are genuinely available for downstream use.

    A metric is included only when:
    1. It is not a protected identifier or ground-truth column (e.g. ``label``).
    2. The column exists in ``window_features``.
    3. It contains at least one valid, finite numeric observation (valid zeros
       count as available; all-NaN or all-Inf columns are excluded).

    Args:
        window_features: Output DataFrame from ``compute_window_features``.
        candidate_metrics: Ordered vocabulary of feature column names to evaluate.

    Returns:
        Ordered list of available metric names matching ``window_features`` columns.
    """
    if not isinstance(window_features, pd.DataFrame) or window_features.empty:
        return []

    available: list[str] = []
    seen: set[str] = set()

    for metric in candidate_metrics:
        if metric in seen or metric in _PROTECTED_NON_FEATURE_COLUMNS:
            continue
        seen.add(metric)

        if metric not in window_features.columns:
            continue

        col = window_features[metric]
        if pd.api.types.is_bool_dtype(col):
            continue

        numeric = pd.to_numeric(col, errors="coerce").to_numpy(dtype="float64", copy=False)
        if np.isfinite(numeric).any():
            available.append(metric)

    return available


def _compute_metric_stats(
    window_features: pd.DataFrame, available_metrics: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    """Compute JSON-safe summary statistics for each available metric."""
    stats: dict[str, dict[str, float | int]] = {}
    for metric in available_metrics:
        series = pd.to_numeric(window_features[metric], errors="coerce").to_numpy(
            dtype="float64", copy=False
        )
        finite_vals = series[np.isfinite(series)]
        if len(finite_vals) == 0:
            continue
        stats[metric] = {
            "mean": round(float(np.mean(finite_vals)), 6),
            "min": round(float(np.min(finite_vals)), 6),
            "max": round(float(np.max(finite_vals)), 6),
            "valid_windows": int(len(finite_vals)),
        }
    return stats


def build_baseline_summary(
    events_df: pd.DataFrame,
    window_features: pd.DataFrame,
    window_size: str = DEFAULT_WINDOW_SIZE,
    prep_stats: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Generate the ``baseline_summary.json`` capability contract payload.

    Args:
        events_df: Prepared canonical events DataFrame used for feature generation.
        window_features: Aggregated window features DataFrame.
        window_size: Configured time-window string (e.g. ``"1min"``).
        prep_stats: Optional preparation statistics from ``prepare_canonical_events``.

    Returns:
        JSON-serializable dictionary adhering to the Member 3 / Member 4 contract.
    """
    validate_window_size(window_size)
    entities = discover_entities(events_df)
    available_metrics = discover_available_metrics(window_features)

    has_labels = bool(
        "label" in window_features.columns
        and window_features["label"].dropna().shape[0] > 0
    )

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_ids": entities["dataset_ids"],
        "window_size": window_size.strip(),
        "available_metrics": available_metrics,
        "services": entities["services"],
        "hosts": entities["hosts"],
        "components": entities["components"],
        "total_events": int(len(events_df)),
        "total_windows": int(len(window_features)),
        "has_ground_truth_labels": has_labels,
        "dropped_invalid_timestamp_events": int(
            prep_stats.get("dropped_invalid_timestamp_events", 0)
            if prep_stats is not None
            else 0
        ),
        "metric_stats": _compute_metric_stats(window_features, available_metrics),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return summary


def save_feature_outputs(
    window_features: pd.DataFrame,
    baseline_summary: dict[str, Any],
    parquet_path: Optional[str | Path] = "outputs/window_features.parquet",
    summary_path: Optional[str | Path] = "outputs/baseline_summary.json",
) -> tuple[Optional[Path], Optional[Path]]:
    """Persist ``window_features.parquet`` and/or ``baseline_summary.json`` to disk."""
    pq_file: Optional[Path] = None
    json_file: Optional[Path] = None

    if parquet_path is not None:
        pq_file = Path(parquet_path)
        pq_file.parent.mkdir(parents=True, exist_ok=True)
        window_features.to_parquet(pq_file, index=False, engine="pyarrow")
        logger.info("Saved %d window(s) to %s.", len(window_features), pq_file)

    if summary_path is not None:
        json_file = Path(summary_path)
        json_file.parent.mkdir(parents=True, exist_ok=True)
        with json_file.open("w", encoding="utf-8") as fh:
            json.dump(baseline_summary, fh, indent=2, allow_nan=False)
        logger.info(
            "Saved baseline summary (metrics=%s) to %s.",
            baseline_summary.get("available_metrics", []),
            json_file,
        )

    return pq_file, json_file


def run_feature_engineering(
    df: pd.DataFrame,
    window_size: str = DEFAULT_WINDOW_SIZE,
    *,
    alpha: float = 1.0,
    min_service_events: int = 10,
    causal_rarity: bool = True,
    reference_df: Optional[pd.DataFrame] = None,
    parquet_path: Optional[str | Path] = "outputs/window_features.parquet",
    summary_path: Optional[str | Path] = "outputs/baseline_summary.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full feature-engineering pipeline and optionally persist outputs.

    Args:
        df: Canonical log events DataFrame.
        window_size: Time-window aggregation size (default ``"1min"``).
        alpha: Laplace smoothing constant for template rarity.
        min_service_events: Minimum service events for service-specific rarity.
        causal_rarity: Avoid future-data leakage in template rarity calculation.
        reference_df: Optional historical reference events DataFrame.
        parquet_path: Output Parquet path, or ``None`` to skip writing to disk.
        summary_path: Output JSON summary path, or ``None`` to skip writing to disk.

    Returns:
        Tuple of ``(window_features_df, baseline_summary_dict)``.
    """
    offset = validate_window_size(window_size)
    prepared, prep_stats = prepare_canonical_events(df)
    window_features = _compute_window_features_from_prepared(
        prepared,
        offset,
        alpha=alpha,
        min_service_events=min_service_events,
        causal_rarity=causal_rarity,
        reference_df=reference_df,
    )
    summary = build_baseline_summary(
        prepared,
        window_features,
        window_size=window_size,
        prep_stats=prep_stats,
    )

    if parquet_path is not None or summary_path is not None:
        save_feature_outputs(
            window_features,
            summary,
            parquet_path=parquet_path,
            summary_path=summary_path,
        )

    return window_features, summary


def build_model_ready_dataset(
    window_features: pd.DataFrame,
    *,
    selected_features: Sequence[str] = COMPACT_MODEL_FEATURES,
    parquet_path: Optional[str | Path] = "outputs/model_ready_features.parquet",
    summary_path: Optional[str | Path] = "outputs/model_feature_summary.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a compact, model-ready numerical dataset for Member 3 anomaly detection.

    Preserves identification columns (``dataset_id``, ``service``, ``window_start``)
    and optional evaluation-only ``label`` separately from the selected numerical
    feature columns, without mutating ``window_features`` or fabricating zeros for
    missing observations.

    Args:
        window_features: Window-aggregated DataFrame from ``compute_window_features``.
        selected_features: Ordered numerical model-input feature names.
        parquet_path: Output path for ``model_ready_features.parquet``, or ``None``.
        summary_path: Output path for ``model_feature_summary.json``, or ``None``.

    Returns:
        Tuple of ``(model_ready_df, model_feature_summary_dict)``.
    """
    if not isinstance(window_features, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(window_features).__name__}.")

    missing_ids = [c for c in MODEL_ID_COLUMNS if c not in window_features.columns]
    if missing_ids:
        raise ValueError(f"window_features missing required identifier columns: {missing_ids}")

    # Never allow protected identifiers or ground-truth columns as model-input features.
    validated_features = [
        f
        for f in selected_features
        if f in window_features.columns and f not in _PROTECTED_NON_FEATURE_COLUMNS
    ]

    output_cols: list[str] = list(MODEL_ID_COLUMNS) + validated_features
    has_label = "label" in window_features.columns
    if has_label:
        output_cols.append("label")

    model_df = window_features[output_cols].copy()
    model_df["dataset_id"] = model_df["dataset_id"].astype("string")
    model_df["service"] = model_df["service"].astype("string")
    model_df["window_start"] = pd.to_datetime(model_df["window_start"], utc=True)

    for col in validated_features:
        if col == "log_volume":
            model_df[col] = pd.to_numeric(model_df[col], errors="coerce").astype("int64")
        else:
            num = pd.to_numeric(model_df[col], errors="coerce").astype("float64")
            model_df[col] = num.replace([np.inf, -np.inf], np.nan)

    if has_label:
        lbl = pd.to_numeric(model_df["label"], errors="coerce").astype("float64")
        model_df["label"] = lbl.replace([np.inf, -np.inf], np.nan)

    valid_counts: dict[str, int] = {}
    missing_counts: dict[str, int] = {}
    feature_dtypes: dict[str, str] = {}
    for col in validated_features:
        feature_dtypes[col] = str(model_df[col].dtype)
        n_valid = int(np.isfinite(model_df[col].to_numpy(dtype="float64", copy=False)).sum())
        valid_counts[col] = n_valid
        missing_counts[col] = int(len(model_df) - n_valid)

    dataset_availability: dict[str, list[str]] = {}
    if not model_df.empty:
        for ds_id, ds_group in model_df.groupby("dataset_id", sort=True):
            dataset_availability[str(ds_id)] = discover_available_metrics(
                ds_group, candidate_metrics=validated_features
            )

    datasets = sorted(model_df["dataset_id"].dropna().astype(str).unique().tolist())
    services = sorted(model_df["service"].dropna().astype(str).unique().tolist())

    excluded = {
        feat: EXCLUDED_FEATURE_REASONS.get(
            feat, "Excluded during compact feature selection."
        )
        for feat in FEATURE_COLUMNS
        if feat not in validated_features
    }

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "selected_features": validated_features,
        "identification_columns": list(MODEL_ID_COLUMNS),
        "evaluation_only_columns": ["label"] if has_label else [],
        "feature_dtypes": feature_dtypes,
        "valid_counts": valid_counts,
        "missing_counts": missing_counts,
        "dataset_feature_availability": dataset_availability,
        "total_rows": int(len(model_df)),
        "total_datasets": int(len(datasets)),
        "total_services": int(len(services)),
        "datasets": datasets,
        "services": services,
        "preprocessing_applied": [
            "Dropped events with missing or unparseable timestamps prior to windowing",
            "Aggregated into fixed 1min UTC tumbling windows grouped by (dataset_id, service, window_start)",
            "Normalized severity levels against VALID_LEVELS; error_rate denominator is valid severity count",
            "Replaced negative or infinite numeric values with NaN; preserved genuine zeros",
            "Preserved NaN for unavailable features (never imputed missing values as 0)",
            "Excluded label and anomaly_event_count from selected_features (evaluation only)",
            "Deferred feature scaling/standardization and NaN imputation to Member 3 anomaly detector",
        ],
        "excluded_features": excluded,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    save_feature_outputs(
        model_df,
        summary,
        parquet_path=parquet_path,
        summary_path=summary_path,
    )
    return model_df, summary


def _load_events_file(input_path: Path) -> pd.DataFrame:
    """Load canonical events from Parquet, JSON, or CSV."""
    suffix = input_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(input_path)
    if suffix == ".json":
        return pd.read_json(input_path)
    if suffix == ".csv":
        return pd.read_csv(input_path)
    raise ValueError(f"Unsupported input file format '{suffix}'. Use .parquet, .json, or .csv.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for running feature engineering on a canonical log dataset."""
    parser = argparse.ArgumentParser(
        description="LogPulse Member 2: Dataset-agnostic feature engineering"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to canonical events file (.parquet, .json, or .csv).",
    )
    parser.add_argument(
        "--window-size",
        default=DEFAULT_WINDOW_SIZE,
        help="Time-window size (e.g. 30s, 1min, 5min, 10min). Default: 1min.",
    )
    parser.add_argument(
        "--parquet-out",
        default="outputs/window_features.parquet",
        help="Destination path for window features Parquet.",
    )
    parser.add_argument(
        "--summary-out",
        default="outputs/baseline_summary.json",
        help="Destination path for baseline summary JSON.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    events_df = _load_events_file(Path(args.input))
    _, summary = run_feature_engineering(
        events_df,
        window_size=args.window_size,
        parquet_path=args.parquet_out,
        summary_path=args.summary_out,
    )
    logger.info(
        "Completed feature engineering: %d events -> %d windows; available_metrics=%s",
        summary["total_events"],
        summary["total_windows"],
        summary["available_metrics"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
