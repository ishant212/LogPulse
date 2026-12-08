"""Universal, dataset-agnostic anomaly detection agent for LogPulse (Member 3).

Combines two complementary, explainable detection layers across arbitrary log
datasets and dynamic feature schemas:

1. **Layer 1 — Time-Based Rolling Z-Score (Statistical)**:
   Computes per-``(dataset_id, service)`` rolling mean and standard deviation
   over a configurable time lookback window (default ``10min``) strictly
   excluding the current observation (``closed="left"``), with safe zero-std
   handling, configurable metric directionality, and benign traffic-burst
   suppression.

2. **Layer 2 — Isolation Forest (Multivariate ML)**:
   Trains separate dataset-specific ``Pipeline(SimpleImputer, RobustScaler,
   IsolationForest)`` models on compatible feature profiles. Uses normal
   baseline windows when trustworthy ground-truth labels exist (without ever
   passing labels as model features) and falls back to unsupervised baseline
   trimming when unlabeled.

Both layers are combined through a transparent, non-averaging decision policy
to produce calibrated ``LOW``/``MEDIUM``/``HIGH``/``CRITICAL`` incidents linked
directly to top-K raw log evidence lines from the canonical log dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# Allow running directly via `python agents/anomaly_agent.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from core import config as cfg
    from core.schema import AnomalyRecord
except ImportError:  # pragma: no cover - standalone fallback
    cfg = None  # type: ignore[assignment]
    AnomalyRecord = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

SCHEMA_VERSION: str = "1.0"
MODEL_NAME: str = "rolling_zscore_and_isolation_forest"
SCORE_INTERPRETATION: str = (
    "Relative anomaly score in [0.0, 1.0] derived from rolling Z-score "
    "deviations and inverted Isolation Forest decision_function output; "
    "NOT a probability of a future incident or crash."
)

# Columns that must NEVER enter the model feature matrix or statistical detectors.
PROTECTED_NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        # Identifiers & timestamps
        "dataset_id",
        "dataset",
        "window_start",
        "window_end",
        "timestamp",
        "service",
        "host",
        "primary_host",
        "component",
        "primary_component",
        "source_file",
        "line_id",
        "feature_profile",
        "split",
        # Structural metadata counts
        "host_count",
        "component_count",
        # Ground-truth labels & target columns
        "label",
        "is_anomaly",
        "anomaly_event_count",
        "ground_truth",
        "y_true",
        "target",
        # Prior detector outputs (if re-ingested)
        "rolling_z_flag",
        "rolling_z_max",
        "if_flag",
        "if_score",
        "if_raw_score",
        "anomaly_score",
        "is_flagged",
    }
)

# Default directional rules for rolling Z-score:
# "high" = only upward deviations trigger; "low" = only downward; "both" = |z|.
DEFAULT_METRIC_DIRECTIONS: dict[str, Literal["high", "low", "both"]] = {
    "error_rate": "high",
    "error_count": "high",
    "warning_count": "high",
    "template_rarity": "high",
    "rare_template_count": "high",
    "avg_latency": "high",
    "latency_mean": "high",
    "max_latency": "high",
    "p95_latency": "high",
    "http_5xx_count": "high",
    "http_failure_rate": "high",
    "log_volume": "both",
    "unique_templates": "both",
    "template_count": "both",
}

# Quality/severity/latency metrics used to distinguish benign traffic bursts from incidents.
NON_VOLUME_QUALITY_METRICS: frozenset[str] = frozenset(
    {
        "error_rate",
        "error_count",
        "warning_count",
        "warning_rate",
        "template_rarity",
        "rare_template_count",
        "avg_latency",
        "latency_mean",
        "max_latency",
        "p95_latency",
        "http_5xx_count",
        "http_failure_rate",
    }
)

DRIFT_CANDIDATE_METRICS: frozenset[str] = frozenset(
    {
        "error_rate",
        "warning_rate",
        "template_rarity",
        "avg_latency",
        "p95_latency",
        "max_latency",
        "http_failure_rate",
    }
)

COUNT_LIKE_METRICS: frozenset[str] = frozenset(
    {
        "log_volume",
        "error_count",
        "warning_count",
        "unique_templates",
        "template_count",
        "rare_template_count",
        "http_5xx_count",
    }
)

DEFAULT_OUTPUT_PATH = Path("data/processed/anomalies.json")


def _read_tabular_file(path: Path) -> pd.DataFrame:
    """Read a Parquet, JSON, or CSV file into a pandas DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(
        f"Unsupported file format '{suffix}' for {path}. Use .parquet, .json, or .csv."
    )


def _resolve_default_paths() -> tuple[Optional[Path], Optional[Path]]:
    """Locate existing default feature and log artifacts in the repository."""
    candidate_features = [
        _PROJECT_ROOT / "outputs" / "window_features.parquet",
        _PROJECT_ROOT / "data" / "processed" / "window_features.parquet",
        _PROJECT_ROOT / "data" / "processed" / "mock_window_features.parquet",
    ]
    candidate_logs = [
        _PROJECT_ROOT / "data" / "processed" / "all_datasets_clean.parquet",
        _PROJECT_ROOT / "data" / "processed" / "clean_logs.parquet",
        _PROJECT_ROOT / "data" / "processed" / "mock_clean_logs.parquet",
    ]
    feat_path = next((p for p in candidate_features if p.exists()), None)
    log_path = next((p for p in candidate_logs if p.exists()), None)
    return feat_path, log_path


def _infer_window_step(df: pd.DataFrame) -> pd.Timedelta:
    """Infer window duration from consecutive window_start values, defaulting to 1min."""
    if "window_start" in df.columns and len(df) > 1:
        diffs = (
            df.sort_values("window_start")["window_start"]
            .diff()
            .dropna()
        )
        pos_diffs = diffs[diffs > pd.Timedelta(0)]
        if not pos_diffs.empty:
            return pd.Timedelta(pos_diffs.min())
    return pd.Timedelta(minutes=1)


def _normalize_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize window feature DataFrame columns and timestamps."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"features_df must be a DataFrame, got {type(df).__name__}.")

    work = df.copy()
    if "window_start" not in work.columns and "timestamp" in work.columns:
        work["window_start"] = work["timestamp"]

    required = ["window_start", "service"]
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise ValueError(
            f"Feature dataset missing required columns: {missing}. "
            f"Found columns: {list(work.columns)}"
        )

    if "dataset_id" not in work.columns:
        if "dataset" in work.columns:
            work["dataset_id"] = work["dataset"].astype("string")
        else:
            work["dataset_id"] = "default"
    work["dataset_id"] = (
        work["dataset_id"].astype("string").fillna("default").str.strip()
    )
    work.loc[work["dataset_id"] == "", "dataset_id"] = "default"

    work["service"] = work["service"].astype("string").fillna("unknown").str.strip()
    work.loc[work["service"] == "", "service"] = "unknown"

    work["window_start"] = pd.to_datetime(
        work["window_start"], utc=True, errors="coerce"
    )
    invalid_ws = int(work["window_start"].isna().sum())
    if invalid_ws > 0:
        logger.warning("Dropping %d feature row(s) with invalid window_start.", invalid_ws)
        work = work.dropna(subset=["window_start"]).copy()

    if "window_end" not in work.columns:
        step = _infer_window_step(work)
        logger.info(
            "Feature dataset lacks 'window_end'; inferring window_end = window_start + %s.",
            step,
        )
        work["window_end"] = work["window_start"] + step
    else:
        work["window_end"] = pd.to_datetime(
            work["window_end"], utc=True, errors="coerce"
        )
        if work["window_end"].isna().any():
            step = _infer_window_step(work)
            work["window_end"] = work["window_end"].fillna(work["window_start"] + step)

    if "host" not in work.columns and "primary_host" in work.columns:
        work["host"] = work["primary_host"]

    work = work.sort_values(
        ["dataset_id", "service", "window_start"], kind="mergesort"
    ).reset_index(drop=True)
    return work


def _normalize_logs_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize canonical log records for evidence retrieval."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"logs_df must be a DataFrame, got {type(df).__name__}.")

    work = df.copy()
    required = ["line_id", "timestamp", "service", "raw_msg", "template"]
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise ValueError(
            f"Log dataset missing required columns for evidence extraction: {missing}. "
            f"Found columns: {list(work.columns)}"
        )

    if "dataset_id" not in work.columns:
        if "dataset" in work.columns:
            work["dataset_id"] = work["dataset"].astype("string")
        else:
            work["dataset_id"] = "default"
    work["dataset_id"] = (
        work["dataset_id"].astype("string").fillna("default").str.strip()
    )

    work["service"] = work["service"].astype("string").fillna("unknown").str.strip()
    work.loc[work["service"] == "", "service"] = "unknown"

    if "level" not in work.columns and "severity" in work.columns:
        work["level"] = work["severity"]
    elif "level" in work.columns and "severity" not in work.columns:
        work["severity"] = work["level"]
    elif "level" not in work.columns and "severity" not in work.columns:
        work["level"] = pd.NA
        work["severity"] = pd.NA

    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work = work.dropna(subset=["timestamp"]).sort_values(
        ["dataset_id", "timestamp", "line_id"], kind="mergesort"
    ).reset_index(drop=True)
    return work


def load_data(
    features_path: Optional[str | Path] = None,
    logs_path: Optional[str | Path] = None,
    *,
    features_df: Optional[pd.DataFrame] = None,
    logs_df: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, validate, and chronologically sort window features and clean logs.

    Supports explicit file paths (Parquet, JSON, CSV), pre-loaded DataFrames,
    or automatic discovery of repository artifacts. If clean logs exist without
    pre-computed window features, ``agents.feature_engine.run_feature_engineering``
    is invoked in-memory without overwriting existing repository files.
    """
    default_feat, default_log = _resolve_default_paths()

    if logs_df is None:
        resolved_log = Path(logs_path) if logs_path is not None else default_log
        if resolved_log is None:
            raise FileNotFoundError(
                "No logs file specified and no default clean logs parquet found."
            )
        raw_logs = _read_tabular_file(resolved_log)
    else:
        raw_logs = logs_df

    clean_logs = _normalize_logs_df(raw_logs)

    if features_df is None:
        resolved_feat = Path(features_path) if features_path is not None else default_feat
        if resolved_feat is not None:
            raw_features = _read_tabular_file(resolved_feat)
        else:
            logger.info(
                "No pre-computed window_features file found; generating features "
                "in-memory via agents.feature_engine."
            )
            from agents.feature_engine import run_feature_engineering

            raw_features, _ = run_feature_engineering(
                clean_logs, parquet_path=None, summary_path=None
            )
    else:
        raw_features = features_df

    clean_features = _normalize_features_df(raw_features)
    return clean_features, clean_logs


def select_features(
    df: pd.DataFrame,
    *,
    exclude_cols: Optional[Sequence[str]] = None,
    min_non_null_ratio: float = 0.10,
    min_non_null_count: int = 3,
) -> dict[str, Any]:
    """Dynamically identify usable numerical model features in a DataFrame.

    Strictly excludes identifiers, timestamps, ground-truth labels, and any
    columns starting with ``z_score_``. Handles missing optional columns and
    all-NaN metrics gracefully without failing.
    """
    excluded_set = set(PROTECTED_NON_FEATURE_COLUMNS)
    if exclude_cols:
        excluded_set.update(exclude_cols)

    features_used: list[str] = []
    unavailable_features: dict[str, str] = {}
    feature_stats: dict[str, dict[str, float | int]] = {}
    n_rows = len(df)

    for col in df.columns:
        if col in excluded_set or str(col).startswith("z_score_"):
            continue
        series = df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            continue

        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", copy=False)
        finite = arr[np.isfinite(arr)]
        n_valid = int(len(finite))

        if n_valid == 0:
            unavailable_features[col] = "all_missing"
            continue
        if n_rows >= min_non_null_count and n_valid < min_non_null_count:
            unavailable_features[col] = f"too_few_valid_values ({n_valid}<{min_non_null_count})"
            continue
        if n_rows >= 10 and (n_valid / n_rows) < min_non_null_ratio:
            unavailable_features[col] = (
                f"below_coverage_threshold ({n_valid}/{n_rows}={n_valid / n_rows:.2%})"
            )
            continue

        std_val = float(np.std(finite))
        if std_val <= 1e-12:
            unavailable_features[col] = "zero_variance"
            continue

        features_used.append(col)
        feature_stats[col] = {
            "valid_count": n_valid,
            "missing_count": int(n_rows - n_valid),
            "median": round(float(np.median(finite)), 6),
            "mean": round(float(np.mean(finite)), 6),
            "std": round(std_val, 6),
        }

    return {
        "features_used": features_used,
        "unavailable_features": unavailable_features,
        "feature_stats": feature_stats,
    }


def _compute_dataset_fallback_scales(
    df: pd.DataFrame, features: Sequence[str]
) -> dict[str, float]:
    """Compute conservative positive fallback std scales per feature for zero-std baselines."""
    scales: dict[str, float] = {}
    for feat in features:
        arr = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype="float64", copy=False)
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            scales[feat] = 1.0
            continue
        med = float(np.median(finite))
        mad_std = 1.4826 * float(np.median(np.abs(finite - med)))
        iqr_std = (float(np.quantile(finite, 0.75)) - float(np.quantile(finite, 0.25))) / 1.349
        base = mad_std if mad_std > 1e-6 else iqr_std
        if feat in COUNT_LIKE_METRICS:
            scales[feat] = max(base, 1.0)
        elif "rate" in feat:
            scales[feat] = max(base, 0.05)
        else:
            scales[feat] = max(base, 0.1 * max(abs(med), 1.0))
    return scales


def _directional_z_value(
    signed_z: float,
    direction: Literal["high", "low", "both"],
) -> float:
    """Convert signed Z-score to directional exceedance magnitude."""
    if not np.isfinite(signed_z):
        return 0.0
    if direction == "high":
        return max(0.0, signed_z)
    if direction == "low":
        return max(0.0, -signed_z)
    return abs(signed_z)


def calculate_rolling_zscore(
    df: pd.DataFrame,
    features: Sequence[str],
    *,
    rolling_window: str = "10min",
    z_threshold: float = 3.0,
    min_periods: int = 3,
    method: Literal["standard", "mad", "auto"] = "auto",
    skew_threshold: float = 2.0,
    metric_directions: Optional[Mapping[str, Literal["high", "low", "both"]]] = None,
    suppress_benign_volume_bursts: bool = True,
) -> pd.DataFrame:
    """Compute causal time-based rolling Z-scores grouped by (dataset_id, service).

    Strictly excludes the current observation (and any observations at or after
    the current timestamp) from its rolling baseline over ``[t - rolling_window, t)``,
    so missing windows, stale observations, and uneven sampling intervals are
    handled accurately by timestamp.

    Supports:
    - ``method="standard"``: Rolling mean and standard deviation.
    - ``method="mad"``: Rolling median and scaled MAD (``1.4826 * MAD``), with
      rolling std fallback when >50% of window observations share a single value.
    - ``method="auto"``: Selects ``"mad"`` per feature when training/baseline
      skewness ``|skew| >= skew_threshold``, otherwise ``"standard"``.
    """
    if z_threshold <= 0:
        raise ValueError("z_threshold must be strictly positive.")
    if min_periods < 1:
        raise ValueError("min_periods must be >= 1.")
    if method not in ("standard", "mad", "auto"):
        raise ValueError(f"Unsupported rolling Z-score method '{method}'. Use 'standard', 'mad', or 'auto'.")

    win_delta = pd.Timedelta(rolling_window)
    if win_delta <= pd.Timedelta(0):
        raise ValueError("rolling_window must be strictly positive.")
    win_ns = int(win_delta.as_unit("ns").value)

    work = df.copy()
    directions = {**DEFAULT_METRIC_DIRECTIONS, **(metric_directions or {})}

    for feat in features:
        work[f"z_score_{feat}"] = np.nan

    work["rolling_z_flag"] = False
    work["rolling_z_max"] = 0.0
    work["rolling_z_triggers"] = [[] for _ in range(len(work))]
    work["rolling_z_metrics"] = [[] for _ in range(len(work))]
    work["rolling_z_methods"] = [{} for _ in range(len(work))]
    work["rolling_z_has_baseline"] = False
    work["benign_volume_burst"] = False

    if work.empty or not features:
        return work

    # Precompute fallback scales and auto-method choices per dataset using train split only if present
    ds_scales: dict[str, dict[str, float]] = {}
    ds_methods: dict[str, dict[str, str]] = {}
    for ds_id, ds_grp in work.groupby("dataset_id", sort=False):
        ds_key = str(ds_id)
        if "split" in ds_grp.columns and (ds_grp["split"] == "train").any():
            ref_grp = ds_grp[ds_grp["split"] == "train"]
        else:
            ref_grp = ds_grp
        ds_scales[ds_key] = _compute_dataset_fallback_scales(ref_grp, features)
        m_map: dict[str, str] = {}
        for feat in features:
            if method in ("standard", "mad"):
                m_map[feat] = method
            else:
                vals_ref = pd.to_numeric(ref_grp[feat], errors="coerce").dropna()
                skew_val = abs(float(vals_ref.skew())) if len(vals_ref) >= 3 else 0.0
                m_map[feat] = "mad" if skew_val >= skew_threshold else "standard"
        ds_methods[ds_key] = m_map

    for (ds_id, _svc), svc_grp in work.groupby(["dataset_id", "service"], sort=False):
        ordered = svc_grp.sort_values("window_start", kind="mergesort")
        orig_indices = ordered.index
        ts_ns = pd.DatetimeIndex(ordered["window_start"]).as_unit("ns").asi8
        ds_key = str(ds_id)
        scales = ds_scales.get(ds_key, {})
        methods_map = ds_methods.get(ds_key, {})

        svc_has_baseline = np.zeros(len(ordered), dtype=bool)

        for feat in features:
            cur_arr = pd.to_numeric(ordered[feat], errors="coerce").to_numpy(dtype="float64")
            z_out = np.full(len(ordered), np.nan, dtype="float64")
            fallback_scale = scales.get(feat, 1.0)
            feat_method = methods_map.get(feat, "standard")

            for i in range(len(ordered)):
                if not np.isfinite(cur_arr[i]):
                    continue
                t_i = ts_ns[i]
                # Strictly causal [t_i - win_ns, t_i): excludes current & future timestamps
                left = int(np.searchsorted(ts_ns, t_i - win_ns, side="left"))
                right = int(np.searchsorted(ts_ns, t_i, side="left"))
                if right <= left:
                    continue
                hist_slice = cur_arr[left:right]
                valid_hist = hist_slice[np.isfinite(hist_slice)]
                if len(valid_hist) < min_periods:
                    continue

                svc_has_baseline[i] = True
                if feat_method == "mad":
                    center = float(np.median(valid_hist))
                    mad_val = float(np.median(np.abs(valid_hist - center)))
                    scale = 1.4826 * mad_val
                    if scale <= 1e-9:
                        std_hist = float(np.std(valid_hist, ddof=0))
                        scale = std_hist if std_hist > 1e-9 else 0.0
                else:
                    center = float(np.mean(valid_hist))
                    scale = float(np.std(valid_hist, ddof=0))

                diff = cur_arr[i] - center
                if abs(diff) <= 1e-12:
                    z_out[i] = 0.0
                    continue

                if not np.isfinite(scale) or scale <= 1e-9:
                    rel_floor = (
                        0.1 * max(abs(center), 1.0)
                        if feat not in COUNT_LIKE_METRICS and "rate" not in feat
                        else fallback_scale
                    )
                    eff_scale = max(fallback_scale, rel_floor, 1e-6)
                else:
                    eff_scale = scale

                z_out[i] = float(np.clip(diff / eff_scale, -25.0, 25.0))

            work.loc[orig_indices, f"z_score_{feat}"] = z_out

        work.loc[orig_indices, "rolling_z_has_baseline"] = svc_has_baseline
        for idx in orig_indices:
            work.at[idx, "rolling_z_methods"] = dict(methods_map)

    # Evaluate triggers row-by-row using directional rules and benign burst check
    non_volume_present = [f for f in features if f in NON_VOLUME_QUALITY_METRICS]
    for idx, row in work.iterrows():
        triggered_metrics: list[str] = []
        trigger_msgs: list[str] = []
        max_dir_z = 0.0
        max_non_vol_z = 0.0
        methods_map = row.get("rolling_z_methods") or {}

        for feat in features:
            z_val = row[f"z_score_{feat}"]
            if not np.isfinite(z_val):
                continue
            direction = directions.get(feat, "both")
            dir_z = _directional_z_value(float(z_val), direction)
            if dir_z > max_dir_z:
                max_dir_z = dir_z
            if feat in NON_VOLUME_QUALITY_METRICS and dir_z > max_non_vol_z:
                max_non_vol_z = dir_z
            if dir_z >= z_threshold:
                triggered_metrics.append(feat)
                m_tag = methods_map.get(feat, "standard")
                trigger_msgs.append(
                    f"{feat} ({m_tag}) Z-score = {float(z_val):+.2f} (|z|={dir_z:.2f} >= {z_threshold:.1f})"
                )

        # Suppress harmless traffic bursts where ONLY log_volume spikes while quality metrics stay normal
        is_benign_burst = False
        if (
            suppress_benign_volume_bursts
            and len(features) >= 2
            and len(non_volume_present) >= 1
            and set(triggered_metrics) == {"log_volume"}
        ):
            err_rate_val = row.get("error_rate", np.nan)
            err_ok = (not np.isfinite(err_rate_val)) or (float(err_rate_val) <= 0.02)
            if max_non_vol_z < 1.5 and err_ok:
                is_benign_burst = True

        work.at[idx, "rolling_z_max"] = round(float(max_dir_z), 4)
        work.at[idx, "benign_volume_burst"] = is_benign_burst
        if triggered_metrics and not is_benign_burst:
            work.at[idx, "rolling_z_flag"] = True
            work.at[idx, "rolling_z_triggers"] = trigger_msgs
            work.at[idx, "rolling_z_metrics"] = triggered_metrics

    return work


def calculate_gradual_drift(
    df: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    *,
    ewma_span: int = 4,
    cusum_k: float = 0.75,
    cusum_h: float = 5.0,
    slope_window: int = 5,
    min_baseline_windows: int = 8,
    min_r2: float = 0.75,
    max_gap: str = "30min",
    rebaseline_after: int = 30,
    metric_directions: Optional[Mapping[str, Literal["high", "low", "both"]]] = None,
) -> pd.DataFrame:
    """Layer 1b: Causal gradual-drift detection (EWMA + one-sided CUSUM + OLS slope).

    Catches slow-burn degradations (memory leaks, creeping latency, rising warning
    rates) that chase a short rolling mean and never cross a single-window Z >= 3.0.

    A silence longer than ``max_gap`` restarts the baseline (creeping change only
    means something across neighbouring windows), and a shift still flagged after
    ``rebaseline_after`` windows becomes part of the baseline.
    """
    work = _normalize_features_df(df) if not df.empty else df.copy()
    work["drift_flag"] = False
    work["drift_score"] = 0.0
    work["drift_triggers"] = [[] for _ in range(len(work))]
    work["drift_metrics"] = [[] for _ in range(len(work))]

    if work.empty:
        return work

    directions = {**DEFAULT_METRIC_DIRECTIONS, **(metric_directions or {})}
    if features is None:
        candidate_feats = [f for f in select_features(work)["features_used"] if f in DRIFT_CANDIDATE_METRICS]
    else:
        candidate_feats = [f for f in features if f in work.columns and f in DRIFT_CANDIDATE_METRICS]

    if not candidate_feats:
        return work

    for (_ds_id, _svc), svc_grp in work.groupby(["dataset_id", "service"], sort=False):
        ordered = svc_grp.sort_values("window_start", kind="mergesort")
        orig_indices = ordered.index
        n = len(ordered)
        if n < min_baseline_windows + 2:
            continue
        times = list(pd.to_datetime(ordered["window_start"], utc=True))
        gap_limit = pd.Timedelta(max_gap)

        svc_flags = np.zeros(n, dtype=bool)
        svc_scores = np.zeros(n, dtype="float64")
        svc_triggers: list[list[str]] = [[] for _ in range(n)]
        svc_metrics: list[list[str]] = [[] for _ in range(n)]

        for feat in candidate_feats:
            arr = pd.to_numeric(ordered[feat], errors="coerce").to_numpy(dtype="float64")
            direction = directions.get(feat, "high")
            cusum = 0.0
            valid_history: list[float] = []
            normal_history: list[float] = []
            alpha = 2.0 / (ewma_span + 1.0)
            ewma_val: Optional[float] = None
            is_rate = "rate" in feat
            flagged_run = 0
            previous_time = None

            for i in range(n):
                val = arr[i]
                if not np.isfinite(val):
                    continue

                if previous_time is not None and times[i] - previous_time > gap_limit:
                    cusum, valid_history, normal_history, ewma_val, flagged_run = 0.0, [], [], None, 0
                previous_time = times[i]

                if len(normal_history) < min_baseline_windows:
                    valid_history.append(float(val))
                    normal_history.append(float(val))
                    ewma_val = float(val) if ewma_val is None else (alpha * float(val) + (1.0 - alpha) * ewma_val)
                    continue

                # Use unflagged history excluding the most recent ewma_span points so slow ramps don't pollute baseline
                if len(normal_history) >= min_baseline_windows + ewma_span:
                    base_slice = normal_history[:-ewma_span][-30:]
                else:
                    base_slice = normal_history[-30:]
                base_arr = np.asarray(base_slice, dtype="float64")
                base_center = float(np.median(base_arr))
                mad = float(np.median(np.abs(base_arr - base_center)))
                std_base = float(np.std(base_arr, ddof=0))
                min_floor = 0.02 if is_rate else max(0.05 * max(abs(base_center), 1.0), 1e-4)
                base_scale = max(1.4826 * mad, std_base, min_floor)

                raw_z = (float(val) - base_center) / base_scale
                dir_z = _directional_z_value(raw_z, direction)
                ewma_val = alpha * float(val) + (1.0 - alpha) * (ewma_val if ewma_val is not None else float(val))
                ewma_z = _directional_z_value((ewma_val - base_center) / base_scale, direction)

                # One-sided CUSUM accumulation for sustained moderate shifts, with faster decay on recovery
                if dir_z <= 0.25:
                    cusum = max(0.0, cusum - 1.0)
                else:
                    cusum = min(cusum_h * 2.0, max(0.0, cusum + (dir_z - cusum_k)))

                min_delta = 0.025 if is_rate else max(0.10 * max(abs(base_center), 1.0), 1e-4)
                ewma_shift_ok = ewma_z >= 1.5 and abs(ewma_val - base_center) >= min_delta

                # Trailing OLS slope + R^2 over recent valid values
                recent = valid_history[-(slope_window - 1) :] + [float(val)]
                slope_hit = False
                slope_val = 0.0
                r2_val = 0.0
                if len(recent) >= slope_window:
                    x = np.arange(len(recent), dtype="float64")
                    y = np.asarray(recent, dtype="float64")
                    x_c = x - x.mean()
                    y_c = y - y.mean()
                    denom = float(np.dot(x_c, x_c))
                    if denom > 0:
                        slope_val = float(np.dot(x_c, y_c) / denom)
                        ss_tot = float(np.dot(y_c, y_c))
                        y_hat = y.mean() + slope_val * x_c
                        ss_res = float(np.sum((y - y_hat) ** 2))
                        r2_val = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
                        pos_dir = (slope_val > 0) if direction != "low" else (slope_val < 0)
                        if pos_dir and r2_val >= min_r2 and ewma_shift_ok:
                            slope_hit = True

                cusum_hit = cusum >= cusum_h and dir_z >= 1.25 and ewma_shift_ok
                if cusum_hit or slope_hit:
                    svc_flags[i] = True
                    svc_metrics[i].append(feat)
                    local_score = min(0.92, max(0.45, 0.35 + 0.10 * min(cusum, 6.0) + 0.20 * r2_val))
                    if local_score > svc_scores[i]:
                        svc_scores[i] = local_score
                    parts: list[str] = []
                    if cusum_hit:
                        parts.append(f"CUSUM={cusum:.2f} (shift={dir_z:+.2f}s)")
                    if slope_hit:
                        parts.append(f"slope={slope_val:+.3f}/win (R2={r2_val:.2f})")
                    svc_triggers[i].append(f"Gradual drift on {feat}: {', '.join(parts)}")
                    flagged_run += 1
                    if flagged_run > rebaseline_after:
                        normal_history.append(float(val))
                else:
                    flagged_run = 0
                    normal_history.append(float(val))

                valid_history.append(float(val))

        work.loc[orig_indices, "drift_flag"] = svc_flags
        work.loc[orig_indices, "drift_score"] = np.round(svc_scores, 4)
        for pos, idx in enumerate(orig_indices):
            work.at[idx, "drift_triggers"] = svc_triggers[pos]
            work.at[idx, "drift_metrics"] = svc_metrics[pos]

    return work


def run_rolling_zscore_from_prepared(
    prepared_path: str | Path = "outputs/training_prepared_features.parquet",
    config_path: str | Path = "outputs/training_feature_config.json",
    *,
    rolling_window: str = "10min",
    z_threshold: float = 3.0,
    min_periods: int = 3,
    method: Literal["standard", "mad", "auto"] = "auto",
    skew_threshold: float = 2.0,
    suppress_benign_volume_bursts: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Phase 3 causal Rolling Z-Score detection on prepared training artifacts."""
    df = pd.read_parquet(prepared_path)
    cfg_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    ds_cfg = cfg_data.get("datasets", {})

    scored_frames: list[pd.DataFrame] = []
    per_dataset_summary: dict[str, dict[str, Any]] = {}

    for ds_id, ds_grp in df.groupby("dataset_id", sort=True, observed=False):
        ds_key = str(ds_id)
        feats = ds_cfg.get(ds_key, {}).get("selected_features")
        if not feats:
            feats = select_features(ds_grp)["features_used"]

        ds_res = calculate_rolling_zscore(
            ds_grp,
            feats,
            rolling_window=rolling_window,
            z_threshold=z_threshold,
            min_periods=min_periods,
            method=method,
            skew_threshold=skew_threshold,
            suppress_benign_volume_bursts=suppress_benign_volume_bursts,
        )
        scored_frames.append(ds_res)

        n_total = len(ds_res)
        n_baseline = int(ds_res["rolling_z_has_baseline"].sum())
        n_flagged = int(ds_res["rolling_z_flag"].sum())
        n_suppressed = int(ds_res["benign_volume_burst"].sum())
        per_dataset_summary[ds_key] = {
            "total_windows": n_total,
            "windows_with_baseline": n_baseline,
            "insufficient_history_windows": n_total - n_baseline,
            "baseline_coverage_pct": round(100.0 * n_baseline / n_total, 2) if n_total else 0.0,
            "flagged_windows": n_flagged,
            "benign_volume_bursts_suppressed": n_suppressed,
            "features_evaluated": list(feats),
            "methods_by_feature": ds_res["rolling_z_methods"].iloc[0] if n_total else {},
        }

    scored_all = pd.concat(scored_frames, ignore_index=True) if scored_frames else df.copy()
    return scored_all, {
        "rolling_window": rolling_window,
        "z_threshold": z_threshold,
        "min_periods": min_periods,
        "method": method,
        "total_windows": int(len(scored_all)),
        "total_with_baseline": int(scored_all["rolling_z_has_baseline"].sum()) if not scored_all.empty else 0,
        "total_flagged": int(scored_all["rolling_z_flag"].sum()) if not scored_all.empty else 0,
        "total_benign_bursts_suppressed": int(scored_all["benign_volume_burst"].sum()) if not scored_all.empty else 0,
        "datasets": per_dataset_summary,
    }


def _select_training_indices(
    ds_df: pd.DataFrame,
    features: Sequence[str],
    *,
    label_col: Optional[str],
    baseline_strategy: str,
    contamination: float | str,
    random_state: int,
) -> tuple[pd.Index, str]:
    """Select clean baseline training rows without ever leaking labels into X."""
    if baseline_strategy in ("auto", "labels_if_available") and label_col and label_col in ds_df.columns:
        lbl = pd.to_numeric(ds_df[label_col], errors="coerce")
        normal_mask = lbl == 0
        n_normal = int(normal_mask.sum())
        if n_normal >= 10:
            return ds_df.index[normal_mask], f"ground_truth_normal_only ({n_normal} rows)"

    if baseline_strategy == "all_windows" or len(ds_df) < 15:
        return ds_df.index, f"all_available_windows ({len(ds_df)} rows)"

    # Unsupervised baseline trimming: exclude top contamination fraction before final fit
    trim_frac = float(contamination) if isinstance(contamination, (int, float)) else 0.05
    trim_frac = min(max(trim_frac, 0.01), 0.25)

    X_raw = ds_df[list(features)].apply(pd.to_numeric, errors="coerce").astype("float64")
    pre_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "iforest",
                IsolationForest(
                    contamination=trim_frac,
                    n_estimators=100,
                    random_state=random_state,
                ),
            ),
        ]
    )
    preds = pre_pipe.fit_predict(X_raw)
    inlier_mask = preds == 1
    if int(inlier_mask.sum()) >= 10:
        return (
            ds_df.index[inlier_mask],
            f"unsupervised_trimmed_baseline ({int(inlier_mask.sum())}/{len(ds_df)} rows)",
        )
    return ds_df.index, f"all_available_windows ({len(ds_df)} rows)"


def _normalize_if_scores(decision_scores: np.ndarray) -> np.ndarray:
    """Convert sklearn decision_function (lower = more anomalous) into [0, 1].

    ``decision_function == 0.0`` (sklearn's decision threshold) maps to ``0.5``;
    negative (anomalous) scores map smoothly into ``(0.5, 1.0]`` and positive
    (normal) scores map smoothly into ``[0.0, 0.5)``.
    """
    # Inverted raw score: higher => more anomalous
    inverted = -np.asarray(decision_scores, dtype="float64")
    # Logistic calibration centered at 0.0 with slope 8.0 for crisp separation
    logits = np.clip(inverted * 8.0, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def run_isolation_forest(
    df: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    *,
    contamination: float | Literal["auto"] = 0.05,
    normal_contamination: float | Literal["auto"] = 0.01,
    n_estimators: int = 200,
    random_state: int = 42,
    baseline_strategy: Literal["auto", "labels_if_available", "unsupervised_trim", "all_windows"] = "auto",
    label_col: Optional[str] = None,
    min_samples: int = 15,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Fit and score dataset-specific Isolation Forest pipelines.

    Fits separate ``Pipeline(SimpleImputer, RobustScaler, IsolationForest)``
    models per ``dataset_id`` using only numerical features available for that
    dataset. When a ``split`` column is present, preprocessing and model fitting
    use ``split == "train"`` rows exclusively to prevent test-set leakage.
    """
    work = df.copy()
    work["if_flag"] = False
    work["if_score"] = 0.0
    work["if_raw_score"] = 0.0

    # Auto-detect evaluation-only label column if caller didn't specify
    resolved_label_col = label_col
    if resolved_label_col is None:
        for cand in ("is_anomaly", "label"):
            if cand in work.columns and work[cand].notna().any():
                resolved_label_col = cand
                break

    dataset_profiles: dict[str, dict[str, Any]] = {}
    if work.empty:
        return work, dataset_profiles

    has_split = "split" in work.columns
    for ds_id, ds_grp in work.groupby("dataset_id", sort=True):
        ds_key = str(ds_id)
        if features is not None:
            sel = select_features(
                ds_grp[[c for c in ds_grp.columns if c in features or c in PROTECTED_NON_FEATURE_COLUMNS]]
            )
            ds_features = [f for f in features if f in sel["features_used"]]
            unavailable = sel["unavailable_features"]
        else:
            sel = select_features(ds_grp)
            ds_features = sel["features_used"]
            unavailable = sel["unavailable_features"]

        if has_split and (ds_grp["split"] == "excluded_ml").all():
            reason = f"excluded_ml (insufficient training windows: {len(ds_grp)})"
            logger.warning("Skipping Isolation Forest for dataset '%s': %s.", ds_key, reason)
            dataset_profiles[ds_key] = {
                "features_used": ds_features,
                "unavailable_features": unavailable,
                "training_strategy": f"skipped ({reason})",
                "total_windows": int(len(ds_grp)),
            }
            continue

        train_pool = ds_grp[ds_grp["split"] == "train"] if has_split and (ds_grp["split"] == "train").any() else ds_grp

        if len(train_pool) < min_samples or len(ds_features) == 0:
            reason = (
                f"insufficient_samples ({len(train_pool)}<{min_samples})"
                if len(train_pool) < min_samples
                else "no_usable_numeric_features"
            )
            logger.warning("Skipping Isolation Forest for dataset '%s': %s.", ds_key, reason)
            dataset_profiles[ds_key] = {
                "features_used": ds_features,
                "unavailable_features": unavailable,
                "training_strategy": f"skipped ({reason})",
                "total_windows": int(len(ds_grp)),
            }
            continue

        train_idx, train_desc = _select_training_indices(
            train_pool,
            ds_features,
            label_col=resolved_label_col,
            baseline_strategy=baseline_strategy,
            contamination=contamination,
            random_state=random_state,
        )

        # When training exclusively on labeled normal data, use normal_contamination
        is_clean_supervised = train_desc.startswith("ground_truth_normal_only")
        fit_contam: float | str = normal_contamination if is_clean_supervised else contamination

        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=n_estimators,
                        contamination=fit_contam,
                        random_state=random_state,
                    ),
                ),
            ]
        )

        X_train = train_pool.loc[train_idx, ds_features].apply(pd.to_numeric, errors="coerce").astype("float64")
        X_all = ds_grp[ds_features].apply(pd.to_numeric, errors="coerce").astype("float64")

        pipeline.fit(X_train)
        raw_decision = pipeline.decision_function(X_all)
        preds = pipeline.predict(X_all)
        norm_scores = _normalize_if_scores(raw_decision)

        work.loc[ds_grp.index, "if_raw_score"] = np.round(raw_decision, 6)
        work.loc[ds_grp.index, "if_score"] = np.round(norm_scores, 6)
        work.loc[ds_grp.index, "if_flag"] = preds == -1

        dataset_profiles[ds_key] = {
            "features_used": ds_features,
            "unavailable_features": unavailable,
            "training_strategy": train_desc,
            "contamination_used": fit_contam,
            "total_windows": int(len(ds_grp)),
            "train_pool_windows": int(len(train_pool)),
        }

    return work, dataset_profiles


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_isolation_forest_bundle(
    bundle: dict[str, Any],
    artifact_path: str | Path,
) -> Path:
    """Persist a trained Isolation Forest pipeline and its exact feature metadata."""
    out = Path(artifact_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    return out


def load_isolation_forest_bundle(
    artifact_path: str | Path,
    *,
    allowed_dir: Optional[str | Path] = None,
    expected_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Load a persisted Isolation Forest model bundle with path & SHA-256 verification."""
    path = Path(artifact_path).resolve()
    if allowed_dir is not None:
        base = Path(allowed_dir).resolve()
        if not path.is_relative_to(base):
            raise ValueError(f"Refusing to load model outside allowed directory {base}: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    if expected_sha256 is not None:
        actual = _file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(f"Model integrity check failed for {path}: sha256 mismatch")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "features" not in bundle:
        raise ValueError(f"Invalid model bundle structure in {path}")
    return bundle


def predict_with_isolation_forest_bundle(
    df: pd.DataFrame,
    bundle: Mapping[str, Any],
) -> pd.DataFrame:
    """Run leakage-free inference with a saved Isolation Forest bundle.

    Validates that all trained feature columns exist in ``df``, aligns columns
    to the exact training feature order, and applies the saved median imputer,
    RobustScaler, and IsolationForest.
    """
    features: list[str] = list(bundle["features"])
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(
            f"Input DataFrame missing required features for model '{bundle.get('dataset_id')}': {missing}"
        )

    work = df.copy()
    if work.empty:
        work["if_raw_score"] = pd.Series(dtype="float64")
        work["if_score"] = pd.Series(dtype="float64")
        work["if_flag"] = pd.Series(dtype="bool")
        return work

    X = work[features].apply(pd.to_numeric, errors="coerce").astype("float64")
    pipeline: Pipeline = bundle["pipeline"]
    raw_decision = pipeline.decision_function(X)
    preds = pipeline.predict(X)
    norm_scores = _normalize_if_scores(raw_decision)

    work["if_raw_score"] = np.round(raw_decision, 6)
    work["if_score"] = np.round(norm_scores, 6)
    work["if_flag"] = preds == -1
    return work


def train_and_evaluate_isolation_forest_from_prepared(
    prepared_path: str | Path = "outputs/training_prepared_features.parquet",
    config_path: str | Path = "outputs/training_feature_config.json",
    *,
    models_dir: str | Path = "models",
    contamination: float = 0.05,
    normal_contamination: float = 0.01,
    n_estimators: int = 200,
    random_state: int = 42,
    min_train_samples: int = 15,
) -> dict[str, Any]:
    """Phase 4 entrypoint: train per-dataset Isolation Forests on chronological train splits,
    save pipeline artifacts under ``models/``, and evaluate strictly on ``split == 'test'``.
    """
    df = pd.read_parquet(prepared_path)
    cfg_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    ds_cfg = cfg_data.get("datasets", {})
    models_root = Path(models_dir)
    models_root.mkdir(parents=True, exist_ok=True)

    registry_datasets: dict[str, dict[str, Any]] = {}
    trained_models: list[str] = []
    excluded_datasets: dict[str, str] = {}
    test_evaluations: dict[str, dict[str, Any]] = {}

    for ds_id, ds_grp in df.groupby("dataset_id", sort=True, observed=False):
        ds_key = str(ds_id)
        cfg_entry = ds_cfg.get(ds_key, {})
        ds_features = list(cfg_entry.get("selected_features") or [])
        profile_name = cfg_entry.get("feature_profile", "unknown")

        if not cfg_entry.get("ml_eligible", True) or (ds_grp["split"] == "excluded_ml").all():
            reason = cfg_entry.get("exclusion_reason") or f"excluded_ml ({len(ds_grp)} total windows)"
            excluded_datasets[ds_key] = reason
            registry_datasets[ds_key] = {
                "status": "excluded",
                "reason": reason,
                "feature_profile": profile_name,
                "selected_features": ds_features,
                "total_windows": int(len(ds_grp)),
            }
            continue

        train_df = ds_grp[ds_grp["split"] == "train"].copy()
        test_df = ds_grp[ds_grp["split"] == "test"].copy()
        if len(train_df) < min_train_samples or len(ds_features) == 0:
            reason = f"insufficient_train_rows ({len(train_df)} < {min_train_samples})"
            excluded_datasets[ds_key] = reason
            registry_datasets[ds_key] = {
                "status": "excluded",
                "reason": reason,
                "feature_profile": profile_name,
                "selected_features": ds_features,
                "total_windows": int(len(ds_grp)),
            }
            continue

        # Select clean normal train rows when trustworthy ground-truth labels exist in train
        lbl_tr = pd.to_numeric(train_df["label"], errors="coerce") if "label" in train_df.columns else pd.Series(dtype="float64")
        normal_mask = lbl_tr == 0
        if int(normal_mask.sum()) >= min_train_samples:
            fit_df = train_df.loc[normal_mask]
            fit_contam = normal_contamination
            train_strategy = f"train_ground_truth_normal_only ({int(normal_mask.sum())}/{len(train_df)} train rows)"
        else:
            fit_df = train_df
            fit_contam = contamination
            train_strategy = f"train_chronological_unsupervised ({len(train_df)} train rows)"

        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=n_estimators,
                        contamination=fit_contam,
                        random_state=random_state,
                    ),
                ),
            ]
        )

        # Explicitly restrict input matrix strictly to selected numerical features
        X_fit = fit_df[ds_features].apply(pd.to_numeric, errors="coerce").astype("float64")
        pipeline.fit(X_fit)

        imputer: SimpleImputer = pipeline.named_steps["imputer"]
        scaler: RobustScaler = pipeline.named_steps["scaler"]
        artifact_path = models_root / f"{ds_key}_isolation_forest.joblib"
        bundle = {
            "schema_version": SCHEMA_VERSION,
            "dataset_id": ds_key,
            "feature_profile": profile_name,
            "features": ds_features,
            "pipeline": pipeline,
            "training_strategy": train_strategy,
            "contamination": fit_contam,
            "n_estimators": n_estimators,
            "random_state": random_state,
            "train_rows_fitted": int(len(fit_df)),
            "train_split_rows": int(len(train_df)),
            "test_split_rows": int(len(test_df)),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        save_isolation_forest_bundle(bundle, artifact_path)
        artifact_sha256 = _file_sha256(artifact_path)
        trained_models.append(ds_key)

        registry_datasets[ds_key] = {
            "status": "trained",
            "artifact_path": str(artifact_path).replace("\\", "/"),
            "sha256": artifact_sha256,
            "feature_profile": profile_name,
            "selected_features": ds_features,
            "training_strategy": train_strategy,
            "contamination": fit_contam,
            "n_estimators": n_estimators,
            "random_state": random_state,
            "train_split_rows": int(len(train_df)),
            "train_rows_fitted": int(len(fit_df)),
            "test_split_rows": int(len(test_df)),
            "imputer_medians": {
                f: round(float(v), 6) for f, v in zip(ds_features, imputer.statistics_)
            },
            "scaler_center": {
                f: round(float(v), 6) for f, v in zip(ds_features, scaler.center_)
            },
            "scaler_scale": {
                f: round(float(v), 6) for f, v in zip(ds_features, scaler.scale_)
            },
        }

        # Chronological held-out test evaluation
        scored_test = predict_with_isolation_forest_bundle(test_df, bundle)
        scores_arr = scored_test["if_score"].to_numpy(dtype="float64")
        preds_arr = scored_test["if_flag"].astype(bool).to_numpy()

        eval_entry: dict[str, Any] = {
            "test_windows": int(len(scored_test)),
            "flagged_windows": int(preds_arr.sum()),
            "flagged_rate_pct": round(100.0 * float(preds_arr.mean()), 2) if len(preds_arr) else 0.0,
            "score_distribution": {
                "min": round(float(np.min(scores_arr)), 4),
                "median": round(float(np.median(scores_arr)), 4),
                "p95": round(float(np.quantile(scores_arr, 0.95)), 4),
                "max": round(float(np.max(scores_arr)), 4),
            },
        }

        has_test_labels = "label" in scored_test.columns and scored_test["label"].notna().any()
        if has_test_labels:
            valid_lbl = scored_test[scored_test["label"].notna()]
            y_true = (pd.to_numeric(valid_lbl["label"], errors="coerce") > 0).astype(int).to_numpy()
            y_pred = valid_lbl["if_flag"].astype(bool).astype(int).to_numpy()
            y_score = valid_lbl["if_score"].to_numpy(dtype="float64")
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            n_pos = int(y_true.sum())
            eval_entry["labeled_evaluation"] = {
                "evaluated_windows": int(len(valid_lbl)),
                "true_positives_in_test": n_pos,
                "true_negatives_in_test": int((y_true == 0).sum()),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "false_positive_rate": round(fpr, 4),
                "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) > 0 else None,
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4) if n_pos > 0 else None,
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4) if n_pos > 0 else None,
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4) if n_pos > 0 else None,
                "pr_auc": round(float(average_precision_score(y_true, y_score)), 4) if n_pos > 0 else None,
                "note": (
                    "Full supervised metrics computed on held-out chronological test split."
                    if n_pos > 0
                    else "Test split contains 0 positive anomaly examples; precision/recall/F1/PR-AUC are undefined and omitted. Only false-positive rate and specificity are meaningful."
                ),
            }
        else:
            eval_entry["labeled_evaluation"] = None
            eval_entry["note"] = "Unlabeled dataset: flags are relative unsupervised outlier scores, not verified true positives."

        test_evaluations[ds_key] = eval_entry

    registry_payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_prepared_features": str(prepared_path).replace("\\", "/"),
        "source_feature_config": str(config_path).replace("\\", "/"),
        "hyperparameters": {
            "n_estimators": n_estimators,
            "unlabeled_contamination": contamination,
            "labeled_normal_contamination": normal_contamination,
            "random_state": random_state,
            "min_train_samples": min_train_samples,
            "contamination_interpretation": (
                "For unlabeled datasets, contamination sets the expected proportion of outliers "
                "in the chronological training baseline (defining the decision_function=0 offset). "
                "For datasets with verified normal training labels, normal_contamination sets a small "
                "false-alarm tail budget on known-normal training windows."
            ),
        },
        "trained_models": trained_models,
        "excluded_datasets": excluded_datasets,
        "datasets": registry_datasets,
        "chronological_test_evaluations": test_evaluations,
    }
    registry_path = models_root / "model_registry.json"
    registry_path.write_text(json.dumps(registry_payload, indent=2), encoding="utf-8")
    return registry_payload


def align_detector_outputs(
    z_df: pd.DataFrame,
    if_df: pd.DataFrame,
) -> pd.DataFrame:
    """Align Rolling Z-Score (Layer 1) and Isolation Forest (Layer 2) outputs
    using stable window keys ``(dataset_id, service, window_start)`` rather
    than positional row order. Deduplicates keys if present so no window is
    counted twice.
    """
    key_cols = ["dataset_id", "service", "window_start"]
    for name, frame in (("z_df", z_df), ("if_df", if_df)):
        missing = [c for c in key_cols if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} missing alignment key columns: {missing}")

    z_clean = z_df.copy()
    if_clean = if_df.copy()
    z_clean["window_start"] = pd.to_datetime(z_clean["window_start"], utc=True)
    if_clean["window_start"] = pd.to_datetime(if_clean["window_start"], utc=True)

    z_clean = z_clean.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
    if_clean = if_clean.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)

    if_cols = [c for c in ("if_flag", "if_score", "if_raw_score", "if_status") if c in if_clean.columns]
    merged = z_clean.merge(
        if_clean[key_cols + if_cols],
        on=key_cols,
        how="left",
        validate="one_to_one",
    )
    if "if_flag" in merged.columns:
        merged["if_flag"] = merged["if_flag"].fillna(False).astype(bool)
    else:
        merged["if_flag"] = False
    if "if_status" not in merged.columns:
        merged["if_status"] = np.where(merged["if_score"].notna(), "evaluated", "model_excluded")
    return merged


DEFAULT_SEVERITY_RULES: dict[str, float] = {
    "combined_critical_z": 5.0,
    "combined_critical_if": 0.70,
    "combined_critical_error_rate": 0.50,
    "combined_critical_error_z": 4.0,
    "stat_high_z": 6.0,
    "if_high_score": 0.75,
    "if_medium_score": 0.58,
}


def combine_detection_results(
    df: pd.DataFrame,
    *,
    features_by_dataset: Optional[Mapping[str, Sequence[str]]] = None,
    suppress_benign_volume_bursts: bool = True,
    severity_rules: Optional[Mapping[str, float]] = None,
) -> pd.DataFrame:
    """Combine Layer 1 (Rolling Z-Score) and Layer 2 (Isolation Forest) results.

    Never averages incompatible raw scores. Preserves individual detector
    outputs and availability statuses separately, enforces unique
    ``(dataset_id, service, window_start)`` keys, applies the 4-way decision
    matrix, and distinguishes statistical feature triggers from model-level
    Isolation Forest detections.
    """
    rules = {**DEFAULT_SEVERITY_RULES, **(severity_rules or {})}
    work = df.copy()
    key_cols = [c for c in ("dataset_id", "service", "window_start") if c in work.columns]
    if len(key_cols) == 3:
        work = work.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)

    z_score_cols = [c for c in work.columns if str(c).startswith("z_score_")]
    has_baseline_col = "rolling_z_has_baseline" in work.columns
    has_if_status_col = "if_status" in work.columns

    detection_types: list[str] = []
    severity_tags: list[str] = []
    combined_scores: list[float] = []
    detectors_list: list[list[str]] = []
    trigger_reasons_list: list[list[str]] = []
    stat_features_list: list[list[str]] = []
    mv_detected_list: list[bool] = []
    mv_note_list: list[Optional[str]] = []
    z_status_list: list[str] = []
    if_status_list: list[str] = []
    flagged_list: list[bool] = []
    clean_z_max: list[float] = []

    for _, row in work.iterrows():
        ds_id = str(row.get("dataset_id", "default"))
        ds_feats = list(features_by_dataset.get(ds_id, [])) if features_by_dataset else []

        # Determine Layer 1 availability explicitly
        if has_baseline_col:
            z_has_base = bool(row.get("rolling_z_has_baseline", False))
        else:
            z_has_base = any(
                row.get(c) is not None and np.isfinite(row.get(c)) for c in z_score_cols
            )
        z_status = "evaluated" if z_has_base else "insufficient_history"

        # Determine Layer 2 availability explicitly
        if has_if_status_col:
            if_stat = str(row.get("if_status") or "model_excluded")
        else:
            if_raw_check = row.get("if_score", np.nan)
            if_stat = "evaluated" if (if_raw_check is not None and np.isfinite(if_raw_check)) else "model_excluded"

        z_flag = bool(row.get("rolling_z_flag", False)) if z_has_base else False
        drift_flag = bool(row.get("drift_flag", False))
        drift_score = float(row.get("drift_score", 0.0) or 0.0)
        if_flag = bool(row.get("if_flag", False)) if if_stat == "evaluated" else False

        raw_z_max = row.get("rolling_z_max", np.nan)
        z_max = float(raw_z_max) if (z_has_base and raw_z_max is not None and np.isfinite(raw_z_max)) else np.nan
        raw_if_score = row.get("if_score", np.nan)
        if_score = float(raw_if_score) if (if_stat == "evaluated" and raw_if_score is not None and np.isfinite(raw_if_score)) else np.nan
        is_benign_burst = bool(row.get("benign_volume_burst", False))

        # Suppress Isolation Forest flag if window was identified as a benign volume-only burst
        if suppress_benign_volume_bursts and is_benign_burst and not z_flag and not drift_flag and if_flag:
            z_vol = row.get("z_score_log_volume", np.nan)
            other_non_vol_high = any(
                np.isfinite(row.get(f"z_score_{f}", np.nan))
                and abs(float(row[f"z_score_{f}"])) >= 1.5
                for f in ds_feats
                if f in NON_VOLUME_QUALITY_METRICS
            )
            err_val = row.get("error_rate", np.nan)
            err_ok = (not np.isfinite(err_val)) or (float(err_val) <= 0.02)
            if np.isfinite(z_vol) and float(z_vol) > 0 and not other_non_vol_high and err_ok:
                if_flag = False

        z_norm = (1.0 - math.exp(-max(0.0, z_max) / 4.0)) if np.isfinite(z_max) else 0.0
        if_for_rank = if_score if np.isfinite(if_score) else 0.0

        triggered: list[str] = []
        stat_feats = list(row.get("rolling_z_metrics") or []) if z_flag else []
        if drift_flag:
            for df_m in (row.get("drift_metrics") or []):
                if df_m not in stat_feats:
                    stat_feats.append(df_m)
        reasons: list[str] = list(row.get("rolling_z_triggers") or []) if z_flag else []
        if drift_flag:
            reasons.extend(list(row.get("drift_triggers") or []))
        mv_note: Optional[str] = None

        if (z_flag or drift_flag) and if_flag:
            det_type = "COMBINED_ANOMALY"
            triggered = (["rolling_zscore"] if z_flag else []) + (["gradual_drift"] if drift_flag else []) + ["isolation_forest"]
            mv_note = "Model-level multivariate outlier across profile features (no individual feature attribution claimed by Isolation Forest)"
            reasons.append(f"Isolation Forest model-level multivariate outlier (score={if_score:.2f})")
            base_stat = max(z_norm if z_flag else 0.0, drift_score if drift_flag else 0.0)
            score = round(min(1.0, 0.50 * base_stat + 0.50 * if_score + 0.10), 4)
            err_val = row.get("error_rate", np.nan)
            is_critical = (
                (z_flag and z_max >= rules["combined_critical_z"] and if_score >= rules["combined_critical_if"])
                or (
                    np.isfinite(err_val)
                    and float(err_val) >= rules["combined_critical_error_rate"]
                    and z_max >= rules["combined_critical_error_z"]
                )
            )
            severity = "CRITICAL" if is_critical else "HIGH"
            flagged = True
        elif z_flag:
            det_type = "STATISTICAL_ANOMALY"
            triggered = ["rolling_zscore"] + (["gradual_drift"] if drift_flag else [])
            if if_stat != "evaluated":
                reasons.append(f"Isolation Forest unavailable ({if_stat})")
            score = (
                round(min(0.95, max(0.45, 0.70 * max(z_norm, drift_score) + 0.30 * if_for_rank)), 4)
                if np.isfinite(if_score)
                else round(min(0.95, max(0.45, max(z_norm, drift_score))), 4)
            )
            severity = "HIGH" if z_max >= rules["stat_high_z"] else "MEDIUM"
            flagged = True
        elif drift_flag:
            det_type = "DRIFT_ANOMALY"
            triggered = ["gradual_drift"]
            score = round(min(0.92, max(0.45, drift_score)), 4)
            severity = "HIGH" if drift_score >= 0.75 else "MEDIUM"
            flagged = True
        elif if_flag:
            det_type = "MULTIVARIATE_ANOMALY"
            triggered = ["isolation_forest"]
            mv_note = "Model-level multivariate outlier across profile features (no individual feature attribution claimed by Isolation Forest)"
            reasons.append(f"Isolation Forest model-level multivariate outlier (score={if_score:.2f})")
            if z_status != "evaluated":
                reasons.append("Rolling Z-Score unavailable (insufficient historical baseline)")
            score = round(min(0.92, max(0.40, if_score)), 4)
            if if_score >= rules["if_high_score"]:
                severity = "HIGH"
            elif if_score >= rules["if_medium_score"]:
                severity = "MEDIUM"
            else:
                severity = "LOW"
            flagged = True
        else:
            det_type = "NORMAL"
            if np.isfinite(z_max) and np.isfinite(if_score):
                score = round(min(0.39, 0.50 * z_norm + 0.50 * if_score), 4)
            elif np.isfinite(if_score):
                score = round(min(0.39, if_score), 4)
            elif np.isfinite(z_max):
                score = round(min(0.39, z_norm), 4)
            else:
                score = 0.0
            severity = "LOW"
            flagged = False

        detection_types.append(det_type)
        severity_tags.append(severity)
        combined_scores.append(score)
        detectors_list.append(triggered)
        trigger_reasons_list.append(reasons)
        stat_features_list.append(stat_feats)
        mv_detected_list.append(bool(if_flag))
        mv_note_list.append(mv_note)
        z_status_list.append(z_status)
        if_status_list.append(if_stat)
        flagged_list.append(flagged)
        clean_z_max.append(round(z_max, 4) if np.isfinite(z_max) else np.nan)

    work["rolling_z_max"] = clean_z_max
    work["rolling_z_status"] = z_status_list
    work["if_status"] = if_status_list
    work["detection_type"] = detection_types
    work["severity_tag"] = severity_tags
    work["anomaly_score"] = combined_scores
    work["detectors_triggered"] = detectors_list
    work["statistical_trigger_features"] = stat_features_list
    work["multivariate_detection"] = mv_detected_list
    work["multivariate_attribution"] = mv_note_list
    work["trigger_reasons"] = trigger_reasons_list
    work["is_flagged"] = flagged_list
    return work


def run_combined_detection_from_saved(
    prepared_path: str | Path = "outputs/training_prepared_features.parquet",
    config_path: str | Path = "outputs/training_feature_config.json",
    registry_path: str | Path = "models/model_registry.json",
    *,
    rolling_window: str = "10min",
    z_threshold: float = 3.0,
    min_periods: int = 3,
    method: Literal["standard", "mad", "auto"] = "auto",
    suppress_benign_volume_bursts: bool = True,
    severity_rules: Optional[Mapping[str, float]] = None,
    output_parquet_path: Optional[str | Path] = "outputs/combined_detections.parquet",
    output_summary_path: Optional[str | Path] = "outputs/combined_detection_summary.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Phase 5 entrypoint: align Phase 3 Rolling Z-Score and Phase 4 saved Isolation Forest
    predictions on ``(dataset_id, service, window_start)`` and apply the combined decision matrix.
    """
    prep_df = pd.read_parquet(prepared_path)
    cfg_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    ds_cfg = cfg_data.get("datasets", {})
    reg_datasets = registry.get("datasets", {})

    # Layer 1: Phase 3 Rolling Z-Score
    z_scored, z_summary = run_rolling_zscore_from_prepared(
        prepared_path,
        config_path,
        rolling_window=rolling_window,
        z_threshold=z_threshold,
        min_periods=min_periods,
        method=method,
        suppress_benign_volume_bursts=suppress_benign_volume_bursts,
    )

    # Layer 2: Inference using saved Phase 4 Isolation Forest bundles
    if_frames: list[pd.DataFrame] = []
    features_by_dataset: dict[str, list[str]] = {}
    for ds_id, ds_grp in prep_df.groupby("dataset_id", sort=True, observed=False):
        ds_key = str(ds_id)
        features_by_dataset[ds_key] = list(ds_cfg.get(ds_key, {}).get("selected_features") or [])
        reg_entry = reg_datasets.get(ds_key, {})
        if reg_entry.get("status") == "trained" and reg_entry.get("artifact_path"):
            bundle = load_isolation_forest_bundle(
                reg_entry["artifact_path"],
                allowed_dir=Path(registry_path).parent,
                expected_sha256=reg_entry.get("sha256"),
            )
            scored_ds = predict_with_isolation_forest_bundle(ds_grp, bundle)
            scored_ds["if_status"] = "evaluated"
        else:
            scored_ds = ds_grp.copy()
            scored_ds["if_raw_score"] = np.nan
            scored_ds["if_score"] = np.nan
            scored_ds["if_flag"] = False
            scored_ds["if_status"] = "model_excluded"
        if_frames.append(scored_ds)

    if_scored = pd.concat(if_frames, ignore_index=True) if if_frames else prep_df.copy()

    # Align strictly by stable key (dataset_id, service, window_start)
    aligned = align_detector_outputs(z_scored, if_scored)
    combined = combine_detection_results(
        aligned,
        features_by_dataset=features_by_dataset,
        suppress_benign_volume_bursts=suppress_benign_volume_bursts,
        severity_rules=severity_rules,
    )

    if output_parquet_path is not None:
        pq_out = Path(output_parquet_path)
        pq_out.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(pq_out, index=False, engine="pyarrow")

    by_method = combined["detection_type"].value_counts().to_dict()
    by_severity = combined[combined["is_flagged"]]["severity_tag"].value_counts().to_dict()
    by_dataset: dict[str, dict[str, int]] = {}
    for ds_id, ds_grp in combined.groupby("dataset_id", sort=True, observed=False):
        counts = ds_grp["detection_type"].value_counts().to_dict()
        by_dataset[str(ds_id)] = {
            "total_windows": int(len(ds_grp)),
            "total_flagged": int(ds_grp["is_flagged"].sum()),
            "COMBINED_ANOMALY": int(counts.get("COMBINED_ANOMALY", 0)),
            "STATISTICAL_ANOMALY": int(counts.get("STATISTICAL_ANOMALY", 0)),
            "MULTIVARIATE_ANOMALY": int(counts.get("MULTIVARIATE_ANOMALY", 0)),
            "NORMAL": int(counts.get("NORMAL", 0)),
            "insufficient_z_baseline": int((ds_grp["rolling_z_status"] == "insufficient_history").sum()),
            "if_status": str(ds_grp["if_status"].iloc[0]) if len(ds_grp) else "unknown",
        }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_windows": int(len(combined)),
        "total_flagged": int(combined["is_flagged"].sum()),
        "by_detection_type": {str(k): int(v) for k, v in by_method.items()},
        "flagged_by_severity": {str(k): int(v) for k, v in by_severity.items()},
        "rolling_z_status_counts": {
            str(k): int(v) for k, v in combined["rolling_z_status"].value_counts().items()
        },
        "if_status_counts": {
            str(k): int(v) for k, v in combined["if_status"].value_counts().items()
        },
        "benign_bursts_suppressed": int(z_summary.get("total_benign_bursts_suppressed", 0)),
        "by_dataset": by_dataset,
    }
    if output_summary_path is not None:
        js_out = Path(output_summary_path)
        js_out.parent.mkdir(parents=True, exist_ok=True)
        js_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return combined, summary


def _severity_priority(level_val: Any) -> int:
    """Rank log severity for evidence ordering (lower number = higher priority)."""
    if level_val is None or pd.isna(level_val):
        return 3
    lvl = str(level_val).strip().upper()
    if lvl in ("FATAL", "CRITICAL"):
        return 0
    if lvl in ("ERROR", "ERR"):
        return 1
    if lvl in ("WARN", "WARNING"):
        return 2
    return 3


def _rank_and_format_evidence(
    matched: pd.DataFrame,
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Deduplicate, rank by severity & rarity, and format matched log lines."""
    if matched.empty or top_k <= 0:
        return []

    work = matched.drop_duplicates(subset=["line_id", "timestamp", "raw_msg"], keep="first").copy()
    lvl_col = "level" if "level" in work.columns else ("severity" if "severity" in work.columns else None)
    work["_sev_rank"] = work[lvl_col].map(_severity_priority) if lvl_col else 3

    if "template" in work.columns:
        tpl_counts = work["template"].fillna("").value_counts()
        work["_tpl_freq"] = work["template"].fillna("").map(tpl_counts)
    else:
        work["_tpl_freq"] = 1

    work = work.sort_values(
        ["_sev_rank", "_tpl_freq", "timestamp", "line_id"], kind="mergesort"
    ).head(top_k)

    evidence: list[dict[str, Any]] = []
    for rec in work.to_dict(orient="records"):
        raw_lid = rec["line_id"]
        line_id: int | str = int(raw_lid) if isinstance(raw_lid, (np.integer, int)) else str(raw_lid)

        lvl_raw = rec.get("level")
        sev_raw = rec.get("severity")
        resolved_sev = (
            str(sev_raw)
            if sev_raw is not None and not pd.isna(sev_raw)
            else (str(lvl_raw) if lvl_raw is not None and not pd.isna(lvl_raw) else None)
        )
        tpl_val = rec.get("template")
        tid_val = rec.get("template_id")
        host_val = rec.get("host")
        src_val = rec.get("source_file")

        ev_item: dict[str, Any] = {
            "line_id": line_id,
            "timestamp": pd.Timestamp(rec["timestamp"]).isoformat(),
            "service": str(rec["service"]),
            "level": resolved_sev,
            "severity": resolved_sev,
            "template": None if tpl_val is None or pd.isna(tpl_val) else str(tpl_val),
            "raw_msg": str(rec["raw_msg"]),
            "template_id": None if tid_val is None or pd.isna(tid_val) else str(tid_val),
            "host": None if host_val is None or pd.isna(host_val) else str(host_val),
            "source_file": None if src_val is None or pd.isna(src_val) else str(src_val),
        }
        evidence.append(ev_item)
    return evidence


def build_evidence_index(
    logs_df: pd.DataFrame,
) -> dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray]]:
    """Pre-index logs by ``(dataset_id, service)`` sorted by UTC timestamp
    for ``O(log N)`` binary-search window evidence lookup.
    """
    if logs_df.empty:
        return {}

    work = logs_df.copy()
    if "dataset_id" not in work.columns:
        work["dataset_id"] = work["dataset"].astype("string") if "dataset" in work.columns else "default"
    work["dataset_id"] = work["dataset_id"].astype("string").fillna("default").str.strip()
    work.loc[work["dataset_id"] == "", "dataset_id"] = "default"

    work["service"] = work["service"].astype("string").fillna("unknown").str.strip()
    work.loc[work["service"] == "", "service"] = "unknown"

    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work = work.dropna(subset=["timestamp"]).copy()

    index: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray]] = {}
    for (ds_id, svc), grp in work.groupby(["dataset_id", "service"], sort=False):
        ordered = grp.sort_values(["timestamp", "line_id"], kind="mergesort").reset_index(drop=True)
        ts_ns = pd.DatetimeIndex(ordered["timestamp"]).as_unit("ns").asi8
        index[(str(ds_id), str(svc))] = (ordered, ts_ns)
    return index


def extract_evidence(
    anomaly_row: Mapping[str, Any] | pd.Series,
    logs_df: pd.DataFrame,
    *,
    top_k: int = 3,
    evidence_index: Optional[Mapping[tuple[str, str], tuple[pd.DataFrame, np.ndarray]]] = None,
) -> list[dict[str, Any]]:
    """Retrieve up to ``top_k`` genuine log records inside the anomalous window.

    Matches strictly on ``dataset_id``, ``service``, and
    ``window_start <= timestamp < window_end`` without fabricating relationships.
    """
    if top_k <= 0 or (logs_df.empty and not evidence_index):
        return []

    win_start = pd.to_datetime(anomaly_row["window_start"], utc=True)
    win_end = pd.to_datetime(anomaly_row["window_end"], utc=True)
    service = str(anomaly_row["service"]).strip() or "unknown"
    ds_id = str(anomaly_row.get("dataset_id", "default")).strip() or "default"

    if evidence_index is not None:
        entry = evidence_index.get((ds_id, service))
        if entry is None:
            return []
        grp_df, ts_ns = entry
        lo = int(np.searchsorted(ts_ns, int(win_start.as_unit("ns").value), side="left"))
        hi = int(np.searchsorted(ts_ns, int(win_end.as_unit("ns").value), side="left"))
        if hi <= lo:
            return []
        matched = grp_df.iloc[lo:hi]
        return _rank_and_format_evidence(matched, top_k=top_k)

    mask = (
        (logs_df["service"].astype("string").fillna("unknown") == service)
        & (logs_df["timestamp"] >= win_start)
        & (logs_df["timestamp"] < win_end)
    )
    if "dataset_id" in logs_df.columns and ds_id != "default":
        mask = mask & (logs_df["dataset_id"].astype("string").fillna("default") == ds_id)

    return _rank_and_format_evidence(logs_df.loc[mask], top_k=top_k)


def extract_evidence_batch(
    combined_df: pd.DataFrame,
    logs_df: pd.DataFrame,
    *,
    top_k: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract up to ``top_k`` original log records for every flagged anomaly.

    Uses a pre-indexed ``(dataset_id, service)`` timestamp lookup to avoid
    scanning the full log dataset per anomaly, enforces exclusive ``window_end``,
    prevents duplicate evidence per anomaly, and marks unmatched anomalies with
    ``evidence_status = 'unavailable'``.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    flagged = (
        combined_df[combined_df["is_flagged"]].copy()
        if "is_flagged" in combined_df.columns
        else combined_df.copy()
    )
    if not flagged.empty:
        flagged = flagged.sort_values(
            ["anomaly_score", "window_start", "dataset_id", "service"],
            ascending=[False, True, True, True],
            kind="mergesort",
        ).reset_index(drop=True)

    ev_index = build_evidence_index(logs_df)
    rows_out: list[dict[str, Any]] = []
    with_ev_count = 0
    without_ev_count = 0
    partial_ev_count = 0
    total_lines = 0
    by_dataset: dict[str, dict[str, Any]] = {}
    by_detection_type: dict[str, dict[str, Any]] = {}

    for seq_idx, (_, anom) in enumerate(flagged.iterrows(), start=1):
        ds_id = str(anom.get("dataset_id", "default"))
        det_type = str(anom.get("detection_type", "UNKNOWN"))
        sev_tag = str(anom.get("severity_tag", "LOW"))
        service = str(anom.get("service", "unknown"))
        win_start = pd.to_datetime(anom["window_start"], utc=True)
        win_end = pd.to_datetime(anom["window_end"], utc=True)
        anom_id = f"anom_{seq_idx:06d}"
        inc_id = f"INC-{seq_idx:04d}"
        host_val = anom.get("primary_host") if "primary_host" in anom else anom.get("host")
        host_str = None if host_val is None or pd.isna(host_val) else str(host_val)

        matched_ev = extract_evidence(
            anom, logs_df, top_k=top_k, evidence_index=ev_index
        )
        n_matched = len(matched_ev)
        ev_status = "available" if n_matched > 0 else "unavailable"

        ds_bucket = by_dataset.setdefault(
            ds_id,
            {"flagged_anomalies": 0, "with_evidence": 0, "without_evidence": 0, "log_lines_retrieved": 0},
        )
        det_bucket = by_detection_type.setdefault(
            det_type,
            {"flagged_anomalies": 0, "with_evidence": 0, "without_evidence": 0, "log_lines_retrieved": 0},
        )
        ds_bucket["flagged_anomalies"] += 1
        det_bucket["flagged_anomalies"] += 1

        if n_matched > 0:
            with_ev_count += 1
            if n_matched < top_k:
                partial_ev_count += 1
            total_lines += n_matched
            ds_bucket["with_evidence"] += 1
            ds_bucket["log_lines_retrieved"] += n_matched
            det_bucket["with_evidence"] += 1
            det_bucket["log_lines_retrieved"] += n_matched

            for rank_i, ev in enumerate(matched_ev, start=1):
                rows_out.append(
                    {
                        "anomaly_id": anom_id,
                        "incident_id": inc_id,
                        "dataset_id": ds_id,
                        "service": service,
                        "primary_host": host_str,
                        "window_start": win_start,
                        "window_end": win_end,
                        "detection_type": det_type,
                        "severity_tag": sev_tag,
                        "anomaly_score": float(anom.get("anomaly_score", 0.0)),
                        "evidence_status": ev_status,
                        "evidence_count": n_matched,
                        "evidence_rank": rank_i,
                        "line_id": str(ev["line_id"]),
                        "log_timestamp": pd.to_datetime(ev["timestamp"], utc=True),
                        "severity": ev["severity"],
                        "level": ev["level"],
                        "template_id": ev.get("template_id"),
                        "template": ev["template"],
                        "raw_msg": ev["raw_msg"],
                        "log_host": ev.get("host"),
                        "source_file": ev.get("source_file"),
                    }
                )
        else:
            without_ev_count += 1
            ds_bucket["without_evidence"] += 1
            det_bucket["without_evidence"] += 1
            rows_out.append(
                {
                    "anomaly_id": anom_id,
                    "incident_id": inc_id,
                    "dataset_id": ds_id,
                    "service": service,
                    "primary_host": host_str,
                    "window_start": win_start,
                    "window_end": win_end,
                    "detection_type": det_type,
                    "severity_tag": sev_tag,
                    "anomaly_score": float(anom.get("anomaly_score", 0.0)),
                    "evidence_status": "unavailable",
                    "evidence_count": 0,
                    "evidence_rank": pd.NA,
                    "line_id": pd.NA,
                    "log_timestamp": pd.NaT,
                    "severity": pd.NA,
                    "level": pd.NA,
                    "template_id": pd.NA,
                    "template": pd.NA,
                    "raw_msg": pd.NA,
                    "log_host": pd.NA,
                    "source_file": pd.NA,
                }
            )

    cols = [
        "anomaly_id", "incident_id", "dataset_id", "service", "primary_host",
        "window_start", "window_end", "detection_type", "severity_tag", "anomaly_score",
        "evidence_status", "evidence_count", "evidence_rank",
        "line_id", "log_timestamp", "severity", "level", "template_id",
        "template", "raw_msg", "log_host", "source_file",
    ]
    ev_df = pd.DataFrame(rows_out, columns=cols)
    if not ev_df.empty:
        ev_df["evidence_rank"] = ev_df["evidence_rank"].astype("Int64")
        ev_df["evidence_count"] = ev_df["evidence_count"].astype("int64")
        ev_df["window_start"] = pd.to_datetime(ev_df["window_start"], utc=True)
        ev_df["window_end"] = pd.to_datetime(ev_df["window_end"], utc=True)
        ev_df["log_timestamp"] = pd.to_datetime(ev_df["log_timestamp"], utc=True)

    for bucket in list(by_dataset.values()) + list(by_detection_type.values()):
        n_f = bucket["flagged_anomalies"]
        bucket["coverage_pct"] = round(100.0 * bucket["with_evidence"] / n_f, 2) if n_f else 0.0

    total_flagged = len(flagged)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "total_flagged_anomalies": total_flagged,
        "anomalies_with_evidence": with_ev_count,
        "anomalies_without_evidence": without_ev_count,
        "partial_evidence_anomalies": partial_ev_count,
        "evidence_coverage_pct": round(100.0 * with_ev_count / total_flagged, 2) if total_flagged else 0.0,
        "total_evidence_lines_retrieved": total_lines,
        "by_dataset": by_dataset,
        "by_detection_type": by_detection_type,
    }
    return ev_df, summary


def run_evidence_extraction_from_saved(
    combined_path: str | Path = "outputs/combined_detections.parquet",
    logs_path: str | Path = "data/processed/all_datasets_clean.parquet",
    *,
    top_k: int = 3,
    output_parquet_path: Optional[str | Path] = "outputs/anomaly_evidence.parquet",
    output_summary_path: Optional[str | Path] = "outputs/evidence_extraction_summary.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Phase 7 entrypoint: extract genuine log evidence for all flagged anomalies
    in ``combined_detections.parquet`` from ``all_datasets_clean.parquet``.
    """
    comb_df = pd.read_parquet(combined_path)
    logs_df = pd.read_parquet(logs_path)
    ev_df, summary = extract_evidence_batch(comb_df, logs_df, top_k=top_k)

    if output_parquet_path is not None:
        pq_out = Path(output_parquet_path)
        pq_out.parent.mkdir(parents=True, exist_ok=True)
        ev_df.to_parquet(pq_out, index=False, engine="pyarrow")

    if output_summary_path is not None:
        js_out = Path(output_summary_path)
        js_out.parent.mkdir(parents=True, exist_ok=True)
        js_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return ev_df, summary


def compute_evaluation_metrics(
    df: pd.DataFrame, *, label_col: Optional[str] = None
) -> Optional[dict[str, Any]]:
    """Compute precision, recall, F1, and FPR on labeled windows (evaluation only)."""
    resolved = label_col
    if resolved is None:
        for cand in ("is_anomaly", "label"):
            if cand in df.columns and df[cand].notna().any():
                resolved = cand
                break
    if resolved is None or resolved not in df.columns:
        return None

    valid = df[df[resolved].notna()].copy()
    if valid.empty:
        return None

    y_true = (pd.to_numeric(valid[resolved], errors="coerce").fillna(0) > 0).astype(int).to_numpy()
    y_pred = valid["is_flagged"].astype(bool).astype(int).to_numpy()

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "label_column": resolved,
        "evaluated_windows": int(len(valid)),
        "true_anomalies": int(y_true.sum()),
        "predicted_anomalies": int(y_pred.sum()),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 4),
    }


def evaluate_detector_on_split(
    df: pd.DataFrame,
    *,
    flag_col: str,
    score_col: str,
    label_col: str = "label",
    split_value: Optional[str] = "test",
) -> dict[str, Any]:
    """Evaluate a single detector column (Z-score, IF, or combined) on a split.

    For test slices with zero positive ground-truth anomalies (e.g. Thunderbird),
    positive-class metrics (precision, recall, F1, PR-AUC) are explicitly omitted
    as ``None`` rather than fabricated.
    """
    work = df.copy()
    if split_value is not None and "split" in work.columns:
        work = work[work["split"] == split_value]
    if label_col not in work.columns:
        raise ValueError(f"Missing label column '{label_col}' for evaluation.")

    valid = work[work[label_col].notna()].copy()
    if valid.empty:
        return {"evaluated_windows": 0, "note": "No labeled rows in target split."}

    y_true = (pd.to_numeric(valid[label_col], errors="coerce").fillna(0) > 0).astype(int).to_numpy()
    y_pred = valid[flag_col].fillna(False).astype(bool).astype(int).to_numpy()

    if score_col == "rolling_z_max":
        raw_s = pd.to_numeric(valid[score_col], errors="coerce").to_numpy(dtype="float64")
        y_score = np.where(np.isfinite(raw_s), 1.0 - np.exp(-np.maximum(0.0, raw_s) / 4.0), 0.0)
    else:
        raw_s = pd.to_numeric(valid[score_col], errors="coerce").to_numpy(dtype="float64")
        y_score = np.where(np.isfinite(raw_s), raw_s, 0.0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n_pos = int(y_true.sum())
    n_neg = int((y_true == 0).sum())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    result: dict[str, Any] = {
        "evaluated_windows": int(len(valid)),
        "positive_windows": n_pos,
        "negative_windows": n_neg,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "false_positive_rate": round(fpr, 4),
        "specificity": round(spec, 4),
    }
    if n_pos > 0:
        result.update(
            {
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
            }
        )
    else:
        result.update(
            {
                "precision": None,
                "recall": None,
                "f1": None,
                "pr_auc": None,
                "note": "Zero positive examples in split; positive-class metrics omitted.",
            }
        )
    return result


def compute_train_test_stability(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute per-dataset train vs. test flag-rate and score stability diagnostics."""
    if "split" not in df.columns:
        return {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for ds_id, grp in df[df["split"].isin(["train", "test"])].groupby("dataset_id", sort=True, observed=False):
        tr = grp[grp["split"] == "train"]
        te = grp[grp["split"] == "test"]
        tr_if = pd.to_numeric(tr["if_score"], errors="coerce").dropna()
        te_if = pd.to_numeric(te["if_score"], errors="coerce").dropna()
        diagnostics[str(ds_id)] = {
            "train_windows": int(len(tr)),
            "test_windows": int(len(te)),
            "train_flagged_rate_pct": round(100.0 * float(tr["is_flagged"].mean()), 2) if len(tr) else 0.0,
            "test_flagged_rate_pct": round(100.0 * float(te["is_flagged"].mean()), 2) if len(te) else 0.0,
            "train_if_median": round(float(tr_if.median()), 4) if len(tr_if) else None,
            "test_if_median": round(float(te_if.median()), 4) if len(te_if) else None,
            "train_volume_median": round(float(tr["log_volume"].median()), 2) if "log_volume" in tr and len(tr) else None,
            "test_volume_median": round(float(te["log_volume"].median()), 2) if "log_volume" in te and len(te) else None,
        }
    return diagnostics


def run_phase6_evaluation(
    combined_path: str | Path = "outputs/combined_detections.parquet",
) -> dict[str, Any]:
    """Read-only Phase 6 evaluation across labeled and unlabeled datasets."""
    df = pd.read_parquet(combined_path)
    bgl = df[df["dataset_id"] == "BGL"]
    tb = df[df["dataset_id"] == "Thunderbird"]
    return {
        "bgl_test": {
            "rolling_zscore": evaluate_detector_on_split(bgl, flag_col="rolling_z_flag", score_col="rolling_z_max", split_value="test"),
            "isolation_forest": evaluate_detector_on_split(bgl, flag_col="if_flag", score_col="if_score", split_value="test"),
            "combined": evaluate_detector_on_split(bgl, flag_col="is_flagged", score_col="anomaly_score", split_value="test"),
        },
        "thunderbird_test": {
            "rolling_zscore": evaluate_detector_on_split(tb, flag_col="rolling_z_flag", score_col="rolling_z_max", split_value="test"),
            "isolation_forest": evaluate_detector_on_split(tb, flag_col="if_flag", score_col="if_score", split_value="test"),
            "combined": evaluate_detector_on_split(tb, flag_col="is_flagged", score_col="anomaly_score", split_value="test"),
        },
        "train_test_stability": compute_train_test_stability(df),
    }


def _json_safe_scalar(val: Any) -> Any:
    """Convert numpy/pandas scalars into RFC-8259 JSON-safe Python primitives."""
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    if pd.isna(val):
        return None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return round(float(val), 6) if math.isfinite(float(val)) else None
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    return val


def generate_anomaly_report(
    scored_df: pd.DataFrame,
    logs_df: pd.DataFrame,
    *,
    dataset_profiles: Mapping[str, dict[str, Any]],
    evaluation_metrics: Optional[dict[str, Any]] = None,
    output_path: Optional[str | Path] = None,
    top_k_evidence: int = 3,
) -> dict[str, Any]:
    """Assemble, validate, and optionally persist the JSON anomaly report."""
    flagged = scored_df[scored_df["is_flagged"]].sort_values(
        ["anomaly_score", "window_start"], ascending=[False, True], kind="mergesort"
    )

    dataset_ids = sorted(
        str(x) for x in scored_df["dataset_id"].dropna().unique().tolist()
    ) if not scored_df.empty else []

    features_union: list[str] = []
    seen_feats: set[str] = set()
    for prof in dataset_profiles.values():
        for f in prof.get("features_used", []):
            if f not in seen_feats:
                seen_feats.add(f)
                features_union.append(f)

    anomalies_payload: list[dict[str, Any]] = []
    by_severity: dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    by_detection_type: dict[str, int] = {}
    by_dataset: dict[str, int] = {}

    ev_index = build_evidence_index(logs_df) if not flagged.empty and not logs_df.empty else {}
    for seq_idx, (_, row) in enumerate(flagged.iterrows(), start=1):
        ds_id = str(row.get("dataset_id", "default"))
        ds_feats = dataset_profiles.get(ds_id, {}).get("features_used", features_union)

        z_scores: dict[str, float] = {}
        feature_values: dict[str, Any] = {}
        for feat in ds_feats:
            z_val = row.get(f"z_score_{feat}", np.nan)
            if z_val is not None and np.isfinite(z_val):
                z_scores[feat] = round(float(z_val), 4)
            f_val = _json_safe_scalar(row.get(feat))
            if f_val is not None:
                feature_values[feat] = f_val

        reasons_list = list(row.get("trigger_reasons") or [])
        trigger_reason_str = (
            "; ".join(reasons_list)
            if reasons_list
            else f"Anomaly detected by {row['detection_type']}"
        )

        win_start_iso = pd.Timestamp(row["window_start"]).isoformat()
        win_end_iso = pd.Timestamp(row["window_end"]).isoformat()
        host_val = _json_safe_scalar(row.get("host"))
        sev_tag = str(row["severity_tag"])
        det_type = str(row["detection_type"])

        evidence = extract_evidence(row, logs_df, top_k=top_k_evidence, evidence_index=ev_index)

        record: dict[str, Any] = {
            "incident_id": f"INC-{seq_idx:04d}",
            "anomaly_id": f"anom_{seq_idx:06d}",
            "dataset_id": ds_id,
            "timestamp": win_start_iso,
            "window_start": win_start_iso,
            "window_end": win_end_iso,
            "service": str(row["service"]),
            "host": host_val,
            "anomaly_score": round(float(row["anomaly_score"]), 4),
            "severity_tag": sev_tag,
            "detection_type": det_type,
            "detectors_triggered": list(row["detectors_triggered"]),
            "trigger_reason": trigger_reason_str,
            "trigger_reasons": reasons_list,
            "z_scores": z_scores,
            "isolation_forest_score": round(float(row.get("if_score", 0.0)), 4),
            "feature_values": feature_values,
            "evidence_logs": evidence,
        }

        if AnomalyRecord is not None:
            AnomalyRecord(**record)

        anomalies_payload.append(record)
        by_severity[sev_tag] = by_severity.get(sev_tag, 0) + 1
        by_detection_type[det_type] = by_detection_type.get(det_type, 0) + 1
        by_dataset[ds_id] = by_dataset.get(ds_id, 0) + 1

    # Include per-dataset evaluation breakdown when ground-truth labels exist
    per_ds_eval: dict[str, dict[str, Any]] = {}
    if not scored_df.empty:
        for ds_id, ds_grp in scored_df.groupby("dataset_id", sort=True):
            ds_eval = compute_evaluation_metrics(ds_grp)
            if ds_eval is not None:
                per_ds_eval[str(ds_id)] = ds_eval

    profiles_out = {
        ds_id: {**prof, **({"evaluation": per_ds_eval[ds_id]} if ds_id in per_ds_eval else {})}
        for ds_id, prof in dataset_profiles.items()
    }

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_ids[0] if len(dataset_ids) == 1 else "ALL_DATASETS",
        "dataset_ids": dataset_ids,
        "model": MODEL_NAME,
        "score_interpretation": SCORE_INTERPRETATION,
        "features_used": features_union,
        "dataset_profiles": profiles_out,
        "summary": {
            "total_windows": int(len(scored_df)),
            "total_anomalies": int(len(anomalies_payload)),
            "by_severity": by_severity,
            "by_detection_type": by_detection_type,
            "by_dataset": by_dataset,
        },
        "anomalies": anomalies_payload,
    }
    if evaluation_metrics is not None:
        report["evaluation"] = evaluation_metrics

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, allow_nan=False)
        logger.info(
            "Saved %d anomalies across %d windows to %s.",
            len(anomalies_payload),
            len(scored_df),
            out_file,
        )

    return report


def _coerce_line_id(val: Any) -> int | str:
    """Convert numeric string line_id back to int while preserving non-numeric IDs."""
    if isinstance(val, (np.integer, int)):
        return int(val)
    s = str(val).strip()
    if s.isdigit():
        return int(s)
    return s


def _as_str_list(val: Any) -> list[str]:
    """Safely convert Python list/tuple/numpy array/NA into a list of strings."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(x) for x in val if x is not None and str(x).strip()]
    if pd.isna(val):
        return []
    return [str(val)] if str(val).strip() else []


def generate_final_anomalies_json_from_saved(
    combined_path: str | Path = "outputs/combined_detections.parquet",
    evidence_path: str | Path = "outputs/anomaly_evidence.parquet",
    *,
    config_path: Optional[str | Path] = "outputs/training_feature_config.json",
    registry_path: Optional[str | Path] = "models/model_registry.json",
    output_path: Optional[str | Path] = DEFAULT_OUTPUT_PATH,
    combined_df: Optional[pd.DataFrame] = None,
    evidence_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Phase 8 entrypoint: build, validate, and persist ``data/processed/anomalies.json``
    from Phase 5 combined detections and Phase 7 extracted evidence without retraining
    models or altering detection thresholds.
    """
    comb = combined_df.copy() if combined_df is not None else pd.read_parquet(combined_path)
    ev = evidence_df.copy() if evidence_df is not None else pd.read_parquet(evidence_path)

    cfg_data = (
        json.loads(Path(config_path).read_text(encoding="utf-8"))
        if config_path is not None and Path(config_path).exists()
        else {}
    )
    reg_data = (
        json.loads(Path(registry_path).read_text(encoding="utf-8"))
        if registry_path is not None and Path(registry_path).exists()
        else {}
    )
    ds_cfg = cfg_data.get("datasets", {})
    reg_eval = reg_data.get("chronological_test_evaluations", {})

    # Index extracted evidence by stable (dataset_id, service, window_start) key
    ev_lookup: dict[tuple[str, str, pd.Timestamp], list[dict[str, Any]]] = {}
    if not ev.empty:
        ev["window_start"] = pd.to_datetime(ev["window_start"], utc=True)
        ev_avail = ev[ev["evidence_status"] == "available"].copy()
        if not ev_avail.empty:
            ev_avail = ev_avail.sort_values(
                ["dataset_id", "service", "window_start", "evidence_rank"],
                kind="mergesort",
            )
            for rec in ev_avail.to_dict(orient="records"):
                key = (
                    str(rec["dataset_id"]),
                    str(rec["service"]),
                    pd.Timestamp(rec["window_start"]),
                )
                lvl_val = _json_safe_scalar(rec.get("level"))
                sev_val = _json_safe_scalar(rec.get("severity"))
                resolved_sev = sev_val if sev_val is not None else lvl_val
                ev_item: dict[str, Any] = {
                    "line_id": _coerce_line_id(rec["line_id"]),
                    "timestamp": pd.Timestamp(rec["log_timestamp"]).isoformat(),
                    "service": str(rec["service"]),
                    "level": resolved_sev,
                    "severity": resolved_sev,
                    "template": _json_safe_scalar(rec.get("template")),
                    "raw_msg": str(rec["raw_msg"]),
                }
                tid = _json_safe_scalar(rec.get("template_id"))
                if tid is not None:
                    ev_item["template_id"] = str(tid)
                ev_lookup.setdefault(key, []).append(ev_item)

    flagged = (
        comb[comb["is_flagged"]].copy()
        if "is_flagged" in comb.columns and not comb.empty
        else comb.iloc[0:0].copy()
    )
    if not flagged.empty:
        flagged["window_start"] = pd.to_datetime(flagged["window_start"], utc=True)
        flagged["window_end"] = pd.to_datetime(flagged["window_end"], utc=True)
        flagged = flagged.sort_values(
            ["anomaly_score", "window_start", "dataset_id", "service"],
            ascending=[False, True, True, True],
            kind="mergesort",
        ).reset_index(drop=True)

    dataset_ids = (
        sorted(str(x) for x in comb["dataset_id"].dropna().unique().tolist())
        if not comb.empty and "dataset_id" in comb.columns
        else []
    )
    features_union: list[str] = []
    seen_feats: set[str] = set()
    dataset_profiles_out: dict[str, dict[str, Any]] = {}
    for ds_id in dataset_ids:
        ds_feats = list(ds_cfg.get(ds_id, {}).get("selected_features") or [])
        if not ds_feats and not comb.empty:
            ds_feats = select_features(comb[comb["dataset_id"] == ds_id])["features_used"]
        for f in ds_feats:
            if f not in seen_feats:
                seen_feats.add(f)
                features_union.append(f)
        dataset_profiles_out[ds_id] = {
            "feature_profile": ds_cfg.get(ds_id, {}).get("feature_profile", "dynamic"),
            "features_used": ds_feats,
            "dropped_features": ds_cfg.get(ds_id, {}).get("dropped_features", {}),
            "ml_eligible": ds_cfg.get(ds_id, {}).get("ml_eligible", True),
            "test_evaluation": reg_eval.get(ds_id),
        }

    anomalies_payload: list[dict[str, Any]] = []
    seen_anomaly_ids: set[str] = set()
    seen_incident_ids: set[str] = set()
    by_severity: dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    by_detection_type: dict[str, int] = {}
    by_dataset: dict[str, int] = {}
    with_evidence_count = 0
    total_evidence_lines = 0

    ev_index = build_evidence_index(logs_df) if not flagged.empty and not logs_df.empty else {}
    for seq_idx, (_, row) in enumerate(flagged.iterrows(), start=1):
        ds_id = str(row["dataset_id"])
        service = str(row["service"])
        ws_ts = pd.Timestamp(row["window_start"])
        we_ts = pd.Timestamp(row["window_end"])
        ds_feats = dataset_profiles_out.get(ds_id, {}).get("features_used", features_union)

        z_scores: dict[str, float] = {}
        feature_values: dict[str, Any] = {}
        z_status = str(row.get("rolling_z_status") or "evaluated")
        for feat in ds_feats:
            if z_status == "evaluated":
                z_val = row.get(f"z_score_{feat}", np.nan)
                if z_val is not None and np.isfinite(z_val):
                    z_scores[feat] = round(float(z_val), 4)
            f_val = _json_safe_scalar(row.get(feat))
            if f_val is not None:
                feature_values[feat] = f_val

        reasons_list = _as_str_list(row.get("trigger_reasons"))
        det_type = str(row["detection_type"])
        trigger_reason_str = (
            "; ".join(reasons_list)
            if reasons_list
            else f"Anomaly detected by {det_type}"
        )

        if_stat = str(row.get("if_status") or "evaluated")
        raw_if = row.get("if_score", np.nan)
        if_score_out = (
            round(float(raw_if), 4)
            if (if_stat == "evaluated" and raw_if is not None and np.isfinite(raw_if))
            else None
        )

        host_raw = row.get("primary_host") if "primary_host" in row else row.get("host")
        host_val = _json_safe_scalar(host_raw)
        sev_tag = str(row["severity_tag"])

        ev_list = ev_lookup.get((ds_id, service, ws_ts), [])[:3]
        ev_status = "available" if len(ev_list) > 0 else "unavailable"
        if len(ev_list) > 0:
            with_evidence_count += 1
            total_evidence_lines += len(ev_list)

        anom_id = f"anom_{seq_idx:06d}"
        inc_id = f"INC-{seq_idx:04d}"
        if anom_id in seen_anomaly_ids or inc_id in seen_incident_ids:
            raise ValueError(f"Duplicate anomaly/incident identifier encountered: {anom_id} / {inc_id}")
        seen_anomaly_ids.add(anom_id)
        seen_incident_ids.add(inc_id)

        stat_feats = _as_str_list(row.get("statistical_trigger_features"))
        mv_det = bool(row.get("multivariate_detection", False))
        mv_attr = _json_safe_scalar(row.get("multivariate_attribution"))

        record: dict[str, Any] = {
            "incident_id": inc_id,
            "anomaly_id": anom_id,
            "dataset_id": ds_id,
            "timestamp": ws_ts.isoformat(),
            "window_start": ws_ts.isoformat(),
            "window_end": we_ts.isoformat(),
            "service": service,
            "host": host_val,
            "anomaly_score": round(float(row["anomaly_score"]), 4),
            "severity_tag": sev_tag,
            "detection_type": det_type,
            "detectors_triggered": _as_str_list(row.get("detectors_triggered")),
            "rolling_z_status": z_status,
            "if_status": if_stat,
            "statistical_trigger_features": stat_feats,
            "multivariate_detection": mv_det,
            "multivariate_attribution": mv_attr,
            "trigger_reason": trigger_reason_str,
            "trigger_reasons": reasons_list,
            "z_scores": z_scores,
            "isolation_forest_score": if_score_out,
            "feature_values": feature_values,
            "evidence_status": ev_status,
            "evidence_count": len(ev_list),
            "evidence_logs": ev_list,
        }

        if AnomalyRecord is not None:
            AnomalyRecord(**record)

        anomalies_payload.append(record)
        by_severity[sev_tag] = by_severity.get(sev_tag, 0) + 1
        by_detection_type[det_type] = by_detection_type.get(det_type, 0) + 1
        by_dataset[ds_id] = by_dataset.get(ds_id, 0) + 1

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_ids[0] if len(dataset_ids) == 1 else "ALL_DATASETS",
        "dataset_ids": dataset_ids,
        "model": MODEL_NAME,
        "score_interpretation": SCORE_INTERPRETATION,
        "features_used": features_union,
        "dataset_profiles": dataset_profiles_out,
        "summary": {
            "total_windows": int(len(comb)),
            "total_anomalies": int(len(anomalies_payload)),
            "anomalies_with_evidence": int(with_evidence_count),
            "anomalies_without_evidence": int(len(anomalies_payload) - with_evidence_count),
            "total_evidence_lines": int(total_evidence_lines),
            "by_severity": by_severity,
            "by_detection_type": by_detection_type,
            "by_dataset": by_dataset,
        },
        "anomalies": anomalies_payload,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, allow_nan=False)
        logger.info(
            "Saved %d validated anomalies (%d evidence lines) to %s.",
            len(anomalies_payload),
            total_evidence_lines,
            out_file,
        )

    return report


def run_anomaly_detection(
    features_path: Optional[str | Path] = None,
    logs_path: Optional[str | Path] = None,
    output_path: Optional[str | Path] = DEFAULT_OUTPUT_PATH,
    *,
    features_df: Optional[pd.DataFrame] = None,
    logs_df: Optional[pd.DataFrame] = None,
    dataset_filter: Optional[str] = None,
    rolling_window: str = "10min",
    z_threshold: float = 3.0,
    min_periods: int = 3,
    contamination: float | Literal["auto"] = 0.05,
    normal_contamination: float | Literal["auto"] = 0.01,
    n_estimators: int = 200,
    random_state: int = 42,
    baseline_strategy: Literal["auto", "labels_if_available", "unsupervised_trim", "all_windows"] = "auto",
    metric_directions: Optional[Mapping[str, Literal["high", "low", "both"]]] = None,
    suppress_benign_volume_bursts: bool = True,
    top_k_evidence: int = 3,
) -> dict[str, Any]:
    """End-to-end anomaly detection entrypoint callable by Member 5 or CLI."""
    features_clean, logs_clean = load_data(
        features_path=features_path,
        logs_path=logs_path,
        features_df=features_df,
        logs_df=logs_df,
    )

    if dataset_filter:
        features_clean = features_clean[features_clean["dataset_id"] == dataset_filter].reset_index(drop=True)
        logs_clean = logs_clean[logs_clean["dataset_id"] == dataset_filter].reset_index(drop=True)

    # Discover global usable feature union for rolling Z-score column preparation
    per_ds_features: dict[str, list[str]] = {}
    all_selected: list[str] = []
    seen: set[str] = set()
    for ds_id, ds_grp in features_clean.groupby("dataset_id", sort=True):
        sel = select_features(ds_grp)
        ds_feats = sel["features_used"]
        per_ds_features[str(ds_id)] = ds_feats
        for f in ds_feats:
            if f not in seen:
                seen.add(f)
                all_selected.append(f)

    # Layer 1a: Rolling Z-Score + Layer 1b: Gradual Drift per dataset
    z_frames: list[pd.DataFrame] = []
    for ds_id, ds_grp in features_clean.groupby("dataset_id", sort=True):
        ds_feats = per_ds_features.get(str(ds_id), [])
        ds_z = calculate_rolling_zscore(
            ds_grp,
            ds_feats,
            rolling_window=rolling_window,
            z_threshold=z_threshold,
            min_periods=min_periods,
            metric_directions=metric_directions,
            suppress_benign_volume_bursts=suppress_benign_volume_bursts,
        )
        ds_z = calculate_gradual_drift(
            ds_z,
            ds_feats,
            metric_directions=metric_directions,
        )
        z_frames.append(ds_z)

    z_scored = (
        pd.concat(z_frames, ignore_index=True)
        if z_frames
        else calculate_rolling_zscore(features_clean, all_selected)
    )

    # Layer 2: Dataset-specific Isolation Forest
    if_scored, dataset_profiles = run_isolation_forest(
        z_scored,
        contamination=contamination,
        normal_contamination=normal_contamination,
        n_estimators=n_estimators,
        random_state=random_state,
        baseline_strategy=baseline_strategy,
    )

    # Combine layers & evaluate labeled slices (evaluation-only, never model input)
    combined = combine_detection_results(
        if_scored,
        features_by_dataset=per_ds_features,
        suppress_benign_volume_bursts=suppress_benign_volume_bursts,
    )
    eval_metrics = compute_evaluation_metrics(combined)

    resolved_output = Path(output_path) if output_path is not None else None
    return generate_anomaly_report(
        combined,
        logs_clean,
        dataset_profiles=dataset_profiles,
        evaluation_metrics=eval_metrics,
        output_path=resolved_output,
        top_k_evidence=top_k_evidence,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for Member 3 anomaly detection."""
    parser = argparse.ArgumentParser(
        description="LogPulse Member 3: Universal Rolling Z-Score + Isolation Forest Anomaly Detection"
    )
    parser.add_argument(
        "--features",
        default=None,
        help="Path to window_features file (.parquet, .json, .csv). Optional if --logs is provided.",
    )
    parser.add_argument(
        "--logs",
        default=None,
        help="Path to clean canonical logs file (.parquet, .json, .csv).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Destination path for anomalies JSON (default: data/processed/anomalies.json).",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional dataset_id filter (e.g. OpenStack, BGL).",
    )
    parser.add_argument(
        "--rolling-window",
        default="10min",
        help="Time-based rolling baseline window (default: 10min).",
    )
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=3.0,
        help="Rolling Z-score trigger threshold (default: 3.0).",
    )
    parser.add_argument(
        "--min-periods",
        type=int,
        default=3,
        help="Minimum prior observations in rolling window before Z-score fires (default: 3).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="Isolation Forest contamination parameter for unlabeled datasets (default: 0.05).",
    )
    parser.add_argument(
        "--from-saved",
        action="store_true",
        help="Assemble validated anomalies.json directly from Phase 5/7 outputs without retraining.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.from_saved:
        report = generate_final_anomalies_json_from_saved(output_path=args.output)
    else:
        report = run_anomaly_detection(
            features_path=args.features,
            logs_path=args.logs,
            output_path=args.output,
            dataset_filter=args.dataset,
            rolling_window=args.rolling_window,
            z_threshold=args.z_threshold,
            min_periods=args.min_periods,
            contamination=args.contamination,
        )
    summary = report["summary"]
    logger.info(
        "Anomaly detection finished: %d window(s) evaluated, %d anomalies detected (%s).",
        summary["total_windows"],
        summary["total_anomalies"],
        summary["by_severity"],
    )
    if "evaluation" in report:
        logger.info("Labeled evaluation metrics: %s", report["evaluation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
