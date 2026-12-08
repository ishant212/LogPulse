"""Milestone 2 Backend: Information-Theoretic Template Novelty & Ensemble Consensus Engine."""
from __future__ import annotations

from collections import Counter
import json
import math
from typing import Any

import numpy as np
import pandas as pd


def _score_window_from_counts(
    win_tids: list[str],
    total_counts: Counter[str],
    total_events: int,
    vocab_size: int,
) -> dict[str, Any]:
    """Compute Shannon Information Content (-log2 P) for a window using O(|win|) subtraction."""
    if not win_tids:
        return {
            "novelty_score": 0.0,
            "mean_surprise_bits": 0.0,
            "max_surprise_bits": 0.0,
            "unseen_templates": [],
        }

    win_counts = Counter(win_tids)
    total_base = max(1, total_events - len(win_tids))
    max_possible_bits = -math.log2(0.5 / (total_base + 0.5 * vocab_size))

    bits: list[float] = []
    unseen: set[str] = set()
    for tid in win_tids:
        base_cnt = max(0, total_counts.get(tid, 0) - win_counts.get(tid, 0))
        if base_cnt == 0:
            unseen.add(tid)
        prob = (float(base_cnt) + 0.5) / (total_base + 0.5 * vocab_size)
        bits.append(-math.log2(prob))

    mean_bits = float(np.mean(bits))
    max_bits = float(np.max(bits))
    novelty_score = round(min(1.0, max_bits / max(max_possible_bits, 1.0)), 3)

    return {
        "novelty_score": novelty_score,
        "mean_surprise_bits": round(mean_bits, 2),
        "max_surprise_bits": round(max_bits, 2),
        "unseen_templates": sorted(unseen),
    }


def compute_window_novelty(
    logs: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> dict[str, Any]:
    """Score a window using Shannon Information Content (-log2 P) of Drain3 templates."""
    if logs.empty or "template_id" not in logs.columns:
        return {
            "novelty_score": 0.0,
            "mean_surprise_bits": 0.0,
            "max_surprise_bits": 0.0,
            "unseen_templates": [],
        }

    ts = pd.to_datetime(logs["timestamp"], utc=True, errors="coerce")
    valid = logs.loc[ts.notna(), ["template_id"]].copy()
    valid_ts = ts.loc[ts.notna()]
    in_mask = (valid_ts >= window_start) & (valid_ts <= window_end)
    win_tids = valid.loc[in_mask, "template_id"].astype(str).tolist()
    total_counts = Counter(valid["template_id"].astype(str).tolist())
    vocab_size = max(1, len(total_counts))
    return _score_window_from_counts(win_tids, total_counts, len(valid), vocab_size)


def evaluate_ensemble_consensus(
    anomalies: list[dict[str, Any]],
    logs: pd.DataFrame,
    window_seconds: int = 60,
    *,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Combine anomaly score with Template Novelty in O(N log N + A log N) time."""
    if not anomalies:
        return []

    # Fast path when all records already carry precomputed ensemble metadata
    if not force and all(isinstance(inc.get("ensemble"), dict) for inc in anomalies):
        return [dict(inc) for inc in anomalies]

    has_logs = not logs.empty and "template_id" in logs.columns and "timestamp" in logs.columns
    ts_ns = np.empty(0, dtype="int64")
    tids_sorted: list[str] = []
    total_counts: Counter[str] = Counter()
    total_events = 0
    vocab_size = 1

    if has_logs:
        ts = pd.to_datetime(logs["timestamp"], utc=True, errors="coerce")
        valid_mask = ts.notna() & logs["template_id"].notna()
        if valid_mask.any():
            ts_valid = pd.DatetimeIndex(ts[valid_mask]).as_unit("ns").asi8
            order = np.argsort(ts_valid, kind="mergesort")
            ts_ns = ts_valid[order]
            tids_arr = logs.loc[valid_mask, "template_id"].astype(str).to_numpy()
            tids_sorted = tids_arr[order].tolist()
            total_counts = Counter(tids_sorted)
            total_events = len(tids_sorted)
            vocab_size = max(1, len(total_counts))

    win_ns = int(pd.Timedelta(seconds=window_seconds).value)
    results: list[dict[str, Any]] = []

    for inc in anomalies:
        if not force and isinstance(inc.get("ensemble"), dict):
            results.append(dict(inc))
            continue

        item = dict(inc)
        ts_start = pd.to_datetime(item.get("timestamp"), utc=True, errors="coerce")
        if total_events > 0 and pd.notna(ts_start):
            start_ns = int(pd.Timestamp(ts_start).as_unit("ns").value)
            end_ns = start_ns + win_ns
            left = int(np.searchsorted(ts_ns, start_ns, side="left"))
            right = int(np.searchsorted(ts_ns, end_ns, side="right"))
            nov = _score_window_from_counts(
                tids_sorted[left:right], total_counts, total_events, vocab_size
            )
        else:
            nov = {
                "novelty_score": 0.0,
                "mean_surprise_bits": 0.0,
                "max_surprise_bits": 0.0,
                "unseen_templates": [],
            }

        m3_score = float(item.get("anomaly_score", 0.0))
        nov_score = float(nov["novelty_score"])
        ensemble_score = round(0.65 * m3_score + 0.35 * nov_score, 3)

        if m3_score >= 0.70 and nov_score >= 0.65:
            agreement = "CONFIRMED_BY_BOTH_MODELS"
        elif m3_score >= 0.70:
            agreement = "METRIC_DRIFT_DOMINANT"
        elif nov_score >= 0.65:
            agreement = "RARE_TEMPLATE_DOMINANT"
        else:
            agreement = "BENIGN_OR_LOW_CONFIDENCE"

        z = item.get("z_scores", {})
        weights = {
            "error_rate_z": abs(float(z.get("error_rate", 0.0))),
            "latency_z": abs(float(z.get("avg_latency", 0.0))),
            "volume_z": abs(float(z.get("log_volume", 0.0))),
            "template_surprise": round(nov_score * 5.0, 2),
        }
        total_w = sum(weights.values()) or 1.0
        contributions = {k: round((v / total_w) * 100, 1) for k, v in weights.items()}

        item["ensemble"] = {
            "member3_iforest_score": round(m3_score, 3),
            "template_novelty_score": nov_score,
            "calibrated_ensemble_score": ensemble_score,
            "consensus_status": agreement,
            "surprise_bits": nov["max_surprise_bits"],
            "unseen_templates": nov["unseen_templates"],
            "feature_contribution_pct": contributions,
        }
        results.append(item)

    return results
