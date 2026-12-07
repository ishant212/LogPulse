"""Milestone 2 Backend: Information-Theoretic Template Novelty & Ensemble Consensus Engine."""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd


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
    baseline = logs[(ts < window_start) | (ts > window_end)]
    in_win = logs[(ts >= window_start) & (ts <= window_end)]

    if in_win.empty:
        return {
            "novelty_score": 0.0,
            "mean_surprise_bits": 0.0,
            "max_surprise_bits": 0.0,
            "unseen_templates": [],
        }

    base_counts = baseline["template_id"].value_counts()
    total_base = max(1, int(base_counts.sum()))
    vocab_size = max(1, int(logs["template_id"].nunique()))

    def surprise_bits(tid: str) -> float:
        prob = (float(base_counts.get(tid, 0)) + 0.5) / (total_base + 0.5 * vocab_size)
        return -math.log2(prob)

    win_tids = in_win["template_id"].astype(str).tolist()
    bits = [surprise_bits(t) for t in win_tids]
    max_possible_bits = -math.log2(0.5 / (total_base + 0.5 * vocab_size))

    mean_bits = float(np.mean(bits))
    max_bits = float(np.max(bits))
    novelty_score = round(min(1.0, max_bits / max(max_possible_bits, 1.0)), 3)

    unseen = sorted(list({tid for tid in win_tids if int(base_counts.get(tid, 0)) == 0}))

    return {
        "novelty_score": novelty_score,
        "mean_surprise_bits": round(mean_bits, 2),
        "max_surprise_bits": round(max_bits, 2),
        "unseen_templates": unseen,
    }


def evaluate_ensemble_consensus(
    anomalies: list[dict[str, Any]],
    logs: pd.DataFrame,
    window_seconds: int = 60,
) -> list[dict[str, Any]]:
    """Combine Member 3's metric anomaly score with Template Novelty for ensemble consensus."""
    results = []
    for inc in anomalies:
        item = dict(inc)
        ts_start = pd.to_datetime(item.get("timestamp"), utc=True, errors="coerce")
        if pd.notna(ts_start):
            nov = compute_window_novelty(
                logs, ts_start, ts_start + pd.Timedelta(seconds=window_seconds)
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

        # Weighted Ensemble Score (65% Member 3 IForest/Z-Score + 35% Information-Theoretic Novelty)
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


if __name__ == "__main__":
    from app import store

    logs = store.load_logs()
    raw = store.load_anomalies(logs)
    print(json.dumps(evaluate_ensemble_consensus(raw, logs), indent=2))
