"""Backtest the incident predictors against what actually happened next.

At every past minute in which a service logged something, each method sees only
the data up to that minute and scores the chance of trouble in the following
``HORIZON`` minutes. The score is then checked against the real logs.

Run:  .venv/bin/python scripts/backtest_predictions.py
Writes only to reports/prediction_backtest/. Agent code is imported, not changed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agents.prediction_agent as pa  # noqa: E402
from agents.anomaly_agent import run_anomaly_detection  # noqa: E402
from agents.feature_engine import run_feature_engineering  # noqa: E402
from agents.forecast import forecast_metric  # noqa: E402
from agents.parser import parse_logs  # noqa: E402

OUT = ROOT / "reports" / "prediction_backtest"
HORIZON = 15
TRAIN_SHARE = 0.6
SEED = 42

AGENT = "LogPulse prediction agent"
AGENT_ANOM = "LogPulse agent + anomaly detector"
FORECAST = "LogPulse forecast tab"
RULE_NOW = "Simple rule: errors right now"
RULE_RECENT = "Simple rule: errors in last 15 min"
RULE_HISTORY = "Simple rule: service's past error rate"
LOGREG = "Standard ML: logistic regression"
FOREST = "Standard ML: random forest"
RANDOM = "Random guess"
OURS = [AGENT, AGENT_ANOM, FORECAST]
SIMPLE = [RULE_NOW, RULE_RECENT, RULE_HISTORY]
METHODS = OURS + SIMPLE + [LOGREG, FOREST, RANDOM]

ML_FEATURES = [
    "log_volume", "error_count", "error_rate", "warning_count", "warning_rate",
    "template_rarity", "unique_templates", "avg_latency",
    "err_15m", "warn_15m", "vol_15m", "past_error_share",
]


def load_events() -> tuple[pd.DataFrame, list[Path]]:
    corpus = ROOT / "data" / "processed" / "all_datasets_clean.parquet"
    frames, used = [pd.read_parquet(corpus)], [corpus]
    extra = ROOT / "data" / "raw" / "openstack_abnormal.log"
    if extra.exists():
        frames.append(parse_logs(extra, dataset_id="OpenStack_abnormal"))
        used.append(extra)
    return pd.concat(frames, ignore_index=True), used


def add_history_and_outcomes(features: pd.DataFrame) -> pd.DataFrame:
    """Past-only inputs for the rules and ML models, plus what happened next."""
    horizon = pd.Timedelta(minutes=HORIZON)
    parts = []
    for ds_id, ds in features.groupby("dataset_id", sort=True):
        ds_end = ds["window_start"].max()
        for _, g in ds.groupby("service", sort=True):
            g = g.sort_values("window_start").copy()
            times = g["window_start"]
            indexed = g.set_index("window_start")
            for out, col in (("err_15m", "error_count"), ("warn_15m", "warning_count"), ("vol_15m", "log_volume")):
                g[out] = indexed[col].astype(float).rolling(horizon, closed="right").sum().to_numpy()
            has_error = g["error_count"].astype(float).gt(0)
            g["past_error_share"] = has_error.expanding().mean().to_numpy()
            alert = g["label"].astype("float").eq(1) if "label" in g else pd.Series(False, index=g.index)
            err_next, alert_next = [], []
            for t in times:
                later = (times > t) & (times <= t + horizon)
                err_next.append(bool(has_error[later].any()))
                alert_next.append(bool(alert[later].any()))
            g["error_next"] = err_next
            g["alert_next"] = alert_next
            g["quiet_now"] = g["err_15m"].eq(0)
            g["horizon_observed"] = times + horizon <= ds_end
            parts.append(g)
    return pd.concat(parts, ignore_index=True)


def replay(data: pd.DataFrame, anomalies: list[dict]) -> pd.DataFrame:
    """Call the real agent and forecast code once per minute, history only."""
    lookup = pa._normalize_anomaly_lookup(anomalies)
    config = dict(
        horizon_minutes=HORIZON, lookback_minutes=60.0, min_observations=3,
        ewma_alpha=0.35, ewma_slow_alpha=0.15,
        thresholds=dict(pa.DEFAULT_BREACH_THRESHOLDS), scoring_weights=dict(pa.DEFAULT_SCORING_WEIGHTS),
    )
    rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "INSUFFICIENT_DATA": 0}
    rows = {}
    for (ds_id, service), g in data.groupby(["dataset_id", "service"], sort=True):
        norm = pa._normalize_window_features(g)
        order = g.sort_values("window_start").index
        print(f"  {ds_id} / {service}: {len(g)} windows", flush=True) if len(g) >= 200 else None
        for i, idx in enumerate(order):
            if not data.at[idx, "horizon_observed"]:
                continue
            history = norm.iloc[: i + 1]
            t = history["window_start"].iloc[-1]
            plain = pa._analyze_single_service(ds_id, service, history, None, **config)
            context = pa._select_causal_anomaly(lookup.get((ds_id, service), []), t)
            with_anom = pa._analyze_single_service(ds_id, service, history, context, **config)

            recent = g.loc[order[: i + 1]]
            recent = recent[recent["window_start"] > t - pd.Timedelta(minutes=240)]
            fc = forecast_metric(recent, service, "error_count", t, horizon=HORIZON)
            breach = fc["time_to_breach_min"]
            # Level first, then sooner breach: the order the dashboard ranks by.
            fc_score = rank[fc["risk_level"]] + (0 if breach is None else (HORIZON - breach) / (HORIZON + 1))

            rows[idx] = {
                AGENT: plain["risk_score"],
                AGENT_ANOM: with_anom["risk_score"],
                FORECAST: fc_score,
            }
    return pd.DataFrame.from_dict(rows, orient="index")


def add_comparators(data: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    data[RULE_NOW] = data["error_rate"].astype(float).fillna(0)
    data[RULE_RECENT] = data["err_15m"].fillna(0)
    data[RULE_HISTORY] = data["past_error_share"]
    data[RANDOM] = rng.random(len(data))
    return data


def split_by_time(data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """First 60% of each dataset's windows train; later windows test. No overlap of outcomes."""
    cut = data.groupby("dataset_id")["window_start"].transform(
        lambda s: s.sort_values().iloc[int(len(s) * TRAIN_SHARE)]
    )
    train = data["window_start"] + pd.Timedelta(minutes=HORIZON) < cut
    test = data["window_start"] >= cut
    return train, test


def train_ml(data: pd.DataFrame, train: pd.Series, target: str) -> None:
    x = data[ML_FEATURES].astype(float).fillna(0).to_numpy()
    y = data[target].to_numpy()
    models = {
        LOGREG: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        FOREST: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED),
    }
    for name, model in models.items():
        model.fit(x[train.to_numpy()], y[train.to_numpy()])
        data[name] = model.predict_proba(x)[:, 1]


def score(frame: pd.DataFrame, target: str) -> list[dict]:
    y = frame[target].to_numpy(dtype=bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return []
    budget = max(1, len(frame) // 10)
    tiebreak = np.random.default_rng(SEED).random(len(frame))
    results = []
    for method in METHODS:
        s = frame[method].to_numpy(dtype=float)
        top = np.lexsort((tiebreak, -s))[:budget]
        results.append({
            "method": method,
            "roc_auc": roc_auc_score(y, s),
            "avg_precision": average_precision_score(y, s),
            "precision_top10pct": y[top].mean(),
            "recall_top10pct": y[top].sum() / y.sum(),
            "predictions": len(frame),
            "positives": int(y.sum()),
            "base_rate": y.mean(),
        })
    return results


def per_dataset_auc(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    for ds_id, g in frame.groupby("dataset_id"):
        y = g[target].astype(bool)
        if min(y.sum(), (~y).sum()) < 10:
            continue
        rows.append({"dataset": ds_id, "predictions": len(g), "positives": int(y.sum()),
                     **{m: roc_auc_score(y, g[m]) for m in METHODS}})
    return pd.DataFrame(rows)


def bootstrap_gap(frame: pd.DataFrame, target: str, a: str, b: str, n: int = 1000) -> list[float]:
    """95% interval of AUC(a) - AUC(b), resampling whole services."""
    rng = np.random.default_rng(SEED)
    groups = [g.index.to_numpy() for _, g in frame.groupby(["dataset_id", "service"])]
    gaps = []
    for _ in range(n):
        picked = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        sample = frame.loc[picked]
        y = sample[target].to_numpy(dtype=bool)
        if y.all() or not y.any():
            continue
        gaps.append(roc_auc_score(y, sample[a]) - roc_auc_score(y, sample[b]))
    return [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]


def alert_levels(frame: pd.DataFrame, target: str) -> list[dict]:
    """The agent's own HIGH / MEDIUM-or-higher alerts, as the dashboard shows them."""
    y = frame[target].astype(bool)
    rows = []
    for method in (AGENT, AGENT_ANOM):
        for name, cut in (("HIGH (>=0.70)", 0.70), ("MEDIUM or HIGH (>=0.40)", 0.40)):
            flag = frame[method] >= cut
            hit = int((flag & y).sum())
            rows.append({
                "method": method, "alert": name, "alerts": int(flag.sum()), "correct": hit,
                "precision": hit / max(int(flag.sum()), 1), "recall": hit / max(int(y.sum()), 1),
                "base_rate": float(y.mean()),
            })
    return rows


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading and parsing logs...", flush=True)
    events, used = load_events()
    features, _ = run_feature_engineering(events, parquet_path=None, summary_path=None)
    features["window_start"] = pd.to_datetime(features["window_start"], utc=True).dt.as_unit("ns")
    features["dataset_id"] = features["dataset_id"].astype(str)
    features["service"] = features["service"].astype("string").fillna("unknown").astype(str)

    print("Running the anomaly detector...", flush=True)
    anomalies = run_anomaly_detection(features_df=features, logs_df=events, output_path=None)["anomalies"]

    data = add_history_and_outcomes(features)
    print(f"Replaying {int(data['horizon_observed'].sum())} predictions...", flush=True)
    data = data.join(replay(data, anomalies))
    data = add_comparators(data[data["horizon_observed"]].reset_index(drop=True))

    results: dict = {}
    tasks = {
        "error_next": ("Will this service log an ERROR/FATAL in the next 15 minutes?", data),
        "alert_next": ("BGL only: will an expert-labelled alert follow within 15 minutes?",
                       data[data["dataset_id"] == "BGL"].reset_index(drop=True)),
    }
    log_parts = []
    for target, (question, frame) in tasks.items():
        frame = frame.copy()
        train, test = split_by_time(frame)
        train_ml(frame, train, target)
        held = frame[test].reset_index(drop=True)
        quiet = held[held["quiet_now"]].reset_index(drop=True)
        overall = score(held, target)
        ranked = {r["method"]: r["roc_auc"] for r in overall}
        best_other = max(SIMPLE + [LOGREG, FOREST], key=ranked.get)
        results[target] = {
            "question": question,
            "train_rows": int(train.sum()),
            "test_rows": int(test.sum()),
            "overall": overall,
            "early_warning": score(quiet, target),
            "alert_levels": alert_levels(held, target),
            "per_dataset_auc": per_dataset_auc(held, target).to_dict("records"),
            "best_other": best_other,
            "auc_gap_vs_best_other": {m: bootstrap_gap(held, target, m, best_other) for m in OURS},
        }
        log_parts.append(held.assign(task=target, actually_happened=held[target]))

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    results["meta"] = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit.stdout.strip(),
        "horizon_minutes": HORIZON,
        "log_events": len(events),
        "datasets": int(data["dataset_id"].nunique()),
        "predictions_replayed": len(data),
        "anomalies_used": len(anomalies),
        "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in used},
        "agent_sha256": sha(ROOT / "agents" / "prediction_agent.py"),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    columns = ["task", "dataset_id", "service", "window_start", *METHODS, "actually_happened"]
    pd.concat(log_parts)[columns].to_csv(OUT / "every_prediction.csv", index=False, float_format="%.4f")

    for target in tasks:
        r = results[target]
        for part in ("overall", "early_warning"):
            print(f"\n== {target} / {part} (best other: {r['best_other']})")
            if r[part]:
                print(pd.DataFrame(r[part]).round(3).to_string(index=False))
        print(pd.DataFrame(r["alert_levels"]).round(3).to_string(index=False))
        print(pd.DataFrame(r["per_dataset_auc"]).round(2).T.to_string())
        print("AUC gap 95% CI:", r["auc_gap_vs_best_other"])


if __name__ == "__main__":
    main()
