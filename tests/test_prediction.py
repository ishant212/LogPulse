"""Unit and integration tests for LogPulse Day 2 Incident Prediction (agents/prediction_agent.py).

All unit tests use synthetic time-series fixtures isolated from real LogHub datasets.
"""

from __future__ import annotations

import json
import math
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agents.prediction_agent import (
    RISK_PATTERN_NAMES,
    calculate_causal_ewma_and_acceleration,
    calculate_causal_ols_slope,
    classify_risk_level,
    estimate_time_to_breach,
    main as prediction_cli_main,
    parse_dependency_graph,
    run_prediction,
)


def _make_ts(n: int, start: str = "2026-12-08T10:00:00Z", step_min: int = 1) -> list[pd.Timestamp]:
    base = pd.Timestamp(start)
    return [base + pd.Timedelta(minutes=i * step_min) for i in range(n)]


def _make_service_df(
    *,
    dataset_id: str = "SynthDS",
    service: str = "api-gw",
    n: int = 6,
    step_min: int = 1,
    log_volume: list[float] | float = 20.0,
    error_rate: list[float] | float | None = 0.01,
    warning_rate: list[float] | float | None = 0.01,
    avg_latency: list[float] | float | None = 100.0,
    template_rarity: list[float] | float = 1.5,
    extra_cols: dict[str, list[float] | float] | None = None,
) -> pd.DataFrame:
    ts = _make_ts(n, step_min=step_min)

    def _expand(v: Any) -> list[Any]:
        if isinstance(v, list):
            return v
        return [v] * n

    data: dict[str, Any] = {
        "dataset_id": [dataset_id] * n,
        "service": [service] * n,
        "window_start": ts,
        "window_end": [t + pd.Timedelta(minutes=1) for t in ts],
        "log_volume": _expand(log_volume),
        "template_rarity": _expand(template_rarity),
    }
    if error_rate is not None:
        data["error_rate"] = _expand(error_rate)
    if warning_rate is not None:
        data["warning_rate"] = _expand(warning_rate)
    if avg_latency is not None:
        data["avg_latency"] = _expand(avg_latency)
    if extra_cols:
        for k, v in extra_cols.items():
            data[k] = _expand(v)
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# 1–4. OLS Slope, EWMA, EWMA Acceleration, Stable Metrics
# ---------------------------------------------------------------------------


def test_1_ols_slope_calculation_units_per_minute() -> None:
    ts = _make_ts(5, step_min=1)
    vals = [100.0, 130.0, 160.0, 190.0, 220.0]
    res = calculate_causal_ols_slope(ts, vals, metric_name="avg_latency")
    assert res["status"] == "evaluated"
    assert res["n_obs"] == 5
    assert res["slope"] == pytest.approx(30.0, abs=1e-6)
    assert res["slope_unit"] == "ms/min"
    assert res["r_squared"] == pytest.approx(1.0, abs=1e-6)
    assert res["trend"] == "increasing"


def test_2_ewma_calculation_and_smoothing() -> None:
    ts = _make_ts(4, step_min=1)
    vals = [10.0, 20.0, 30.0, 40.0]
    res = calculate_causal_ewma_and_acceleration(ts, vals, alpha=0.5, slow_alpha=0.2)
    # Manual fast EWMA (alpha=0.5): e0=10, e1=15, e2=22.5, e3=31.25
    assert res["status"] == "evaluated"
    assert res["ewma"] == pytest.approx(31.25, abs=1e-4)
    assert res["velocity"] == pytest.approx(8.75, abs=1e-4)
    assert res["trend_state"] in ("increasing", "accelerating_deterioration")


def test_3_ewma_acceleration_detection() -> None:
    ts = _make_ts(6, step_min=1)
    # Convex accelerating spike: 10 -> 11 -> 14 -> 22 -> 40 -> 80
    vals = [10.0, 11.0, 14.0, 22.0, 40.0, 80.0]
    res = calculate_causal_ewma_and_acceleration(
        ts, vals, alpha=0.5, slow_alpha=0.2, velocity_deadband=0.1, accel_deadband=0.1
    )
    assert res["accelerating_deterioration"] is True
    assert res["trend_state"] == "accelerating_deterioration"
    assert res["acceleration"] > 0.0

    # Decreasing trend
    dec = calculate_causal_ewma_and_acceleration(
        ts, [80.0, 60.0, 40.0, 25.0, 15.0, 10.0], alpha=0.5, slow_alpha=0.2
    )
    assert dec["accelerating_deterioration"] is False
    assert dec["trend_state"] == "decreasing"


def test_4_stable_metric_behaviour() -> None:
    ts = _make_ts(6, step_min=1)
    vals = [50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
    ols = calculate_causal_ols_slope(ts, vals, metric_name="avg_latency")
    ewma = calculate_causal_ewma_and_acceleration(ts, vals)
    assert ols["slope"] == 0.0
    assert ols["trend"] == "stable"
    assert ewma["velocity"] == 0.0
    assert ewma["acceleration"] == 0.0
    assert ewma["trend_state"] == "stable"
    assert ewma["accelerating_deterioration"] is False


# ---------------------------------------------------------------------------
# 5–8. Risk Pattern Detection
# ---------------------------------------------------------------------------


def test_5_increasing_latency_detection() -> None:
    df = _make_service_df(avg_latency=[200.0, 260.0, 330.0, 410.0, 500.0, 600.0])
    res = run_prediction(df, output_path=None)
    pred = res["predictions"][0]
    assert "increasing_latency" in pred["risk_patterns"]
    assert pred["risk_score"] >= 0.70
    assert pred["risk_level"] == "HIGH"


def test_6_error_spike_detection() -> None:
    df = _make_service_df(error_rate=[0.01, 0.02, 0.05, 0.14, 0.30, 0.55], avg_latency=None)
    res = run_prediction(df, output_path=None)
    pred = res["predictions"][0]
    assert "error_spike" in pred["risk_patterns"]
    assert pred["risk_level"] == "HIGH"


def test_7_warning_escalation_detection() -> None:
    # Provide warning_count (as in real window_features.parquet) rather than warning_rate directly
    df = _make_service_df(
        warning_rate=None,
        error_rate=0.0,
        avg_latency=None,
        log_volume=[100.0] * 6,
        extra_cols={"warning_count": [2.0, 5.0, 10.0, 18.0, 28.0, 40.0]},
    )
    res = run_prediction(df, output_path=None)
    pred = res["predictions"][0]
    assert "warning_escalation" in pred["risk_patterns"]
    assert pred["risk_level"] in ("MEDIUM", "HIGH")


def test_8_resource_saturation_detection_and_absence_safety() -> None:
    # Absent resource metrics -> never classify resource_saturation
    df_no_res = _make_service_df(error_rate=0.0, avg_latency=100.0)
    res_no_res = run_prediction(df_no_res, output_path=None)
    assert "resource_saturation" not in res_no_res["predictions"][0]["risk_patterns"]

    # Present cpu_percent rising toward saturation -> classify resource_saturation
    df_res = _make_service_df(
        error_rate=0.0,
        avg_latency=100.0,
        extra_cols={"cpu_percent": [55.0, 62.0, 70.0, 78.0, 85.0, 91.0]},
    )
    res_sat = run_prediction(df_res, output_path=None)
    pred = res_sat["predictions"][0]
    assert "resource_saturation" in pred["risk_patterns"]
    assert pred["risk_level"] == "HIGH"


# ---------------------------------------------------------------------------
# 9–11. Dependency Propagation, Direction, and Circular Protection
# ---------------------------------------------------------------------------


def test_9_and_10_cascading_dependency_risk_and_direction() -> None:
    df_up = _make_service_df(service="auth-db", error_rate=[0.02, 0.08, 0.18, 0.35, 0.55, 0.70], avg_latency=None)
    df_dn = _make_service_df(service="checkout-api", error_rate=0.0, warning_rate=0.0, avg_latency=90.0)
    df_unrel = _make_service_df(service="static-cdn", error_rate=0.0, warning_rate=0.0, avg_latency=40.0)
    df = pd.concat([df_up, df_dn, df_unrel], ignore_index=True)

    # Directed: auth-db -> checkout-api (upstream -> downstream)
    correlations = {
        "edges": [
            {"upstream": "auth-db", "downstream": "checkout-api", "weight": 0.9, "relationship": "calls"},
        ]
    }
    res = run_prediction(df, correlations=correlations, output_path=None)
    by_svc = {p["service"]: p for p in res["predictions"]}

    assert "cascading_dependency_risk" in by_svc["checkout-api"]["risk_patterns"]
    assert by_svc["checkout-api"]["risk_score"] > by_svc["static-cdn"]["risk_score"]
    assert len(by_svc["checkout-api"]["dependency_contributions"]) == 1
    assert by_svc["checkout-api"]["dependency_contributions"][0]["upstream_service"] == "auth-db"

    # Reverse direction check: upstream auth-db must NOT receive cascading risk from healthy checkout-api
    assert "cascading_dependency_risk" not in by_svc["auth-db"]["risk_patterns"]
    assert by_svc["auth-db"]["dependency_contributions"] == []


def test_11_circular_dependency_protection() -> None:
    df_a = _make_service_df(service="svc-a", error_rate=[0.05, 0.15, 0.30, 0.50, 0.65, 0.80], avg_latency=None)
    df_b = _make_service_df(service="svc-b", error_rate=0.0, warning_rate=0.0, avg_latency=None)
    df_c = _make_service_df(service="svc-c", error_rate=0.0, warning_rate=0.0, avg_latency=None)
    df = pd.concat([df_a, df_b, df_c], ignore_index=True)

    # Cycle: svc-a -> svc-b -> svc-c -> svc-a
    correlations = {
        "edges": [
            {"source": "svc-a", "target": "svc-b", "weight": 0.8},
            {"source": "svc-b", "target": "svc-c", "weight": 0.8},
            {"source": "svc-c", "target": "svc-a", "weight": 0.8},
        ]
    }
    res = run_prediction(df, correlations=correlations, output_path=None)
    by_svc = {p["service"]: p for p in res["predictions"]}

    # No infinite loop, bounded scores in [0, 1], svc-a doesn't amplify itself from its own downstream
    for p in res["predictions"]:
        assert 0.0 <= p["risk_score"] <= 1.0
    assert by_svc["svc-a"]["dependency_contributions"] == []
    assert by_svc["svc-b"]["risk_score"] > by_svc["svc-c"]["risk_score"]


# ---------------------------------------------------------------------------
# 12–15. Risk Score Boundaries, Classification, Time-to-Breach & Null TTB
# ---------------------------------------------------------------------------


def test_12_and_13_risk_score_boundaries_and_classification() -> None:
    assert classify_risk_level(0.0) == "LOW"
    assert classify_risk_level(0.3999) == "LOW"
    assert classify_risk_level(0.40) == "MEDIUM"
    assert classify_risk_level(0.6999) == "MEDIUM"
    assert classify_risk_level(0.70) == "HIGH"
    assert classify_risk_level(1.0) == "HIGH"

    df_healthy = _make_service_df(error_rate=0.0, warning_rate=0.0, avg_latency=80.0)
    res_low = run_prediction(df_healthy, output_path=None)
    p_low = res_low["predictions"][0]
    assert 0.0 <= p_low["risk_score"] < 0.40
    assert p_low["risk_level"] == "LOW"


def test_14_time_to_breach_calculation() -> None:
    # Exact prompt example: 400 ms, threshold 700 ms, +30 ms/min -> 10.0 min
    ttb = estimate_time_to_breach(400.0, 30.0, 700.0, trend="increasing", n_obs=5)
    assert ttb == pytest.approx(10.0, abs=1e-4)

    # End-to-end check with synthetic latency ramp
    df = _make_service_df(
        n=5,
        error_rate=0.0,
        warning_rate=0.0,
        avg_latency=[280.0, 310.0, 340.0, 370.0, 400.0],
    )
    res = run_prediction(df, thresholds={"avg_latency": 700.0}, output_path=None)
    assert res["predictions"][0]["time_to_breach_min"] == pytest.approx(10.0, abs=0.1)


def test_15_null_time_to_breach_conditions() -> None:
    assert estimate_time_to_breach(400.0, 0.0, 700.0, trend="stable", n_obs=5) is None
    assert estimate_time_to_breach(400.0, -10.0, 700.0, trend="decreasing", n_obs=5) is None
    assert estimate_time_to_breach(400.0, 30.0, None, trend="increasing", n_obs=5) is None
    assert estimate_time_to_breach(400.0, 30.0, 700.0, trend="increasing", n_obs=2, min_observations=3) is None
    assert estimate_time_to_breach(400.0, 1e-9, 700.0, trend="increasing", n_obs=5) is None


# ---------------------------------------------------------------------------
# 16–18. Missing Metrics, Insufficient Observations, No Future Leakage
# ---------------------------------------------------------------------------


def test_16_and_17_missing_metrics_and_insufficient_observations() -> None:
    # Only 2 rows + avg_latency=NaN + no warning_count -> must not fail or fabricate
    df = pd.DataFrame(
        {
            "dataset_id": ["SparseDS", "SparseDS"],
            "service": ["worker", "worker"],
            "window_start": _make_ts(2),
            "log_volume": [5.0, 6.0],
            "template_rarity": [2.0, 2.1],
            "error_rate": [np.nan, np.nan],
            "avg_latency": [np.nan, np.nan],
        }
    )
    res = run_prediction(df, output_path=None)
    pred = res["predictions"][0]
    assert pred["time_to_breach_min"] is None
    assert "avg_latency" not in pred["evidence_metrics"]["metrics"]
    assert "error_rate" not in pred["evidence_metrics"]["metrics"]
    assert pred["evidence_metrics"]["metrics"]["log_volume"]["ols_slope"] is None
    assert pred["evidence_metrics"]["metrics"]["log_volume"]["ols_trend"] == "insufficient_history"


def test_18_no_future_data_leakage() -> None:
    ts = _make_ts(10, step_min=1)
    vals_a = [100.0, 110.0, 120.0, 130.0, 140.0, 900.0, 950.0, 990.0, 1000.0, 1200.0]
    vals_b = [100.0, 110.0, 120.0, 130.0, 140.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    t_cut = ts[4]

    ols_a = calculate_causal_ols_slope(ts, vals_a, target_time=t_cut, metric_name="avg_latency")
    ols_b = calculate_causal_ols_slope(ts, vals_b, target_time=t_cut, metric_name="avg_latency")
    assert ols_a == ols_b

    ewma_a = calculate_causal_ewma_and_acceleration(ts, vals_a, target_time=t_cut)
    ewma_b = calculate_causal_ewma_and_acceleration(ts, vals_b, target_time=t_cut)
    assert ewma_a == ewma_b

    # Future anomaly timestamp > latest window_start must NOT leak into prediction
    df_past = _make_service_df(n=5, error_rate=0.0, warning_rate=0.0, avg_latency=100.0)
    future_anom = [
        {
            "incident_id": "INC-9999",
            "dataset_id": "SynthDS",
            "service": "api-gw",
            "timestamp": (ts[4] + pd.Timedelta(minutes=10)).isoformat(),
            "anomaly_score": 0.99,
            "severity_tag": "CRITICAL",
        }
    ]
    res_with_future = run_prediction(df_past, anomalies=future_anom, output_path=None)
    assert "anomaly_context" not in res_with_future["predictions"][0]["evidence_metrics"]
    assert res_with_future["predictions"][0]["risk_level"] == "LOW"


# ---------------------------------------------------------------------------
# 19–22. Recommendations, Evidence Integrity, Offline & LLM Fallback
# ---------------------------------------------------------------------------


def test_19_and_20_recommendation_ranking_and_evidence_integrity() -> None:
    df_up = _make_service_df(
        service="db",
        error_rate=[0.10, 0.25, 0.40, 0.55, 0.70, 0.85],
        avg_latency=None,
    )
    df_dn = _make_service_df(
        service="web",
        error_rate=[0.01, 0.02, 0.05, 0.12, 0.22, 0.35],
        avg_latency=[200.0, 260.0, 340.0, 430.0, 520.0, 620.0],
    )
    df = pd.concat([df_up, df_dn], ignore_index=True)
    corrs = {"edges": [{"upstream": "db", "downstream": "web", "weight": 0.85}]}

    res = run_prediction(df, correlations=corrs, output_path=None)
    by_svc = {p["service"]: p for p in res["predictions"]}
    web_pred = by_svc["web"]

    assert web_pred["risk_level"] == "HIGH"
    assert 0.0 <= web_pred["confidence"] <= 1.0
    assert isinstance(web_pred["impact"], str) and "db" in web_pred["impact"] or "web" in web_pred["impact"]
    assert web_pred["expected_recovery_time_min"] is not None and web_pred["expected_recovery_time_min"] > 0

    actions = web_pred["recommended_actions"]
    assert len(actions) >= 2
    assert [a["rank"] for a in actions] == list(range(1, len(actions) + 1))
    # Upstream dependency triage should rank HIGH
    assert actions[0]["priority"] == "HIGH"
    # Evidence metrics preserve exact values & slopes
    assert web_pred["evidence_metrics"]["metrics"]["avg_latency"]["current"] == pytest.approx(620.0)
    assert web_pred["evidence_metrics"]["metrics"]["error_rate"]["ols_slope"] > 0


def test_21_and_22_offline_execution_and_llm_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    df = _make_service_df(error_rate=[0.05, 0.10, 0.20, 0.35, 0.50, 0.65])

    # Offline execution without Ollama
    res_off = run_prediction(df, use_llm=False, output_path=None)
    assert res_off["llm_used"] is False
    assert res_off["llm_status"] == "disabled"

    # Simulate Ollama unreachable when use_llm=True
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"reasoning_model": "qwen3:8b", "ollama_url": "http://127.0.0.1:59999"}), encoding="utf-8")

    def _fail_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)
    res_fb = run_prediction(df, use_llm=True, settings_path=settings_file, output_path=None)
    assert res_fb["status"] == "ok"
    assert res_fb["llm_used"] is False
    assert res_fb["llm_model"] == "qwen3:8b"
    assert "fallback_deterministic" in res_fb["llm_status"]
    assert res_fb["predictions"][0]["risk_score"] == res_off["predictions"][0]["risk_score"]


# ---------------------------------------------------------------------------
# 23–24. CLI Execution & JSON Output Schema
# ---------------------------------------------------------------------------


def test_23_and_24_cli_execution_and_json_schema(tmp_path: Path) -> None:
    df = _make_service_df(
        service="payment-svc",
        error_rate=[0.02, 0.05, 0.12, 0.24, 0.40, 0.60],
        avg_latency=[150.0, 210.0, 290.0, 380.0, 480.0, 590.0],
    )
    feat_path = tmp_path / "features.parquet"
    df.to_parquet(feat_path, index=False)

    anom_path = tmp_path / "anomalies.json"
    anom_path.write_text(
        json.dumps(
            {
                "anomalies": [
                    {
                        "incident_id": "INC-0001",
                        "dataset_id": "SynthDS",
                        "service": "payment-svc",
                        "timestamp": df["window_start"].iloc[-1].isoformat(),
                        "anomaly_score": 0.91,
                        "severity_tag": "CRITICAL",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    corr_path = tmp_path / "correlations.json"
    corr_path.write_text(json.dumps({"edges": []}), encoding="utf-8")

    out_path = tmp_path / "predictions.json"
    exit_code = prediction_cli_main(
        [
            "--features",
            str(feat_path),
            "--anomalies",
            str(anom_path),
            "--correlations",
            str(corr_path),
            "--output",
            str(out_path),
            "--no-llm",
        ]
    )
    assert exit_code == 0
    assert out_path.exists()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["horizon_minutes"] == 15
    assert len(payload["predictions"]) == 1

    required_fields = {
        "prediction_id",
        "prediction_timestamp",
        "dataset_id",
        "service",
        "horizon_minutes",
        "risk_score",
        "risk_level",
        "risk_patterns",
        "time_to_breach_min",
        "evidence_metrics",
        "dependency_contributions",
        "recommended_actions",
        "confidence",
        "impact",
        "expected_recovery_time_min",
        "prediction_method",
        "model_or_rule_version",
    }
    pred = payload["predictions"][0]
    assert required_fields.issubset(set(pred.keys()))
    assert pred["risk_level"] in ("LOW", "MEDIUM", "HIGH")
    assert set(pred["risk_patterns"]).issubset(set(RISK_PATTERN_NAMES))
    assert parse_dependency_graph(corr_path) == []
