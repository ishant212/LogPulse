"""Tests for the trend forecast behind the Causal Graph & Forecast tab."""
from __future__ import annotations

import pandas as pd

from agents.forecast import forecast_metric


def _features(values):
    start = pd.Timestamp("2017-05-16T00:00:00Z")
    return pd.DataFrame(
        {
            "service": "api",
            "window_start": [start + pd.Timedelta(minutes=i) for i in range(len(values))],
            "avg_latency": values,
        }
    )


def _run(values, as_of_index):
    features = _features(values)
    return forecast_metric(features, "api", "avg_latency", features["window_start"][as_of_index])


def test_steady_ramp_predicts_a_breach():
    result = _run([100 + 20 * i for i in range(20)], 19)
    assert result["risk_level"] in {"HIGH", "MEDIUM"}
    assert result["time_to_breach_min"] is not None
    assert result["next_step"]


def test_flat_series_is_low_risk():
    result = _run([100.0] * 20, 19)
    assert result["risk_level"] == "LOW"
    assert result["time_to_breach_min"] is None


def test_values_after_as_of_do_not_change_the_forecast():
    calm = _run([100.0] * 30, 14)
    spiky = _run([100.0] * 15 + [9000.0] * 15, 14)
    for key in ("threshold", "slope_per_min", "risk_level", "current"):
        assert calm[key] == spiky[key]
    assert [p.get("forecast") for p in calm["points"]] == [p.get("forecast") for p in spiky["points"]]


def test_too_little_data_makes_no_prediction():
    result = _run([100.0, 200.0], 1)
    assert result["risk_level"] == "INSUFFICIENT_DATA"
