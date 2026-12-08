"""Short-horizon trend forecast per service, used by the Causal Graph & Forecast tab.

A linear fit over the trailing minutes up to ``as_of``. Nothing after ``as_of``
enters the fit or the threshold; later values are returned only so the chart can
compare the projection with what actually happened.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

METRICS = ("error_count", "warning_count", "log_volume", "avg_latency")
_COUNT_METRICS = {"error_count", "warning_count", "log_volume"}
_RISK_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "INSUFFICIENT_DATA": 0}
_MIN_OBSERVED = 4
_MIN_R_SQUARED = 0.3
_NEXT_STEPS = {
    "error_count": "Inspect the newest ERROR/FATAL lines and recent changes to this service.",
    "warning_count": "Review the repeating warnings before they turn into errors.",
    "log_volume": "Check for retry loops or a traffic surge, and confirm capacity headroom.",
    "avg_latency": "Check dependency response times, connection pools and queue depth.",
}


def forecast_metric(
    features: pd.DataFrame,
    service: str,
    metric: str,
    as_of: pd.Timestamp,
    *,
    horizon: int = 15,
    lookback: int = 30,
) -> dict[str, Any]:
    """Project one metric of one service ``horizon`` minutes past ``as_of``."""
    as_of = pd.Timestamp(as_of).floor("min")
    minute = pd.Timedelta(minutes=1)
    rows = features[features["service"] == service]
    observed = (
        rows.set_index("window_start")[metric].astype(float).sort_index()
        if metric in rows.columns
        else pd.Series(dtype=float)
    )
    observed = observed[~observed.index.duplicated(keep="last")]
    result: dict[str, Any] = {
        "service": service,
        "metric": metric,
        "as_of": as_of.isoformat(),
        "horizon_minutes": horizon,
        "risk_level": "INSUFFICIENT_DATA",
        "current": None,
        "threshold": None,
        "slope_per_min": None,
        "r_squared": None,
        "time_to_breach_min": None,
        "why": "Not enough recent data to fit a trend.",
        "next_step": None,
        "points": [],
    }
    if features.empty or observed.dropna().empty:
        return result

    start = max(as_of - (lookback - 1) * minute, features["window_start"].min())
    end = min(as_of + horizon * minute, features["window_start"].max())
    grid = pd.date_range(start, max(end, as_of), freq="min")
    actual = observed.reindex(grid)
    if metric in _COUNT_METRICS:
        actual = actual.fillna(0.0)  # a minute without logs is a real zero count

    points = {
        t: {
            "timestamp": t.isoformat(),
            "actual": None if t > as_of or pd.isna(v) else round(float(v), 3),
            "later_actual": None if t < as_of or pd.isna(v) else round(float(v), 3),
        }
        for t, v in actual.items()
    }
    history = actual[actual.index <= as_of].dropna()
    seen = observed[(observed.index >= start) & (observed.index <= as_of)].dropna()
    result["points"] = list(points.values())
    if len(seen) < _MIN_OBSERVED or len(history) < _MIN_OBSERVED:
        return result

    x = np.array([(t - as_of) / minute for t in history.index], dtype=float)
    y = history.to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    total = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 - float((residual**2).sum()) / total if total > 0 else 0.0
    sigma = float(np.sqrt((residual**2).sum() / max(len(x) - 2, 1)))
    spread = float(((x - x.mean()) ** 2).sum()) or 1.0

    past = observed[observed.index <= as_of].dropna()
    threshold = float(past.quantile(0.95))
    if metric in _COUNT_METRICS:
        threshold = max(threshold, 1.0)
    current = float(y[-1])
    trending = r_squared >= _MIN_R_SQUARED and slope > 0

    breach: Optional[int] = 0 if current > threshold else None
    for step in range(0, horizon + 1):
        t = as_of + step * minute
        value = max(0.0, float(slope * step + intercept))
        half = 1.96 * sigma * float(np.sqrt(1 + 1 / len(x) + (step - x.mean()) ** 2 / spread))
        point = points.setdefault(t, {"timestamp": t.isoformat(), "actual": None, "later_actual": None})
        point["forecast"] = round(value, 3)
        point["band"] = [round(max(0.0, value - half), 3), round(value + half, 3)]
        # A weak fit is noise, not a trend, so it never predicts a breach.
        if breach is None and trending and step > 0 and value > threshold:
            breach = step

    if (breach == 0 and trending) or (breach is not None and 0 < breach <= 5):
        level = "HIGH"
    elif breach is not None:
        level = "MEDIUM"
    else:
        level = "LOW"

    label = metric.replace("_", " ")
    if breach == 0:
        why = f"{label} is {current:g} per minute, above its usual limit of {threshold:g}."
    elif breach is not None:
        why = f"{label} is rising {slope:.2f} per minute and would pass {threshold:g} in about {breach} min."
    else:
        why = f"{label} shows no sustained rise toward its usual limit of {threshold:g}."
    if metric == "avg_latency":
        why = why.replace(" per minute, above", " ms, above")

    result.update(
        {
            "risk_level": level,
            "current": round(current, 3),
            "threshold": round(threshold, 3),
            "slope_per_min": round(float(slope), 4),
            "r_squared": round(r_squared, 3),
            "time_to_breach_min": breach,
            "why": why,
            "next_step": _NEXT_STEPS[metric] if level != "LOW" else None,
            "points": [points[t] for t in sorted(points)],
        }
    )
    return result


def rank_risks(features: pd.DataFrame, as_of: pd.Timestamp, *, horizon: int = 15) -> list[dict[str, Any]]:
    """The riskiest metric of every service at ``as_of``, highest risk first."""
    as_of = pd.Timestamp(as_of).floor("min")
    recent = features[
        (features["window_start"] <= as_of) & (features["window_start"] > as_of - pd.Timedelta(minutes=30))
    ]
    risks = []
    for service in sorted(recent["service"].dropna().unique()):
        options = [forecast_metric(features, service, m, as_of, horizon=horizon) for m in METRICS]
        worst = max(
            options,
            key=lambda r: (
                _RISK_RANK[r["risk_level"]],
                -(r["time_to_breach_min"] if r["time_to_breach_min"] is not None else horizon + 1),
            ),
        )
        risks.append({k: v for k, v in worst.items() if k != "points"})
    return sorted(risks, key=lambda r: (-_RISK_RANK[r["risk_level"]], r["service"]))
