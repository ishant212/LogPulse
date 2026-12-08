"""Tests for the LangGraph pipeline orchestrator."""
from __future__ import annotations

import json

from agents.orchestrator import build_pipeline_graph, overview_mermaid
from run_day1 import run_pipeline


def _ramp_log(tmp_path):
    """Latency climbing 20 ms every minute, so the true slope is known."""
    lines = [
        json.dumps(
            {
                "timestamp": f"2017-05-16T00:{minute:02d}:{second:02d}Z",
                "service": "nova-api",
                "level": "INFO",
                "message": "GET /servers",
                "latency": 100 + 20 * minute,
            }
        )
        for minute in range(12)
        for second in (5, 35)
    ]
    path = tmp_path / "ramp.json"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_graph_contains_every_pipeline_agent():
    nodes = set(build_pipeline_graph().get_graph().nodes)
    assert {"parser", "feature_engine", "anomaly_detector", "novelty_consensus", "triage",
            "correlation", "prediction"} <= nodes
    assert "pipe_prediction" in overview_mermaid()


def test_pipeline_runs_prediction_with_correct_slope_units(tmp_path):
    out = tmp_path / "out"
    result = run_pipeline(_ramp_log(tmp_path), output_dir=out, enable_triage=False)
    assert result.total_events == 24
    predictions = json.loads((out / "predictions.json").read_text())["predictions"]
    slopes = [
        m["ols_slope"]
        for p in predictions
        for m in p["evidence_metrics"]["metrics"].values()
        if m.get("unit") == "ms" or m.get("slope_unit", "").startswith("ms")
        if m.get("ols_slope") is not None
    ]
    assert slopes and abs(max(slopes) - 20) < 0.5  # 20000 if the units were wrong
