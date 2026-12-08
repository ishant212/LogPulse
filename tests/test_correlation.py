"""Tests for the event correlation and enrichment agent."""
from __future__ import annotations

import json

import pandas as pd

from agents.correlation_agent import main, run_correlation


def _anomaly(incident_id, service, timestamp, severity="HIGH", dataset_id="OpenStack"):
    return {
        "incident_id": incident_id,
        "dataset_id": dataset_id,
        "service": service,
        "timestamp": timestamp,
        "severity_tag": severity,
        "anomaly_score": 0.8,
        "trigger_reason": "test",
    }


def test_upstream_then_downstream_forms_one_group():
    result = run_correlation(
        [
            _anomaly("INC-2", "nova-compute", "2017-05-16T00:00:15Z", "CRITICAL"),
            _anomaly("INC-1", "nova-api", "2017-05-16T00:00:00Z"),
        ],
        output_path=None,
    )

    [group] = result["correlated_groups"]
    assert group["root_service"] == "nova-api"
    assert group["incident_ids"] == ["INC-1", "INC-2"]
    assert group["severity"] == "CRITICAL"
    assert group["lag_seconds"] == 15
    assert 0.0 <= group["correlation_confidence"] <= 1.0

    [edge] = result["edges"]
    assert (edge["source"], edge["target"]) == ("nova-api", "nova-compute")
    assert edge["relation"] == "causal_dependency"
    assert edge["lag_seconds"] == 15

    assert all(n["environment"] == "production" and n["version"] == "v2.4.1" for n in result["nodes"])
    assert {n["id"]: n["status"] for n in result["nodes"]} == {
        "nova-api": "root_cause",
        "nova-compute": "affected",
    }
    stamps = [item["timestamp"] for item in result["timeline"]]
    assert stamps == sorted(stamps) and len(stamps) == 2


def test_far_apart_anomalies_do_not_correlate():
    result = run_correlation(
        [
            _anomaly("INC-1", "nova-api", "2017-05-16T00:00:00Z"),
            _anomaly("INC-2", "nova-compute", "2017-05-16T02:00:00Z"),
        ],
        output_path=None,
    )
    assert result["correlated_groups"] == []
    assert result["edges"] == []


def test_datasets_are_never_correlated_with_each_other():
    result = run_correlation(
        [
            _anomaly("INC-1", "kernel", "2005-06-01T00:00:00Z", dataset_id="BGL"),
            _anomaly("INC-2", "kernel", "2005-06-01T00:00:00Z", dataset_id="Linux"),
        ],
        output_path=None,
    )
    assert result["correlated_groups"] == []
    assert {n["id"] for n in result["nodes"]} == {"BGL:kernel", "Linux:kernel"}


def test_dependency_raises_confidence_and_order_matters():
    def edge(first, second):
        return run_correlation(
            [_anomaly("a", first, "2017-05-16T00:00:00Z"), _anomaly("b", second, "2017-05-16T00:01:00Z")],
            output_path=None,
        )["edges"][0]

    causal = edge("nova-api", "nova-scheduler")
    reversed_order = edge("nova-scheduler", "nova-api")
    unrelated = edge("nova-api", "apache")
    assert causal["confidence"] > reversed_order["confidence"] > unrelated["confidence"]
    assert reversed_order["relation"] == "dependency_out_of_order"
    assert reversed_order["lag_seconds"] == -60
    assert unrelated["relation"] == "temporal"


def test_unknown_service_defaults_and_metric_transition():
    features = pd.DataFrame(
        {
            "dataset_id": ["X", "X"],
            "service": ["mystery", "mystery"],
            "window_start": ["2017-05-16T00:00:00Z", "2017-05-16T00:01:00Z"],
            "error_rate": [0.0, 0.9],
        }
    )
    result = run_correlation(
        [_anomaly("a", "mystery", "2017-05-16T00:01:00Z", dataset_id="X")],
        features,
        output_path=None,
    )
    assert result["nodes"][0]["version"] == "unknown"
    assert [i["event_type"] for i in result["timeline"]].count("metric_transition") == 1


def test_cli_writes_output(tmp_path):
    source = tmp_path / "anomalies.json"
    source.write_text(json.dumps({"anomalies": [_anomaly("a", "nova-api", "2017-05-16T00:00:00Z")]}))
    out = tmp_path / "correlations.json"
    assert main(["--anomalies", str(source), "--features", str(tmp_path / "none"), "--output", str(out)]) == 0
    assert json.loads(out.read_text())["summary"]["total_events"] == 1
