"""Pipeline contract and schema validator tests."""

from __future__ import annotations

import json
from pathlib import Path

from agents.feature_engine import run_feature_engineering
from agents.parser import parse_logs
from core.validators import (
    validate_anomalies,
    validate_baseline_summary,
    validate_canonical_logs,
    validate_window_features,
)


def test_sample_logs_parse_and_validate_through_feature_stage() -> None:
    sample_path = Path("data/sample/sample_logs.json")
    assert sample_path.exists()
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    assert len(raw) == 50

    df_logs = parse_logs(sample_path)
    log_check = validate_canonical_logs(df_logs, strict_dtypes=True)
    assert log_check.valid, log_check.errors
    assert df_logs["dataset_id"].nunique() == 5

    wf, summary = run_feature_engineering(
        df_logs,
        window_size="1min",
        parquet_path=None,
        summary_path=None,
    )
    wf_check = validate_window_features(wf)
    assert wf_check.valid, wf_check.errors

    summary_check = validate_baseline_summary(summary)
    assert summary_check.valid, summary_check.errors


def test_validators_catch_label_leakage_and_bad_anomalies() -> None:
    bad_summary = {
        "dataset_ids": ["BGL"],
        "window_size": "1min",
        "available_metrics": ["log_volume", "label"],
        "services": ["kernel"],
        "total_events": 10,
        "total_windows": 2,
    }
    res = validate_baseline_summary(bad_summary)
    assert not res.valid
    assert any("leaked" in e for e in res.errors)

    bad_anomalies = [{"service": "nova-api", "anomaly_score": 0.9}]
    anom_res = validate_anomalies(bad_anomalies)
    assert not anom_res.valid
