"""Tests for the dataset-agnostic feature engineering module (Member 2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.feature_engine import (
    ALL_WINDOW_COLUMNS,
    COMPACT_MODEL_FEATURES,
    CORE_METRIC_VOCABULARY,
    DEFAULT_MISSING_SERVICE,
    FEATURE_COLUMNS,
    MODEL_ID_COLUMNS,
    build_baseline_summary,
    build_model_ready_dataset,
    compute_template_rarity,
    compute_window_features,
    discover_available_metrics,
    discover_entities,
    prepare_canonical_events,
    run_feature_engineering,
)
from core.schema import CANONICAL_COLUMNS, empty_canonical_dataframe


def _make_canonical_events(records: list[dict]) -> pd.DataFrame:
    """Build a canonical-shaped DataFrame from partial event dictionaries."""
    base_defaults = {
        "line_id": 1,
        "timestamp": "2026-01-15T10:00:05Z",
        "service": "auth-api",
        "level": "INFO",
        "template_id": "T1",
        "template": "User login succeeded",
        "http_status": 200,
        "latency": 12.5,
        "raw_msg": "INFO auth-api login ok",
        "label": 0,
        "dataset_id": "DatasetA",
        "source_file": "app.log",
        "host": "node-01",
        "component": "auth",
        "attributes": {},
        "parse_confidence": 1.0,
    }
    rows = []
    for i, rec in enumerate(records, start=1):
        row = dict(base_defaults)
        row["line_id"] = i
        row.update(rec)
        rows.append(row)
    return pd.DataFrame(rows, columns=list(CANONICAL_COLUMNS))


def test_all_four_initial_metrics_available() -> None:
    """Dataset A: timestamps, severity, template IDs, and latency all present."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:01Z", "level": "INFO", "template_id": "T1", "latency": 10.0},
            {"timestamp": "2026-01-15T10:00:20Z", "level": "ERROR", "template_id": "T2", "latency": 30.0},
            {"timestamp": "2026-01-15T10:01:05Z", "level": "WARN", "template_id": "T1", "latency": 20.0},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert summary["available_metrics"] == [
        "log_volume",
        "error_rate",
        "template_rarity",
        "avg_latency",
    ]
    assert len(features) == 2
    assert features["avg_latency"].notna().all()
    assert features["max_latency"].iloc[0] == pytest.approx(30.0)
    assert features["p95_latency"].iloc[0] == pytest.approx(29.0)


def test_latency_missing_excludes_avg_latency() -> None:
    """Dataset B: no latency observations -> avg_latency excluded, others kept."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:01Z", "level": "INFO", "template_id": "T1", "latency": None},
            {"timestamp": "2026-01-15T10:00:15Z", "level": "ERROR", "template_id": "T2", "latency": np.nan},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert summary["available_metrics"] == [
        "log_volume",
        "error_rate",
        "template_rarity",
    ]
    assert "avg_latency" not in summary["available_metrics"]
    assert features["avg_latency"].isna().all()
    assert features["max_latency"].isna().all()
    assert features["p95_latency"].isna().all()


def test_severity_missing_excludes_error_rate() -> None:
    """Missing or all-invalid severity -> error_rate excluded (not fabricated as 0)."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:01Z", "level": None, "template_id": "T1", "latency": 15.0},
            {"timestamp": "2026-01-15T10:00:10Z", "level": "NOT_A_LEVEL", "template_id": "T2", "latency": 25.0},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert "error_rate" not in summary["available_metrics"]
    assert summary["available_metrics"] == [
        "log_volume",
        "template_rarity",
        "avg_latency",
    ]
    assert features["error_count"].isna().all()
    assert features["error_rate"].isna().all()
    assert features["warning_count"].isna().all()


def test_template_ids_missing_excludes_template_rarity() -> None:
    """Missing template IDs -> template_rarity excluded and unique_templates is NaN."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:01Z", "level": "INFO", "template_id": None, "latency": 10.0},
            {"timestamp": "2026-01-15T10:00:10Z", "level": "ERROR", "template_id": "", "latency": 20.0},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert "template_rarity" not in summary["available_metrics"]
    assert summary["available_metrics"] == [
        "log_volume",
        "error_rate",
        "avg_latency",
    ]
    assert features["template_rarity"].isna().all()
    assert features["unique_templates"].isna().all()


def test_only_timestamps_available_dataset_c() -> None:
    """Dataset C: timestamps only -> only log_volume is available."""
    df = _make_canonical_events(
        [
            {
                "timestamp": "2026-01-15T10:00:01Z",
                "level": None,
                "template_id": None,
                "latency": None,
                "http_status": None,
            },
            {
                "timestamp": "2026-01-15T10:00:30Z",
                "level": None,
                "template_id": None,
                "latency": None,
                "http_status": None,
            },
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert summary["available_metrics"] == ["log_volume"]
    assert features["log_volume"].iloc[0] == 2
    assert features["http_5xx_count"].isna().all()
    assert features["http_failure_rate"].isna().all()


def test_multiple_services_separated_in_windows() -> None:
    """Events from different services in the same minute create separate service windows."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:05Z", "service": "svc-alpha", "level": "INFO"},
            {"timestamp": "2026-01-15T10:00:10Z", "service": "svc-beta", "level": "ERROR"},
            {"timestamp": "2026-01-15T10:00:15Z", "service": "svc-beta", "level": "INFO"},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert summary["services"] == ["svc-alpha", "svc-beta"]
    assert len(features) == 2
    alpha_row = features[features["service"] == "svc-alpha"].iloc[0]
    beta_row = features[features["service"] == "svc-beta"].iloc[0]
    assert alpha_row["log_volume"] == 1
    assert alpha_row["error_rate"] == pytest.approx(0.0)
    assert beta_row["log_volume"] == 2
    assert beta_row["error_rate"] == pytest.approx(0.5)


def test_multiple_hosts_discovered_dynamically() -> None:
    """Multiple hosts and components are discovered dynamically without hardcoding."""
    df = _make_canonical_events(
        [
            {"host": "worker-b", "component": "scheduler"},
            {"host": "worker-a", "component": "executor"},
            {"host": "worker-b", "component": None},
        ]
    )
    _, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert summary["hosts"] == ["worker-a", "worker-b"]
    assert summary["components"] == ["executor", "scheduler"]


def test_multiple_dataset_ids_isolated() -> None:
    """Unrelated datasets remain isolated in windows and template rarity distributions."""
    df = _make_canonical_events(
        [
            {"dataset_id": "BGL", "service": "kernel", "template_id": "T1", "timestamp": "2026-01-15T10:00:01Z"},
            {"dataset_id": "BGL", "service": "kernel", "template_id": "T1", "timestamp": "2026-01-15T10:00:02Z"},
            {"dataset_id": "BGL", "service": "kernel", "template_id": "T1", "timestamp": "2026-01-15T10:00:03Z"},
            {"dataset_id": "HDFS", "service": "kernel", "template_id": "T1", "timestamp": "2026-01-15T10:00:01Z"},
            {"dataset_id": "HDFS", "service": "kernel", "template_id": "T2", "timestamp": "2026-01-15T10:00:02Z"},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert summary["dataset_ids"] == ["BGL", "HDFS"]
    assert len(features) == 2

    bgl = features[features["dataset_id"] == "BGL"].iloc[0]
    hdfs = features[features["dataset_id"] == "HDFS"].iloc[0]
    assert bgl["log_volume"] == 3
    assert hdfs["log_volume"] == 2
    # BGL has only T1 (N=3, K=1 -> R=-log((3+1)/(3+1))=0.0); HDFS has 2 distinct templates -> rarity > 0.
    assert bgl["template_rarity"] == pytest.approx(0.0)
    assert hdfs["template_rarity"] > 0.0


def test_invalid_timestamps_dropped_safely() -> None:
    """Missing and unparseable timestamps are dropped without crashing or mutating input."""
    df = _make_canonical_events(
        [
            {"timestamp": "not-a-timestamp", "service": "api"},
            {"timestamp": None, "service": "api"},
            {"timestamp": "2026-01-15T10:00:10Z", "service": "api"},
        ]
    )
    original_copy = df.copy(deep=True)
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    # Original input DataFrame must remain untouched.
    pd.testing.assert_frame_equal(df, original_copy)
    assert summary["total_events"] == 1
    assert summary["dropped_invalid_timestamp_events"] == 2
    assert len(features) == 1


def test_empty_input_handled_gracefully() -> None:
    """Empty canonical DataFrame produces valid empty features and summary."""
    empty_df = empty_canonical_dataframe()
    features, summary = run_feature_engineering(
        empty_df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert features.empty
    assert list(features.columns) == list(ALL_WINDOW_COLUMNS)
    assert summary["available_metrics"] == []
    assert summary["total_events"] == 0
    assert summary["total_windows"] == 0
    assert summary["dataset_ids"] == []
    assert summary["services"] == []


def test_null_values_and_duplicate_line_ids_preserved() -> None:
    """Null services normalize consistently; duplicate line_ids are not deduplicated."""
    df = _make_canonical_events(
        [
            {"line_id": 1, "service": None, "host": None, "component": None, "source_file": "a.log"},
            {"line_id": 1, "service": "  ", "host": "", "component": None, "source_file": "b.log"},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert len(features) == 1
    assert features["service"].iloc[0] == DEFAULT_MISSING_SERVICE
    assert features["log_volume"].iloc[0] == 2
    assert summary["services"] == [DEFAULT_MISSING_SERVICE]
    assert summary["hosts"] == []
    assert summary["components"] == []


def test_genuine_zero_error_counts_remain_available() -> None:
    """Genuine zero error counts/rates are valid numeric data and keep error_rate available."""
    df = _make_canonical_events(
        [
            {"level": "INFO", "template_id": "T1", "latency": 5.0},
            {"level": "DEBUG", "template_id": "T1", "latency": 10.0},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert features["error_count"].iloc[0] == pytest.approx(0.0)
    assert features["error_rate"].iloc[0] == pytest.approx(0.0)
    assert "error_rate" in summary["available_metrics"]


def test_invalid_latency_sanitized() -> None:
    """Negative or non-numeric latencies become NaN rather than corrupting averages."""
    df = _make_canonical_events(
        [
            {"latency": -10.0},
            {"latency": "bad-latency"},
            {"latency": 40.0},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert "avg_latency" in summary["available_metrics"]
    assert features["avg_latency"].iloc[0] == pytest.approx(40.0)
    assert features["max_latency"].iloc[0] == pytest.approx(40.0)


def test_infinite_latency_excluded() -> None:
    """All-infinite latency values result in NaN and exclude avg_latency."""
    df = _make_canonical_events(
        [
            {"latency": np.inf},
            {"latency": -np.inf},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert features["avg_latency"].isna().all()
    assert "avg_latency" not in summary["available_metrics"]


def test_correct_error_rate_and_http_metrics_calculation() -> None:
    """Verify exact error_rate, warning_count, http_5xx_count, and http_failure_rate."""
    df = _make_canonical_events(
        [
            {"level": "ERROR", "http_status": 502},
            {"level": "CRITICAL", "http_status": 500},
            {"level": "warning", "http_status": 404},
            {"level": "INFO", "http_status": 200},
            {"level": "INFO", "http_status": None},
        ]
    )
    features = compute_window_features(df, window_size="1min")
    row = features.iloc[0]

    assert row["log_volume"] == 5
    assert row["error_count"] == pytest.approx(2.0)
    assert row["error_rate"] == pytest.approx(2.0 / 5.0)
    assert row["warning_count"] == pytest.approx(1.0)
    assert row["http_5xx_count"] == pytest.approx(2.0)
    assert row["http_failure_rate"] == pytest.approx(3.0 / 4.0)


def test_template_rarity_calculation_and_no_future_leakage() -> None:
    """Verify smoothed information-content rarity and chronological non-leakage."""
    # Window 0: 4x T1; Window 1: 1x T2 (unseen in Window 0); Window 2: 4x T2
    # With causal_rarity=True, Window 1 sees only Window 0 (T2 count=0, N=4, K=1),
    # unaffected by Window 2's burst of T2.
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:01Z", "template_id": "T1"},
            {"timestamp": "2026-01-15T10:00:02Z", "template_id": "T1"},
            {"timestamp": "2026-01-15T10:00:03Z", "template_id": "T1"},
            {"timestamp": "2026-01-15T10:00:04Z", "template_id": "T1"},
            {"timestamp": "2026-01-15T10:01:05Z", "template_id": "T2"},
            {"timestamp": "2026-01-15T10:02:05Z", "template_id": "T2"},
            {"timestamp": "2026-01-15T10:02:06Z", "template_id": "T2"},
            {"timestamp": "2026-01-15T10:02:07Z", "template_id": "T2"},
            {"timestamp": "2026-01-15T10:02:08Z", "template_id": "T2"},
        ]
    )
    features_full = compute_window_features(df, window_size="1min", alpha=1.0, causal_rarity=True)
    features_prefix = compute_window_features(df.iloc[:5], window_size="1min", alpha=1.0, causal_rarity=True)

    # Window 1 rarity must be identical whether future Window 2 exists or not.
    expected_w1_rarity = -math.log((0 + 1.0) / (4 + 1.0 * 1))
    assert features_full["template_rarity"].iloc[1] == pytest.approx(expected_w1_rarity)
    assert features_full["template_rarity"].iloc[1] == pytest.approx(
        features_prefix["template_rarity"].iloc[1]
    )


def test_dynamic_capability_detection_rules() -> None:
    """discover_available_metrics checks finite numeric observations and excludes label."""
    synthetic = pd.DataFrame(
        {
            "dataset_id": ["D1", "D1"],
            "window_start": pd.to_datetime(["2026-01-15T10:00:00Z", "2026-01-15T10:01:00Z"], utc=True),
            "service": ["s1", "s1"],
            "log_volume": [5, 10],
            "error_rate": [0.0, 0.0],
            "template_rarity": [np.nan, np.nan],
            "avg_latency": [np.inf, -np.inf],
            "label": [0, 1],
        }
    )
    available = discover_available_metrics(
        synthetic, candidate_metrics=list(CORE_METRIC_VOCABULARY) + ["label"]
    )
    assert available == ["log_volume", "error_rate"]
    assert "label" not in available


def test_json_and_parquet_outputs_and_downstream_contract(tmp_path: Path) -> None:
    """Verify Parquet & JSON outputs match and support Member 3/4 consumption."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:05Z", "level": "INFO", "template_id": "T1", "latency": 12.0, "label": 0},
            {"timestamp": "2026-01-15T10:00:35Z", "level": "ERROR", "template_id": "T2", "latency": 88.0, "label": 1},
            {"timestamp": "2026-01-15T10:05:10Z", "level": "INFO", "template_id": "T1", "latency": 14.0, "label": 0},
        ]
    )
    pq_path = tmp_path / "window_features.parquet"
    json_path = tmp_path / "baseline_summary.json"

    _, summary = run_feature_engineering(
        df,
        window_size="1min",
        parquet_path=pq_path,
        summary_path=json_path,
    )

    assert pq_path.exists()
    assert json_path.exists()

    # Downstream Member 3 integration pattern
    loaded_features = pd.read_parquet(pq_path)
    with json_path.open("r", encoding="utf-8") as fh:
        loaded_summary = json.load(fh)

    assert loaded_summary == summary
    assert loaded_summary["schema_version"] == "1.0"
    assert loaded_summary["window_size"] == "1min"
    assert loaded_summary["total_events"] == 3
    assert loaded_summary["total_windows"] == 2

    available_metrics = loaded_summary["available_metrics"]
    assert "label" not in available_metrics
    X = loaded_features[available_metrics]
    assert list(X.columns) == available_metrics
    assert len(X) == 2
    for col in FEATURE_COLUMNS:
        assert col in loaded_features.columns
    assert loaded_features["label"].tolist() == [1.0, 0.0]


def test_no_label_leakage_into_features_or_available_metrics() -> None:
    """Changing ground-truth label must never alter detection features or available_metrics."""
    records_a = [
        {"timestamp": "2026-01-15T10:00:05Z", "level": "INFO", "template_id": "T1", "latency": 10.0, "label": 0},
        {"timestamp": "2026-01-15T10:00:25Z", "level": "INFO", "template_id": "T1", "latency": 20.0, "label": 0},
    ]
    records_b = [
        {"timestamp": "2026-01-15T10:00:05Z", "level": "INFO", "template_id": "T1", "latency": 10.0, "label": 1},
        {"timestamp": "2026-01-15T10:00:25Z", "level": "INFO", "template_id": "T1", "latency": 20.0, "label": 1},
    ]
    feat_a, sum_a = run_feature_engineering(
        _make_canonical_events(records_a), parquet_path=None, summary_path=None
    )
    feat_b, sum_b = run_feature_engineering(
        _make_canonical_events(records_b), parquet_path=None, summary_path=None
    )

    assert sum_a["available_metrics"] == sum_b["available_metrics"]
    assert "label" not in sum_a["available_metrics"]
    pd.testing.assert_frame_equal(
        feat_a[list(FEATURE_COLUMNS)], feat_b[list(FEATURE_COLUMNS)]
    )


@pytest.mark.parametrize("window_size,expected_windows", [("30s", 3), ("1min", 2), ("5min", 1), ("10min", 1)])
def test_configurable_window_sizes(window_size: str, expected_windows: int) -> None:
    """Supported window sizes (30s, 1min, 5min, 10min) aggregate accurately."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:05Z"},
            {"timestamp": "2026-01-15T10:00:40Z"},
            {"timestamp": "2026-01-15T10:01:10Z"},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size=window_size, parquet_path=None, summary_path=None
    )
    assert len(features) == expected_windows
    assert summary["window_size"] == window_size


def test_validation_errors_are_clear() -> None:
    """Invalid inputs raise clear, descriptive errors."""
    with pytest.raises(TypeError, match="DataFrame"):
        prepare_canonical_events({"not": "a dataframe"})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="timestamp"):
        prepare_canonical_events(pd.DataFrame({"service": ["api"]}))

    df = _make_canonical_events([{"timestamp": "2026-01-15T10:00:05Z"}])
    with pytest.raises(ValueError, match="window_size"):
        compute_window_features(df, window_size="0min")


def test_service_specific_rarity_preferred_when_sufficient_data() -> None:
    """Service-specific template distribution is used once min_service_events is met."""
    records = []
    # Window 0: service A has 10x T_A (meets min_service_events=5), service B has 2x T_B.
    for i in range(10):
        records.append(
            {
                "timestamp": f"2026-01-15T10:00:{i:02d}Z",
                "service": "svc-a",
                "template_id": "T_A",
            }
        )
    for i in range(2):
        records.append(
            {
                "timestamp": f"2026-01-15T10:00:{i+20:02d}Z",
                "service": "svc-b",
                "template_id": "T_B",
            }
        )
    # Window 1: svc-a sees T_B (unseen for svc-a, though present in dataset);
    # svc-b sees T_A (svc-b < min_service_events, so falls back to dataset dist where T_A is common).
    records.append({"timestamp": "2026-01-15T10:01:05Z", "service": "svc-a", "template_id": "T_B"})
    records.append({"timestamp": "2026-01-15T10:01:06Z", "service": "svc-b", "template_id": "T_A"})

    features = compute_window_features(
        _make_canonical_events(records),
        window_size="1min",
        alpha=1.0,
        min_service_events=5,
        causal_rarity=True,
    )
    w1 = features[features["window_start"] == pd.Timestamp("2026-01-15T10:01:00Z")]
    svc_a_rarity = w1[w1["service"] == "svc-a"]["template_rarity"].iloc[0]
    svc_b_rarity = w1[w1["service"] == "svc-b"]["template_rarity"].iloc[0]

    # svc-a uses svc-a prior (N=10, K=1, count(T_B)=0 -> -log(1/11))
    assert svc_a_rarity == pytest.approx(-math.log(1.0 / 11.0))
    # svc-b falls back to dataset prior (N=12, K=2, count(T_A)=10 -> -log(11/14))
    assert svc_b_rarity == pytest.approx(-math.log(11.0 / 14.0))


def test_partially_missing_severity_uses_valid_severity_denominator() -> None:
    """error_rate divides error_count by valid severity observations, not log_volume."""
    df = _make_canonical_events(
        [
            {"level": "ERROR"},
            {"level": "INFO"},
            {"level": None},
            {"level": "INVALID_SEV"},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )
    row = features.iloc[0]

    assert row["log_volume"] == 4
    assert row["error_count"] == pytest.approx(1.0)
    assert row["warning_count"] == pytest.approx(0.0)
    assert row["error_rate"] == pytest.approx(0.5)
    assert "error_rate" in summary["available_metrics"]


def test_zero_error_window_and_completely_missing_severity_window() -> None:
    """Zero-error window yields 0.0; completely missing severity window yields NaN."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:05Z", "level": "INFO"},
            {"timestamp": "2026-01-15T10:00:15Z", "level": "DEBUG"},
            {"timestamp": "2026-01-15T10:01:05Z", "level": None},
            {"timestamp": "2026-01-15T10:01:15Z", "level": "UNKNOWN"},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    w0 = features.iloc[0]
    w1 = features.iloc[1]
    assert w0["error_count"] == pytest.approx(0.0)
    assert w0["warning_count"] == pytest.approx(0.0)
    assert w0["error_rate"] == pytest.approx(0.0)

    assert np.isnan(w1["error_count"])
    assert np.isnan(w1["warning_count"])
    assert np.isnan(w1["error_rate"])
    assert "error_rate" in summary["available_metrics"]


def test_completely_missing_severity_across_all_windows() -> None:
    """When all severity observations are missing/invalid, severity metrics are NaN."""
    df = _make_canonical_events(
        [
            {"timestamp": "2026-01-15T10:00:05Z", "level": None},
            {"timestamp": "2026-01-15T10:01:05Z", "level": "BOGUS"},
        ]
    )
    features, summary = run_feature_engineering(
        df, window_size="1min", parquet_path=None, summary_path=None
    )

    assert features["error_count"].isna().all()
    assert features["warning_count"].isna().all()
    assert features["error_rate"].isna().all()
    assert "error_rate" not in summary["available_metrics"]


def test_decimal_http_status_values_rejected() -> None:
    """Decimal HTTP status codes are treated as invalid (NaN)."""
    df_all_decimal = _make_canonical_events(
        [
            {"http_status": 200.5},
            {"http_status": 500.25},
            {"http_status": "404.7"},
        ]
    )
    features_all = compute_window_features(df_all_decimal, window_size="1min")
    assert features_all["http_5xx_count"].isna().all()
    assert features_all["http_failure_rate"].isna().all()

    df_mixed = _make_canonical_events(
        [
            {"http_status": 500.5},
            {"http_status": 503},
            {"http_status": 200},
        ]
    )
    features_mixed = compute_window_features(df_mixed, window_size="1min")
    assert features_mixed["http_5xx_count"].iloc[0] == pytest.approx(1.0)
    assert features_mixed["http_failure_rate"].iloc[0] == pytest.approx(0.5)


def test_valid_and_out_of_range_http_status_values() -> None:
    """Integer HTTP statuses in [100, 599] are accepted; out-of-range codes become NaN."""
    df = _make_canonical_events(
        [
            {"http_status": 100},
            {"http_status": 200},
            {"http_status": 404},
            {"http_status": 599},
            {"http_status": 99},
            {"http_status": 600},
        ]
    )
    features = compute_window_features(df, window_size="1min")
    row = features.iloc[0]

    # 4 valid HTTP codes: 100, 200, 404, 599 -> 1 5xx (599), 2 failures (404, 599)
    assert row["http_5xx_count"] == pytest.approx(1.0)
    assert row["http_failure_rate"] == pytest.approx(2.0 / 4.0)


def test_independent_disabling_of_parquet_and_json_outputs(tmp_path: Path) -> None:
    """Passing None to either parquet_path or summary_path disables only that output."""
    df = _make_canonical_events([{"timestamp": "2026-01-15T10:00:05Z"}])

    only_json_pq = tmp_path / "should_not_exist.parquet"
    only_json_path = tmp_path / "only_summary.json"
    run_feature_engineering(df, parquet_path=None, summary_path=only_json_path)
    assert not only_json_pq.exists()
    assert only_json_path.exists()

    only_pq_path = tmp_path / "only_features.parquet"
    only_pq_json = tmp_path / "should_not_exist.json"
    run_feature_engineering(df, parquet_path=only_pq_path, summary_path=None)
    assert only_pq_path.exists()
    assert not only_pq_json.exists()


def test_build_model_ready_dataset_contract(tmp_path: Path) -> None:
    """Verify compact model-ready Parquet/JSON contract, types, NaNs, zeros, and no label leakage."""
    df = _make_canonical_events(
        [
            {
                "dataset_id": "DS_WithLatency",
                "service": "api",
                "timestamp": "2026-01-15T10:00:05Z",
                "level": "INFO",
                "template_id": "T1",
                "latency": 25.0,
                "label": 0,
            },
            {
                "dataset_id": "DS_NoLatency",
                "service": "worker",
                "timestamp": "2026-01-15T10:00:10Z",
                "level": "INFO",
                "template_id": "T2",
                "latency": None,
                "label": 1,
            },
            {
                "dataset_id": "DS_NoSeverity",
                "service": "proxy",
                "timestamp": "2026-01-15T10:00:15Z",
                "level": None,
                "template_id": "T3",
                "latency": np.inf,
                "label": None,
            },
        ]
    )
    wf = compute_window_features(df, window_size="1min")
    pq_out = tmp_path / "model_ready_features.parquet"
    json_out = tmp_path / "model_feature_summary.json"

    model_df, summary = build_model_ready_dataset(
        wf,
        parquet_path=pq_out,
        summary_path=json_out,
    )

    assert pq_out.exists()
    assert json_out.exists()

    loaded_df = pd.read_parquet(pq_out)
    with json_out.open("r", encoding="utf-8") as fh:
        loaded_summary = json.load(fh)

    assert loaded_summary == summary
    assert loaded_summary["selected_features"] == list(COMPACT_MODEL_FEATURES)
    assert loaded_summary["identification_columns"] == list(MODEL_ID_COLUMNS)
    assert loaded_summary["evaluation_only_columns"] == ["label"]
    assert "label" not in loaded_summary["selected_features"]
    assert loaded_summary["total_rows"] == 3
    assert loaded_summary["total_datasets"] == 3
    assert loaded_summary["total_services"] == 3

    # Verify all selected features are numeric and free of +/-inf
    for col in loaded_summary["selected_features"]:
        assert pd.api.types.is_numeric_dtype(loaded_df[col])
        arr = loaded_df[col].to_numpy(dtype="float64", copy=False)
        assert not np.isinf(arr).any()

    # Genuine zeros preserved (error_rate=0.0 on DS_WithLatency and DS_NoLatency); NaNs preserved (not 0)
    ds_no_sev = loaded_df[loaded_df["dataset_id"] == "DS_NoSeverity"].iloc[0]
    ds_with_lat = loaded_df[loaded_df["dataset_id"] == "DS_WithLatency"].iloc[0]
    assert np.isnan(ds_no_sev["error_rate"])
    assert np.isnan(ds_no_sev["avg_latency"])
    assert ds_with_lat["error_rate"] == pytest.approx(0.0)

    # Per-dataset dynamic availability
    assert loaded_summary["dataset_feature_availability"]["DS_WithLatency"] == [
        "log_volume",
        "error_rate",
        "warning_rate",
        "unique_templates",
        "template_rarity",
        "avg_latency",
    ]
    assert loaded_summary["dataset_feature_availability"]["DS_NoLatency"] == [
        "log_volume",
        "error_rate",
        "warning_rate",
        "unique_templates",
        "template_rarity",
    ]
    assert loaded_summary["dataset_feature_availability"]["DS_NoSeverity"] == [
        "log_volume",
        "unique_templates",
        "template_rarity",
    ]


def test_build_model_ready_dataset_rejects_label_in_selected_features() -> None:
    """Passing label in selected_features is silently stripped so labels cannot leak."""
    df = _make_canonical_events([{"timestamp": "2026-01-15T10:00:05Z", "label": 1}])
    wf = compute_window_features(df, window_size="1min")
    model_df, summary = build_model_ready_dataset(
        wf,
        selected_features=["log_volume", "label", "dataset_id"],
        parquet_path=None,
        summary_path=None,
    )
    assert summary["selected_features"] == ["log_volume"]
    assert "label" in model_df.columns


