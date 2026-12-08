"""Comprehensive unit and integration tests for Member 3: agents/anomaly_agent.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.anomaly_agent import (
    PROTECTED_NON_FEATURE_COLUMNS,
    align_detector_outputs,
    build_evidence_index,
    calculate_rolling_zscore,
    combine_detection_results,
    compute_evaluation_metrics,
    compute_train_test_stability,
    evaluate_detector_on_split,
    extract_evidence,
    extract_evidence_batch,
    generate_anomaly_report,
    generate_final_anomalies_json_from_saved,
    load_data,
    load_isolation_forest_bundle,
    predict_with_isolation_forest_bundle,
    run_anomaly_detection,
    run_combined_detection_from_saved,
    run_evidence_extraction_from_saved,
    run_isolation_forest,
    run_phase6_evaluation,
    run_rolling_zscore_from_prepared,
    select_features,
    train_and_evaluate_isolation_forest_from_prepared,
)
from agents.feature_engine import build_model_ready_dataset, run_feature_engineering
from core.schema import AnomalyRecord


def _make_synthetic_dataset(
    *,
    n_windows: int = 45,
    include_latency: bool = True,
    include_metadata: bool = True,
    inject_anomalies: bool = True,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate reproducible synthetic multi-service window features and logs."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-12-07T10:00:00Z")
    anomaly_minutes = {25, 26, 35} if inject_anomalies else set()

    feat_rows: list[dict] = []
    log_rows: list[dict] = []
    line_id = 1

    for service in ("nova", "neutron"):
        host = f"{service}_node_01"
        for m in range(n_windows):
            w_start = start + pd.Timedelta(minutes=m)
            w_end = w_start + pd.Timedelta(minutes=1)
            is_anom = int(service == "nova" and m in anomaly_minutes)

            if is_anom:
                log_vol = int(rng.integers(90, 120))
                err_cnt = int(rng.integers(25, 45))
                warn_cnt = int(rng.integers(8, 15))
                tpl_cnt = int(rng.integers(10, 16))
                rare_cnt = int(rng.integers(5, 10))
                lat_mean = float(rng.uniform(520.0, 680.0))
            else:
                log_vol = int(rng.integers(18, 26))
                err_cnt = int(rng.integers(0, 2))
                warn_cnt = int(rng.integers(0, 3))
                tpl_cnt = int(rng.integers(3, 6))
                rare_cnt = 0
                lat_mean = float(rng.uniform(35.0, 65.0))

            row: dict = {
                "window_start": w_start,
                "window_end": w_end,
                "service": service,
                "log_volume": log_vol,
                "error_count": err_cnt,
                "error_rate": round(err_cnt / log_vol, 4),
                "warning_count": warn_cnt,
                "template_count": tpl_cnt,
                "rare_template_count": rare_cnt,
                "is_anomaly": is_anom,
            }
            if include_latency:
                row["latency_mean"] = round(lat_mean, 2)
            if include_metadata:
                row["dataset"] = "MOCK_OPENSTACK"
                row["host"] = host
            feat_rows.append(row)

            # Matching raw logs for evidence retrieval
            n_logs_to_emit = 4 if is_anom else 2
            for j in range(n_logs_to_emit):
                ts = w_start + pd.Timedelta(seconds=10 * (j + 1))
                if is_anom and j < 2:
                    sev = "ERROR"
                    tpl = "Database connection timeout"
                    raw = f"{ts.isoformat()} ERROR {service} Database connection timeout on {host}"
                elif is_anom and j == 2:
                    sev = "WARN"
                    tpl = "Connection pool exhausted"
                    raw = f"{ts.isoformat()} WARN {service} Connection pool exhausted"
                else:
                    sev = "INFO"
                    tpl = "Request processed successfully"
                    raw = f"{ts.isoformat()} INFO {service} Request processed successfully"

                log_row: dict = {
                    "line_id": f"log_{line_id:06d}",
                    "timestamp": ts,
                    "service": service,
                    "severity": sev,
                    "template": tpl,
                    "raw_msg": raw,
                }
                if include_metadata:
                    log_row["dataset"] = "MOCK_OPENSTACK"
                    log_row["host"] = host
                log_rows.append(log_row)
                line_id += 1

    return pd.DataFrame(feat_rows), pd.DataFrame(log_rows)


def test_parquet_load_and_chronological_sort(tmp_path: Path) -> None:
    feat_df, log_df = _make_synthetic_dataset(n_windows=15)
    # Shuffle rows before saving
    feat_path = tmp_path / "mock_window_features.parquet"
    log_path = tmp_path / "mock_clean_logs.parquet"
    feat_df.sample(frac=1.0, random_state=7).to_parquet(feat_path, index=False)
    log_df.sample(frac=1.0, random_state=7).to_parquet(log_path, index=False)

    loaded_feat, loaded_log = load_data(feat_path, log_path)
    assert len(loaded_feat) == len(feat_df)
    assert len(loaded_log) == len(log_df)
    assert pd.api.types.is_datetime64_any_dtype(loaded_feat["window_start"])
    assert pd.api.types.is_datetime64_any_dtype(loaded_log["timestamp"])

    # Sorted per (dataset_id, service, window_start)
    for _, grp in loaded_feat.groupby(["dataset_id", "service"]):
        assert grp["window_start"].is_monotonic_increasing


def test_load_data_validation_errors() -> None:
    bad_feat = pd.DataFrame({"service": ["nova"], "log_volume": [10]})
    good_logs = pd.DataFrame(
        {
            "line_id": [1],
            "timestamp": ["2026-12-07T10:00:00Z"],
            "service": ["nova"],
            "template": ["ok"],
            "raw_msg": ["ok"],
        }
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_data(features_df=bad_feat, logs_df=good_logs)

    good_feat = pd.DataFrame(
        {
            "window_start": ["2026-12-07T10:00:00Z"],
            "service": ["nova"],
            "log_volume": [10],
        }
    )
    bad_logs = pd.DataFrame({"timestamp": ["2026-12-07T10:00:00Z"], "service": ["nova"]})
    with pytest.raises(ValueError, match="missing required columns"):
        load_data(features_df=good_feat, logs_df=bad_logs)


def test_dynamic_feature_selection_excludes_labels_and_handles_all_nan() -> None:
    feat_df, _ = _make_synthetic_dataset(n_windows=20)
    feat_df["label"] = feat_df["is_anomaly"]
    feat_df["cpu_usage"] = np.nan
    feat_df["constant_metric"] = 5.0

    sel = select_features(feat_df)
    used = sel["features_used"]

    assert "is_anomaly" not in used
    assert "label" not in used
    assert "cpu_usage" not in used
    assert "constant_metric" not in used
    assert set(used).isdisjoint(PROTECTED_NON_FEATURE_COLUMNS)
    assert {"log_volume", "error_count", "latency_mean"}.issubset(set(used))
    assert sel["unavailable_features"]["cpu_usage"] == "all_missing"
    assert sel["unavailable_features"]["constant_metric"] == "zero_variance"


def test_rolling_zscore_is_time_based_causal_and_per_service() -> None:
    # Build two services with a 20-minute time gap in service A to verify time-based 10min window
    rows = []
    t0 = pd.Timestamp("2026-12-07T10:00:00Z")
    # First 5 consecutive minutes for svc_a: normal values
    for m in range(5):
        rows.append(
            {
                "dataset_id": "ds",
                "service": "svc_a",
                "window_start": t0 + pd.Timedelta(minutes=m),
                "window_end": t0 + pd.Timedelta(minutes=m + 1),
                "error_rate": 0.01 + 0.002 * (m % 2),
                "log_volume": 20 + m,
            }
        )
    # Minute 5: huge spike right inside 10min baseline -> MUST trigger
    rows.append(
        {
            "dataset_id": "ds",
            "service": "svc_a",
            "window_start": t0 + pd.Timedelta(minutes=5),
            "window_end": t0 + pd.Timedelta(minutes=6),
            "error_rate": 0.85,
            "log_volume": 22,
        }
    )
    # Minute 40 (35 min gap): prior observations are >10min old -> insufficient 10min history -> MUST NOT trigger
    rows.append(
        {
            "dataset_id": "ds",
            "service": "svc_a",
            "window_start": t0 + pd.Timedelta(minutes=40),
            "window_end": t0 + pd.Timedelta(minutes=41),
            "error_rate": 0.90,
            "log_volume": 22,
        }
    )
    # Service B stays flat; must not be polluted by svc_a's spike
    for m in range(6):
        rows.append(
            {
                "dataset_id": "ds",
                "service": "svc_b",
                "window_start": t0 + pd.Timedelta(minutes=m),
                "window_end": t0 + pd.Timedelta(minutes=m + 1),
                "error_rate": 0.01 + 0.001 * (m % 2),
                "log_volume": 15,
            }
        )

    df = pd.DataFrame(rows)
    res = calculate_rolling_zscore(
        df, ["error_rate", "log_volume"], rolling_window="10min", z_threshold=3.0, min_periods=3
    )

    svc_a = res[res["service"] == "svc_a"].reset_index(drop=True)
    # First 3 rows have <3 prior observations -> never flagged
    assert not svc_a.loc[0:2, "rolling_z_flag"].any()
    # Minute 5 row excluded itself from baseline -> catches spike
    assert bool(svc_a.loc[5, "rolling_z_flag"]) is True
    assert "error_rate" in svc_a.loc[5, "rolling_z_metrics"]
    # Minute 40 row has 0 prior observations in [30m, 40m) -> NaN z-score & not flagged
    assert pd.isna(svc_a.loc[6, "z_score_error_rate"])
    assert bool(svc_a.loc[6, "rolling_z_flag"]) is False

    svc_b = res[res["service"] == "svc_b"]
    assert not svc_b["rolling_z_flag"].any()


def test_rolling_zscore_zero_std_and_benign_volume_burst_suppression() -> None:
    t0 = pd.Timestamp("2026-12-07T10:00:00Z")
    # Constant error_rate=0.0 and constant log_volume=20, then:
    # minute 5: benign volume burst ONLY (log_volume=150, error_rate=0.0) -> suppressed
    # minute 6: real error spike from 0.0 -> 0.8 -> must trigger cleanly without inf/nan
    rows = []
    for m in range(7):
        rows.append(
            {
                "dataset_id": "ds",
                "service": "api",
                "window_start": t0 + pd.Timedelta(minutes=m),
                "window_end": t0 + pd.Timedelta(minutes=m + 1),
                "log_volume": 150 if m == 5 else 20,
                "error_rate": 0.80 if m == 6 else 0.0,
            }
        )
    df = pd.DataFrame(rows)
    res = calculate_rolling_zscore(
        df, ["log_volume", "error_rate"], rolling_window="10min", z_threshold=3.0, min_periods=3
    )
    assert bool(res.loc[5, "benign_volume_burst"]) is True
    assert bool(res.loc[5, "rolling_z_flag"]) is False
    assert bool(res.loc[6, "rolling_z_flag"]) is True
    assert np.isfinite(res.loc[6, "z_score_error_rate"])


def test_full_synthetic_pipeline_detection_evidence_and_metrics(tmp_path: Path) -> None:
    feat_df, log_df = _make_synthetic_dataset(n_windows=45, include_latency=True, inject_anomalies=True)
    feat_path = tmp_path / "mock_window_features.parquet"
    log_path = tmp_path / "mock_clean_logs.parquet"
    out_path = tmp_path / "anomalies.json"
    feat_df.to_parquet(feat_path, index=False)
    log_df.to_parquet(log_path, index=False)

    report = run_anomaly_detection(
        features_path=feat_path,
        logs_path=log_path,
        output_path=out_path,
    )

    assert out_path.exists()
    parsed_json = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed_json["schema_version"] == "1.0"
    assert "is_anomaly" not in parsed_json["features_used"]
    assert parsed_json["summary"]["total_anomalies"] >= 3

    # Evaluation metrics on synthetic labels
    ev = parsed_json["evaluation"]
    assert ev["recall"] == 1.0
    assert ev["precision"] >= 0.5
    assert ev["false_positive_rate"] < 0.1

    # Validate each anomaly record against core.schema.AnomalyRecord and evidence matching
    neutron_flags = [a for a in parsed_json["anomalies"] if a["service"] == "neutron"]
    assert len(neutron_flags) <= 3  # neutron kept mostly normal

    for anom in parsed_json["anomalies"]:
        AnomalyRecord(**anom)
        assert anom["detection_type"] in {
            "STATISTICAL_ANOMALY",
            "MULTIVARIATE_ANOMALY",
            "COMBINED_ANOMALY",
        }
        assert len(anom["evidence_logs"]) <= 3
        for e in anom["evidence_logs"]:
            assert e["service"] == anom["service"]
            assert e["line_id"].startswith("log_")
            assert e["raw_msg"]
            assert anom["window_start"] <= e["timestamp"] < anom["window_end"]


def test_missing_optional_latency_and_missing_metadata(tmp_path: Path) -> None:
    feat_df, log_df = _make_synthetic_dataset(
        n_windows=40, include_latency=False, include_metadata=False, inject_anomalies=True
    )
    out_path = tmp_path / "no_lat_anomalies.json"
    report = run_anomaly_detection(
        features_df=feat_df,
        logs_df=log_df,
        output_path=out_path,
    )
    assert report["summary"]["total_anomalies"] >= 3
    assert "latency_mean" not in report["features_used"]


def test_insufficient_windows_and_empty_anomalies(tmp_path: Path) -> None:
    # Very small dataset (<8 windows) should not crash and returns valid empty anomalies list
    feat_df, log_df = _make_synthetic_dataset(n_windows=4, inject_anomalies=False)
    out_path = tmp_path / "empty_anomalies.json"
    report = run_anomaly_detection(
        features_df=feat_df,
        logs_df=log_df,
        output_path=out_path,
    )
    assert out_path.exists()
    assert report["anomalies"] == []
    assert report["summary"]["total_anomalies"] == 0


def test_integration_with_real_openstack_and_feature_engine(tmp_path: Path) -> None:
    openstack_path = Path("data/processed/parsed/OpenStack_clean.parquet")
    if not openstack_path.exists():
        pytest.skip("Real OpenStack_clean.parquet not present")

    logs_df = pd.read_parquet(openstack_path)
    win_df, _ = run_feature_engineering(logs_df, parquet_path=None, summary_path=None)
    model_df, _ = build_model_ready_dataset(win_df, parquet_path=None, summary_path=None)

    # Works seamlessly with both full window_features and compact model_ready_features
    report_full = run_anomaly_detection(
        features_df=win_df, logs_df=logs_df, output_path=tmp_path / "os_full.json"
    )
    report_compact = run_anomaly_detection(
        features_df=model_df, logs_df=logs_df, output_path=tmp_path / "os_compact.json"
    )
    assert report_full["dataset"] == "OpenStack"
    assert "avg_latency" in report_full["features_used"]
    assert report_compact["dataset"] == "OpenStack"
    assert "avg_latency" in report_compact["features_used"]


def test_rolling_zscore_mad_and_no_future_leakage() -> None:
    t0 = pd.Timestamp("2026-12-07T10:00:00Z")
    # Include one mild outlier inside the historical baseline + skewed values
    vals = [10.0, 10.0, 11.0, 45.0, 10.0, 11.0, 60.0, 10.0]
    df = pd.DataFrame(
        {
            "dataset_id": ["ds"] * len(vals),
            "service": ["svc"] * len(vals),
            "window_start": [t0 + pd.Timedelta(minutes=i) for i in range(len(vals))],
            "window_end": [t0 + pd.Timedelta(minutes=i + 1) for i in range(len(vals))],
            "split": ["train"] * 6 + ["test"] * 2,
            "error_rate": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
            "template_rarity": vals,
        }
    )

    res_mad = calculate_rolling_zscore(
        df, ["template_rarity", "error_rate"], method="mad", rolling_window="10min", min_periods=3
    )
    # Row 6 (60.0) should trigger on MAD despite row 3 (45.0) being inside the 10-min window
    assert bool(res_mad.loc[6, "rolling_z_flag"]) is True
    assert "template_rarity" in res_mad.loc[6, "rolling_z_metrics"]

    # Mutate future test row 7 massively and verify rows 0..6 are bit-for-bit unchanged
    df_mut = df.copy()
    df_mut.loc[7, "template_rarity"] = 999999.0
    df_mut.loc[7, "error_rate"] = 1.0
    res_mut = calculate_rolling_zscore(
        df_mut, ["template_rarity", "error_rate"], method="mad", rolling_window="10min", min_periods=3
    )
    pd.testing.assert_series_equal(
        res_mad.loc[0:6, "z_score_template_rarity"],
        res_mut.loc[0:6, "z_score_template_rarity"],
    )


def test_rolling_zscore_from_prepared_artifacts() -> None:
    prep = Path("outputs/training_prepared_features.parquet")
    cfg = Path("outputs/training_feature_config.json")
    if not (prep.exists() and cfg.exists()):
        pytest.skip("Prepared Phase 2 artifacts not present")

    scored, summary = run_rolling_zscore_from_prepared(prep, cfg, method="auto")
    assert len(scored) == 7830
    assert summary["total_windows"] == 7830
    assert summary["total_with_baseline"] > 0
    # Verify metadata & original columns preserved
    for col in ("dataset_id", "service", "window_start", "window_end", "split", "feature_profile"):
        assert col in scored.columns
    flagged = scored[scored["rolling_z_flag"]]
    assert all(len(m) > 0 for m in flagged["rolling_z_metrics"])


def test_phase4_model_loading_feature_consistency_and_missing_values() -> None:
    registry_path = Path("models/model_registry.json")
    prep_path = Path("outputs/training_prepared_features.parquet")
    if not (registry_path.exists() and prep_path.exists()):
        pytest.skip("Phase 4 model registry or prepared features not present")

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert len(registry["trained_models"]) == 14
    assert set(registry["excluded_datasets"].keys()) == {"Spark", "Windows"}

    df = pd.read_parquet(prep_path)

    # Test BGL model loading, column permutation consistency, and missing-feature error
    bgl_bundle = load_isolation_forest_bundle("models/BGL_isolation_forest.joblib")
    assert "label" not in bgl_bundle["features"]
    assert list(bgl_bundle["pipeline"].feature_names_in_) == bgl_bundle["features"]

    bgl_test = df[(df["dataset_id"] == "BGL") & (df["split"] == "test")].copy()
    pred_ordered = predict_with_isolation_forest_bundle(bgl_test, bgl_bundle)
    # Shuffle feature columns in input DataFrame
    shuffled_cols = list(reversed(bgl_bundle["features"])) + ["dataset_id", "service"]
    pred_shuffled = predict_with_isolation_forest_bundle(bgl_test[shuffled_cols], bgl_bundle)
    np.testing.assert_allclose(pred_ordered["if_score"], pred_shuffled["if_score"])
    assert (pred_ordered["if_flag"] == pred_shuffled["if_flag"]).all()

    # Missing required feature raises ValueError
    with pytest.raises(ValueError, match="missing required features"):
        predict_with_isolation_forest_bundle(bgl_test.drop(columns=["error_rate"]), bgl_bundle)

    # Test OpenStack inference with missing (NaN) avg_latency values handled by train-fitted imputer
    os_bundle = load_isolation_forest_bundle("models/OpenStack_isolation_forest.joblib")
    os_test = df[(df["dataset_id"] == "OpenStack") & (df["split"] == "test")].copy()
    assert os_test["avg_latency"].isna().any()
    os_pred = predict_with_isolation_forest_bundle(os_test, os_bundle)
    assert np.isfinite(os_pred["if_score"]).all()
    assert np.isfinite(os_pred["if_raw_score"]).all()


def test_phase5_decision_matrix_alignment_duplicates_and_missing_detectors() -> None:
    t0 = pd.Timestamp("2026-12-07T10:00:00Z")
    keys = [
        ("ds1", "svc", t0 + pd.Timedelta(minutes=i)) for i in range(6)
    ]
    z_df = pd.DataFrame(
        {
            "dataset_id": [k[0] for k in keys] + [keys[2][0]],  # duplicate key[2]
            "service": [k[1] for k in keys] + [keys[2][1]],
            "window_start": [k[2] for k in keys] + [keys[2][2]],
            "rolling_z_has_baseline": [True, True, True, False, True, False, True],
            "rolling_z_flag": [False, True, False, False, True, True, False],
            "rolling_z_max": [0.5, 4.2, 0.8, np.nan, 6.2, 4.0, 0.8],
            "rolling_z_metrics": [[], ["error_rate"], [], [], ["error_rate", "log_volume"], ["error_rate"], []],
            "rolling_z_triggers": [[], ["error_rate Z=4.2"], [], [], ["error_rate Z=6.2"], ["error_rate Z=4.0"], []],
            "z_score_error_rate": [0.5, 4.2, 0.8, np.nan, 6.2, 4.0, 0.8],
            "error_rate": [0.0, 0.3, 0.05, 0.1, 0.7, 0.4, 0.05],
        }
    )
    # Deliberately reverse row order of if_df to verify key-based alignment (not row order)
    if_df = pd.DataFrame(
        {
            "dataset_id": [k[0] for k in reversed(keys)],
            "service": [k[1] for k in reversed(keys)],
            "window_start": [k[2] for k in reversed(keys)],
            "if_flag": [False, True, True, True, False, False],  # indices 5,4,3,2,1,0
            "if_score": [np.nan, 0.78, 0.65, 0.62, 0.20, 0.10],
            "if_raw_score": [np.nan, -0.15, -0.08, -0.06, 0.17, 0.25],
            "if_status": ["model_excluded", "evaluated", "evaluated", "evaluated", "evaluated", "evaluated"],
        }
    )

    aligned = align_detector_outputs(z_df, if_df)
    assert len(aligned) == 6  # duplicate key prevented

    comb = combine_detection_results(aligned)
    assert len(comb) == 6
    # Row 0: neither -> NORMAL
    assert comb.loc[0, "detection_type"] == "NORMAL"
    assert bool(comb.loc[0, "is_flagged"]) is False
    # Row 1: Z-score only -> STATISTICAL_ANOMALY with exact feature attribution
    assert comb.loc[1, "detection_type"] == "STATISTICAL_ANOMALY"
    assert comb.loc[1, "statistical_trigger_features"] == ["error_rate"]
    assert bool(comb.loc[1, "multivariate_detection"]) is False
    # Row 2: IF only -> MULTIVARIATE_ANOMALY without fabricated feature attribution
    assert comb.loc[2, "detection_type"] == "MULTIVARIATE_ANOMALY"
    assert comb.loc[2, "statistical_trigger_features"] == []
    assert bool(comb.loc[2, "multivariate_detection"]) is True
    assert "Model-level multivariate outlier" in str(comb.loc[2, "multivariate_attribution"])
    # Row 3: Insufficient Z baseline + IF only -> Z status preserved as insufficient_history (NaN, not 0.0)
    assert comb.loc[3, "detection_type"] == "MULTIVARIATE_ANOMALY"
    assert comb.loc[3, "rolling_z_status"] == "insufficient_history"
    assert pd.isna(comb.loc[3, "rolling_z_max"])
    assert any("insufficient historical baseline" in r for r in comb.loc[3, "trigger_reasons"])
    # Row 4: Both flag -> COMBINED_ANOMALY, CRITICAL
    assert comb.loc[4, "detection_type"] == "COMBINED_ANOMALY"
    assert comb.loc[4, "severity_tag"] == "CRITICAL"
    assert set(comb.loc[4, "detectors_triggered"]) == {"rolling_zscore", "isolation_forest"}
    # Row 5: Z-score with insufficient_history flag False -> treated unavailable, and if_status model_excluded
    assert comb.loc[5, "if_status"] == "model_excluded"
    assert pd.isna(comb.loc[5, "if_score"])


def test_phase5_combined_detection_on_saved_models(tmp_path: Path) -> None:
    prep = Path("outputs/training_prepared_features.parquet")
    cfg = Path("outputs/training_feature_config.json")
    reg = Path("models/model_registry.json")
    if not (prep.exists() and cfg.exists() and reg.exists()):
        pytest.skip("Phase 2/4 artifacts not present")

    comb, summ = run_combined_detection_from_saved(
        prep,
        cfg,
        reg,
        output_parquet_path=tmp_path / "combined.parquet",
        output_summary_path=tmp_path / "combined_summary.json",
    )
    assert len(comb) == 7830
    assert comb.duplicated(subset=["dataset_id", "service", "window_start"]).sum() == 0
    assert set(summ["by_detection_type"].keys()).issubset(
        {"NORMAL", "STATISTICAL_ANOMALY", "MULTIVARIATE_ANOMALY", "COMBINED_ANOMALY"}
    )
    # Spark & Windows explicitly marked model_excluded
    for ds in ("Spark", "Windows"):
        assert summ["by_dataset"][ds]["if_status"] == "model_excluded"
        assert comb[comb["dataset_id"] == ds]["if_score"].isna().all()


def test_phase6_evaluation_helpers_and_saved_combined_outputs() -> None:
    # Synthetic positive-present & normal-only split evaluation
    df_syn = pd.DataFrame(
        {
            "dataset_id": ["ds"] * 6,
            "split": ["train", "train", "test", "test", "test", "test"],
            "is_flagged": [False, True, True, False, True, False],
            "anomaly_score": [0.1, 0.8, 0.9, 0.2, 0.7, 0.15],
            "if_score": [0.1, 0.8, 0.9, 0.2, 0.7, 0.15],
            "rolling_z_max": [0.5, 4.0, 5.0, 0.4, 1.0, 0.2],
            "log_volume": [10, 20, 30, 10, 12, 11],
            "label": [0, 1, 1, 0, 0, 0],
        }
    )
    ev_pos = evaluate_detector_on_split(
        df_syn, flag_col="is_flagged", score_col="anomaly_score", split_value="test"
    )
    assert ev_pos["tp"] == 1 and ev_pos["fp"] == 1 and ev_pos["tn"] == 2 and ev_pos["fn"] == 0
    assert ev_pos["precision"] == 0.5
    assert ev_pos["recall"] == 1.0
    assert ev_pos["pr_auc"] == 1.0

    # Zero-positive split omits positive-class metrics cleanly
    df_neg_only = df_syn.copy()
    df_neg_only["label"] = 0
    ev_neg = evaluate_detector_on_split(
        df_neg_only, flag_col="is_flagged", score_col="anomaly_score", split_value="test"
    )
    assert ev_neg["precision"] is None
    assert ev_neg["recall"] is None
    assert ev_neg["f1"] is None
    assert ev_neg["pr_auc"] is None
    assert ev_neg["false_positive_rate"] == 0.5

    stab = compute_train_test_stability(df_syn)
    assert stab["ds"]["train_windows"] == 2 and stab["ds"]["test_windows"] == 4

    comb_path = Path("outputs/combined_detections.parquet")
    if comb_path.exists():
        res = run_phase6_evaluation(comb_path)
        assert res["bgl_test"]["combined"]["evaluated_windows"] == 415
        assert res["thunderbird_test"]["combined"]["evaluated_windows"] == 35
        assert res["thunderbird_test"]["combined"]["precision"] is None


def test_phase7_evidence_boundaries_matching_missing_and_duplicates() -> None:
    t0 = pd.Timestamp("2026-12-07T10:00:00Z")
    t1 = t0 + pd.Timedelta(minutes=1)
    t2 = t0 + pd.Timedelta(minutes=2)
    t3 = t0 + pd.Timedelta(minutes=3)

    comb_df = pd.DataFrame(
        {
            "dataset_id": ["dsA", "dsA", "dsA", "dsA"],
            "service": ["svc1", "svc1", "svc2", "unknown"],
            "primary_host": ["h1", "h1", "h2", pd.NA],
            "window_start": [t0, t1, t2, t3],
            "window_end": [t1, t2, t3, t3 + pd.Timedelta(minutes=1)],
            "detection_type": ["COMBINED_ANOMALY", "STATISTICAL_ANOMALY", "MULTIVARIATE_ANOMALY", "STATISTICAL_ANOMALY"],
            "severity_tag": ["CRITICAL", "MEDIUM", "LOW", "HIGH"],
            "anomaly_score": [0.95, 0.70, 0.55, 0.80],
            "is_flagged": [True, True, True, True],
        }
    )

    logs_df = pd.DataFrame(
        [
            {"line_id": 1, "timestamp": t0, "dataset_id": "dsA", "service": "svc1", "level": "INFO", "template": "T_info", "raw_msg": "info at exact start"},
            {"line_id": 2, "timestamp": t0 + pd.Timedelta(seconds=10), "dataset_id": "dsA", "service": "svc1", "level": "ERROR", "template": "T_err", "raw_msg": "err 1"},
            {"line_id": 2, "timestamp": t0 + pd.Timedelta(seconds=10), "dataset_id": "dsA", "service": "svc1", "level": "ERROR", "template": "T_err", "raw_msg": "err 1"},
            {"line_id": 3, "timestamp": t0 + pd.Timedelta(seconds=20), "dataset_id": "dsA", "service": "svc1", "level": "WARN", "template": "T_warn", "raw_msg": "warn 1"},
            {"line_id": 4, "timestamp": t0 + pd.Timedelta(seconds=30), "dataset_id": "dsA", "service": "svc1", "level": "CRITICAL", "template": "T_crit", "raw_msg": "crit 1"},
            {"line_id": 5, "timestamp": t0 + pd.Timedelta(seconds=15), "dataset_id": "dsB", "service": "svc1", "level": "FATAL", "template": "T_other", "raw_msg": "wrong dataset"},
            {"line_id": 6, "timestamp": t0 + pd.Timedelta(seconds=15), "dataset_id": "dsA", "service": "svc2", "level": "FATAL", "template": "T_other", "raw_msg": "wrong service"},
            {"line_id": 7, "timestamp": t1, "dataset_id": "dsA", "service": "svc1", "level": "FATAL", "template": "T_end", "raw_msg": "at exclusive end t1"},
            {"line_id": 8, "timestamp": t3 + pd.Timedelta(seconds=5), "dataset_id": "dsA", "service": pd.NA, "level": pd.NA, "template": pd.NA, "raw_msg": "null svc msg"},
        ]
    )

    ev_df, summ = extract_evidence_batch(comb_df, logs_df, top_k=3)
    assert summ["total_flagged_anomalies"] == 4
    assert summ["anomalies_with_evidence"] == 3
    assert summ["anomalies_without_evidence"] == 1
    assert summ["partial_evidence_anomalies"] == 2
    assert summ["evidence_coverage_pct"] == 75.0

    a1 = ev_df[ev_df["window_start"] == t0]
    assert len(a1) == 3
    assert list(a1["line_id"]) == ["4", "2", "3"]
    assert (a1["evidence_status"] == "available").all()
    assert a1["detection_type"].iloc[0] == "COMBINED_ANOMALY"

    a2 = ev_df[(ev_df["window_start"] == t1) & (ev_df["service"] == "svc1")]
    assert len(a2) == 1
    assert a2["line_id"].iloc[0] == "7"
    assert a2["evidence_count"].iloc[0] == 1

    a3 = ev_df[(ev_df["window_start"] == t2) & (ev_df["service"] == "svc2")]
    assert len(a3) == 1
    assert a3["evidence_status"].iloc[0] == "unavailable"
    assert a3["evidence_count"].iloc[0] == 0
    assert pd.isna(a3["line_id"].iloc[0])

    a4 = ev_df[ev_df["service"] == "unknown"]
    assert len(a4) == 1
    assert a4["line_id"].iloc[0] == "8"
    assert a4["raw_msg"].iloc[0] == "null svc msg"


def test_phase7_saved_evidence_outputs_reconcile() -> None:
    ev_path = Path("outputs/anomaly_evidence.parquet")
    sum_path = Path("outputs/evidence_extraction_summary.json")
    if not (ev_path.exists() and sum_path.exists()):
        pytest.skip("Phase 7 outputs not generated")

    ev_df = pd.read_parquet(ev_path)
    summ = json.loads(sum_path.read_text(encoding="utf-8"))
    assert ev_df["anomaly_id"].nunique() == summ["total_flagged_anomalies"]
    avail = ev_df[ev_df["evidence_status"] == "available"]
    assert len(avail) == summ["total_evidence_lines_retrieved"]
    assert (avail["log_timestamp"] >= avail["window_start"]).all()
    assert (avail["log_timestamp"] < avail["window_end"]).all()


def test_phase8_final_json_schema_reconciliation_and_empty_handling(tmp_path: Path) -> None:
    anomalies_path = Path("data/processed/anomalies.json")
    if not anomalies_path.exists():
        pytest.skip("data/processed/anomalies.json not generated")

    payload = json.loads(anomalies_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["summary"]["total_anomalies"] >= 1
    assert len(payload["anomalies"]) == payload["summary"]["total_anomalies"]

    seen_anom_ids: set[str] = set()
    seen_inc_ids: set[str] = set()
    total_ev = 0

    for item in payload["anomalies"]:
        AnomalyRecord(**item)
        assert item["anomaly_id"] not in seen_anom_ids
        assert item["incident_id"] not in seen_inc_ids
        seen_anom_ids.add(item["anomaly_id"])
        seen_inc_ids.add(item["incident_id"])
        assert 1 <= len(item["evidence_logs"]) <= 3
        total_ev += len(item["evidence_logs"])
        ws = pd.Timestamp(item["window_start"])
        we = pd.Timestamp(item["window_end"])
        for ev in item["evidence_logs"]:
            ts = pd.Timestamp(ev["timestamp"])
            assert ws <= ts < we
            assert ev["service"] == item["service"]

    if "total_evidence_lines" in payload["summary"]:
        assert payload["summary"]["total_evidence_lines"] == total_ev
    assert total_ev >= len(payload["anomalies"])

    # Empty-anomaly result handling
    empty_comb = pd.DataFrame(
        {
            "dataset_id": ["ds"],
            "service": ["svc"],
            "window_start": [pd.Timestamp("2026-12-07T10:00:00Z")],
            "window_end": [pd.Timestamp("2026-12-07T10:01:00Z")],
            "is_flagged": [False],
            "anomaly_score": [0.1],
            "severity_tag": ["LOW"],
            "detection_type": ["NORMAL"],
        }
    )
    empty_ev = pd.DataFrame()
    empty_rep = generate_final_anomalies_json_from_saved(
        output_path=tmp_path / "empty.json",
        config_path=None,
        registry_path=None,
        combined_df=empty_comb,
        evidence_df=empty_ev,
    )
    assert empty_rep["anomalies"] == []
    assert empty_rep["summary"]["total_anomalies"] == 0


def test_phase8_fastapi_endpoints_with_generated_anomalies() -> None:
    if not Path("data/processed/anomalies.json").exists():
        pytest.skip("data/processed/anomalies.json not generated")

    from fastapi.testclient import TestClient
    from app.app import app

    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    res = client.get("/api/anomalies?profile=raw")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == len(body["anomalies"])
    assert body["total"] >= 1

    # Verify descending score sort and EvidenceCard.jsx required fields
    first = body["anomalies"][0]
    assert first["incident_id"]
    assert first["trigger_reason"]
    assert isinstance(first["z_scores"], dict)
    assert isinstance(first.get("ensemble"), dict)
    assert len(first["evidence_logs"]) >= 1
    assert "line_id" in first["evidence_logs"][0]
    assert "raw_msg" in first["evidence_logs"][0]

    # Detail lookup & 404 check
    detail = client.get(f"/api/anomalies/{first['incident_id']}?profile=raw")
    assert detail.status_code == 200
    assert detail.json()["incident_id"] == first["incident_id"]
    assert client.get("/api/anomalies/INC-999999").status_code == 404

    # Filtering by severity, service, q, and bosch profile
    expected_crit = sum(1 for a in body["anomalies"] if a["severity_tag"] == "CRITICAL")
    crit = client.get("/api/anomalies?severity=CRITICAL&profile=raw")
    assert crit.status_code == 200
    assert crit.json()["total"] == expected_crit
    assert all(a["severity_tag"] == "CRITICAL" for a in crit.json()["anomalies"])

    svc_os = client.get("/api/anomalies?service=nova-api&profile=raw")
    assert svc_os.status_code == 200

    bosch = client.get("/api/anomalies?service=IoT-Ingestion-Gateway&profile=bosch")
    assert bosch.status_code == 200

    # Empty query result handling
    empty_q = client.get("/api/anomalies?severity=CRITICAL&q=nonexistent_query_xyz")
    assert empty_q.status_code == 200
    assert empty_q.json()["total"] == 0
    assert empty_q.json()["anomalies"] == []


def test_gradual_drift_catches_slow_latency_leak_without_flat_false_positives() -> None:
    from agents.anomaly_agent import calculate_gradual_drift, combine_detection_results

    start = pd.Timestamp("2026-12-07T10:00:00Z")
    rng = np.random.default_rng(7)
    flat_rows = [
        {
            "dataset_id": "SYNTH_DRIFT",
            "window_start": start + pd.Timedelta(minutes=i),
            "service": "payment-api",
            "log_volume": 40,
            "error_rate": 0.01,
            "warning_rate": 0.02,
            "avg_latency": float(200.0 + rng.normal(0.0, 4.0)),
            "template_rarity": 0.05,
        }
        for i in range(25)
    ]
    flat_df = calculate_gradual_drift(pd.DataFrame(flat_rows))
    assert not bool(flat_df["drift_flag"].any())

    ramp_rows = flat_rows[:12] + [
        {
            "dataset_id": "SYNTH_DRIFT",
            "window_start": start + pd.Timedelta(minutes=12 + j),
            "service": "payment-api",
            "log_volume": 40,
            "error_rate": 0.01,
            "warning_rate": 0.02,
            "avg_latency": float(205.0 + j * 8.0),
            "template_rarity": 0.05,
        }
        for j in range(12)
    ]
    ramp_df = calculate_gradual_drift(pd.DataFrame(ramp_rows))
    assert bool(ramp_df["drift_flag"].iloc[-1])
    assert "avg_latency" in ramp_df["drift_metrics"].iloc[-1]

    # Verify combine_detection_results emits DRIFT_ANOMALY when only drift_flag is True
    ramp_df["rolling_z_flag"] = False
    ramp_df["rolling_z_max"] = 1.2
    ramp_df["rolling_z_triggers"] = [[] for _ in range(len(ramp_df))]
    ramp_df["rolling_z_metrics"] = [[] for _ in range(len(ramp_df))]
    ramp_df["iso_flag"] = False
    ramp_df["iso_score"] = 0.2
    combined = combine_detection_results(ramp_df)
    assert "DRIFT_ANOMALY" in set(combined["detection_type"])







