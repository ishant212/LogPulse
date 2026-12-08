"""End-to-end pipeline integration, validator, and ground-truth evaluation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agents.feature_engine import run_feature_engineering
from agents.parser import parse_logs
from core.validators import (
    validate_anomalies,
    validate_baseline_summary,
    validate_canonical_logs,
    validate_window_features,
)
from run_day1 import evaluate_ground_truth, main as cli_main, run_pipeline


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


def test_run_pipeline_multi_format_and_cli(tmp_path: Path) -> None:
    openstack = tmp_path / "OpenStack_test.log"
    openstack.write_text(
        'nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-1] 10.11.10.1 "GET /v2/servers HTTP/1.1" status: 200 len: 1893 time: 0.250\n',
        encoding="utf-8",
    )
    bgl = tmp_path / "BGL_test.log"
    bgl.write_text(
        "\n".join(
            [
                "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
                "APPREAD 1117869872 2005.06.04 R04-M1-N4-I:J18-U11 2005-06-04-00.24.32.432192 R04-M1-N4-I:J18-U11 RAS APP FATAL ciod: failed to read message",
            ]
        ),
        encoding="utf-8",
    )

    def _stub_detector(wf: pd.DataFrame, logs: pd.DataFrame) -> list[dict]:
        bgl_row = logs[logs["dataset_id"] == "BGL"].iloc[1]
        return [
            {
                "timestamp": bgl_row["timestamp"].isoformat(),
                "service": str(bgl_row["service"]),
                "anomaly_score": 0.95,
                "severity_tag": "CRITICAL",
                "trigger_reason": "error_rate z=4.5; FATAL event",
                "evidence_logs": [
                    {"line_id": int(bgl_row["line_id"]), "raw_msg": str(bgl_row["raw_msg"])}
                ],
                "dataset_id": "BGL",
            }
        ]

    out_dir = tmp_path / "out"
    result = run_pipeline(
        [openstack, bgl],
        window_size="1min",
        output_dir=out_dir,
        detector_fn=_stub_detector,
        triage_use_llm=False,
    )
    assert result.validation_errors == []
    assert result.dataset_ids == ["BGL", "OpenStack"]
    assert result.total_events == 3
    assert result.total_anomalies == 1
    assert result.triage_summary["agent_framework"] == "langgraph"
    assert result.triage_summary["triaged_count"] == 1
    assert Path(result.clean_logs_path).exists()
    assert Path(result.window_features_path).exists()
    assert Path(result.anomalies_path).exists()
    saved_anomalies = json.loads(Path(result.anomalies_path).read_text(encoding="utf-8"))
    assert saved_anomalies[0]["triage"]["source"] == "heuristic_fallback"

    gt = result.baseline_summary["ground_truth_eval"]["BGL"]
    assert gt["tp"] == 1
    assert gt["fp"] == 0
    assert gt["fn"] == 0
    assert gt["f1"] == 1.0

    # Verify CLI interface matching app/routes/pipeline.py (`--input`)
    cli_out = tmp_path / "cli_out"
    rc = cli_main(["--input", str(openstack), "--output-dir", str(cli_out), "--no-triage"])
    assert rc == 0
    assert (cli_out / "clean_logs.parquet").exists()
    assert (cli_out / "anomalies.json").exists()


def test_evaluate_ground_truth_handles_unlabeled_gracefully() -> None:
    wf = pd.DataFrame(
        {
            "dataset_id": ["OpenStack"],
            "service": ["nova-api"],
            "window_start": [pd.Timestamp("2017-05-16T00:00:00Z")],
            "label": [float("nan")],
        }
    )
    assert evaluate_ground_truth(wf, []) == {}


def test_run_pipeline_calls_member3_anomaly_detection_and_triage(tmp_path: Path) -> None:
    bgl = tmp_path / "BGL_live.log"
    lines = [
        f"- 1117838{570 + m * 60} 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.{40 + m:02d}.10.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected"
        for m in range(5)
    ]
    # Add an extreme multi-line spike on minute 5
    for k in range(8):
        lines.append(
            f"APPREAD 111783888{k} 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.45.1{k}.432192 R02-M1-N0-C:J12-U11 RAS KERNEL FATAL ciod: failed to read message"
        )
    bgl.write_text("\n".join(lines), encoding="utf-8")

    out_dir = tmp_path / "live_out"
    result = run_pipeline(
        [bgl],
        window_size="1min",
        output_dir=out_dir,
        triage_use_llm=False,
    )
    assert result.validation_errors == []
    assert result.total_anomalies >= 1
    assert result.triage_summary["agent_framework"] == "langgraph"
    assert result.anomalies[0].model_dump()["triage"]["source"] == "heuristic_fallback"


def test_parse_logs_to_parquet_streams_chunks(tmp_path: Path) -> None:
    from agents.parser import parse_logs_to_parquet

    log_file = tmp_path / "OpenStack_stream.log"
    lines = [
        f"nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:0{i % 9}:01.100 2931 INFO nova.osapi_compute.wsgi.server [req-{i}] 10.11.10.1 \"GET /v2/servers HTTP/1.1\" status: 200 len: 120 time: 0.123"
        for i in range(15)
    ]
    log_file.write_text("\n".join(lines), encoding="utf-8")

    out_pq = tmp_path / "stream_clean.parquet"
    stats = parse_logs_to_parquet(log_file, out_pq, chunk_size=5, use_drain3=False)
    assert out_pq.exists()
    assert stats["row_count"] == 15
    df = pd.read_parquet(out_pq)
    assert len(df) == 15
    assert "raw_msg" in df.columns


def test_duckdb_store_query_logs_pagination_and_dataset_isolation(tmp_path: Path, monkeypatch) -> None:
    from app import store
    from core import config as cfg

    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    monkeypatch.setattr(cfg, "PARSED_PARQUET_DIR", parsed_dir)
    monkeypatch.setattr(cfg, "CLEAN_LOGS_PATH", tmp_path / "missing_clean.parquet")

    df_a = pd.DataFrame(
        {
            "line_id": [1, 2, 3],
            "timestamp": pd.to_datetime(["2026-12-08T00:00:00Z", "2026-12-08T00:01:00Z", "2026-12-08T00:02:00Z"]),
            "service": ["nova-api", "nova-api", "nova-compute"],
            "host": ["h1", "h1", "h2"],
            "level": ["INFO", "ERROR", "ERROR"],
            "template_id": ["T1", "T2", "T2"],
            "template": ["ok", "fail", "fail"],
            "latency": [10.0, 20.0, 30.0],
            "raw_msg": ["ok", "fail one", "fail two"],
            "dataset_id": ["ds_a", "ds_a", "ds_a"],
        }
    )
    df_b = df_a.copy()
    df_b["dataset_id"] = "ds_b"
    df_b["raw_msg"] = ["b_ok", "b_fail", "b_fail2"]
    df_a.to_parquet(parsed_dir / "ds_a_clean.parquet", index=False)
    df_b.to_parquet(parsed_dir / "ds_b_clean.parquet", index=False)

    total, page = store.query_logs(dataset_id="ds_a", level="ERROR", limit=1, offset=1)
    assert total == 2
    assert len(page) == 1
    assert page.iloc[0]["raw_msg"] == "fail two"
    assert set(store.list_processed_datasets()) == {"ds_a", "ds_b"}


def test_upload_rejects_oversized_payload_with_413(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from app.app import app
    from core import config as cfg

    monkeypatch.setattr(cfg, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(cfg, "MAX_UPLOAD_BYTES", 128)
    client = TestClient(app)
    resp = client.post(
        "/api/upload",
        files={"file": ("big.log", b"x" * 512, "text/plain")},
    )
    assert resp.status_code == 413

