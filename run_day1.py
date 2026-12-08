"""Dataset-independent master integration pipeline for LogPulse (Day 1)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import pandas as pd

import agents.anomaly_agent as anomaly_module
from agents.correlation_agent import run_correlation
from agents.feature_engine import (
    build_model_ready_dataset,
    run_feature_engineering,
    validate_window_size,
)
from agents.novelty_consensus import evaluate_ensemble_consensus
from agents.parser import parse_logs, save_canonical_parquet
from agents.triage_agent import run_triage_agent
from core import config as cfg
from core.schema import AnomalyRecord, PipelineResult, empty_canonical_dataframe
from core.validators import (
    validate_anomalies,
    validate_baseline_summary,
    validate_canonical_logs,
    validate_window_features,
)

logger = logging.getLogger(__name__)


def evaluate_ground_truth(
    window_features: pd.DataFrame,
    anomalies: list[dict[str, Any]],
    *,
    window_size: str = "1min",
) -> dict[str, dict[str, Any]]:
    """Evaluate predicted anomalies against window-level ground-truth labels (eval only)."""
    if (
        window_features.empty
        or "label" not in window_features.columns
        or window_features["label"].dropna().empty
    ):
        return {}

    offset = validate_window_size(window_size)
    labeled = window_features.dropna(subset=["label"]).copy()
    labeled["window_start"] = pd.to_datetime(labeled["window_start"], utc=True)

    # Index predicted anomaly windows by (dataset_id, window_start, optional service)
    pred_ds_win: set[tuple[str, pd.Timestamp]] = set()
    pred_svc_win: set[tuple[str, str, pd.Timestamp]] = set()
    for item in anomalies:
        ts = pd.to_datetime(item.get("timestamp"), utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        win_ts = ts.floor(offset)
        ds_id = str(item.get("dataset_id") or "")
        svc = item.get("service")
        pred_ds_win.add((ds_id, win_ts))
        if svc:
            pred_svc_win.add((ds_id, str(svc), win_ts))

    metrics_by_ds: dict[str, dict[str, Any]] = {}
    for ds_id, grp in labeled.groupby("dataset_id", sort=True):
        ds_key = str(ds_id)
        y_true = (pd.to_numeric(grp["label"], errors="coerce") == 1).tolist()
        y_pred: list[bool] = []
        for row in grp.itertuples():
            win_ts = pd.Timestamp(row.window_start)
            svc_match = (ds_key, str(row.service), win_ts) in pred_svc_win
            ds_match = (ds_key, win_ts) in pred_ds_win and not any(
                k[0] == ds_key and k[2] == win_ts for k in pred_svc_win
            )
            y_pred.append(svc_match or ds_match)

        tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
        fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
        tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        metrics_by_ds[ds_key] = {
            "labeled_windows": int(len(grp)),
            "positive_windows": int(sum(y_true)),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "false_positive_rate": round(fpr, 4),
        }

    return metrics_by_ds


def _normalize_input_files(input_files: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(input_files, (str, Path)):
        return [Path(input_files)]
    return [Path(p) for p in input_files]


def run_pipeline(
    input_files: str | Path | Sequence[str | Path],
    *,
    dataset_id: Optional[str] = None,
    window_size: Optional[str] = None,
    output_dir: Optional[str | Path] = None,
    detector_fn: Optional[Callable[[pd.DataFrame, pd.DataFrame], list[dict[str, Any]]]] = None,
    enable_triage: Optional[bool] = None,
    triage_model: Optional[str] = None,
    max_triage_incidents: Optional[int] = None,
    triage_use_llm: bool = True,
    triage_llm: Any = None,
) -> PipelineResult:
    """Execute parsing, feature engineering, anomaly detection, and schema validation."""
    settings = cfg.load_settings()
    resolved_window = window_size or str(settings["window_size"])
    resolved_out = Path(output_dir) if output_dir is not None else cfg.ROOT_DIR / str(settings["output_dir"])
    resolved_out.mkdir(parents=True, exist_ok=True)

    paths = _normalize_input_files(input_files)
    if not paths:
        raise ValueError("input_files must contain at least one file path.")

    validation_errors: list[str] = []

    # 1. Parsing (chunked per file, isolated by dataset_id)
    parsed_frames: list[pd.DataFrame] = []
    source_files: list[str] = []
    for path in paths:
        df_part = parse_logs(
            path,
            dataset_id=dataset_id,
            chunk_size=int(settings["chunk_size"]),
            use_drain3=bool(settings["use_drain3"]),
            infer_missing_year=bool(settings["infer_missing_year"]),
        )
        parsed_frames.append(df_part)
        source_files.append(str(path))

    clean_logs = (
        pd.concat(parsed_frames, ignore_index=True)
        if parsed_frames
        else empty_canonical_dataframe()
    )

    log_check = validate_canonical_logs(clean_logs, strict_dtypes=True)
    if not log_check.valid:
        validation_errors.extend(log_check.errors)

    clean_logs_path = resolved_out / "clean_logs.parquet"
    save_canonical_parquet(clean_logs, clean_logs_path)

    # 2. Feature extraction & compact model features
    window_features_path = resolved_out / "window_features.parquet"
    baseline_summary_path = resolved_out / "baseline_summary.json"
    window_features, baseline_summary = run_feature_engineering(
        clean_logs,
        window_size=resolved_window,
        parquet_path=window_features_path,
        summary_path=baseline_summary_path,
    )

    wf_check = validate_window_features(window_features)
    if not wf_check.valid:
        validation_errors.extend(wf_check.errors)

    sum_check = validate_baseline_summary(baseline_summary)
    if not sum_check.valid:
        validation_errors.extend(sum_check.errors)

    build_model_ready_dataset(
        window_features,
        parquet_path=resolved_out / "model_ready_features.parquet",
        summary_path=resolved_out / "model_feature_summary.json",
    )

    # 3. Anomaly detection (uses detector_fn override or Member 3's run_anomaly_detection)
    active_detector = detector_fn or getattr(anomaly_module, "detect_anomalies", None)
    anomaly_report: Optional[dict[str, Any]] = None
    raw_anomalies: list[dict[str, Any]] = []
    if callable(active_detector):
        raw_anomalies = active_detector(window_features, clean_logs) or []
    elif callable(getattr(anomaly_module, "run_anomaly_detection", None)):
        anomaly_report = anomaly_module.run_anomaly_detection(
            features_df=window_features,
            logs_df=clean_logs,
            output_path=None,
            top_k_evidence=int(settings["top_evidence_logs"]),
        )
        raw_anomalies = list(anomaly_report.get("anomalies") or [])
    else:
        logger.info("No anomaly detector available in agents.anomaly_agent; writing empty anomalies.json.")

    if raw_anomalies:
        anom_check = validate_anomalies(raw_anomalies)
        if not anom_check.valid:
            validation_errors.extend(anom_check.errors)
        # Precompute information-theoretic ensemble consensus once offline
        raw_anomalies = evaluate_ensemble_consensus(raw_anomalies, clean_logs)

    # 4. Agentic incident triage (LangGraph + local Ollama Qwen)
    should_triage = (
        enable_triage
        if enable_triage is not None
        else bool(settings.get("enable_triage_agent", True))
    )
    triage_summary: dict[str, Any] = {}
    if should_triage and raw_anomalies:
        raw_anomalies, triage_summary = run_triage_agent(
            raw_anomalies,
            baseline_summary=baseline_summary,
            model=triage_model,
            max_incidents=max_triage_incidents,
            use_llm=triage_use_llm,
            llm=triage_llm,
        )

    anomalies_path = resolved_out / "anomalies.json"
    if anomaly_report is not None:
        out_payload: Any = {
            **anomaly_report,
            "anomalies": raw_anomalies,
            **({"triage_summary": triage_summary} if triage_summary else {}),
        }
    else:
        out_payload = raw_anomalies
    anomalies_path.write_text(
        json.dumps(out_payload, indent=2, default=str),
        encoding="utf-8",
    )

    # 5. Cross-service and temporal correlation
    run_correlation(raw_anomalies, window_features, output_path=resolved_out / "correlations.json")

    # Attach evaluation-only metrics / triage summary when available
    gt_eval = evaluate_ground_truth(window_features, raw_anomalies, window_size=resolved_window)
    if gt_eval:
        baseline_summary["ground_truth_eval"] = gt_eval
    if triage_summary:
        baseline_summary["triage_summary"] = triage_summary
    if gt_eval or triage_summary:
        baseline_summary_path.write_text(
            json.dumps(baseline_summary, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    validated_anomalies: list[AnomalyRecord] = []
    for item in raw_anomalies:
        try:
            validated_anomalies.append(AnomalyRecord.model_validate(item))
        except Exception:
            continue

    dataset_ids = sorted(str(d) for d in clean_logs["dataset_id"].dropna().unique())
    return PipelineResult(
        dataset_ids=dataset_ids,
        source_files=source_files,
        total_events=int(len(clean_logs)),
        total_windows=int(len(window_features)),
        total_anomalies=int(len(raw_anomalies)),
        baseline_summary=baseline_summary,
        anomalies=validated_anomalies,
        validation_errors=validation_errors,
        clean_logs_path=str(clean_logs_path),
        window_features_path=str(window_features_path),
        anomalies_path=str(anomalies_path),
        triage_summary=triage_summary,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the LogPulse Day 1 integration pipeline.")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more input log/JSON/CSV file paths.",
    )
    parser.add_argument(
        "--dataset-id",
        default=None,
        help="Optional explicit dataset_id override (for single-dataset runs).",
    )
    parser.add_argument(
        "--window-size",
        default=None,
        help="Time-window size (e.g. 30s, 1min, 5min). Defaults to config/settings.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for clean_logs, window_features, baseline_summary, anomalies.",
    )
    parser.add_argument(
        "--no-triage",
        action="store_true",
        help="Disable LangGraph + Ollama Qwen incident triage stage.",
    )
    parser.add_argument(
        "--triage-model",
        default=None,
        help="Override Ollama model for incident triage (default: config/settings.json).",
    )
    parser.add_argument(
        "--max-triage",
        type=int,
        default=None,
        help="Maximum top-priority anomalies to triage with Qwen.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    result = run_pipeline(
        args.input,
        dataset_id=args.dataset_id,
        window_size=args.window_size,
        output_dir=args.output_dir,
        enable_triage=False if args.no_triage else None,
        triage_model=args.triage_model,
        max_triage_incidents=args.max_triage,
    )
    print(
        f"LogPulse pipeline complete: datasets={result.dataset_ids}, "
        f"events={result.total_events}, windows={result.total_windows}, "
        f"anomalies={result.total_anomalies}, validation_errors={len(result.validation_errors)}"
    )
    if result.validation_errors:
        for err in result.validation_errors:
            print(f"VALIDATION ERROR: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
