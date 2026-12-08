"""Inspect and batch-parse raw LogHub datasets into canonical Parquet outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

# Allow running directly via `python scripts/inspect_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.parser import detect_format, parse_logs, save_canonical_parquet


def _to_json_safe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a canonical DataFrame into RFC-8259 valid JSON records (no NaN/NaT)."""
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, dict):
                clean[k] = v
            elif v is None or pd.isna(v):
                clean[k] = None
            elif isinstance(v, pd.Timestamp):
                clean[k] = v.isoformat()
            elif hasattr(v, "item"):
                clean[k] = v.item()
            else:
                clean[k] = v
        records.append(clean)
    return records


def save_canonical_json(df: pd.DataFrame, output_path: Path, *, indent: int | None = 2) -> Path:
    """Write canonical DataFrame to valid JSON for presentation and inspection."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = _to_json_safe_records(df)
    output_path.write_text(json.dumps(records, indent=indent, ensure_ascii=False), encoding="utf-8")
    return output_path


def discover_log_files(input_dir: Path) -> list[tuple[str, Path]]:
    """Find one primary .log file per dataset directory under ``input_dir``."""
    discovered: list[tuple[str, Path]] = []
    if not input_dir.exists():
        return discovered

    for ds_dir in sorted(p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        log_files = sorted(ds_dir.glob("*.log"))
        if log_files:
            discovered.append((ds_dir.name, log_files[0]))
    return discovered


def summarize_dataset(dataset_id: str, fmt: str, source_path: Path, df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA and schema coverage stats for a parsed canonical DataFrame."""
    valid_ts = df["timestamp"].dropna()
    return {
        "dataset_id": dataset_id,
        "source_file": str(source_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "detected_format": fmt,
        "row_count": int(len(df)),
        "timestamp_coverage_pct": round(float(df["timestamp"].notna().mean() * 100), 2) if len(df) else 0.0,
        "min_timestamp": valid_ts.min().isoformat() if not valid_ts.empty else None,
        "max_timestamp": valid_ts.max().isoformat() if not valid_ts.empty else None,
        "level_coverage_pct": round(float(df["level"].notna().mean() * 100), 2) if len(df) else 0.0,
        "levels": {str(k): int(v) for k, v in df["level"].dropna().value_counts().items()},
        "unique_services": int(df["service"].nunique(dropna=True)),
        "services": sorted(str(s) for s in df["service"].dropna().unique()),
        "unique_hosts": int(df["host"].nunique(dropna=True)),
        "unique_components": int(df["component"].nunique(dropna=True)),
        "unique_templates": int(df["template_id"].nunique(dropna=True)),
        "http_status_count": int(df["http_status"].notna().sum()),
        "latency_count": int(df["latency"].notna().sum()),
        "label_count": int(df["label"].notna().sum()),
        "anomalous_label_count": int((df["label"] == 1).sum()) if df["label"].notna().any() else 0,
        "min_parse_confidence": round(float(df["parse_confidence"].min()), 2) if len(df) else 0.0,
    }


def parse_all_datasets(
    input_dir: Path,
    output_dir: Path,
    *,
    write_outputs: bool = True,
    include_json: bool = False,
) -> list[dict[str, Any]]:
    """Parse all discovered datasets into partitioned Parquet (and optional JSON)."""
    targets = discover_log_files(input_dir)
    if not targets:
        raise FileNotFoundError(f"No dataset .log files found under {input_dir}")

    parsed_dir = output_dir / "parsed"
    json_dir = output_dir / "json"
    summaries: list[dict[str, Any]] = []
    all_frames: list[pd.DataFrame] = []

    for dataset_id, log_path in targets:
        fmt, _ = detect_format(log_path)
        df = parse_logs(log_path, dataset_id=dataset_id)
        summary = summarize_dataset(dataset_id, fmt, log_path, df)

        if write_outputs:
            per_ds_path = parsed_dir / f"{dataset_id}_clean.parquet"
            save_canonical_parquet(df, per_ds_path)
            summary["parquet_path"] = str(per_ds_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if include_json:
                per_ds_json = json_dir / f"{dataset_id}_clean.json"
                save_canonical_json(df, per_ds_json, indent=2)
                summary["json_path"] = str(per_ds_json.relative_to(PROJECT_ROOT)).replace("\\", "/")
            all_frames.append(df)

        summaries.append(summary)

    if write_outputs and all_frames:
        combined = pd.concat(all_frames, ignore_index=True)
        combined_path = output_dir / "all_datasets_clean.parquet"
        save_canonical_parquet(combined, combined_path)

        manifest: dict[str, Any] = {
            "total_datasets": len(summaries),
            "total_rows": int(len(combined)),
            "combined_parquet": str(combined_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "datasets": summaries,
        }
        if include_json:
            combined_json = output_dir / "all_datasets_clean.json"
            save_canonical_json(combined, combined_json, indent=None)
            manifest["combined_json"] = str(combined_json.relative_to(PROJECT_ROOT)).replace("\\", "/")

        summary_path = output_dir / "parse_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and parse LogHub datasets into data/processed.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "loghub-master",
        help="Root directory containing dataset subdirectories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Destination directory for processed Parquet and summary JSON files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and parse without writing files to data/processed.",
    )
    parser.add_argument(
        "--include-json",
        action="store_true",
        help="Also emit legacy JSON exports under data/processed/json/ (disabled by default).",
    )
    args = parser.parse_args()

    summaries = parse_all_datasets(
        args.input_dir,
        args.output_dir,
        write_outputs=not args.dry_run,
        include_json=args.include_json,
    )
    for item in summaries:
        print(
            f"{item['dataset_id']:12s} | fmt={item['detected_format']:11s} "
            f"| rows={item['row_count']:4d} | ts={item['timestamp_coverage_pct']:5.1f}% "
            f"| lvl={item['level_coverage_pct']:5.1f}% | svcs={item['unique_services']:2d} "
            f"| tpls={item['unique_templates']:3d} | http={item['http_status_count']:4d} "
            f"| lat={item['latency_count']:4d} | lbl={item['label_count']:4d}"
        )


if __name__ == "__main__":
    main()
