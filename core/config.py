"""Configuration loading and path settings for LogPulse."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
CONFIG_DIR = ROOT_DIR / "config"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

CLEAN_LOGS_PATH = PROCESSED_DIR / "clean_logs.parquet"
WINDOW_FEATURES_PATH = PROCESSED_DIR / "window_features.parquet"
BASELINE_PATH = PROCESSED_DIR / "baseline_summary.json"
ANOMALIES_PATH = PROCESSED_DIR / "anomalies.json"
ALIASES_PATH = CONFIG_DIR / "service_aliases.json"

CORS_ORIGINS = os.getenv(
    "LOGPULSE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")

PIPELINE_SCRIPT = ROOT_DIR / "run_day1.py"
PIPELINE_TIMEOUT_S = int(os.getenv("LOGPULSE_PIPELINE_TIMEOUT", "900"))
USE_MOCK_FALLBACK = os.getenv("LOGPULSE_MOCK", "1") == "1"