"""Configuration loading and path settings for LogPulse."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
CONFIG_DIR = ROOT_DIR / "config"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

CLEAN_LOGS_PATH = PROCESSED_DIR / "clean_logs.parquet"
PARSED_PARQUET_DIR = PROCESSED_DIR / "parsed"
WINDOW_FEATURES_PATH = PROCESSED_DIR / "window_features.parquet"
BASELINE_PATH = PROCESSED_DIR / "baseline_summary.json"
ANOMALIES_PATH = PROCESSED_DIR / "anomalies.json"
CORRELATIONS_PATH = PROCESSED_DIR / "correlations.json"
ALIASES_PATH = CONFIG_DIR / "service_aliases.json"
DEPENDENCIES_PATH = CONFIG_DIR / "service_dependencies.json"
SETTINGS_PATH = CONFIG_DIR / "settings.json"

DEFAULT_SETTINGS: dict[str, Any] = {
    "window_size": "1min",
    "chunk_size": 5000,
    "infer_missing_year": True,
    "default_inferred_year": 2005,
    "use_drain3": True,
    "top_evidence_logs": 3,
    "output_dir": "data/processed",
    "enable_triage_agent": True,
    "triage_model": os.getenv("LOGPULSE_TRIAGE_MODEL", "qwen3:4b"),
    "reasoning_model": os.getenv("LOGPULSE_REASONING_MODEL", "qwen3:8b"),
    "advisor_model": os.getenv("LOGPULSE_ADVISOR_MODEL", "llama3.2:3b"),
    "embedding_model": os.getenv("LOGPULSE_EMBEDDING_MODEL", "nomic-embed-text:latest"),
    "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    "max_triage_incidents": 10,
    "max_upload_mb": int(os.getenv("LOGPULSE_MAX_UPLOAD_MB", "50")),
}


def load_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    """Load pipeline runtime settings merged with safe defaults."""
    settings = dict(DEFAULT_SETTINGS)
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            settings.update(loaded)
    for key, variable in (
        ("triage_model", "LOGPULSE_TRIAGE_MODEL"),
        ("reasoning_model", "LOGPULSE_REASONING_MODEL"),
        ("advisor_model", "LOGPULSE_ADVISOR_MODEL"),
        ("ollama_base_url", "OLLAMA_BASE_URL"),
    ):
        if os.getenv(variable):
            settings[key] = os.environ[variable]
    return settings

CORS_ORIGINS = os.getenv(
    "LOGPULSE_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
).split(",")

PIPELINE_SCRIPT = ROOT_DIR / "run_day1.py"
PIPELINE_TIMEOUT_S = int(os.getenv("LOGPULSE_PIPELINE_TIMEOUT", "900"))
USE_MOCK_FALLBACK = os.getenv("LOGPULSE_MOCK", "1") == "1"
MAX_UPLOAD_BYTES = int(os.getenv("LOGPULSE_MAX_UPLOAD_MB", "50")) * 1024 * 1024
API_KEY = os.getenv("LOGPULSE_API_KEY", "").strip()