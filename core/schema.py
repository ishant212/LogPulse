"""Canonical event schema and shared data contracts for LogPulse.

All log parsers must normalize source records into the canonical columns
defined here so downstream feature engineering, anomaly detection, validation,
and dashboard components remain completely dataset-agnostic.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator


CORE_COLUMNS: tuple[str, ...] = (
    "line_id",
    "timestamp",
    "service",
    "level",
    "template_id",
    "template",
    "http_status",
    "latency",
    "raw_msg",
    "label",
)

METADATA_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "source_file",
    "host",
    "component",
    "attributes",
    "parse_confidence",
)

CANONICAL_COLUMNS: tuple[str, ...] = CORE_COLUMNS + METADATA_COLUMNS

VALID_LEVELS: frozenset[str] = frozenset(
    {
        "TRACE",
        "DEBUG",
        "INFO",
        "NOTICE",
        "WARN",
        "ERROR",
        "CRITICAL",
        "FATAL",
    }
)

# Canonical pandas dtypes for DataFrame creation and validation.
# Nullable extension types ensure missing fields remain missing (pd.NA / NaN / NaT).
CANONICAL_PANDAS_DTYPES: dict[str, str] = {
    "line_id": "Int64",
    "timestamp": "datetime64[ns, UTC]",
    "service": "string",
    "level": "string",
    "template_id": "string",
    "template": "string",
    "http_status": "Int64",
    "latency": "float64",
    "raw_msg": "string",
    "label": "Int8",
    "dataset_id": "string",
    "source_file": "string",
    "host": "string",
    "component": "string",
    "attributes": "object",
    "parse_confidence": "float64",
}


class CanonicalLogEvent(BaseModel):
    """Row-level canonical representation of a single parsed log record."""

    model_config = ConfigDict(extra="forbid")

    # Core agreed columns
    line_id: int = Field(..., ge=1, description="1-based line number in the source file.")
    timestamp: Optional[datetime] = Field(
        default=None,
        description="Parsed UTC timestamp; None when genuinely unavailable or unparseable.",
    )
    service: Optional[str] = Field(
        default=None,
        description="Logical service or application name; None if unavailable.",
    )
    level: Optional[str] = Field(
        default=None,
        description="Normalized severity level (e.g. DEBUG, INFO, NOTICE, WARN, ERROR, CRITICAL, FATAL).",
    )
    template_id: Optional[str] = Field(
        default=None,
        description="Identifier for the extracted log template (e.g. Drain3 cluster ID).",
    )
    template: Optional[str] = Field(
        default=None,
        description="Extracted log template with variable placeholders.",
    )
    http_status: Optional[int] = Field(
        default=None,
        ge=100,
        le=599,
        description="HTTP status code when present; None otherwise.",
    )
    latency: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Request or operation latency standardized to milliseconds; None if absent.",
    )
    raw_msg: str = Field(..., description="Original, unmodified log line.")
    label: Optional[Literal[0, 1]] = Field(
        default=None,
        description="Ground-truth anomaly label only (0=normal, 1=anomalous, None=unknown).",
    )

    # Recommended metadata columns
    dataset_id: str = Field(..., min_length=1, description="Originating dataset identifier.")
    source_file: str = Field(..., min_length=1, description="Originating log filename or relative path.")
    host: Optional[str] = Field(
        default=None,
        description="Host, node, or machine identifier; None if unavailable.",
    )
    component: Optional[str] = Field(
        default=None,
        description="Subsystem, module, or logger component; None if unavailable.",
    )
    attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="Source-specific fields (e.g. pid, tid, request_id, raw_label) preserved without schema drift.",
    )
    parse_confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Parser confidence score in [0.0, 1.0].",
    )

    @field_validator("level", mode="before")
    @classmethod
    def _normalize_level(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip().upper()
        if not cleaned:
            return None
        aliases = {
            "D": "DEBUG",
            "I": "INFO",
            "N": "NOTICE",
            "W": "WARN",
            "WARNING": "WARN",
            "E": "ERROR",
            "ERR": "ERROR",
            "C": "CRITICAL",
            "CRIT": "CRITICAL",
            "F": "FATAL",
            "SEVERE": "CRITICAL",
            "ALERT": "CRITICAL",
            "EMERG": "FATAL",
        }
        normalized = aliases.get(cleaned, cleaned)
        return normalized if normalized in VALID_LEVELS else None


class AnomalyRecord(BaseModel):
    """Canonical anomaly record produced by the anomaly detection agent."""

    model_config = ConfigDict(extra="allow")

    timestamp: Optional[datetime] = Field(default=None, description="Window or event timestamp.")
    service: Optional[str] = Field(default=None, description="Affected service, or None if global.")
    anomaly_score: float = Field(..., description="Normalized or model-specific anomaly score.")
    severity_tag: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(
        ..., description="Discrete severity classification."
    )
    trigger_reason: str = Field(..., min_length=1, description="Human-readable explanation of trigger metrics.")
    evidence_logs: list[dict[str, Any]] = Field(
        default_factory=list,
        max_length=10,
        description="Top supporting raw log records (typically top 3) linked to the anomaly.",
    )
    dataset_id: Optional[str] = Field(default=None, description="Dataset identifier for cross-dataset isolation.")


class PipelineResult(BaseModel):
    """Structured return object for the master integration pipeline."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_ids: list[str] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)
    total_events: int = Field(default=0, ge=0)
    total_windows: int = Field(default=0, ge=0)
    total_anomalies: int = Field(default=0, ge=0)
    baseline_summary: dict[str, Any] = Field(default_factory=dict)
    anomalies: list[AnomalyRecord] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    clean_logs_path: Optional[str] = Field(default=None)
    window_features_path: Optional[str] = Field(default=None)
    anomalies_path: Optional[str] = Field(default=None)
    triage_summary: dict[str, Any] = Field(default_factory=dict)


def empty_canonical_dataframe() -> pd.DataFrame:
    """Create an empty DataFrame adhering strictly to CANONICAL_PANDAS_DTYPES."""
    series_map = {
        col: pd.Series(dtype=dtype) for col, dtype in CANONICAL_PANDAS_DTYPES.items()
    }
    return pd.DataFrame(series_map, columns=list(CANONICAL_COLUMNS))
