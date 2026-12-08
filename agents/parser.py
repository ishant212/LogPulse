"""Universal log ingestion and parser for LogPulse.

Supports multi-format log detection via an extensible adapter registry,
chunked file streaming, cascading timestamp and severity extraction,
Drain3 template mining, HTTP/latency normalization, and mapping into the
central canonical schema defined in ``core.schema``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterator, Optional

from dateutil import parser as dateutil_parser
import pandas as pd

from core.schema import (
    CANONICAL_COLUMNS,
    CANONICAL_PANDAS_DTYPES,
    VALID_LEVELS,
    empty_canonical_dataframe,
)

try:
    from drain3 import TemplateMiner
    from drain3.masking import MaskingInstruction
    from drain3.template_miner_config import TemplateMinerConfig

    _HAS_DRAIN3 = True
except ImportError:  # pragma: no cover - fallback when drain3 is absent
    TemplateMiner = None  # type: ignore[assignment]
    MaskingInstruction = None  # type: ignore[assignment]
    TemplateMinerConfig = None  # type: ignore[assignment]
    _HAS_DRAIN3 = False


_LEVEL_ALIASES: dict[str, str] = {
    "V": "TRACE",
    "VERBOSE": "TRACE",
    "T": "TRACE",
    "TRACE": "TRACE",
    "D": "DEBUG",
    "DEBUG": "DEBUG",
    "I": "INFO",
    "INFO": "INFO",
    "N": "NOTICE",
    "NOTICE": "NOTICE",
    "W": "WARN",
    "WARN": "WARN",
    "WARNING": "WARN",
    "E": "ERROR",
    "ERR": "ERROR",
    "ERROR": "ERROR",
    "C": "CRITICAL",
    "CRIT": "CRITICAL",
    "CRITICAL": "CRITICAL",
    "SEVERE": "CRITICAL",
    "ALERT": "CRITICAL",
    "F": "FATAL",
    "FATAL": "FATAL",
    "EMERG": "FATAL",
}

_HTTP_STATUS_RE = re.compile(r"\bstatus[:=]\s*([1-5]\d{2})\b", re.IGNORECASE)
_OPENSTACK_TIME_RE = re.compile(r"\btime[:=]\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_LATENCY_UNIT_RE = re.compile(
    r"\b(?:latency|duration|elapsed|response_time|rt)[:=]\s*(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds)?\b",
    re.IGNORECASE,
)
_BYTES_LEN_RE = re.compile(r"\blen[:=]\s*(\d+)\b", re.IGNORECASE)
_GENERIC_LEVEL_RE = re.compile(
    r"\b(TRACE|DEBUG|INFO|NOTICE|WARNING|WARN|ERROR|CRITICAL|CRIT|FATAL|SEVERE)\b",
    re.IGNORECASE,
)
_GENERIC_TS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
    re.compile(r"\b\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b"),
    re.compile(r"\b[A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+\d{4}\b"),
    re.compile(r"\b\d{2}/[A-Z][a-z]{2}/\d{4}:\d{2}:\d{2}:\d{2}(?:\s+[+-]\d{4})?\b"),
)
_EMBEDDED_CTIME_YEAR_RE = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+((?:19|20)\d{2})\b"
)


DEFAULT_INFERRED_YEAR = 2005


def _infer_year_from_lines(
    sample_lines: list[str], fallback_year: int = DEFAULT_INFERRED_YEAR
) -> int:
    """Infer a reference year from embedded full timestamps, else fallback_year (2005)."""
    for ln in sample_lines:
        m = _EMBEDDED_CTIME_YEAR_RE.search(ln)
        if m:
            return int(m.group(1))
    return fallback_year


def normalize_level(raw_level: Optional[str]) -> Optional[str]:
    """Normalize a raw severity token to a canonical VALID_LEVELS string or None."""
    if raw_level is None:
        return None
    cleaned = str(raw_level).strip().upper()
    if not cleaned:
        return None
    mapped = _LEVEL_ALIASES.get(cleaned, cleaned)
    return mapped if mapped in VALID_LEVELS else None


def _parse_timestamp_str(
    raw_ts: Optional[str],
    *,
    formats: tuple[str, ...] = (),
    default_year: Optional[int] = None,
) -> Optional[datetime]:
    """Parse a timestamp string into UTC datetime without fabricating missing years."""
    if not raw_ts:
        return None
    text = str(raw_ts).strip()
    if not text:
        return None

    # Handle epoch timestamps (seconds or milliseconds)
    if re.fullmatch(r"\d{10}(?:\.\d+)?", text):
        return datetime.fromtimestamp(float(text), tz=timezone.utc)
    if re.fullmatch(r"\d{13}", text):
        return datetime.fromtimestamp(int(text) / 1000.0, tz=timezone.utc)

    # Normalize comma milliseconds (e.g. 2015-10-18 18:01:47,978 -> .978)
    normalized = re.sub(r"(\d{2}:\d{2}:\d{2}),(\d+)", r"\1.\2", text)

    for fmt in formats:
        try:
            if "%Y" not in fmt and "%y" not in fmt:
                if default_year is None:
                    return None
                dt = datetime.strptime(f"{default_year} {normalized}", f"%Y {fmt}")
            else:
                dt = datetime.strptime(normalized, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            continue

    # Fallback via dateutil only when a 4-digit year or explicit yearless opt-in exists
    has_year = bool(re.search(r"\b(?:19|20)\d{2}\b", normalized))
    if not has_year and default_year is None:
        return None

    try:
        default_dt = (
            datetime(default_year, 1, 1, tzinfo=timezone.utc)
            if default_year is not None
            else datetime(1970, 1, 1, tzinfo=timezone.utc)
        )
        dt = dateutil_parser.parse(normalized, default=default_dt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        return None


def _extract_http_and_latency(
    text: str, *, allow_bare_time: bool = False
) -> tuple[Optional[int], Optional[float], Optional[int]]:
    """Extract (http_status, latency_ms, bytes_len) from a message string."""
    http_status: Optional[int] = None
    latency_ms: Optional[float] = None
    bytes_len: Optional[int] = None

    status_match = _HTTP_STATUS_RE.search(text)
    if status_match:
        http_status = int(status_match.group(1))

    lat_match = _LATENCY_UNIT_RE.search(text)
    if lat_match:
        val = float(lat_match.group(1))
        unit = (lat_match.group(2) or "ms").lower()
        latency_ms = val * 1000.0 if unit in {"s", "sec", "seconds"} else val
    elif allow_bare_time:
        time_match = _OPENSTACK_TIME_RE.search(text)
        if time_match:
            # OpenStack WSGI logs record `time:` in seconds -> standardize to ms
            latency_ms = float(time_match.group(1)) * 1000.0

    len_match = _BYTES_LEN_RE.search(text)
    if len_match:
        bytes_len = int(len_match.group(1))

    return http_status, latency_ms, bytes_len


class _TemplateExtractor:
    """Drain3-backed online log template miner with deterministic fallback."""

    def __init__(self, use_drain3: bool = True) -> None:
        self._miner = None
        if use_drain3 and _HAS_DRAIN3:
            cfg = TemplateMinerConfig()
            cfg.drain_depth = 4
            cfg.drain_sim_th = 0.5
            cfg.drain_max_children = 100
            cfg.parametrize_numeric_tokens = True
            cfg.masking_instructions = [
                MaskingInstruction(r"\breq-[0-9a-fA-F-]+\b", "REQ_ID"),
                MaskingInstruction(r"\bblk_-?\d+\b", "BLK"),
                MaskingInstruction(
                    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
                    "UUID",
                ),
                MaskingInstruction(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "IP"),
                MaskingInstruction(r"\b(?:0x)?[0-9a-fA-F]{16,}\b", "HEX"),
                MaskingInstruction(r"(?<=[:=\s])\d+(?:\.\d+)?\b", "NUM"),
            ]
            self._miner = TemplateMiner(config=cfg)

    def extract(self, message: str) -> tuple[str, str]:
        """Return (template_id, template_str) for a log message body."""
        msg = (message or "").strip()
        if not msg:
            return ("E0", "")

        if self._miner is not None:
            result = self._miner.add_log_message(msg)
            cluster_id = result.get("cluster_id")
            template = result.get("template_mined") or msg
            return (f"E{cluster_id}", template)

        # Deterministic fallback when drain3 package is unavailable
        masked = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "<IP>", msg)
        masked = re.sub(r"\bblk_-?\d+\b", "<BLK>", masked)
        masked = re.sub(r"\b(?:0x)?[0-9a-fA-F]{16,}\b", "<HEX>", masked)
        masked = re.sub(r"\b\d+(?:\.\d+)?\b", "<NUM>", masked)
        digest = hashlib.md5(masked.encode("utf-8")).hexdigest()[:8]
        return (f"E_{digest}", masked)

    def resolve_template(self, template_id: Optional[str], current: Optional[str]) -> Optional[str]:
        """Return the latest merged template string for a Drain3 cluster ID."""
        if self._miner is None or not template_id or not template_id.startswith("E"):
            return current
        try:
            cid = int(template_id[1:])
        except ValueError:
            return current
        cluster = self._miner.drain.id_to_cluster.get(cid)
        return cluster.get_template() if cluster is not None else current


class BaseLogAdapter(ABC):
    """Base contract for dataset-specific and generic log line adapters."""

    name: str = "base"

    @abstractmethod
    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        """Return confidence in [0.0, 1.0] that this adapter owns the file format."""

    @abstractmethod
    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        """Parse one raw log line into canonical fields + ``body`` for templating."""


class OpenStackAdapter(BaseLogAdapter):
    """Parser for OpenStack nova-api / nova-compute / nova-scheduler logs."""

    name = "openstack"
    _PATTERN = re.compile(
        r"^(?:(?P<logrecord>(?:nova|neutron|cinder|glance|keystone)[^\s]*)\s+)?"
        r"(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+"
        r"(?P<pid>\d+)\s+"
        r"(?P<level>[A-Za-z]+)\s+"
        r"(?P<component>[a-zA-Z0-9_.\-]+)\s+"
        r"(?:\[(?P<addr>[^\]]+)\]\s+)?"
        r"(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        logrecord = m.group("logrecord")
        component = m.group("component")
        service = (
            logrecord.split(".")[0]
            if logrecord
            else (component.split(".")[0] if component else None)
        )
        body = m.group("body").strip()
        http_status, latency_ms, bytes_len = _extract_http_and_latency(
            body, allow_bare_time=True
        )
        attrs: dict[str, Any] = {"pid": int(m.group("pid"))}
        if logrecord:
            attrs["logrecord"] = logrecord
        if m.group("addr"):
            attrs["addr"] = m.group("addr").strip()
        if bytes_len is not None:
            attrs["bytes_len"] = bytes_len

        return {
            "line_id": line_id,
            "timestamp": _parse_timestamp_str(
                m.group("ts"),
                formats=("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"),
            ),
            "service": service,
            "level": normalize_level(m.group("level")),
            "http_status": http_status,
            "latency": latency_ms,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": component,
            "attributes": attrs,
            "parse_confidence": 1.0,
            "body": body,
        }


class BGLAdapter(BaseLogAdapter):
    """Parser for Blue Gene/L (BGL) supercomputer logs."""

    name = "bgl"
    _PATTERN = re.compile(
        r"^(?P<raw_label>\S+)\s+"
        r"(?P<epoch>\d{9,12})\s+"
        r"(?P<date>\d{4}\.\d{2}\.\d{2})\s+"
        r"(?P<node>\S+)\s+"
        r"(?P<ts>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+)\s+"
        r"(?P<node2>\S+)\s+"
        r"(?P<ras_type>\S+)\s+"
        r"(?P<component>\S+)\s+"
        r"(?P<level>[A-Za-z]+)\s+"
        r"(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        raw_label = m.group("raw_label")
        label = 0 if raw_label == "-" else 1
        component = m.group("component")
        ras_type = m.group("ras_type")
        body = m.group("body").strip()
        ts = _parse_timestamp_str(
            m.group("ts"), formats=("%Y-%m-%d-%H.%M.%S.%f",)
        ) or _parse_timestamp_str(m.group("epoch"))

        return {
            "line_id": line_id,
            "timestamp": ts,
            "service": component.lower(),
            "level": normalize_level(m.group("level")),
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": label,
            "host": m.group("node"),
            "component": component,
            "attributes": {"raw_label": raw_label, "ras_type": ras_type},
            "parse_confidence": 1.0,
            "body": body,
        }


class ThunderbirdAdapter(BaseLogAdapter):
    """Parser for Thunderbird supercomputer logs."""

    name = "thunderbird"
    _PATTERN = re.compile(
        r"^(?P<raw_label>\S+)\s+"
        r"(?P<epoch>\d{9,12})\s+"
        r"(?P<date>\d{4}\.\d{2}\.\d{2})\s+"
        r"(?P<user>\S+)\s+"
        r"[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+"
        r"(?P<location>\S+)\s+"
        r"(?:(?P<component>[^\s\[:]+)(?:\[(?P<pid>\d+)\])?:\s*)?"
        r"(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        raw_label = m.group("raw_label")
        component = m.group("component")
        attrs: dict[str, Any] = {
            "raw_label": raw_label,
            "location": m.group("location"),
        }
        if m.group("pid"):
            attrs["pid"] = int(m.group("pid"))

        return {
            "line_id": line_id,
            "timestamp": _parse_timestamp_str(m.group("epoch")),
            "service": component.split("(")[0] if component else None,
            "level": None,
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": 0 if raw_label == "-" else 1,
            "host": m.group("user"),
            "component": component,
            "attributes": attrs,
            "parse_confidence": 1.0,
            "body": m.group("body").strip(),
        }


class HDFSAdapter(BaseLogAdapter):
    """Parser for Hadoop Distributed File System (HDFS) logs."""

    name = "hdfs"
    _PATTERN = re.compile(
        r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+"
        r"(?P<level>[A-Z]+)\s+(?P<component>[^:]+):\s*(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        component = m.group("component").strip()
        service = component.split("$")[0]
        ts = _parse_timestamp_str(
            f"{m.group('date')} {m.group('time')}", formats=("%y%m%d %H%M%S",)
        )
        return {
            "line_id": line_id,
            "timestamp": ts,
            "service": service,
            "level": normalize_level(m.group("level")),
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": component,
            "attributes": {"pid": int(m.group("pid"))},
            "parse_confidence": 1.0,
            "body": m.group("body").strip(),
        }


class HadoopAdapter(BaseLogAdapter):
    """Parser for Hadoop MapReduce/YARN application logs."""

    name = "hadoop"
    _PATTERN = re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}[,\.]\d{3})\s+"
        r"(?P<level>[A-Z]+)\s+\[(?P<process>[^\]]+)\]\s+"
        r"(?P<component>[^:]+):\s*(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        component = m.group("component").strip()
        return {
            "line_id": line_id,
            "timestamp": _parse_timestamp_str(
                m.group("ts"), formats=("%Y-%m-%d %H:%M:%S.%f",)
            ),
            "service": component.split(".")[-1],
            "level": normalize_level(m.group("level")),
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": component,
            "attributes": {"process": m.group("process")},
            "parse_confidence": 1.0,
            "body": m.group("body").strip(),
        }


class SparkAdapter(BaseLogAdapter):
    """Parser for Apache Spark executor/driver logs."""

    name = "spark"
    _PATTERN = re.compile(
        r"^(?P<ts>\d{2}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+"
        r"(?P<level>[A-Z]+)\s+(?P<component>[^:]+):\s*(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        component = m.group("component").strip()
        return {
            "line_id": line_id,
            "timestamp": _parse_timestamp_str(
                m.group("ts"), formats=("%y/%m/%d %H:%M:%S",)
            ),
            "service": component.split(".")[0],
            "level": normalize_level(m.group("level")),
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": component,
            "attributes": {},
            "parse_confidence": 1.0,
            "body": m.group("body").strip(),
        }


class ZookeeperAdapter(BaseLogAdapter):
    """Parser for Apache ZooKeeper logs."""

    name = "zookeeper"
    _PATTERN = re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}[,\.]\d{3})\s+-\s+"
        r"(?P<level>[A-Z]+)\s+\[(?P<ctx>.+?)\]\s+-\s+(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        ctx = m.group("ctx")
        comp = ctx.split(":")[-1].split("@")[0] if ":" in ctx else ctx
        return {
            "line_id": line_id,
            "timestamp": _parse_timestamp_str(
                m.group("ts"), formats=("%Y-%m-%d %H:%M:%S.%f",)
            ),
            "service": "zookeeper",
            "level": normalize_level(m.group("level")),
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": comp,
            "attributes": {"thread_context": ctx},
            "parse_confidence": 1.0,
            "body": m.group("body").strip(),
        }


class WindowsAdapter(BaseLogAdapter):
    """Parser for Windows CBS/CSI servicing logs."""

    name = "windows"
    _PATTERN = re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}),\s+"
        r"(?P<level>[A-Za-z]+)\s+(?P<component>\S+)\s+(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        component = m.group("component")
        return {
            "line_id": line_id,
            "timestamp": _parse_timestamp_str(
                m.group("ts"), formats=("%Y-%m-%d %H:%M:%S",)
            ),
            "service": component.lower(),
            "level": normalize_level(m.group("level")),
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": component,
            "attributes": {},
            "parse_confidence": 1.0,
            "body": m.group("body").strip(),
        }


class ApacheAdapter(BaseLogAdapter):
    """Parser for Apache HTTP error logs and Common/Combined access logs."""

    name = "apache"
    _ERROR_RE = re.compile(
        r"^\[(?P<ts>[A-Za-z]{3}\s+[A-Za-z]{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+\d{4})\]\s+"
        r"\[(?P<level>[A-Za-z]+)\]\s+(?P<body>.*)$"
    )
    _ACCESS_RE = re.compile(
        r'^(?P<client_ip>\S+)\s+\S+\s+\S+\s+\[(?P<ts>[^\]]+)\]\s+'
        r'"(?P<method>[A-Z]+)\s+(?P<path>\S+)[^"]*"\s+'
        r'(?P<status>\d{3})\s+(?P<bytes>\d+|-)(?P<rest>.*)$'
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(
            1
            for ln in sample_lines
            if self._ERROR_RE.match(ln) or self._ACCESS_RE.match(ln)
        )
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m_err = self._ERROR_RE.match(line)
        if m_err:
            body = m_err.group("body").strip()
            http_status, latency_ms, _ = _extract_http_and_latency(body)
            return {
                "line_id": line_id,
                "timestamp": _parse_timestamp_str(
                    m_err.group("ts"), formats=("%a %b %d %H:%M:%S %Y",)
                ),
                "service": "apache",
                "level": normalize_level(m_err.group("level")),
                "http_status": http_status,
                "latency": latency_ms,
                "raw_msg": line,
                "label": None,
                "host": None,
                "component": "httpd",
                "attributes": {},
                "parse_confidence": 1.0,
                "body": body,
            }

        m_acc = self._ACCESS_RE.match(line)
        if m_acc:
            status = int(m_acc.group("status"))
            level = "ERROR" if status >= 500 else ("WARN" if status >= 400 else "INFO")
            _, latency_ms, _ = _extract_http_and_latency(m_acc.group("rest"))
            attrs: dict[str, Any] = {
                "client_ip": m_acc.group("client_ip"),
                "http_method": m_acc.group("method"),
                "http_path": m_acc.group("path"),
            }
            if m_acc.group("bytes") != "-":
                attrs["bytes_len"] = int(m_acc.group("bytes"))
            return {
                "line_id": line_id,
                "timestamp": _parse_timestamp_str(
                    m_acc.group("ts"), formats=("%d/%b/%Y:%H:%M:%S %z",)
                ),
                "service": "apache",
                "level": level,
                "http_status": status,
                "latency": latency_ms,
                "raw_msg": line,
                "label": None,
                "host": None,
                "component": "httpd-access",
                "attributes": attrs,
                "parse_confidence": 1.0,
                "body": f"{m_acc.group('method')} {m_acc.group('path')} status={status}",
            }

        return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)


class LinuxSyslogAdapter(BaseLogAdapter):
    """Parser for BSD syslog formats (Linux, OpenSSH, Mac)."""

    name = "syslog"
    _PATTERN = re.compile(
        r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+"
        r"(?P<host>\S+)\s+(?P<proc>[^\[:]+?)(?:\[(?P<pid>\d+)\])?(?:\s*\([^)]*\))?:\s*(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        proc = m.group("proc").strip()
        service = proc.split("(")[0]
        raw_ts = f"{m.group('month')} {int(m.group('day')):02d} {m.group('time')}"
        ts = _parse_timestamp_str(
            raw_ts, formats=("%b %d %H:%M:%S",), default_year=default_year
        )
        body = m.group("body").strip()
        lvl_match = _GENERIC_LEVEL_RE.search(body)
        attrs: dict[str, Any] = {}
        if default_year is not None or ts is None:
            attrs["raw_timestamp"] = raw_ts
        if ts is not None:
            attrs["year_inferred"] = True
        if m.group("pid"):
            attrs["pid"] = int(m.group("pid"))

        return {
            "line_id": line_id,
            "timestamp": ts,
            "service": service,
            "level": normalize_level(lvl_match.group(1)) if lvl_match else None,
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": m.group("host"),
            "component": proc,
            "attributes": attrs,
            "parse_confidence": 0.95,
            "body": body,
        }


class HealthAppAdapter(BaseLogAdapter):
    """Parser for pipe-delimited HealthApp mobile logs."""

    name = "healthapp"
    _PATTERN = re.compile(
        r"^(?P<date>\d{8})-(?P<hh>\d{1,2}):(?P<mm>\d{1,2}):(?P<ss>\d{1,2}):(?P<ms>\d{1,3})\|"
        r"(?P<component>[^|]+)\|(?P<pid>\d+)\|(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        component = m.group("component")
        ts_str = (
            f"{m.group('date')}-"
            f"{m.group('hh').zfill(2)}:{m.group('mm').zfill(2)}:{m.group('ss').zfill(2)}."
            f"{m.group('ms').zfill(3)}"
        )
        return {
            "line_id": line_id,
            "timestamp": _parse_timestamp_str(
                ts_str, formats=("%Y%m%d-%H:%M:%S.%f",)
            ),
            "service": "healthapp",
            "level": None,
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": component,
            "attributes": {"pid": int(m.group("pid"))},
            "parse_confidence": 1.0,
            "body": m.group("body").strip(),
        }


class HPCAdapter(BaseLogAdapter):
    """Parser for HPC cluster state-change logs."""

    name = "hpc"
    _PATTERN = re.compile(
        r"^(?P<log_id>\d+)\s+(?P<node>\S+)\s+(?P<component>\S+)\s+"
        r"(?P<state>\S+)\s+(?P<epoch>\d{9,12})\s+(?P<flag>-?\d+)\s+(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        state = m.group("state")
        level = "WARN" if "unavailable" in state.lower() or "fail" in state.lower() else None
        return {
            "line_id": line_id,
            "timestamp": _parse_timestamp_str(m.group("epoch")),
            "service": m.group("component"),
            "level": level,
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": m.group("node"),
            "component": m.group("component"),
            "attributes": {
                "log_id": int(m.group("log_id")),
                "state": state,
                "flag": int(m.group("flag")),
            },
            "parse_confidence": 1.0,
            "body": m.group("body").strip(),
        }


class AndroidAdapter(BaseLogAdapter):
    """Parser for Android logcat logs."""

    name = "android"
    _PATTERN = re.compile(
        r"^(?P<date>\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2}\.\d{3})\s+"
        r"(?P<pid>\d+)\s+(?P<tid>\d+)\s+(?P<level>[VDIWEFA])\s+(?P<component>[^:]+):\s*(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        raw_ts = f"{m.group('date')} {m.group('time')}"
        ts = _parse_timestamp_str(
            raw_ts, formats=("%m-%d %H:%M:%S.%f",), default_year=default_year
        )
        attrs: dict[str, Any] = {
            "pid": int(m.group("pid")),
            "tid": int(m.group("tid")),
            "raw_timestamp": raw_ts,
        }
        if ts is not None:
            attrs["year_inferred"] = True

        component = m.group("component").strip()
        return {
            "line_id": line_id,
            "timestamp": ts,
            "service": component,
            "level": normalize_level(m.group("level")),
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": component,
            "attributes": attrs,
            "parse_confidence": 0.95,
            "body": m.group("body").strip(),
        }


class ProxifierAdapter(BaseLogAdapter):
    """Parser for Proxifier client connection logs."""

    name = "proxifier"
    _PATTERN = re.compile(
        r"^\[(?P<date>\d{2}\.\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2})\]\s+"
        r"(?P<program>.+?)\s+-\s+(?P<body>.*)$"
    )

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        if not sample_lines:
            return 0.0
        hits = sum(1 for ln in sample_lines if self._PATTERN.match(ln))
        return hits / len(sample_lines)

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        m = self._PATTERN.match(line)
        if not m:
            return GenericFallbackAdapter().parse_line(line, line_id, default_year=default_year)

        raw_ts = f"{m.group('date')} {m.group('time')}"
        ts = _parse_timestamp_str(
            raw_ts, formats=("%m.%d %H:%M:%S",), default_year=default_year
        )
        attrs: dict[str, Any] = {"raw_timestamp": raw_ts}
        if ts is not None:
            attrs["year_inferred"] = True
        program = m.group("program")
        return {
            "line_id": line_id,
            "timestamp": ts,
            "service": program,
            "level": None,
            "http_status": None,
            "latency": None,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": program,
            "attributes": attrs,
            "parse_confidence": 0.95,
            "body": m.group("body").strip(),
        }


class GenericFallbackAdapter(BaseLogAdapter):
    """Fallback parser for unknown text log formats."""

    name = "generic"

    def match_score(self, sample_lines: list[str], source_path: Path) -> float:
        return 0.1

    def parse_line(
        self, line: str, line_id: int, *, default_year: Optional[int] = None
    ) -> dict[str, Any]:
        ts: Optional[datetime] = None
        for pat in _GENERIC_TS_PATTERNS:
            tm = pat.search(line)
            if tm:
                ts = _parse_timestamp_str(tm.group(0), default_year=default_year)
                if ts is not None:
                    break

        lvl_match = _GENERIC_LEVEL_RE.search(line)
        http_status, latency_ms, bytes_len = _extract_http_and_latency(line)
        attrs: dict[str, Any] = {}
        if bytes_len is not None:
            attrs["bytes_len"] = bytes_len

        confidence = 0.35
        if ts is not None:
            confidence += 0.25
        if lvl_match is not None:
            confidence += 0.15

        return {
            "line_id": line_id,
            "timestamp": ts,
            "service": None,
            "level": normalize_level(lvl_match.group(1)) if lvl_match else None,
            "http_status": http_status,
            "latency": latency_ms,
            "raw_msg": line,
            "label": None,
            "host": None,
            "component": None,
            "attributes": attrs,
            "parse_confidence": round(confidence, 2),
            "body": line.strip(),
        }


PARSER_REGISTRY: list[BaseLogAdapter] = [
    OpenStackAdapter(),
    BGLAdapter(),
    ThunderbirdAdapter(),
    HDFSAdapter(),
    HadoopAdapter(),
    SparkAdapter(),
    ZookeeperAdapter(),
    WindowsAdapter(),
    ApacheAdapter(),
    HealthAppAdapter(),
    HPCAdapter(),
    AndroidAdapter(),
    ProxifierAdapter(),
    LinuxSyslogAdapter(),
    GenericFallbackAdapter(),
]


def register_adapter(adapter: BaseLogAdapter, *, prepend: bool = True) -> None:
    """Register a custom log adapter ahead of the generic fallback."""
    if prepend:
        PARSER_REGISTRY.insert(0, adapter)
    else:
        PARSER_REGISTRY.insert(max(len(PARSER_REGISTRY) - 1, 0), adapter)


def detect_format(
    input_file: str | Path, sample_size: int = 25
) -> tuple[str, BaseLogAdapter]:
    """Inspect a log file header and select the highest-confidence adapter."""
    path = Path(input_file)
    suffix = path.suffix.lower()
    if suffix in {".json", ".jsonl", ".ndjson"}:
        return ("json", GenericFallbackAdapter())
    if suffix == ".csv":
        return ("csv", GenericFallbackAdapter())

    sample_lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            stripped = raw.rstrip("\r\n")
            if stripped.strip():
                sample_lines.append(stripped)
            if len(sample_lines) >= sample_size:
                break

    if sample_lines and all(ln.lstrip().startswith("{") for ln in sample_lines[:5]):
        return ("json", GenericFallbackAdapter())

    best_adapter: BaseLogAdapter = GenericFallbackAdapter()
    best_score = 0.0
    for adapter in PARSER_REGISTRY:
        if isinstance(adapter, GenericFallbackAdapter):
            continue
        score = adapter.match_score(sample_lines, path)
        if score > best_score:
            best_score = score
            best_adapter = adapter

    if best_score < 0.5:
        return ("generic", GenericFallbackAdapter())
    return (best_adapter.name, best_adapter)


def _infer_dataset_id(path: Path, adapter_name: str) -> str:
    stem = path.stem.split("_")[0]
    return stem or adapter_name


def _clean_optional_str(val: Any) -> Optional[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    text = str(val).strip()
    return text if text else None


def _coerce_http_status(val: Any) -> Optional[int]:
    if val is None or val == "" or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        code = int(float(val))
    except (ValueError, TypeError):
        return None
    return code if 100 <= code <= 599 else None


def _coerce_latency_ms(val: Any) -> Optional[float]:
    if val is None or val == "" or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, str):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds)?\s*", val, re.IGNORECASE)
        if not m:
            return None
        num = float(m.group(1))
        unit = (m.group(2) or "ms").lower()
        return num * 1000.0 if unit in {"s", "sec", "seconds"} else num
    try:
        num = float(val)
    except (ValueError, TypeError):
        return None
    return num if pd.notna(num) and num >= 0.0 else None


def _normalize_structured_record(
    record: dict[str, Any],
    *,
    line_id: int,
    dataset_id: str,
    source_file: str,
    extractor: _TemplateExtractor,
    default_year: Optional[int] = None,
) -> dict[str, Any]:
    """Normalize a JSON/CSV dict row (already-canonical or LogHub CSV) into schema."""
    lower_map = {str(k).lower(): v for k, v in record.items()}
    raw_msg = str(
        lower_map.get("raw_msg")
        or lower_map.get("content")
        or lower_map.get("message")
        or json.dumps(record, ensure_ascii=False)
    )
    body = str(lower_map.get("content") or lower_map.get("message") or raw_msg)

    raw_ts = lower_map.get("timestamp")
    if not raw_ts and lower_map.get("date") and lower_map.get("time"):
        raw_ts = f"{lower_map['date']} {lower_map['time']}"
    elif not raw_ts and lower_map.get("time"):
        raw_ts = lower_map.get("time")

    ts = _parse_timestamp_str(
        str(raw_ts) if raw_ts is not None else None, default_year=default_year
    )
    level = normalize_level(_clean_optional_str(lower_map.get("level")))

    raw_label = lower_map.get("label")
    label: Optional[int]
    if raw_label in (None, "", "null", "None") or (isinstance(raw_label, float) and pd.isna(raw_label)):
        label = None
    elif str(raw_label).strip() in {"-", "0"}:
        label = 0
    elif str(raw_label).strip() == "1":
        label = 1
    else:
        label = 1

    http_status = _coerce_http_status(lower_map.get("http_status"))
    latency = _coerce_latency_ms(lower_map.get("latency"))
    if http_status is None or latency is None:
        ext_status, ext_lat, _ = _extract_http_and_latency(
            raw_msg,
            allow_bare_time="nova" in raw_msg.lower() or "openstack" in dataset_id.lower(),
        )
        if http_status is None:
            http_status = ext_status
        if latency is None:
            latency = ext_lat

    template_id = _clean_optional_str(lower_map.get("template_id") or lower_map.get("eventid"))
    template = _clean_optional_str(lower_map.get("template") or lower_map.get("eventtemplate"))
    if not template_id or not template:
        gen_id, gen_tpl = extractor.extract(body)
        template_id = template_id or gen_id
        template = template or gen_tpl

    logrecord = _clean_optional_str(lower_map.get("logrecord"))
    component = _clean_optional_str(lower_map.get("component"))
    service = _clean_optional_str(lower_map.get("service") or lower_map.get("program"))
    if not service and logrecord:
        service = logrecord.split(".")[0]
    elif not service and component:
        service = component.split("$")[0]

    known_keys = {
        "line_id",
        "lineid",
        "timestamp",
        "date",
        "time",
        "service",
        "level",
        "template_id",
        "eventid",
        "template",
        "eventtemplate",
        "http_status",
        "latency",
        "raw_msg",
        "content",
        "message",
        "label",
        "dataset_id",
        "source_file",
        "host",
        "node",
        "component",
        "attributes",
        "parse_confidence",
    }
    attrs = dict(lower_map.get("attributes") or {}) if isinstance(lower_map.get("attributes"), dict) else {}
    for k, v in record.items():
        if str(k).lower() not in known_keys and v not in (None, ""):
            attrs[k] = v

    raw_conf = lower_map.get("parse_confidence")
    try:
        parse_conf = float(raw_conf) if raw_conf not in (None, "") else 1.0
    except (ValueError, TypeError):
        parse_conf = 1.0
    parse_conf = min(max(parse_conf, 0.0), 1.0)

    return {
        "line_id": int(lower_map.get("line_id") or lower_map.get("lineid") or line_id),
        "timestamp": ts,
        "service": service,
        "level": level,
        "template_id": template_id,
        "template": template,
        "http_status": http_status,
        "latency": latency,
        "raw_msg": raw_msg,
        "label": label,
        "dataset_id": _clean_optional_str(lower_map.get("dataset_id")) or dataset_id,
        "source_file": _clean_optional_str(lower_map.get("source_file")) or source_file,
        "host": _clean_optional_str(lower_map.get("host") or lower_map.get("node")),
        "component": component,
        "attributes": attrs,
        "parse_confidence": parse_conf,
    }


def _records_to_canonical_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert parsed record dicts to a DataFrame enforcing CANONICAL_PANDAS_DTYPES."""
    if not records:
        return empty_canonical_dataframe()

    df = pd.DataFrame.from_records(records, columns=list(CANONICAL_COLUMNS))
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    ).astype(CANONICAL_PANDAS_DTYPES["timestamp"])
    for col, dtype in CANONICAL_PANDAS_DTYPES.items():
        if col == "timestamp":
            continue
        if dtype == "object":
            df[col] = df[col].apply(lambda x: x if isinstance(x, dict) else {})
        else:
            df[col] = df[col].astype(dtype)
    return df


def iter_parse_logs(
    input_file: str | Path,
    dataset_id: Optional[str] = None,
    *,
    chunk_size: int = 5000,
    use_drain3: bool = True,
    default_year: Optional[int] = None,
    infer_missing_year: bool = True,
    max_lines: Optional[int] = None,
) -> Iterator[pd.DataFrame]:
    """Stream-parse a log, JSON, or CSV file in canonical DataFrame chunks."""
    path = Path(input_file)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")

    format_name, adapter = detect_format(path)
    resolved_dataset_id = dataset_id or _infer_dataset_id(path, format_name)
    source_file = path.name
    extractor = _TemplateExtractor(use_drain3=use_drain3)

    resolved_year = default_year
    if resolved_year is None and infer_missing_year and format_name not in {"json", "csv"}:
        sample_head: list[str] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                if raw.strip():
                    sample_head.append(raw.rstrip("\r\n"))
                if len(sample_head) >= 200:
                    break
        resolved_year = _infer_year_from_lines(sample_head)

    if format_name == "json":
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return
        if text.startswith("["):
            items = json.loads(text)
            if max_lines is not None:
                items = items[:max_lines]
            for start in range(0, len(items), chunk_size):
                batch = [
                    _normalize_structured_record(
                        item,
                        line_id=idx + 1,
                        dataset_id=resolved_dataset_id,
                        source_file=source_file,
                        extractor=extractor,
                        default_year=default_year,
                    )
                    for idx, item in enumerate(items[start : start + chunk_size], start=start)
                ]
                yield _records_to_canonical_df(batch)
            return

        # JSONL / NDJSON streaming
        batch: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, raw in enumerate(fh, start=1):
                if max_lines is not None and idx > max_lines:
                    break
                stripped = raw.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                batch.append(
                    _normalize_structured_record(
                        item,
                        line_id=idx,
                        dataset_id=resolved_dataset_id,
                        source_file=source_file,
                        extractor=extractor,
                        default_year=default_year,
                    )
                )
                if len(batch) >= chunk_size:
                    yield _records_to_canonical_df(batch)
                    batch = []
        if batch:
            yield _records_to_canonical_df(batch)
        return

    if format_name == "csv":
        batch = []
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                if max_lines is not None and idx > max_lines:
                    break
                batch.append(
                    _normalize_structured_record(
                        row,
                        line_id=idx,
                        dataset_id=resolved_dataset_id,
                        source_file=source_file,
                        extractor=extractor,
                        default_year=default_year,
                    )
                )
                if len(batch) >= chunk_size:
                    yield _records_to_canonical_df(batch)
                    batch = []
        if batch:
            yield _records_to_canonical_df(batch)
        return

    # Plain-text log streaming
    batch = []
    current_year = resolved_year
    prev_month: Optional[int] = None
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, raw in enumerate(fh, start=1):
            if max_lines is not None and idx > max_lines:
                break
            line = raw.rstrip("\r\n")
            if not line.strip():
                continue
            parsed = adapter.parse_line(line, idx, default_year=current_year)
            ts_val = parsed.get("timestamp")
            if (
                ts_val is not None
                and current_year is not None
                and parsed.get("attributes", {}).get("year_inferred")
            ):
                if prev_month is not None and (prev_month - ts_val.month) >= 6:
                    current_year += 1
                    parsed = adapter.parse_line(line, idx, default_year=current_year)
                    ts_val = parsed.get("timestamp")
                if ts_val is not None:
                    prev_month = ts_val.month
            body = parsed.pop("body", line)
            template_id, template = extractor.extract(body)
            parsed["template_id"] = template_id
            parsed["template"] = template
            parsed["dataset_id"] = resolved_dataset_id
            parsed["source_file"] = source_file
            batch.append(parsed)
            if len(batch) >= chunk_size:
                for row in batch:
                    row["template"] = extractor.resolve_template(row["template_id"], row["template"])
                yield _records_to_canonical_df(batch)
                batch = []

    if batch:
        for row in batch:
            row["template"] = extractor.resolve_template(row["template_id"], row["template"])
        yield _records_to_canonical_df(batch)


def parse_logs(
    input_file: str | Path,
    dataset_id: Optional[str] = None,
    *,
    chunk_size: int = 5000,
    use_drain3: bool = True,
    default_year: Optional[int] = None,
    infer_missing_year: bool = True,
    max_lines: Optional[int] = None,
) -> pd.DataFrame:
    """Return a pandas DataFrame with the canonical log schema."""
    chunks = list(
        iter_parse_logs(
            input_file,
            dataset_id=dataset_id,
            chunk_size=chunk_size,
            use_drain3=use_drain3,
            default_year=default_year,
            infer_missing_year=infer_missing_year,
            max_lines=max_lines,
        )
    )
    if not chunks:
        return empty_canonical_dataframe()
    if len(chunks) == 1:
        return chunks[0]
    return pd.concat(chunks, ignore_index=True)


def _prepare_parquet_frame(df: pd.DataFrame) -> pd.DataFrame:
    """JSON-encode ``attributes`` dicts so PyArrow writes a stable string column."""
    out_df = df.copy()
    if "attributes" in out_df.columns:
        out_df["attributes"] = out_df["attributes"].apply(
            lambda x: json.dumps(x, ensure_ascii=False)
            if isinstance(x, dict)
            else (x if isinstance(x, str) else "{}")
        ).astype("string")
    return out_df


def parse_logs_to_parquet(
    input_file: str | Path,
    output_path: str | Path,
    dataset_id: Optional[str] = None,
    *,
    chunk_size: int = 5000,
    use_drain3: bool = True,
    default_year: Optional[int] = None,
    infer_missing_year: bool = True,
    max_lines: Optional[int] = None,
) -> dict[str, Any]:
    """Stream-parse a log file directly to Parquet in ``O(chunk_size)`` memory."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer: Optional[pq.ParquetWriter] = None
    total_rows = 0
    resolved_ds = dataset_id
    services: set[str] = set()
    min_ts: Optional[pd.Timestamp] = None
    max_ts: Optional[pd.Timestamp] = None

    try:
        for chunk in iter_parse_logs(
            input_file,
            dataset_id=dataset_id,
            chunk_size=chunk_size,
            use_drain3=use_drain3,
            default_year=default_year,
            infer_missing_year=infer_missing_year,
            max_lines=max_lines,
        ):
            if chunk.empty:
                continue
            if resolved_ds is None and not chunk["dataset_id"].dropna().empty:
                resolved_ds = str(chunk["dataset_id"].dropna().iloc[0])
            services.update(str(s) for s in chunk["service"].dropna().unique())
            valid_ts = chunk["timestamp"].dropna()
            if not valid_ts.empty:
                c_min, c_max = valid_ts.min(), valid_ts.max()
                min_ts = c_min if min_ts is None or c_min < min_ts else min_ts
                max_ts = c_max if max_ts is None or c_max > max_ts else max_ts

            pq_chunk = _prepare_parquet_frame(chunk)
            table = pa.Table.from_pandas(pq_chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
            writer.write_table(table)
            total_rows += len(chunk)
    finally:
        if writer is not None:
            writer.close()

    if total_rows == 0:
        save_canonical_parquet(empty_canonical_dataframe(), out_path)

    return {
        "dataset_id": resolved_ds or Path(input_file).stem.split("_")[0],
        "output_path": str(out_path),
        "row_count": total_rows,
        "services": sorted(services),
        "min_timestamp": min_ts.isoformat() if min_ts is not None else None,
        "max_timestamp": max_ts.isoformat() if max_ts is not None else None,
    }


def save_canonical_parquet(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Persist canonical logs DataFrame to Parquet safely (JSON-encoding attributes)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out_df = _prepare_parquet_frame(df)
    out_df.to_parquet(path, index=False)
    return path


def load_canonical_parquet(input_path: str | Path) -> pd.DataFrame:
    """Load canonical logs from Parquet and restore dict attributes and canonical dtypes."""
    df = pd.read_parquet(input_path)
    if df.empty:
        return empty_canonical_dataframe()
    if "attributes" in df.columns:
        df["attributes"] = df["attributes"].apply(
            lambda x: json.loads(x) if isinstance(x, str) and x else ({} if pd.isna(x) else x)
        )
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], utc=True, errors="coerce"
        ).astype(CANONICAL_PANDAS_DTYPES["timestamp"])
    for col, dtype in CANONICAL_PANDAS_DTYPES.items():
        if col in {"timestamp", "attributes"} or col not in df.columns:
            continue
        df[col] = df[col].astype(dtype)
    return df[list(CANONICAL_COLUMNS)]
