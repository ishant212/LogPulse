"""Day 2 event correlation and context enrichment agent for LogPulse.

Enriches anomaly records with service context, clusters them in time per
dataset, and builds an evidence graph plus a unified event timeline. A
correlation is a hypothesis from timing and the configured dependency map,
not proof of causation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from core import config as cfg

_SEVERITY_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
_FALLBACK_CONTEXT = {"environment": "production", "version": "unknown", "tier": "compute", "depends_on": []}


class _Topology:
    """Service context and dependency lookups backed by service_dependencies.json."""

    def __init__(self, dependencies_path: str | Path, aliases_path: str | Path) -> None:
        data = _read_json(dependencies_path)
        self.services: dict[str, dict[str, Any]] = data.get("services", {})
        self.default: dict[str, Any] = {**_FALLBACK_CONTEXT, **data.get("default", {})}
        self.name_map: dict[str, str] = data.get("name_map", {})
        aliases = _read_json(aliases_path)
        self.aliases: dict[str, str] = aliases.get("services", aliases)

    def key(self, service: str) -> str:
        return self.name_map.get(service, service)

    def context(self, service: str) -> dict[str, Any]:
        key = self.key(service)
        meta = {**self.default, **self.services.get(key, {})}
        return {
            "environment": meta["environment"],
            "version": meta["version"],
            "tier": meta["tier"],
            "depends_on": list(meta["depends_on"]),
            "dependents": sorted(
                name for name, other in self.services.items() if key in other.get("depends_on", [])
            ),
            "bosch_alias": self.aliases.get(service, self.aliases.get(key, service)),
        }

    def distance(self, upstream: str, downstream: str) -> Optional[int]:
        """Number of dependency hops from ``upstream`` to ``downstream``, or None."""
        source, target = self.key(upstream), self.key(downstream)
        if source == target:
            return None
        frontier, seen, hops = [target], {target}, 0
        while frontier:
            hops += 1
            parents = {p for s in frontier for p in self.services.get(s, {}).get("depends_on", [])}
            if source in parents:
                return hops
            frontier = list(parents - seen)
            seen |= parents
        return None


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _max_severity(events: list[dict[str, Any]]) -> str:
    return max((e["severity"] for e in events), key=lambda s: _SEVERITY_RANK.get(s, 0))


def _normalize_events(anomalies: Sequence[dict[str, Any]], topology: _Topology) -> list[dict[str, Any]]:
    events = []
    for index, record in enumerate(anomalies):
        ts = pd.to_datetime(record.get("timestamp"), utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        service = str(record.get("service") or "unknown")
        events.append(
            {
                "incident_id": str(record.get("incident_id") or record.get("anomaly_id") or f"event_{index}"),
                "dataset_id": str(record.get("dataset_id") or "unknown"),
                "service": service,
                "timestamp": ts,
                "severity": str(record.get("severity_tag") or "LOW").upper(),
                "anomaly_score": float(record.get("anomaly_score") or 0.0),
                "detection_type": record.get("detection_type"),
                "trigger_reason": str(record.get("trigger_reason") or ""),
                "evidence_line_ids": [
                    e["line_id"] for e in record.get("evidence_logs") or [] if e.get("line_id") is not None
                ],
                "group_id": None,
                **topology.context(service),
            }
        )
    return sorted(events, key=lambda e: (e["dataset_id"], e["timestamp"], e["service"], e["incident_id"]))


def _cluster(events: list[dict[str, Any]], window: pd.Timedelta) -> list[list[dict[str, Any]]]:
    """Group events of one dataset that start within ``window`` of the group's first event.

    Anchoring on the first event (not chaining gap to gap) keeps a steady
    trickle of anomalies from merging into one unbounded group.
    """
    clusters: list[list[dict[str, Any]]] = []
    for event in events:
        head = clusters[-1][0] if clusters else None
        if head and head["dataset_id"] == event["dataset_id"] and event["timestamp"] - head["timestamp"] <= window:
            clusters[-1].append(event)
        else:
            clusters.append([event])
    return clusters


def _score_pair(
    first: dict[str, Any], second: dict[str, Any], topology: _Topology, window_s: float
) -> dict[str, Any]:
    """Score two events, where ``first`` is not later than ``second``.

    Base 0.2, up to 0.3 for closeness in time, 0.35 for a direct dependency
    (0.2 for an indirect one) and 0.15 when the upstream service moved first.
    Capped at 0.95: timing and topology never prove causation.
    """
    gap = (second["timestamp"] - first["timestamp"]).total_seconds()
    closeness = max(0.0, 1.0 - gap / window_s) if window_s > 0 else 1.0
    confidence = 0.2 + 0.3 * closeness
    source, target, lag, relation = first, second, gap, "temporal"

    hops = topology.distance(first["service"], second["service"])
    if hops is not None:
        relation = "causal_dependency"
        confidence += 0.15
    else:
        hops = topology.distance(second["service"], first["service"])
        if hops is not None:
            # The dependency points from the later event to the earlier one.
            source, target = second, first
            relation = "causal_dependency" if gap == 0 else "dependency_out_of_order"
            lag = -gap
            if gap == 0:
                confidence += 0.15
    if hops is not None:
        confidence += 0.35 if hops == 1 else 0.2

    return {
        "source": source,
        "target": target,
        "relation": relation,
        "lag_seconds": lag + 0.0,
        "confidence": round(min(confidence, 0.95), 3),
    }


def _root_service(members: list[dict[str, Any]], topology: _Topology) -> str:
    """Earliest anomalous service not explained by an upstream service that moved first."""
    onset: dict[str, pd.Timestamp] = {}
    for event in members:
        onset.setdefault(event["service"], event["timestamp"])
    candidates = [
        s
        for s in onset
        if not any(topology.distance(other, s) is not None and onset[other] <= onset[s] for other in onset)
    ] or list(onset)
    return min(
        candidates,
        key=lambda s: (onset[s], -sum(topology.distance(s, o) is not None for o in onset), s),
    )


def _metric_transitions(
    features: Optional[pd.DataFrame],
    events: list[dict[str, Any]],
    window: pd.Timedelta,
) -> list[dict[str, Any]]:
    """Sharp changes between consecutive windows of a service, close to any anomaly."""
    required = {"dataset_id", "service", "window_start"}
    if features is None or features.empty or not events or not required <= set(features.columns):
        return []

    frame = features.copy()
    frame["window_start"] = pd.to_datetime(frame["window_start"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["window_start"]).sort_values("window_start")
    transitions = []

    for (dataset_id, service), group in frame.groupby(["dataset_id", "service"], sort=True):
        anomaly_times = [e["timestamp"] for e in events if e["dataset_id"] == str(dataset_id)]
        if not anomaly_times:
            continue
        previous = None
        for row in group.to_dict("records"):
            before, previous = previous, row
            if before is None or row["window_start"] - before["window_start"] > window:
                continue
            if not any(abs(row["window_start"] - t) <= window for t in anomaly_times):
                continue
            for metric, is_sharp in (
                ("error_rate", lambda a, b: b - a >= 0.5),
                ("warning_count", lambda a, b: b >= 3 and b >= 3 * a),
                ("log_volume", lambda a, b: b >= 10 and b >= 3 * a),
                ("avg_latency", lambda a, b: a > 0 and b >= 2 * a),
            ):
                old, new = before.get(metric), row.get(metric)
                if pd.isna(old) or pd.isna(new) or not is_sharp(float(old), float(new)):
                    continue
                transitions.append(
                    {
                        "timestamp": row["window_start"],
                        "event_type": "metric_transition",
                        "dataset_id": str(dataset_id),
                        "service": str(service),
                        "metric": metric,
                        "previous_value": round(float(old), 4),
                        "value": round(float(new), 4),
                        "description": f"{metric} rose from {float(old):g} to {float(new):g}",
                    }
                )
    return transitions


def run_correlation(
    anomalies: Sequence[dict[str, Any]] | dict[str, Any],
    window_features_df: Optional[pd.DataFrame] = None,
    *,
    dependencies_path: str | Path = cfg.DEPENDENCIES_PATH,
    window_minutes: float = 10,
    output_path: Optional[str | Path] = cfg.CORRELATIONS_PATH,
) -> dict[str, Any]:
    """Correlate anomalies into groups, an evidence graph and a timeline.

    Pass ``output_path=None`` to skip writing the JSON file.
    """
    if isinstance(anomalies, dict):
        anomalies = anomalies.get("anomalies") or []
    topology = _Topology(dependencies_path, cfg.ALIASES_PATH)
    window = pd.Timedelta(minutes=window_minutes)
    events = _normalize_events(anomalies, topology)

    # A service name can exist in several datasets; qualify node ids only then.
    datasets_by_service: dict[str, set[str]] = {}
    for event in events:
        datasets_by_service.setdefault(event["service"], set()).add(event["dataset_id"])

    def node_id(event: dict[str, Any]) -> str:
        if len(datasets_by_service[event["service"]]) > 1:
            return f"{event['dataset_id']}:{event['service']}"
        return event["service"]

    groups: list[dict[str, Any]] = []
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    statuses: dict[str, str] = {}

    for members in _cluster(events, window):
        if len(members) < 2:
            continue
        group_id = f"GRP-{len(groups) + 1:04d}"
        for event in members:
            event["group_id"] = group_id

        services = list(dict.fromkeys(e["service"] for e in members))
        root = _root_service(members, topology)
        pairs = [_score_pair(a, b, topology, window.total_seconds()) for a, b in combinations(members, 2)]
        cross = [p for p in pairs if p["source"]["service"] != p["target"]["service"]]

        for pair in cross:
            source, target = node_id(pair["source"]), node_id(pair["target"])
            # Temporal links have no direction, so A-B and B-A are one edge.
            if pair["relation"] == "temporal" and (target, source, "temporal") in edges:
                source, target = target, source
                pair["lag_seconds"] = 0.0 - pair["lag_seconds"]
            edge = edges.setdefault(
                (source, target, pair["relation"]),
                {
                    "source": source,
                    "target": target,
                    "relation": pair["relation"],
                    "confidence": -1.0,
                    "lag_seconds": 0.0,
                    "evidence_count": 0,
                    "dataset_id": members[0]["dataset_id"],
                },
            )
            edge["evidence_count"] += 1
            if pair["confidence"] > edge["confidence"]:
                edge["confidence"], edge["lag_seconds"] = pair["confidence"], pair["lag_seconds"]

        if cross:
            for event in members:
                if event["service"] == root:
                    statuses[node_id(event)] = "root_cause"
                elif statuses.get(node_id(event)) != "root_cause":
                    statuses[node_id(event)] = "affected"

        scored = cross or pairs
        onsets = {s: next(e["timestamp"] for e in members if e["service"] == s) for s in services}
        lag = max((onsets[s] - onsets[root]).total_seconds() for s in services)
        severity = _max_severity(members)
        if len(services) > 1:
            summary = (
                f"{len(members)} anomalies across {', '.join(services)} within "
                f"{(members[-1]['timestamp'] - members[0]['timestamp']).total_seconds():.0f}s; "
                f"likely origin: {root}."
            )
        else:
            summary = f"{len(members)} repeated anomalies on {root} (no cross-service link)."
        groups.append(
            {
                "group_id": group_id,
                "dataset_id": members[0]["dataset_id"],
                "scope": "cross_service" if len(services) > 1 else "single_service",
                "root_service": root,
                "affected_services": services,
                "incident_ids": [e["incident_id"] for e in members],
                "start_time": members[0]["timestamp"].isoformat(),
                "end_time": members[-1]["timestamp"].isoformat(),
                "severity": severity,
                "lag_seconds": lag,
                "correlation_confidence": round(sum(p["confidence"] for p in scored) / len(scored), 3),
                "summary": summary,
            }
        )

    by_node: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        by_node.setdefault(node_id(event), []).append(event)
    nodes = [
        {
            "id": key,
            "label": members[0]["service"],
            "dataset_id": members[0]["dataset_id"],
            "bosch_alias": members[0]["bosch_alias"],
            "environment": members[0]["environment"],
            "version": members[0]["version"],
            "tier": members[0]["tier"],
            "anomaly_count": len(members),
            "max_severity": _max_severity(members),
            "status": statuses.get(key, "anomalous"),
        }
        for key, members in sorted(by_node.items())
    ]

    timeline = [
        {
            "timestamp": e["timestamp"],
            "event_type": "anomaly",
            "dataset_id": e["dataset_id"],
            "service": e["service"],
            "incident_id": e["incident_id"],
            "group_id": e["group_id"],
            "severity": e["severity"],
            "description": e["trigger_reason"],
        }
        for e in events
    ] + _metric_transitions(window_features_df, events, window)
    timeline.sort(key=lambda item: (item["timestamp"], item["dataset_id"], item["service"]))
    for item in timeline:
        item["timestamp"] = item["timestamp"].isoformat()
    for event in events:
        event["timestamp"] = event["timestamp"].isoformat()

    result = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_minutes": window_minutes,
        "summary": {
            "total_events": len(events),
            "skipped_events": len(anomalies) - len(events),
            "correlated_groups": len(groups),
            "cross_service_groups": sum(g["scope"] == "cross_service" for g in groups),
        },
        "enriched_events": events,
        "nodes": nodes,
        "edges": sorted(edges.values(), key=lambda e: (-e["confidence"], e["source"], e["target"])),
        "correlated_groups": groups,
        "timeline": timeline,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LogPulse event correlation and enrichment agent")
    parser.add_argument("--anomalies", default=str(cfg.ANOMALIES_PATH), help="anomalies.json path.")
    parser.add_argument("--features", default=str(cfg.WINDOW_FEATURES_PATH), help="window_features.parquet path.")
    parser.add_argument("--output", default=str(cfg.CORRELATIONS_PATH), help="Output JSON path.")
    parser.add_argument("--window-minutes", type=float, default=10, help="Correlation window.")
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.anomalies).read_text(encoding="utf-8"))
    features = pd.read_parquet(args.features) if Path(args.features).exists() else None
    summary = run_correlation(
        payload, features, window_minutes=args.window_minutes, output_path=args.output
    )["summary"]
    print(
        f"Correlation complete: events={summary['total_events']}, groups={summary['correlated_groups']} "
        f"(cross-service={summary['cross_service_groups']}) -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
