"""LangGraph orchestrator: decides which pipeline agent runs, in what order.

parser -> feature engine -> anomaly detector -> novelty -> (triage) -> correlation -> prediction

The routing is rule-based (no language model chooses the steps). Run
``python -m agents.orchestrator`` to regenerate docs/architecture.md from the
compiled graphs, so the diagram always matches the code.
"""

from __future__ import annotations

import functools
import logging
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

import agents.anomaly_agent as anomaly_module
from agents.advisor_agent import build_advisor_graph
from agents.correlation_agent import run_correlation
from agents.feature_engine import build_model_ready_dataset, run_feature_engineering
from agents.novelty_consensus import evaluate_ensemble_consensus
from agents.parser import parse_logs, save_canonical_parquet
from agents.prediction_agent import run_prediction
from agents.triage_agent import build_triage_graph, run_triage_agent
from core import agent_trace
from core import config as cfg
from core.schema import empty_canonical_dataframe
from core.validators import (
    validate_anomalies,
    validate_baseline_summary,
    validate_canonical_logs,
    validate_window_features,
)

logger = logging.getLogger(__name__)


class PipelineState(TypedDict, total=False):
    # inputs
    paths: list[Path]
    dataset_id: Optional[str]
    window_size: str
    out_dir: Path
    settings: dict[str, Any]
    detector_fn: Optional[Callable]
    enable_triage: bool
    triage_options: dict[str, Any]
    # produced by agents
    clean_logs: pd.DataFrame
    window_features: pd.DataFrame
    baseline_summary: dict[str, Any]
    anomaly_report: Optional[dict[str, Any]]
    anomalies: list[dict[str, Any]]
    triage_summary: dict[str, Any]
    correlations: dict[str, Any]
    predictions: Optional[dict[str, Any]]
    validation_errors: list[str]


def _errors(state: PipelineState, *checks: Any) -> list[str]:
    return state.get("validation_errors", []) + [e for c in checks if not c.valid for e in c.errors]


def parser(state: PipelineState) -> dict[str, Any]:
    settings = state["settings"]
    frames = [
        parse_logs(
            path,
            dataset_id=state.get("dataset_id"),
            chunk_size=int(settings["chunk_size"]),
            use_drain3=bool(settings["use_drain3"]),
            infer_missing_year=bool(settings["infer_missing_year"]),
        )
        for path in state["paths"]
    ]
    logs = pd.concat(frames, ignore_index=True) if frames else empty_canonical_dataframe()
    check = validate_canonical_logs(logs, strict_dtypes=True)
    save_canonical_parquet(logs, state["out_dir"] / "clean_logs.parquet")
    return {"clean_logs": logs, "validation_errors": _errors(state, check)}


def feature_engine(state: PipelineState) -> dict[str, Any]:
    out = state["out_dir"]
    features, summary = run_feature_engineering(
        state["clean_logs"],
        window_size=state["window_size"],
        parquet_path=out / "window_features.parquet",
        summary_path=out / "baseline_summary.json",
    )
    errors = _errors(state, validate_window_features(features), validate_baseline_summary(summary))
    build_model_ready_dataset(
        features,
        parquet_path=out / "model_ready_features.parquet",
        summary_path=out / "model_feature_summary.json",
    )
    return {"window_features": features, "baseline_summary": summary, "validation_errors": errors}


def anomaly_detector(state: PipelineState) -> dict[str, Any]:
    features, logs = state["window_features"], state["clean_logs"]
    detector = state.get("detector_fn") or getattr(anomaly_module, "detect_anomalies", None)
    report = None
    if callable(detector):
        found = detector(features, logs) or []
    else:
        report = anomaly_module.run_anomaly_detection(
            features_df=features,
            logs_df=logs,
            output_path=None,
            top_k_evidence=int(state["settings"]["top_evidence_logs"]),
        )
        found = list(report.get("anomalies") or [])
    errors = _errors(state, validate_anomalies(found)) if found else state.get("validation_errors", [])
    return {"anomaly_report": report, "anomalies": found, "validation_errors": errors}


def novelty_consensus(state: PipelineState) -> dict[str, Any]:
    return {"anomalies": evaluate_ensemble_consensus(state["anomalies"], state["clean_logs"])}


def triage(state: PipelineState) -> dict[str, Any]:
    """Runs the triage agent, which is itself a LangGraph graph."""
    found, summary = run_triage_agent(
        state["anomalies"], baseline_summary=state["baseline_summary"], **state["triage_options"]
    )
    return {"anomalies": found, "triage_summary": summary}


def correlation(state: PipelineState) -> dict[str, Any]:
    result = run_correlation(
        state["anomalies"], state["window_features"], output_path=state["out_dir"] / "correlations.json"
    )
    return {"correlations": result}


def prediction(state: PipelineState) -> dict[str, Any]:
    features = state["window_features"].copy()
    # The prediction agent reads timestamps as nanoseconds; pandas 3 may store microseconds.
    features["window_start"] = pd.to_datetime(features["window_start"], utc=True).dt.as_unit("ns")
    # Only dependency-backed links may spread risk; time-only links have no direction.
    edges = [e for e in state["correlations"]["edges"] if e["relation"] == "causal_dependency"]
    try:
        result = run_prediction(
            features,
            state["anomalies"],
            {"edges": edges},
            output_path=state["out_dir"] / "predictions.json",
        )
    except Exception:  # a prediction failure must not lose the detection results
        logger.exception("Prediction agent failed; keeping earlier pipeline outputs.")
        result = None
    return {"predictions": result}


def _outputs(result: dict[str, Any]) -> str:
    """One line saying what a step produced."""
    parts = []
    for key, label in (("clean_logs", "log lines"), ("window_features", "time windows"), ("anomalies", "anomalies")):
        if key in result:
            parts.append(f"{len(result[key])} {label}")
    if "correlations" in result:
        found = result["correlations"]
        parts.append(f"{len(found.get('nodes', []))} services, {len(found.get('edges', []))} links")
    if "predictions" in result:
        parts.append(f"{len((result['predictions'] or {}).get('predictions', []))} predictions")
    return ", ".join(parts)


def _traced(node: Callable) -> Callable:
    """Record each step's duration, output and any Python traceback."""

    @functools.wraps(node)
    def run(state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        fields = {"kind": "pipeline", "step": node.__name__,
                  "input": ", ".join(Path(p).name for p in state.get("paths", []))}

        def save(**extra: Any) -> None:
            agent_trace.record(node.__name__.replace("_", " "), directory=state.get("out_dir"),
                               duration_ms=round((time.perf_counter() - started) * 1000), **fields, **extra)

        try:
            result = node(state)
        except Exception:
            save(status="error", error=traceback.format_exc())
            raise
        save(status="ok", detail=_outputs(result))
        return result

    return run


def build_pipeline_graph():
    graph = StateGraph(PipelineState)
    for node in (parser, feature_engine, anomaly_detector, novelty_consensus, triage, correlation, prediction):
        graph.add_node(node.__name__, _traced(node))
    graph.add_edge(START, "parser")
    graph.add_edge("parser", "feature_engine")
    graph.add_edge("feature_engine", "anomaly_detector")
    graph.add_conditional_edges(
        "anomaly_detector",
        lambda s: "anomalies found" if s["anomalies"] else "nothing unusual",
        {"anomalies found": "novelty_consensus", "nothing unusual": "correlation"},
    )
    graph.add_conditional_edges(
        "novelty_consensus",
        lambda s: "triage on" if s["enable_triage"] else "triage off",
        {"triage on": "triage", "triage off": "correlation"},
    )
    graph.add_edge("triage", "correlation")
    graph.add_edge("correlation", "prediction")
    graph.add_edge("prediction", END)
    return graph.compile()


# ------------------------------------------------------------------ diagram
def overview_mermaid() -> str:
    """One diagram of the whole system, with agent nodes and edges read from the compiled graphs."""

    def subgraph(prefix: str, title: str, compiled: Any) -> list[str]:
        drawn = compiled.get_graph()
        name = lambda node: f"{prefix}_{node.strip('_')}"
        lines = [f'  subgraph {prefix}["{title}"]', "    direction TB"]
        for node in drawn.nodes:
            label = {"__start__": "start", "__end__": "end"}.get(node, node.replace("_", " "))
            shape = f'(["{label}"])' if node.startswith("__") else f'["{label}"]'
            lines.append(f"    {name(node)}{shape}")
        for edge in drawn.edges:
            arrow = "-.->" if edge.conditional else "-->"
            text = f"|{edge.data}|" if edge.data else ""
            lines.append(f"    {name(edge.source)} {arrow}{text} {name(edge.target)}")
        return lines + ["  end"]

    return "\n".join(
        [
            "flowchart LR",
            '  logs[/"Log file"/]',
            *subgraph("pipe", "LangGraph pipeline (runs on upload)", build_pipeline_graph()),
            '  store[("data/processed")]',
            '  ui["React dashboard + FastAPI"]',
            *subgraph("tri", "LangGraph triage (Explain with AI)", build_triage_graph()),
            *subgraph("adv", "LangGraph advisor (chat)", build_advisor_graph()),
            '  llm{{"Ollama local models"}}',
            "  logs --> pipe",
            "  pipe --> store",
            "  store --> ui",
            "  ui -->|incident| tri",
            "  ui -->|question| adv",
            "  tri <--> llm",
            "  adv <--> llm",
        ]
    )


def write_architecture(path: Path = cfg.ROOT_DIR / "docs" / "architecture.md") -> Path:
    graphs = {
        "Pipeline orchestrator": build_pipeline_graph(),
        "Triage agent": build_triage_graph(),
        "Advisor agent": build_advisor_graph(),
    }
    parts = [
        "# LogPulse architecture",
        "Generated by `python -m agents.orchestrator`; do not edit by hand. Dotted arrows are conditional.",
        f"## Whole system\n\n```mermaid\n{overview_mermaid()}\n```",
    ]
    parts += [f"## {title}\n\n```mermaid\n{g.get_graph().draw_mermaid().strip()}\n```" for title, g in graphs.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(f"Wrote {write_architecture()}")
