# LogPulse Agent Architecture & Dataflow Guide

This document explains how every agent in `agents/` receives input (from the environment, configuration, API requests, or upstream agents), processes it, and persists or passes outputs downstream—with direct code references from the repository.

---

## 1. End-to-End Pipeline & Environment Integration

LogPulse uses a **local file-based lakehouse** (`data/raw/` and `data/processed/`) orchestrated by [run_day1.py](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/run_day1.py) and served to the React UI via FastAPI ([app.py](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/app/app.py)) + DuckDB ([store.py](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/app/store.py)).

```mermaid
flowchart TD
    Env["Environment & Config\n(config/settings.json, .env,\nservice_dependencies.json)"] --> Pipeline["run_day1.py / POST /api/upload"]
    Raw["Raw Logs\n(data/raw/*.log, *.txt)"] --> Parser["1. Parser Agent\n(agents/parser.py)"]
    Parser -->|"clean_logs.parquet"| FE["2. Feature Engine\n(agents/feature_engine.py)"]
    FE -->|"window_features.parquet\nbaseline_summary.json"| AD["3. Anomaly Agent\n(agents/anomaly_agent.py)"]
    Parser -->|"clean_logs.parquet"| AD
    AD -->|"raw anomalies"| NC["4. Novelty Consensus\n(agents/novelty_consensus.py)"]
    NC -->|"anomalies.json"| Corr["5. Correlation Agent\n(agents/correlation_agent.py)"]
    FE -->|"window_features.parquet"| Corr
    Corr -->|"correlations.json"| Pred["6. Prediction Agent (LangGraph + Ollama)\n(agents/prediction_agent.py)"]
    AD -->|"anomalies.json"| Pred
    FE -->|"window_features.parquet"| Pred
    Pred -->|"predictions.json\nPOST /api/predictions/{id}/analyze"| UI
    FE -->|"window_features.parquet"| Fcst["7. Forecast Helper\n(agents/forecast.py)"]
    NC -->|"anomalies.json"| Triage["8. Triage Agent (LangGraph + Ollama)\n(agents/triage_agent.py)"]
    Triage -->|"POST /api/anomalies/{id}/triage"| UI["React Dashboard\n(frontend/src/)"]
    Advisor["9. Advisor Agent (LangGraph + Ollama)\n(agents/advisor_agent.py)"] -->|"POST /api/advisor/chat"| UI
    DuckDB["DuckDB + mtime Cache\n(app/store.py)"] --> UI
```

### How Agents Get Information from the Environment
- **Runtime Configuration ([config.py](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/core/config.py) & [settings.json](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/config/settings.json)):** `cfg.load_settings()` merges `DEFAULT_SETTINGS`, `config/settings.json`, and environment variables (`LOGPULSE_TRIAGE_MODEL`, `LOGPULSE_REASONING_MODEL`, `OLLAMA_BASE_URL`, `LOGPULSE_API_KEY`, `LOGPULSE_MOCK`, `LOGPULSE_MAX_UPLOAD_MB`).
- **Topology & Aliases:** Agents read `config/service_dependencies.json` (service dependency edges) and `config/service_aliases.json` (e.g., mapping `nova-api` → `IoT-Ingestion-Gateway`).
- **Local LLM Runtime:** `triage_agent.py`, `prediction_agent.py`, and `advisor_agent.py` connect to local **Ollama** at `ollama_base_url` (default `http://localhost:11434`) via `langchain_ollama.ChatOllama`. If Ollama is offline, all three fall back to deterministic rule-based outputs.

---

## 2. Detailed Agent Breakdown

### Agent 1: Universal Log Parser (`agents/parser.py`)

- **Input:** Raw `.log` / `.txt` file path (`input_file`), plus runtime settings (`chunk_size`, `use_drain3`, `infer_missing_year`) passed from `run_day1.py`.
- **Processing:**
  1. `detect_format()` inspects sample lines to select a registered schema adapter (BGL, OpenStack, HDFS, Linux, Apache, etc.).
  2. `iter_parse_logs()` streams the file in chunks (default `5000` lines), normalizes timestamps to UTC and severity levels (`normalize_level`), and mines log templates with **Drain3** (`use_drain3=True`).
  3. `parse_logs()` concatenates chunks into a single DataFrame conforming to `CANONICAL_PANDAS_DTYPES` in [schema.py](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/core/schema.py).
- **Output:** Returns canonical `pd.DataFrame` and persists `data/processed/clean_logs.parquet` (and per-dataset files in `data/processed/parsed/`).

```python
# agents/parser.py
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
```

---

### Agent 2: Feature Engineering Engine (`agents/feature_engine.py`)

- **Input:** Canonical `clean_logs` DataFrame from `parser.py` and `window_size` from `config/settings.json` (default `"1min"`).
- **Processing:**
  1. `prepare_canonical_events()` cleans timestamps and normalizes entity keys (`dataset_id`, `service`).
  2. `_compute_window_features_from_prepared()` buckets events into `window_size` intervals, computes causal Laplace-smoothed `template_rarity` (preventing future-data leakage), `log_volume`, `error_rate`, `warn_count`, and optional `avg_latency` when present.
  3. `build_baseline_summary()` computes global and per-dataset `mean`, `std`, and `p95` across `discover_available_metrics()`.
  4. `build_model_ready_dataset()` builds scaled/clean feature matrices for ML.
- **Output:** Writes `data/processed/window_features.parquet`, `data/processed/baseline_summary.json`, and `data/processed/model_ready_features.parquet`.

```python
# agents/feature_engine.py
def run_feature_engineering(
    df: pd.DataFrame,
    window_size: str = DEFAULT_WINDOW_SIZE,
    *,
    alpha: float = 1.0,
    min_service_events: int = 10,
    causal_rarity: bool = True,
    reference_df: Optional[pd.DataFrame] = None,
    parquet_path: Optional[str | Path] = "outputs/window_features.parquet",
    summary_path: Optional[str | Path] = "outputs/baseline_summary.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    offset = validate_window_size(window_size)
    prepared, prep_stats = prepare_canonical_events(df)
    window_features = _compute_window_features_from_prepared(
        prepared,
        offset,
        alpha=alpha,
        min_service_events=min_service_events,
        causal_rarity=causal_rarity,
        reference_df=reference_df,
    )
    summary = build_baseline_summary(
        prepared, window_features, window_size=window_size, prep_stats=prep_stats
    )
```

---

### Agent 3: Anomaly Detection Agent (`agents/anomaly_agent.py`)

- **Input:** `window_features` DataFrame (from `feature_engine.py`) and `clean_logs` DataFrame (from `parser.py`), plus `top_k_evidence` from settings.
- **Processing:**
  1. **Feature Selection:** Per dataset, `select_features()` picks non-constant numeric metrics.
  2. **Layer 1a (Rolling Z-Score):** `calculate_rolling_zscore()` flags sudden spikes over a `10min` rolling window (`z_threshold=3.0`, suppressing benign volume-only bursts).
  3. **Layer 1b (Gradual Drift):** `calculate_gradual_drift()` catches slow-burn shifts.
  4. **Layer 2 (IsolationForest):** `run_isolation_forest()` scores multivariate feature vectors (`n_estimators=200`, `contamination=0.05`).
  5. **Evidence Attachment:** Matches flagged windows back to `clean_logs` to attach `top_k_evidence` raw log lines and trigger attribution.
- **Output:** Returns an anomaly report dict (`anomalies` list with `incident_id`, `service`, `timestamp`, `anomaly_score`, `severity_tag`, `z_scores`, `trigger_reason`, `evidence_logs`).

```python
# agents/anomaly_agent.py
def run_anomaly_detection(
    features_path: Optional[str | Path] = None,
    logs_path: Optional[str | Path] = None,
    output_path: Optional[str | Path] = DEFAULT_OUTPUT_PATH,
    *,
    features_df: Optional[pd.DataFrame] = None,
    logs_df: Optional[pd.DataFrame] = None,
    rolling_window: str = "10min",
    z_threshold: float = 3.0,
    n_estimators: int = 200,
    top_k_evidence: int = 3,
) -> dict[str, Any]:
```

---

### Agent 4: Novelty & Ensemble Consensus (`agents/novelty_consensus.py`)

- **Input:** `anomalies` list (from `anomaly_agent.py`) and `logs` DataFrame (`timestamp`, `template_id`).
- **Processing:**
  1. Sorts log timestamps into a nanosecond array (`ts_ns`) once in $O(N \log N)$ time.
  2. For each anomaly window, uses binary search (`np.searchsorted`) in $O(\log N)$ to slice the window's `template_id` sequence and compute Shannon surprise bits ($-\log_2 P(\text{template})$) and `novelty_score`.
  3. Combines `member3_iforest_score` and `template_novelty_score` into `calibrated_ensemble_score` and `consensus_status`.
- **Output:** Enriches each anomaly dict with an `"ensemble"` block (used both in `run_day1.py` and lazily in `GET /api/anomalies`).

```python
# agents/novelty_consensus.py
def evaluate_ensemble_consensus(
    anomalies: list[dict[str, Any]],
    logs: pd.DataFrame,
    window_seconds: int = 60,
    *,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Combine anomaly score with Template Novelty in O(N log N + A log N) time."""
    if not anomalies:
        return []
    if not force and all(isinstance(inc.get("ensemble"), dict) for inc in anomalies):
        return [dict(inc) for inc in anomalies]
```

---

### Agent 5: Incident Triage Agent (`agents/triage_agent.py`) — LangGraph + Ollama

- **Input:** A single anomaly record (when triggered on-demand via `POST /api/anomalies/{incident_id}/triage`) or a list of anomalies (when invoked via `run_triage_agent`), plus `baseline_summary` and Ollama config (`triage_model`, `ollama_base_url`).
- **Processing (LangGraph `StateGraph`):**
  1. `prepare_context`: Deduplicates `evidence_logs` by template, redacts secrets/PII, wraps untrusted log text in `<untrusted_log_evidence>` tags (`sanitize_log_evidence`), and builds a compact JSON metrics payload.
  2. `route_triage_mode` (conditional edge): Sends state to `llm_triage` if `use_llm=True`, else `heuristic_triage`.
  3. `llm_triage`: Calls `ChatOllama.with_structured_output(IncidentTriage)` (`temperature=0.0`, `reasoning=False`, `num_ctx=2048`, `num_predict=256`). On error/offline Ollama, falls back to `_heuristic_triage_payload`.
  4. `finalize_triage`: Normalizes any placeholder values and attaches `agent_framework: "langgraph"`, `source`, and `triaged_at`.
- **Output:** Returns enriched anomaly with `"triage"` (`category`, `root_cause`, `impact`, `recommended_actions`, `confidence`).

```python
# agents/triage_agent.py
graph = StateGraph(TriageState)
graph.add_node("prepare_context", prepare_context)
graph.add_node("llm_triage", llm_triage)
graph.add_node("heuristic_triage", heuristic_triage)
graph.add_node("finalize_triage", finalize_triage)

graph.add_edge(START, "prepare_context")
graph.add_conditional_edges(
    "prepare_context",
    route_triage_mode,
    {"llm_triage": "llm_triage", "heuristic_triage": "heuristic_triage"},
)
graph.add_edge("llm_triage", "finalize_triage")
graph.add_edge("heuristic_triage", "finalize_triage")
graph.add_edge("finalize_triage", END)
```

---

### Agent 6: Event Correlation Agent (`agents/correlation_agent.py`)

- **Input:** `anomalies` (from `anomalies.json`), optional `window_features_df`, and environment topology from `config/service_dependencies.json` and `config/service_aliases.json`.
- **Processing:**
  1. Normalizes anomaly timestamps and maps services against `_Topology`.
  2. `_cluster(events, window=10min)` groups temporally proximate anomalies into incident groups (`GRP-0001`, ...).
  3. `_root_service()` and `_score_pair()` determine directed causal/dependency edges vs. undirected temporal edges across services.
- **Output:** Persists `data/processed/correlations.json` (groups, graph nodes/edges, and timeline) consumed by `GET /api/graph`.

```python
# agents/correlation_agent.py
def run_correlation(
    anomalies: Sequence[dict[str, Any]] | dict[str, Any],
    window_features_df: Optional[pd.DataFrame] = None,
    *,
    dependencies_path: str | Path = cfg.DEPENDENCIES_PATH,
    window_minutes: float = 10,
    output_path: Optional[str | Path] = cfg.CORRELATIONS_PATH,
) -> dict[str, Any]:
```

---

### Agent 7: Short-Horizon Forecast Helper (`agents/forecast.py`)

- **Input:** `window_features` DataFrame, target `service`, `metric`, `as_of` timestamp, `horizon` (default `15` min), and `lookback` (`30` min).
- **Processing:** Reindexes the metric onto a regular 1-minute grid (filling missing count windows with `0.0`), fits a linear trend, estimates slope, $R^2$, and `time_to_breach_min` against metric thresholds. `rank_risks()` scores and orders services by forecast risk.
- **Output:** Returned directly by `GET /api/forecast` ([graph.py](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/app/routes/graph.py)) for the **Causal Graph & Forecast** tab.

---

### Agent 8: Incident Prediction & Risk Propagation Agent (`agents/prediction_agent.py`) — LangGraph + Ollama

- **Input:** `window_features_df` (`window_features.parquet`), `anomalies` (`anomalies.json`), `correlations` (`correlations.json`), and `config/settings.json`.
- **Processing:**
  1. **Deterministic Statistical & Graph Stage (`run_prediction`):** Groups features by `(dataset_id, service)` and runs `_analyze_single_service()` using causal OLS slopes (`calculate_causal_ols_slope`), fast/slow EWMA & acceleration (`calculate_causal_ewma_and_acceleration`), `estimate_time_to_breach()`, `propagate_dependency_risk()`, and `classify_risk_level()`.
  2. **LangGraph + Ollama Stage (`build_prediction_graph` / `analyze_prediction_with_langgraph`):** Compiles a 4-node `StateGraph(PredictionState)` (`prepare_context` → `llm_predict` / `deterministic_predict` → `finalize_prediction`) using `ChatOllama(...).with_structured_output(ServiceRiskAssessment)` (default `qwen3:8b`) with deterministic fallback if Ollama is offline.
- **Output:** `run_day1.py` runs `run_prediction(..., use_llm=False)` at the end of `run_pipeline()` to write `data/processed/predictions.json` strictly for the current input logs. `GET /api/predictions` serves those results to [Predictions.jsx](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/frontend/src/pages/Predictions.jsx), and `POST /api/predictions/{prediction_id}/analyze` runs `analyze_prediction_with_langgraph(..., use_llm=True)` on demand and persists the updated record.

```python
# agents/prediction_agent.py
graph = StateGraph(PredictionState)
graph.add_node("prepare_context", prepare_context)
graph.add_node("llm_predict", llm_predict)
graph.add_node("deterministic_predict", deterministic_predict)
graph.add_node("finalize_prediction", finalize_prediction)

graph.add_edge(START, "prepare_context")
graph.add_conditional_edges(
    "prepare_context",
    route_mode,
    {"llm_predict": "llm_predict", "deterministic_predict": "deterministic_predict"},
)
graph.add_edge("llm_predict", "finalize_prediction")
graph.add_edge("deterministic_predict", "finalize_prediction")
graph.add_edge("finalize_prediction", END)
```

---

### Agent 9: Offline SRE Advisor Agent (`agents/advisor_agent.py`) — LangGraph + Ollama

- **Input:** User question, chat `history`, live `log_stats` / anomalies from `store.py`, `config/requirements.json`, and repository source/docs (`README*.md`, `docs/*.md`, `agents/*.py`, `app/**/*.py`, `core/*.py`, `frontend/src/**/*.js*`).
- **Processing (LangGraph `StateGraph`):**
  1. `route`: `classify()` determines whether the question asks about live `incidents` or `project` / architecture / next steps.
  2. `incidents` branch: `_incident_context()` pulls sanitized anomaly summaries and evidence from processed artifacts.
  3. `project` branch: `_project_context()` checks `config/requirements.json` status against actual files on disk and retrieves top-3 matching code/doc snippets (`retrieve(..., k=3)`).
  4. `stream_answer()`: Feeds the grounded context into `ChatOllama` and streams NDJSON chunks to `POST /api/advisor/chat` ([advisor.py](file:///c:/Users/ishan/OneDrive/Desktop/LogPulse/app/routes/advisor.py)), falling back to `fallback_answer()` / `verified_answer()` if Ollama is offline.

```python
# agents/advisor_agent.py
graph = StateGraph(AdvisorState)
graph.add_node("route", route)
graph.add_node("incidents", incidents)
graph.add_node("project", project)
graph.add_edge(START, "route")
graph.add_conditional_edges(
    "route",
    lambda s: "incidents" if s["intent"] == "incidents" else "project",
    {"incidents": "incidents", "project": "project"},
)
graph.add_edge("incidents", END)
graph.add_edge("project", END)
```
