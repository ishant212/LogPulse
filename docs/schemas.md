# LogPulse schemas

LogPulse has no database server. Data lives in Parquet and JSON files under `data/processed/`,
queried with DuckDB. The relationships below are logical links on shared fields, not enforced keys.

## 1. Entity relationship diagram

```mermaid
erDiagram
    LOG_EVENT }o--|| WINDOW_FEATURE : "aggregated into"
    WINDOW_FEATURE ||--o| ANOMALY : "may raise"
    ANOMALY ||--o{ EVIDENCE_LOG : "proved by"
    LOG_EVENT ||--o{ EVIDENCE_LOG : "copied as"
    ANOMALY ||--o| ENSEMBLE : "scored by"
    ANOMALY ||--o| TRIAGE : "explained by"
    CORRELATED_GROUP ||--|{ ANOMALY : "contains"
    GRAPH_NODE ||--o{ GRAPH_EDGE : "linked by"
    WINDOW_FEATURE }o--|| PREDICTION : "trend feeds"
    PREDICTION ||--|{ RECOMMENDED_ACTION : "suggests"

    LOG_EVENT {
        int line_id
        datetime timestamp
        string dataset_id
        string service
        string level
        string template_id
        string raw_msg
    }
    WINDOW_FEATURE {
        string dataset_id
        string service
        datetime window_start
        int log_volume
        float error_rate
        float warning_rate
        float template_rarity
        float avg_latency
    }
    ANOMALY {
        string incident_id
        string dataset_id
        string service
        datetime timestamp
        float anomaly_score
        string severity_tag
        string detection_type
        string trigger_reason
    }
    EVIDENCE_LOG {
        int line_id
        string level
        string template_id
        string raw_msg
    }
    ENSEMBLE {
        float template_novelty_score
        float calibrated_ensemble_score
        string consensus_status
    }
    TRIAGE {
        string category
        string root_cause
        string impact
        list recommended_actions
        float confidence
        string source
    }
    CORRELATED_GROUP {
        string group_id
        string root_service
        list affected_services
        list incident_ids
        float correlation_confidence
        string severity
    }
    GRAPH_NODE {
        string id
        string tier
        string environment
        string version
        string status
        int anomaly_count
    }
    GRAPH_EDGE {
        string source
        string target
        string relation
        float confidence
        float lag_seconds
    }
    PREDICTION {
        string prediction_id
        string dataset_id
        string service
        float risk_score
        string risk_level
        float time_to_breach_min
        float confidence
        int expected_recovery_time_min
    }
    RECOMMENDED_ACTION {
        int rank
        string action
        string priority
        string rationale
    }
```

## 2. Data files

### `clean_logs.parquet` — one row per log line (written by the parser)

| Field | Type | Meaning |
|---|---|---|
| `line_id` | int | line number in the source file |
| `timestamp` | datetime (UTC) | when it happened |
| `dataset_id`, `source_file` | string | which log set and file |
| `service`, `host`, `component` | string | where it came from |
| `level` | string | INFO, WARNING, ERROR, FATAL … |
| `template_id`, `template` | string | message type; `<*>` marks changing parts |
| `http_status`, `latency` | int, float | only where the log records them |
| `raw_msg` | string | the original line |
| `label` | int (0/1) | ground truth, used only for evaluation |
| `attributes` | string | extra parsed fields |
| `parse_confidence` | float | parser's confidence |

Code contract: `CanonicalLogEvent` in `core/schema.py`.

### `window_features.parquet` — one row per service per minute (feature engine)

| Field | Type |
|---|---|
| `dataset_id`, `service` | string |
| `window_start`, `window_end` | datetime (UTC) |
| `primary_host`, `primary_component` | string |
| `host_count`, `component_count`, `log_volume` | int |
| `error_count`, `error_rate`, `warning_count`, `warning_rate` | float |
| `unique_templates`, `template_rarity` | float |
| `avg_latency`, `max_latency`, `p95_latency` | float |
| `http_5xx_count`, `http_failure_rate` | float |
| `label`, `anomaly_event_count` | float (evaluation only) |

`model_ready_features.parquet` is a subset: identifiers, `log_volume`, `error_rate`, `warning_rate`,
`unique_templates`, `template_rarity`, `avg_latency`, `label`.

`baseline_summary.json` holds the normal values: `window_size`, `available_metrics`, `metric_stats`,
`services`, `total_events`, `total_windows`.

### `anomalies.json` — `{ ..., "anomalies": [Anomaly] }` (anomaly detector)

| Field | Type | Meaning |
|---|---|---|
| `incident_id`, `anomaly_id` | string | identifiers |
| `dataset_id`, `service`, `host` | string | where |
| `timestamp`, `window_start`, `window_end` | ISO datetime | when |
| `anomaly_score` | float 0–1 | how unusual |
| `severity_tag` | LOW, MEDIUM, HIGH, CRITICAL | priority |
| `detection_type` | STATISTICAL_, MULTIVARIATE_, COMBINED_ or DRIFT_ANOMALY | which detector |
| `detectors_triggered`, `trigger_reasons` | list of string | why |
| `trigger_reason` | string | why, as one sentence |
| `z_scores`, `feature_values` | object: metric → number | the numbers |
| `isolation_forest_score` | float | model score |
| `evidence_logs` | list | `line_id`, `timestamp`, `service`, `level`, `template_id`, `template`, `raw_msg`, `host` |
| `ensemble` | object, optional | `template_novelty_score`, `calibrated_ensemble_score`, `consensus_status`, `surprise_bits`, `unseen_templates`, `feature_contribution_pct` (added by novelty consensus) |
| `triage` | object, optional | `category`, `root_cause`, `impact`, `recommended_actions`, `confidence`, `source`, `model`, `triaged_at` |

### `correlations.json` (correlation agent)

| Section | Fields |
|---|---|
| top level | `schema_version`, `generated_at`, `window_minutes`, `summary` |
| `enriched_events[]` | anomaly basics plus `environment`, `version`, `tier`, `depends_on`, `dependents`, `bosch_alias`, `group_id` |
| `nodes[]` | `id`, `label`, `dataset_id`, `tier`, `environment`, `version`, `anomaly_count`, `max_severity`, `status` (root_cause, affected, anomalous) |
| `edges[]` | `source`, `target`, `relation` (causal_dependency, dependency_out_of_order, temporal), `confidence`, `lag_seconds`, `evidence_count`, `dataset_id` |
| `correlated_groups[]` | `group_id`, `scope`, `root_service`, `affected_services`, `incident_ids`, `start_time`, `end_time`, `severity`, `lag_seconds`, `correlation_confidence`, `summary` |
| `timeline[]` | `timestamp`, `event_type` (anomaly, metric_transition), `service`, `severity`, `description` |

### `predictions.json` — `{ ..., "predictions": [Prediction] }` (prediction agent)

| Field | Type |
|---|---|
| `prediction_id`, `dataset_id`, `service` | string |
| `prediction_timestamp` | ISO datetime |
| `horizon_minutes` | int |
| `risk_score` | float 0–1 (rule-based rating, not a probability) |
| `risk_level` | LOW, MEDIUM, HIGH |
| `risk_patterns` | error_spike, warning_escalation, increasing_latency, resource_saturation, cascading_dependency_risk |
| `time_to_breach_min` | float or null |
| `evidence_metrics` | per metric: `current`, `ols_slope`, `r_squared`, `ols_trend`, `breach_threshold`, `time_to_breach_min`, EWMA values |
| `dependency_contributions` | list |
| `recommended_actions[]` | `rank`, `action`, `category`, `priority`, `target_service`, `rationale`, `supporting_metrics` |
| `confidence`, `impact` | float, string |
| `expected_recovery_time_min`, `recovery_time_basis` | number, string (preset estimate) |
| `prediction_method`, `model_or_rule_version` | string |

## 3. LangGraph state

| Graph | State fields |
|---|---|
| Pipeline (`agents/orchestrator.py`) | inputs: `paths`, `dataset_id`, `window_size`, `out_dir`, `settings`, `detector_fn`, `enable_triage`, `triage_options`; produced: `clean_logs`, `window_features`, `baseline_summary`, `anomaly_report`, `anomalies`, `triage_summary`, `correlations`, `predictions`, `validation_errors` |
| Triage (`agents/triage_agent.py`) | `incident`, `baseline_context`, `context_text`, `use_llm`, `model`, `base_url`, `triage_result`, `source`, `error` |
| Advisor (`agents/advisor_agent.py`) | `question`, `history`, `dataset`, `anomalies`, `correlations`, `predictions`, `progress`, `intent`, `report`, `sources` |

## 4. API

| Method and path | Parameters | Returns |
|---|---|---|
| GET `/api/health` | – | status, mock flag |
| GET `/api/aliases` | – | service aliases |
| GET `/api/datasets` | – | available datasets |
| GET `/api/overview` | `dataset_id`, `profile`, `top_templates` | totals, services with health, templates, time series |
| GET `/api/logs` | `q`, `level`, `service`, `template_id`, `dataset_id`, `limit`, `offset` | `total`, `rows` |
| GET `/api/anomalies` | `severity`, `service`, `q`, `dataset_id`, `limit`, `offset` | `total`, `anomalies` |
| GET `/api/anomalies/{incident_id}` | – | one anomaly |
| POST `/api/anomalies/{incident_id}/triage` | `use_llm` | anomaly with `triage` |
| GET `/api/baselines` | `dataset_id` | normal values and windows |
| POST `/api/upload` | file; `async_job`, `triage_llm` | pipeline status or job id |
| GET `/api/jobs/{job_id}` | – | job status |
| GET `/api/graph` | `dataset_id`, `group_id` | nodes, edges, groups, timeline |
| GET `/api/forecast` | `dataset_id`, `as_of`, `service`, `metric`, `horizon` | `risks`, `series` |
| GET `/api/predictions` | – | saved predictions |
| GET `/api/advisor/dataset` | – | ingested file facts and biggest problems |
| POST `/api/advisor/chat` | `message`, `history[{role, content}]`, `use_llm`, `progress{current, done, skipped, stuck}` | stream of `meta`, `token`, `done` or `error` events |

Upload, triage and chat require an `X-API-Key` header only if `LOGPULSE_API_KEY` is set.

## 5. Configuration files (`config/`)

| File | Contents |
|---|---|
| `settings.json` | window and chunk size, model names, Ollama URL, upload limit |
| `service_dependencies.json` | per service: `environment`, `version`, `tier`, `depends_on` (illustrative values) |
| `service_aliases.json` | service name → display alias |
