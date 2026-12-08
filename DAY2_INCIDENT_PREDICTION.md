# LogPulse Day 2 — Incident Prediction, Risk Scoring & Actionable Recommendations

**Module:** `agents/prediction_agent.py`  
**Version:** `causal_ols_ewma_rules_v1` (`schema_version = "1.0"`)  
**Default Output:** `data/processed/predictions.json`  

---

## 1. Phase 0 Audit Findings

Before implementing `agents/prediction_agent.py`, the existing Day 1 repository (`LogPulse/`) was audited:

1. **Git / Repository State:** No `.git` metadata is present; Day 1 modules (`agents/parser.py`, `agents/feature_engine.py`, `agents/anomaly_agent.py`, `core/schema.py`, `core/validators.py`) and processed artifacts are present and intact.
2. **`outputs/window_features.parquet` (`7,830 × 21`):**
   - **Identifiers & Timestamps:** `dataset_id` (`string`, 16 datasets), `window_start` & `window_end` (`datetime64[ns, UTC]`, 1-min tumbling UTC windows), `service` (`string`, 284 `(dataset_id, service)` streams across 273 unique service names), `primary_host`, `primary_component`, `host_count`, `component_count`.
   - **Available Metrics:** `log_volume` (`7,830` non-null), `unique_templates` (`7,830`), `template_rarity` (`7,830`), `error_count` (`3,465`), `error_rate` (`3,465`), `warning_count` (`3,465`), `avg_latency` (`15`, OpenStack `nova-api` only), `max_latency` (`15`), `p95_latency` (`15`), `http_5xx_count` (`15`), `http_failure_rate` (`15`).
   - **Evaluation-Only Columns (Excluded from Prediction Inputs):** `label` (`1,497`), `anomaly_event_count` (`1,497`).
   - **Schema Notes:** `warning_rate` is not stored directly in `window_features.parquet`, so `prediction_agent.py` derives `warning_rate = clip(warning_count / log_volume, 0, 1)` *only* where `warning_count` is non-null and `log_volume > 0` (preserving `NaN` otherwise). No resource utilization columns (`cpu_usage`, `memory_usage`, etc.) exist in `window_features.parquet`.
3. **`data/processed/anomalies.json` (`560` flagged anomalies):** Provides `incident_id`, `anomaly_id`, `dataset_id`, `timestamp`, `window_start`, `window_end`, `service`, `anomaly_score`, `severity_tag`, `detection_type`, `statistical_trigger_features`, `z_scores`, and `evidence_logs`.
4. **`correlations.json`:** Not present anywhere in the repository at Day 2 start. `prediction_agent.py` therefore treats `correlations` as optional (`None` / missing file handled gracefully with `0` edges) while supporting standard directed edge/adjacency JSON schemas when supplied.
5. **`config/settings.json`:** Empty `{}`. `prediction_agent.py` safely reads optional `ollama_url` / `reasoning_model` keys and defaults to `http://localhost:11434` and `qwen3:8b` when `use_llm=True`.

---

## 2. Architecture

```
outputs/window_features.parquet ──▶ _normalize_window_features (UTC sort, no NaN fabrication)
                                           │
                                           ▼ (grouped per dataset_id, service)
data/processed/anomalies.json ───▶ Causal OLS Slope + Causal EWMA & Acceleration
  (causal t <= target_time +               │
   2h half-life recency decay)             ▼
                                   Risk Pattern Classification (5 patterns)
                                           │
                                           ▼
correlations.json (optional) ────▶ Cycle-Safe Dependency Propagation (bounded hops)
                                           │
                                           ▼
                                   Heuristic Risk Score [0, 1] + Time-to-Breach (min)
                                           │
                                           ▼
                                   Deterministic Remediation Rules (+ Optional qwen3:8b)
                                           │
                                           ▼
                                   data/processed/predictions.json
```

All Day 1 pipelines (`parser.py`, `feature_engine.py`, `anomaly_agent.py`) remain completely unmodified.

---

## 3. Input Data Schema

- **Window Features (`pd.DataFrame` / `.parquet` / `.json`):** Requires `window_start` (or `timestamp`), `dataset_id`, `service`, and any subset of `warning_rate`, `warning_count`, `error_rate`, `avg_latency`, `log_volume`, `template_rarity`, plus optional resource metrics (`cpu_usage`, `cpu_percent`, `memory_usage`, `memory_percent`, `disk_usage`, `queue_depth`, etc.). Missing values stay `NaN`.
- **Anomalies (optional `.json` / `.parquet` / `list[dict]`):** Uses `dataset_id`, `service`, `timestamp`/`window_start`, `anomaly_score`, `severity_tag`, `z_scores`, `statistical_trigger_features`. Filtered strictly to `timestamp <= target_time` with exponential recency decay (`half_life = 120 min`, `max_age = 1440 min`) so historical anomalies do not inflate current predictions.
- **Correlations (optional `.json` / `dict` / `list`):** Supports `{"edges": [...]}`, `{"dependencies": [...]}`, `{"correlations": [...]}`, `{"links": [...]}`, edge lists, or service adjacency maps with optional `dataset_id`, `weight`, `relationship`, and `direction`/`bidirectional` attributes.

---

## 4. Causal Rolling OLS Methodology

`calculate_causal_ols_slope()` evaluates each `(dataset_id, service)` time series independently:

- **Causal Lookback:** Selects only finite observations in `[t_target - lookback_minutes, t_target]` (default `60 min`), strictly excluding future timestamps (`t > t_target`).
- **Elapsed-Minute Axis:** Converts timestamps to elapsed minutes $x_i = (t_i - t_0) / 60\text{s}$ and computes exact OLS:
  $$\text{slope} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}$$
- **Units:** Strictly `<metric_unit> / minute` (e.g., `ms/min` for `avg_latency`, `fraction/min` for `error_rate` and `warning_rate`, `events/window/min` for `log_volume`, `nats/min` for `template_rarity`).
- **Edge Cases:** Returns `status = "insufficient_observations"` (`slope = None`) when `< min_observations` (`3`) finite points exist; returns `slope = 0.0, trend = "stable"` for constant series ($\text{SS}_{yy} \le 10^{-15}$) or within metric deadbands (`SLOPE_DEADBAND`).

---

## 5. EWMA & Acceleration Methodology

`calculate_causal_ewma_and_acceleration()` computes causal fast ($\alpha = 0.35$) and slow ($\alpha_{\text{slow}} = 0.15$) exponentially weighted moving averages over finite observations at `t <= t_target`:

$$E_t = \alpha y_t + (1 - \alpha) E_{t-1}$$

- **Velocity:** $\Delta E_t / \Delta t_{\text{min}}$ (per-minute EWMA rate of change).
- **Acceleration:** $(\Delta E_t / \Delta t_t - \Delta E_{t-1} / \Delta t_{t-1}) / \Delta t_{\text{mid}}$.
- **Four Trend States:**
  1. `accelerating_deterioration`: positive velocity above deadband, positive acceleration above deadband, and `ewma_fast > ewma_slow`.
  2. `increasing`: positive velocity above deadband without acceleration trigger.
  3. `decreasing`: negative velocity below `-deadband`.
  4. `stable`: within deadband (or constant).

---

## 6. Risk Pattern Definitions

Each `(dataset_id, service)` can trigger zero or more deterministic patterns:

1. **`increasing_latency`:** `avg_latency` is present and either has positive OLS slope $\ge 3.0\text{ ms/min}$ with elevated level / acceleration / near-term breach, rising EWMA above `max(250 ms, 1.2 * trailing_mean)`, or has breached threshold.
2. **`error_spike`:** `error_rate` is present and $\ge 0.15$, or rising ($\text{slope} \ge 0.005/\text{min}$ with `error_rate >= 0.04`), or accelerating deterioration / active `error_rate` Z-score anomaly ($\ge 3.0\sigma$) with `error_rate >= 0.05`.
3. **`warning_escalation`:** `warning_rate` (or derived `warning_count / log_volume`) is present and rising ($\text{slope} \ge 0.005/\text{min}$ with `warning_rate >= 0.05`), accelerating upward, or $\ge 0.20$ with positive EWMA velocity.
4. **`resource_saturation`:** Evaluated **only** when finite resource columns (`cpu_usage`, `cpu_percent`, `memory_usage`, `disk_usage`, `queue_depth`, etc.) exist. Triggers when utilization reaches $\ge 85\%$ of threshold or trends upward toward saturation within $2 \times \text{horizon}$.
5. **`cascading_dependency_risk`:** Triggered when one or more upstream dependencies exceed `upstream_risk_threshold` (`0.40`) or `upstream_anomaly_threshold` (`0.55`) and propagate risk along directed edges.

---

## 7. Dependency Propagation Methodology

`parse_dependency_graph()` and `propagate_dependency_risk()` model directed upstream-to-downstream risk propagation:

- **Directionality:** Propagates strictly from `upstream -> downstream` (does not reverse-propagate from downstream to upstream, and does not equate correlation with causality).
- **Cycle & Amplification Protection:** Performs bounded simple-path traversal (`max_hops = 3`, `hop_decay = 0.60`, `base_propagation_weight = 0.50`, `max_dependency_boost = 0.35`) starting strictly from each upstream service's **intrinsic** risk (`visited` set blocks cycles such as `A -> B -> C -> A`).
- **Deduplication & Provenance:** Keeps at most one maximal contribution per unique `(upstream_dataset_id, upstream_service)` ancestor and records full provenance (`upstream_service`, `relationship`, `edge_weight`, `hop`, `path`, `upstream_intrinsic_risk`, `risk_contribution`) in `dependency_contributions`.

---

## 8. Risk Scoring Formula & Horizon Support

Each observable metric produces a bounded sub-signal $S_m \in [0, 1]$ using `max(level_ratio, projected_horizon_trend) + accel_bonus + ttb_bonus` (avoiding double-counting level and slope). Available sub-signals combine as:

$$\text{intrinsic\_risk} = \text{clip}\!\left(0.68 \cdot S_{\max,\text{primary}} + 0.32 \cdot \frac{\sum_{m \in \text{avail}} w_m S_m}{\sum_{m \in \text{avail}} w_m},\; 0,\; 1\right)$$

where $S_{\max,\text{primary}} = \max(S_{\text{error}}, S_{\text{latency}}, S_{\text{resource}}, S_{\text{anomaly}}, 0.85 \cdot S_{\text{warning}})$ excludes `log_volume` alone so pure traffic spikes do not trigger `HIGH` risk. Background noise with no active pattern or anomaly is capped at `0.35`. Final score adds bounded dependency boost:

$$\text{risk\_score} = \min(1.0,\; \text{intrinsic\_risk} + \text{dependency\_boost})$$

- **Classifications:** `HIGH` (`>= 0.70`), `MEDIUM` (`0.40 <= score < 0.70`), `LOW` (`< 0.40`).
- **Horizons:** Supports configurable `horizon_minutes` (`15` default, `30` supported).
- **Important Interpretation Note:** `risk_score` is a **heuristic operational prioritization score**, *not* a calibrated probability of failure.

---

## 9. Time-to-Breach Calculation

`estimate_time_to_breach()` estimates minutes until an increasing metric reaches its configured breach threshold $T_m$:

$$\text{time\_to\_breach\_min} = \frac{T_m - v_{\text{current}}}{\text{slope}_m} \quad (\text{units: minutes})$$

- **Already Breached:** Returns `0.0` when $v_{\text{current}} \ge T_m$ under a positive increasing trend.
- **Returns `None` when:** threshold is unconfigured (`None`), `< 3` finite observations exist, `ols_trend` is `"stable"`, `"decreasing"`, or `"insufficient_history"`, `slope <= 1e-6`, or the projected horizon exceeds `1440.0` minutes.
- Default thresholds: `avg_latency = 700.0 ms`, `error_rate = 0.25`, `warning_rate = 0.35`, resource metrics `0.90` / `90.0`. This is a linear threshold-breach estimate, not a guaranteed failure timestamp.

---

## 10. Actionable Recommendation Rules

For every `MEDIUM`/`HIGH` risk (and ongoing anomaly context), `_generate_deterministic_recommendations()` maps observed patterns and evidence to ranked remediation steps:

- `cascading_dependency_risk` → inspect named upstream service first (prevents premature downstream restarts).
- `error_spike` → inspect error templates/recent changes, check DB/RPC connection pools & timeouts; controlled rolling restart is only suggested when local `error_rate >= 0.50`, `risk_level == "HIGH"`, and no upstream cascade exists.
- `increasing_latency` → profile slow endpoints/locks, inspect connection pools.
- `resource_saturation` → scale workers horizontally, inspect CPU/memory/queue saturation.
- `warning_escalation` → inspect retry/timeout warnings and drain stalled queues.
- **Fields:** `recommended_actions` (ranked `1..N`), `confidence` (data completeness + OLS $R^2$ + multi-signal corroboration), `impact` (SLA & downstream blast radius), `expected_recovery_time_min` (explicitly tagged as a configurable operational estimate, not observed historical MTTR), and `evidence_metrics`.

---

## 11. Optional LLM Refinement Architecture (`qwen3:8b`)

- Default is **`use_llm=False`** (100% offline deterministic execution).
- When `use_llm=True`, `_refine_with_ollama()` reads `config/settings.json` (defaulting to `qwen3:8b` at `http://localhost:11434/api/chat`), sends compact structured context for `MEDIUM`/`HIGH` predictions, validates JSON schema output, refines only narrative wording (`impact` and `llm_note`), preserves all deterministic numbers/evidence, and falls back cleanly to deterministic output if Ollama is unreachable or invalid.

---

## 12. CLI Usage

```powershell
# Default offline prediction (15-min horizon)
python agents/prediction_agent.py `
  --features outputs/window_features.parquet `
  --anomalies data/processed/anomalies.json `
  --output data/processed/predictions.json `
  --no-llm

# With optional dependency graph and 30-min horizon
python agents/prediction_agent.py `
  --features outputs/window_features.parquet `
  --anomalies data/processed/anomalies.json `
  --correlations correlations.json `
  --horizon 30 `
  --output data/processed/predictions.json `
  --no-llm
```

---

## 13. Test Results & Known Limitations

- **Day 2 Unit & Integration Tests (`tests/test_prediction.py`):** `18/18` passed (`6.35s`), covering all 24 test scenarios (OLS, EWMA, acceleration, stable metrics, all 5 risk patterns, directionality, circular protection, TTB & null conditions, missing metrics, insufficient history, zero future leakage, recommendations, offline & LLM fallback, CLI, and schema).
- **Combined Regression Suite (`tests/test_parser.py`, `test_features.py`, `test_pipeline.py`, `test_anomaly.py`, `test_prediction.py`):** `76 passed, 1 deselected` (`test_phase8_fastapi_endpoints_with_generated_anomalies` deselected in sandboxed Windows execution).
- **Known Limitations:**
  1. `correlations.json` is not present in the repository yet, so `cascading_dependency_risk` is `0` on the current corpus until service topology edges are supplied.
  2. `window_features.parquet` contains no host/container resource metrics (`cpu`, `memory`, `disk`), so `resource_saturation` never triggers on the current 16 LogHub datasets.
  3. Sparse multi-month 2,000-line LogHub samples (e.g., `BGL` `213` days, `HPC` `994` days) often leave fewer than `3` observations inside the trailing `60min` window, yielding `insufficient_history` OLS slopes (`time_to_breach_min = null`).
  4. Heuristic risk scores and `expected_recovery_time_min` are operational rules, not statistically calibrated failure probabilities or observed MTTR.
