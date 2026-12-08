# LogPulse Day 2 — Incident Prediction Validation Report

**Module Evaluated:** `agents/prediction_agent.py`  
**Test Suite:** `tests/test_prediction.py`  
**Real Corpus Inputs:** `outputs/window_features.parquet` (`7,830 × 21`), `data/processed/anomalies.json` (`560` anomalies)  
**Generated Output:** `data/processed/predictions.json`  

---

## 1. Automated Test Results

### A. Day 2 Prediction Test Suite (`tests/test_prediction.py`)
Command executed from `LogPulse/`:
```powershell
python -m pytest tests/test_prediction.py -v
```
- **Result:** **`18 passed in 6.35s`** (`0` failed, `0` skipped), covering all 24 required test items:
  1. OLS slope calculation (`ms/min` units verified)
  2. EWMA calculation & smoothing
  3. EWMA acceleration detection & decreasing trend separation
  4. Stable / constant metric behaviour (`slope = 0.0`, `accelerating_deterioration = False`)
  5. `increasing_latency` detection
  6. `error_spike` detection
  7. `warning_escalation` detection (via derived `warning_count / log_volume`)
  8. `resource_saturation` detection & absence safety when resource columns are absent
  9. `cascading_dependency_risk` propagation
  10. Dependency direction correctness (`upstream -> downstream` only)
  11. Circular dependency protection (`A -> B -> C -> A` terminates cleanly with bounded scores)
  12. Risk score boundaries (`[0.0, 1.0]`)
  13. Risk level classification (`HIGH >= 0.70`, `0.40 <= MEDIUM < 0.70`, `LOW < 0.40`)
  14. Time-to-breach calculation (`400 ms` -> `700 ms` at `+30 ms/min` = `10.0 min`)
  15. Null `time_to_breach_min` conditions (stable, decreasing, missing threshold, `< 3` observations, tiny slope)
  16. Missing metric handling (`NaN` preserved without zero-imputation)
  17. Insufficient historical observations (`< 3` rows -> `insufficient_history`)
  18. No future-data leakage (future window & future anomaly invariance)
  19. Recommendation ranking (`rank = 1..N` ordered by priority & specificity)
  20. Recommendation evidence integrity (exact current values & slopes preserved)
  21. Offline execution without Ollama (`use_llm=False`)
  22. LLM fallback behaviour (`use_llm=True` with unreachable endpoint falls back to deterministic output preserving `risk_score`)
  23. CLI execution (`main()` with `--features`, `--anomalies`, `--correlations`, `--output`, `--no-llm`)
  24. JSON output schema validation (all 17 required prediction fields)

### B. Day 1 Regression Suite
Command executed from `LogPulse/`:
```powershell
python -m pytest tests/test_parser.py tests/test_features.py tests/test_pipeline.py tests/test_anomaly.py tests/test_prediction.py -k "not test_phase8_fastapi_endpoints_with_generated_anomalies" -q
```
- **Result:** **`76 passed, 1 deselected in 40.45s`** (confirming zero regression across parser, feature engineering, pipeline validators, and anomaly detection; `test_phase8_fastapi_endpoints_with_generated_anomalies` was deselected because `asyncio.run` / `httpx` socketpair initialization blocks inside the sandboxed Windows shell).

---

## 2. Observed Real-Corpus Outputs (`data/processed/predictions.json`)

### Execution & Runtime Measurement
- **Total `(dataset_id, service)` Streams Evaluated:** `284` across `16` datasets (`7,830` 1-minute windows)
- **Prior Anomalies Loaded:** `560` (filtered causally with 2h recency half-life & 24h max age)
- **Dependency Edges Loaded:** `0` (`correlations.json` not present in repository)
- **Measured End-to-End Runtime (`horizon_minutes = 15`, `use_llm = False`):** **`12.885 seconds`**

### Summary Counts (`15-min` vs. `30-min` Horizon)
| Metric / Category | `horizon_minutes = 15` (Saved) | `horizon_minutes = 30` |
| --- | ---: | ---: |
| Total Services Evaluated | `284` | `284` |
| `HIGH` (`risk_score >= 0.70`) | `30` | `30` |
| `MEDIUM` (`0.40 <= risk_score < 0.70`) | `48` | `49` |
| `LOW` (`risk_score < 0.40`) | `206` | `205` |
| `error_spike` | `22` | `22` |
| `warning_escalation` | `2` | `2` |
| `increasing_latency` | `0` | `0` |
| `resource_saturation` | `0` | `0` |
| `cascading_dependency_risk` | `0` | `0` |
| Services with Non-Null `time_to_breach_min` | `4` | `4` |

### Top-5 Prioritized Services (`horizon_minutes = 15`)
| `prediction_id` | Dataset | Service | `risk_score` | `risk_level` | `risk_patterns` | `time_to_breach_min` | `confidence` | `expected_recovery_time_min` |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `PRED-0001` | `Hadoop` | `RMContainerAllocator` | `0.9004` | `HIGH` | `error_spike` | `0.0` | `0.8853` | `15.0` |
| `PRED-0002` | `Proxifier` | `chrome.exe` | `0.9000` | `HIGH` | `[]` | `null` | `0.6800` | `20.0` |
| `PRED-0003` | `Linux` | `klogind` | `0.8962` | `HIGH` | `[]` | `null` | `0.3883` | `20.0` |
| `PRED-0004` | `Linux` | `kernel` | `0.8955` | `HIGH` | `[]` | `null` | `0.4467` | `20.0` |
| `PRED-0005` | `Mac` | `Microsoft Word` | `0.8948` | `HIGH` | `error_spike` | `null` | `0.4583` | `15.0` |

### Services With Non-Null `time_to_breach_min`
| `prediction_id` | Dataset | Service | `risk_score` | `risk_level` | `risk_patterns` | `time_to_breach_min` |
| --- | --- | --- | ---: | --- | --- | ---: |
| `PRED-0001` | `Hadoop` | `RMContainerAllocator` | `0.9004` | `HIGH` | `error_spike` | `0.0` (already breached) |
| `PRED-0007` | `Hadoop` | `TaskAttemptListenerImpl` | `0.8684` | `HIGH` | `error_spike` | `8.75` min |
| `PRED-0030` | `Android` | `PhoneInterfaceManager` | `0.7113` | `HIGH` | `warning_escalation` | `0.0` (already breached) |
| `PRED-0087` | `Zookeeper` | `zookeeper` | `0.3063` | `LOW` | `[]` | `35.07` min |

### Sample Domain Observations (`BGL` & `OpenStack`)
- **`BGL` (`5` services):** `app` (`0.8578`, `HIGH`, `error_spike`), `mmcs` (`0.8376`, `HIGH`, `error_spike`), `discovery` (`0.35`, `LOW`), `hardware` (`0.35`, `LOW`), `kernel` (`0.0`, `LOW`).
- **`OpenStack` (`3` services):** `nova-api` (`0.5915`, `MEDIUM`, stable `avg_latency` around `235 ms`), `nova-scheduler` (`0.3911`, `LOW`), `nova-compute` (`0.0810`, `LOW`).

---

## 3. Honesty & Predictive Calibration Caveat

- **No Predictive Accuracy Claims:** `14` of `16` LogHub 2k datasets lack ground-truth future incident labels, and `BGL` / `Thunderbird` are sparse historical snapshots rather than continuous SLA outage labels. Accordingly, **no predictive accuracy, precision, or recall figures are claimed** on future incident forecasting for the 2k corpus.
- All outputs represent deterministic causal trend slopes, threshold-breach linear projections, and heuristic operational prioritization scores (`[0.0, 1.0]`).
