# LogPulse — Universal Anomaly Detection Agent (Member 3)

## 1. Module Overview & Architecture

`agents/anomaly_agent.py` implements Member 3's dataset-agnostic statistical + ML anomaly detection pipeline for **LogPulse**. It consumes canonical log records (Member 1: `agents/parser.py`) and time-windowed numerical features (Member 2: `agents/feature_engine.py`), produces explainable anomaly detections linked to raw log evidence (`data/processed/anomalies.json`), and integrates directly with Member 4's FastAPI/React dashboard (`app/`, `frontend/`) and Member 5's pipeline (`run_day1.py`).

Key design guarantees:
- **Dataset-agnostic:** Dynamically selects available numerical metrics per dataset profile (`general`, `error_aware`, `latency_aware`) without hardcoding OpenStack/BGL columns or zero-imputing missing metrics.
- **Leakage-free:** Excludes ground-truth labels (`label`, `is_anomaly`), identifiers, and timestamps from model matrices; computes causal rolling baselines (`[t - window, t)`) and fits `SimpleImputer` + `RobustScaler` + `IsolationForest` strictly on chronological training splits (`split == "train"`).
- **Explainable:** Preserves statistical Z-scores per metric separately from model-level Isolation Forest scores, and attaches up to 3 genuine log lines per incident.

---

## 2. Detection Pipeline (Phases 1–8)

1. **Feature Materialization & Preparation:** `agents/feature_engine.py` aggregates `data/processed/all_datasets_clean.parquet` (`32,000` logs across `16` datasets) into `outputs/window_features.parquet` (`7,830 × 21`) and `outputs/model_ready_features.parquet` (`7,830 × 9`), then separates metadata, profiles, chronological `70/30` splits, and evaluation-only `label` into `outputs/training_prepared_features.parquet` and `outputs/training_feature_config.json`.
2. **Layer 1 — Rolling Z-Score (`calculate_rolling_zscore` / `run_rolling_zscore_from_prepared`):** Evaluates causal rolling deviations per `(dataset_id, service)`.
3. **Layer 2 — Isolation Forest (`train_and_evaluate_isolation_forest_from_prepared`):** Trains per-dataset `Pipeline(SimpleImputer("median"), RobustScaler(), IsolationForest(n_estimators=200, random_state=42))` models saved under `models/`.
4. **Detector Alignment & Combination (`align_detector_outputs` / `combine_detection_results` / `run_combined_detection_from_saved`):** Joins Layer 1 and Layer 2 on `(dataset_id, service, window_start)` and applies the 4-way decision matrix into `outputs/combined_detections.parquet`.
5. **Original Log Evidence Extraction (`build_evidence_index` / `extract_evidence_batch` / `run_evidence_extraction_from_saved`):** Binary-searches `(dataset_id, service)` logs in `[window_start, window_end)` and writes `outputs/anomaly_evidence.parquet`.
6. **Final JSON Assembly (`generate_final_anomalies_json_from_saved`):** Validates every incident against `core.schema.AnomalyRecord` and writes `data/processed/anomalies.json`.

---

## 3. Layer 1: Rolling Z-Score Methodology

- **Grouping & Causality:** Grouped by `(dataset_id, service)`. For each window at `t`, the baseline is strictly `[t - rolling_window, t)` (default `10min`), excluding `t` and all future timestamps, and ignoring stale observations older than `rolling_window`.
- **Standard & Robust Median/MAD Modes (`method="auto" | "standard" | "mad"`):**
  - `"standard"`: `(x - mean) / std`.
  - `"mad"`: `(x - median) / (1.4826 * MAD)` (falling back to window `std` if `MAD == 0` when >50% of baseline values match).
  - `"auto"` (default): Selects `"mad"` when training-split `|skew| >= 2.0`, otherwise `"standard"`.
- **Minimum History & Zero-Variance Safety:** Windows with `< min_periods` (`3`) observations in `[t - 10min, t)` are marked `rolling_z_status = "insufficient_history"` (`rolling_z_max = NaN`, never treated as normal `0.0`). Constant baselines use a train-only MAD/IQR fallback scale.
- **Directionality & Benign Burst Suppression:** Quality/error/latency/rarity metrics trigger on upward spikes (`"high"`); `log_volume` and `unique_templates` are bidirectional (`"both"`). When `>= 2` features exist and `log_volume` spikes alone while quality metrics stay normal (`|z| < 1.5`, `error_rate <= 0.02`), `benign_volume_burst` suppresses the alert (`77/80` suppressed bursts stayed `NORMAL`).

---

## 4. Layer 2: Isolation Forest Methodology

- **Per-Dataset Profiles:** Separate pipelines are trained for `14` ML-eligible datasets (`Spark` and `Windows` are excluded due to `< 15` training rows).
  - `general` (`log_volume`, `unique_templates`, `template_rarity`): `HDFS`, `HPC`, `HealthApp`, `Linux`, `Mac`, `OpenSSH`, `Proxifier`, `Thunderbird` (`Spark`, `Windows` excluded).
  - `error_aware` (`+ error_rate`): `Android`, `Apache`, `BGL`, `Hadoop`, `Zookeeper`.
  - `latency_aware` (`+ avg_latency`): `OpenStack` (`15/37` windows have `avg_latency` in `nova-api`; missing rows in `nova-compute`/`nova-scheduler` are median-imputed from train only).
- **Training Selection & Contamination:**
  - Unlabeled datasets (`12`): fitted on chronological `train` (`70%`) with `contamination=0.05`.
  - Verified normal baselines (`BGL`, `Thunderbird`): fitted exclusively on `label == 0` rows in `train` with `normal_contamination=0.01`.
- **Score Orientation:** `sklearn.ensemble.IsolationForest.decision_function(X)` returns lower/negative scores for outliers. We invert the sign and map monotonically via `1 / (1 + exp(8 * decision_function))` into `[0.0, 1.0]` (`> 0.5` when `predict == -1`). This is a **relative unusualness score**, not a probability of future failure.

---

## 5. Combined Detection & Severity Logic

Raw incompatible scores are never averaged. Detectors align on `(dataset_id, service, window_start)`:
- Neither flags → `NORMAL` (`LOW`, `is_flagged=False`)
- Z-Score only → `STATISTICAL_ANOMALY` (`HIGH` if `rolling_z_max >= 6.0`, else `MEDIUM`)
- Isolation Forest only → `MULTIVARIATE_ANOMALY` (`HIGH` if `if_score >= 0.75`, `MEDIUM` if `>= 0.58`, else `LOW`)
- Both flag → `COMBINED_ANOMALY` (`CRITICAL` if `(z_max >= 5.0 and if_score >= 0.70)` or `(error_rate >= 0.50 and z_max >= 4.0)`, else `HIGH`)

Honest attribution: `statistical_trigger_features` lists exact metrics exceeding Z-score thresholds, while Isolation Forest flags are explicitly labeled model-level (`multivariate_attribution`).

---

## 6. Evidence Extraction Approach

`build_evidence_index()` pre-indexes `data/processed/all_datasets_clean.parquet` by `(dataset_id, service)` sorted by `(timestamp, line_id)` (normalizing blank/null `service` to `"unknown"`). Each flagged anomaly queries `[window_start, window_end)` via binary search (`O(log N)`), deduplicates `(line_id, timestamp, raw_msg)`, prioritizes `CRITICAL`/`FATAL` > `ERROR` > `WARN` > other + rare templates, and returns up to `3` genuine log lines (`line_id`, `timestamp`, `service`, `level`, `severity`, `template_id`, `template`, `raw_msg`). Unmatched windows record `evidence_status = "unavailable"` without fabricating logs.

---

## 7. Evaluation Results & Known Limitations

- **Final Output Summary (`7,830` windows):** `560` flagged anomalies (`19` `CRITICAL`, `158` `HIGH`, `226` `MEDIUM`, `157` `LOW`; `51` `COMBINED_ANOMALY`, `353` `MULTIVARIATE_ANOMALY`, `156` `STATISTICAL_ANOMALY`) with `100.0%` evidence coverage (`1,324` genuine log lines).
- **Held-Out `BGL` Chronological Test Split (`415` windows: `37` pos, `378` neg):**
  - Rolling Z-Score alone (`88/415` had 10m baseline, `0/37` pos): `TP=0, FP=2, TN=376, FN=37`, `P=0.0000`, `R=0.0000`, `F1=0.0000`, `PR-AUC=0.0892`, `FPR=0.0053`, `Specificity=0.9947`.
  - Isolation Forest alone (`415/415`): `TP=1, FP=26, TN=352, FN=36`, `P=0.0370`, `R=0.0270`, `F1=0.0312`, `PR-AUC=0.1219`, `FPR=0.0688`, `Specificity=0.9312`.
  - Combined (`415/415`): `TP=1, FP=25, TN=353, FN=36`, `P=0.0385`, `R=0.0270`, `F1=0.0317`, `PR-AUC=0.1164`, `FPR=0.0661`, `Specificity=0.9339`.
- **Held-Out `Thunderbird` Test Split (`35` normal-only windows):** `FP=1, TN=34, FPR=0.0286, Specificity=0.9714` (one `ib_sm.x` volume drop `z = -6.02`). Positive-class metrics are omitted because there are `0` positive test examples.
- **Known Limitations:**
  1. **Low `BGL` recall (`0.0270`):** In the 2,000-line LogHub sample, `~13.7%` of normal `BGL` training windows already carry `ERROR`/`FATAL` levels (`error_rate = 1.0`), overlapping heavily with positive single-event windows across coarse 1-min aggregates, alongside 213-day drift.
  2. **Sparse rolling baselines (`70.86%` insufficient 10m history):** Multi-month 2k samples (`BGL`, `HPC`, `Linux`, `Mac`) have gaps `> 10min` between consecutive same-service logs; Rolling Z-Score safely abstains rather than using stale data.
  3. **Unlabeled regime shifts:** Elevated test flag rates on `OpenSSH` (`47.62%`), `Hadoop` (`46.15%`), `Linux` (`23.91%`), and `Proxifier` (`22.16%`) reflect temporal traffic/template shifts without ground-truth labels and must not be interpreted as verified true/false positives.

---

## 8. Input & Output File Locations

- **Inputs:** `data/processed/all_datasets_clean.parquet`, `outputs/window_features.parquet`, `outputs/model_ready_features.parquet`, `outputs/training_prepared_features.parquet`, `outputs/training_feature_config.json`
- **Saved Models:** `models/model_registry.json`, `models/<dataset_id>_isolation_forest.joblib` (`14` bundles)
- **Intermediate Outputs:** `outputs/combined_detections.parquet`, `outputs/combined_detection_summary.json`, `outputs/anomaly_evidence.parquet`, `outputs/evidence_extraction_summary.json`
- **Final Output:** `data/processed/anomalies.json`
- **Reports:** `reports/member3_progress_audit.md`, `reports/member3_training_data_preparation.md`, `reports/member3_rolling_zscore.md`, `reports/member3_isolation_forest.md`, `reports/member3_combined_detection.md`, `reports/member3_model_evaluation.md`, `reports/member3_evidence_extraction.md`, `reports/member3_schema_mapping.md`

---

## 9. How to Run the Pipeline & API

```powershell
# 1. Assemble final validated anomalies.json from Phase 5 & 7 outputs
python agents/anomaly_agent.py --from-saved

# 2. Or run end-to-end anomaly detection on custom/new Parquet files
python agents/anomaly_agent.py --features outputs/window_features.parquet --logs data/processed/all_datasets_clean.parquet --output data/processed/anomalies.json

# 3. Run the complete test suite
python -m pytest tests/test_parser.py tests/test_features.py tests/test_anomaly.py -v

# 4. Launch the FastAPI backend API
uvicorn app.app:app --host 0.0.0.0 --port 8000
```

---

## 10. API Endpoints & Response Contracts

- `GET /api/health` → `{"status": "ok", "mock": bool}`
- `GET /api/anomalies?profile=raw&severity=CRITICAL&service=...&q=...` → `{"total": int, "mock": bool, "anomalies": [...]}` sorted by `anomaly_score` descending.
- `GET /api/anomalies/{incident_id}?profile=raw` → single anomaly dict with `z_scores`, `trigger_reason`, and `evidence_logs` (`404` if not found).
- *(Backend/Frontend Note for Member 4:)* `frontend/src/App.jsx` currently initializes `profile = "openstack"`, whereas `app/routes/anomalies.py` enforces `Literal["raw", "bosch"]` (so `?profile=openstack` returns HTTP `422` until `App.jsx` defaults to `"raw"`). Also `/api/anomalies` does not yet expose `dataset_id`/`detection_type` filters or `limit`/`offset` pagination.

---

## 11. Integration Instructions for Team Members

- **Member 2 (`agents/feature_engine.py`):** Continue emitting `window_features.parquet` or `model_ready_features.parquet` with `dataset_id`, `service`, `window_start`, optional `window_end`/`primary_host`, and `NaN` (not `0`) for unavailable metrics.
- **Member 4 (`app/` & `frontend/`):** `data/processed/anomalies.json` is directly read by `app/store.py` (`data["anomalies"]`). Update `App.jsx` default `profile` from `"openstack"` to `"raw"`, and optionally add `dataset_id` filtering on `/api/anomalies` so `AnomalyTimeline.jsx` does not merge `HH:MM` buckets across multiple dates/datasets.
- **Member 5 (`run_day1.py`):** Import and call:
  ```python
  from agents.anomaly_agent import run_anomaly_detection
  report = run_anomaly_detection(
      features_path="outputs/window_features.parquet",
      logs_path="data/processed/clean_logs.parquet",
      output_path="data/processed/anomalies.json",
  )
  ```
  All records validate cleanly against `core.schema.AnomalyRecord`.
