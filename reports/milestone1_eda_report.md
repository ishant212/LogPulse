# LogPulse — Milestone 1 (Setup & Exploration) EDA Report

## 1. Corpus Overview
- **Source corpus:** 16 LogHub datasets under `loghub-master/` (`*_2k.log`), **32,000** total log events (`2,000` per dataset).
- **Canonical schema (`core/schema.py`):** 16 columns (`10` core + `6` metadata), `100.0%` timestamp coverage across all 16 datasets (`0` dropped events during feature engineering).
- **Windowed aggregation (`agents/feature_engine.py`, `1min` UTC tumbling windows):** `7,830` `(dataset_id, service, window_start)` rows across `16` datasets and `273` discovered services.
- **Shared sample (`data/sample/sample_logs.json`):** `50` multi-format canonical rows (`10` each from `OpenStack`, `HDFS`, `BGL`, `Linux`, and `Apache`).

## 2. Per-Dataset Schema & Baseline Metrics (`1min` Windows)

| Dataset | Format | Services | Templates | Windows | Mean Vol/Win | Mean Error Rate | Mean Template Rarity | Mean Latency (ms) | Ground-Truth Labels |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Android** | `android` | 19 | 161 | 57 | 35.09 | 0.003 | 3.04 | N/A | None |
| **Apache** | `apache` | 1 | 6 | 297 | 6.73 | 0.274 | 1.30 | N/A | None |
| **BGL** | `bgl` | 5 | 106 | 1,382 | 1.45 | 0.215 | 2.64 | N/A | 2,000 (`143` anom events) |
| **HDFS** | `hdfs` | 4 | 16 | 1,159 | 1.73 | 0.000 | 1.31 | N/A | None |
| **HPC** | `hpc` | 11 | 46 | 1,820 | 1.10 | 0.000 | 1.16 | N/A | None |
| **Hadoop** | `hadoop` | 30 | 101 | 84 | 23.81 | 0.083 | 2.86 | N/A | None |
| **HealthApp** | `healthapp` | 1 | 312 | 145 | 13.79 | N/A | 3.20 | N/A | None |
| **Linux** | `syslog` | 30 | 111 | 306 | 6.54 | 0.000 | 1.66 | N/A | None |
| **Mac** | `syslog` | 66 | 304 | 1,457 | 1.37 | 0.754 | 3.29 | N/A | None |
| **OpenSSH** | `syslog` | 1 | 23 | 67 | 29.85 | 1.000 | 2.65 | N/A | None |
| **OpenStack** | `openstack` | 3 | 32 | 37 | 54.05 | 0.000 | 2.56 | 235.56 | None |
| **Proxifier** | `proxifier` | 32 | 38 | 584 | 3.42 | N/A | 1.85 | N/A | None |
| **Spark** | `spark` | 13 | 33 | 19 | 105.26 | 0.000 | 2.54 | N/A | None |
| **Thunderbird** | `thunderbird` | 64 | 182 | 115 | 17.39 | N/A | 3.96 | N/A | 2,000 (`0` anom events) |
| **Windows** | `windows` | 2 | 46 | 13 | 153.85 | 0.000 | 4.23 | N/A | None |
| **Zookeeper** | `zookeeper` | 1 | 46 | 288 | 6.94 | 0.009 | 4.25 | N/A | None |

## 3. Key Milestone 1 Findings

1. **Feature availability & sparsity across heterogeneous logs:**
   - `log_volume`, `unique_templates`, and `template_rarity` have **100% window coverage** (`7,830 / 7,830` windows).
   - `error_rate` is available for `3,465 / 7,830` windows (`44.25%`); `HealthApp`, `Proxifier`, and `Thunderbird` omit severity tokens and remain `NaN`.
   - `avg_latency` is available **only** in `OpenStack` (`15 / 7,830` windows; range `201.23–263.91 ms`, mean `235.56 ms`).
2. **BGL normal vs. anomalous window separation (ground-truth baseline):**
   - **Normal (`label=0`, `1,257` windows):** `mean_vol=1.47`, `mean_err_rate=0.1368`, `mean_rarity=2.598`, `mean_uniq_tpl=1.05`.
   - **Anomalous (`label=1`, `125` windows):** `mean_vol=1.21`, **`mean_err_rate=1.0000`**, **`mean_rarity=3.013`**, `mean_uniq_tpl=1.06`.
   - **Takeaway for Member 3:** Volume alone does not distinguish BGL incidents (`1.21` vs `1.47`); `error_rate` + `template_rarity` provide the primary separation signal.
3. **OpenStack `2k` limitation & caution on sparse-level syslogs:**
   - `OpenStack_2k.log` contains `1,969` `INFO` and `31` `WARN` lines (`0` `ERROR`s, `0` HTTP `5xx`, `0` anomaly labels), so Milestone 2 OpenStack validation requires either the full labeled OpenStack LogHub dataset (`openstack_abnormal.log` + `anomaly_label.csv`) or pairing with labeled `BGL`.
   - In `OpenSSH` and `Mac`, only lines containing explicit error keywords have non-null `level` (`2.4%` and `9.3%`), making `error_rate` over non-null levels high (`1.000` and `0.754`); Member 3 should calibrate thresholds per dataset and account for `level` coverage.
4. **Compact model feature set (`outputs/model_ready_features.parquet`):**
   - `COMPACT_MODEL_FEATURES`: `["log_volume", "error_rate", "unique_templates", "template_rarity", "avg_latency"]` (`7,830` rows, excluding redundant/ultra-sparse `error_count`, `warning_count`, `max_latency`, `p95_latency`, `http_5xx_count`, `http_failure_rate`).
