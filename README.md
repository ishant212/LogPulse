# LogPulse — Predictive Incident Intelligence

Dataset-agnostic log parsing, feature engineering, anomaly detection, and React dashboard served by a FastAPI backend.

## Structure

- `agents/` — Parsing, feature engineering, and anomaly detection agents
- `core/` — Canonical schema, configuration, and validators
- `app/` — FastAPI backend API serving the React dashboard
- `frontend/` — React (Vite) dashboard UI
- `config/` — Service aliases and runtime settings
- `data/` — Sample, raw, and processed datasets
- `outputs/` & `reports/` — Pipeline artifacts and validation reports
- `tests/` — Unit and pipeline integration tests
