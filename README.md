# LogPulse — Predictive Incident Intelligence

Local, dataset-agnostic log intelligence: parsing, anomaly detection, event correlation,
triage and an advisor chatbot, served by a FastAPI backend and a React dashboard.

## Run it

Needs Python 3.11, Node 20+ and [Ollama](https://ollama.com) with `qwen3:8b` (triage) and
`llama3.2:3b` (advisor chat; change `advisor_model` in `config/settings.json` to use another).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama serve                                          # separate terminal
.venv/bin/uvicorn app.app:app --port 8000             # separate terminal
cd frontend && npm install && npm run dev             # http://localhost:5173
```

With Docker (Ollama on the host): `docker compose up --build`.

## Workflow

```bash
.venv/bin/python run_day1.py --input path/to/file.log
```

parse → window features → anomaly detection → template novelty → triage → correlation.
Results go to `data/processed/`. The dashboard's upload button runs the same pipeline.

## Dashboard

1. **Telemetry & Baselines** — volume, error rate, log templates, service health
2. **Anomaly & Evidence** — incidents with raw log lines and on-demand triage
3. **Causal Graph & Forecast** — correlated groups, evidence graph, trend forecast, timeline
4. **Predictions & Risk** — saved risk scores, evidence metrics and recommended actions
5. **Advisor** — questions about the logs or the project, with sources

## Advisor

`agents/advisor_agent.py` routes each question with LangGraph. Log questions get matching
incidents, evidence lines, correlations and forecasts. Project questions get requirement status
(`config/requirements.json`, checked against the code) plus BM25 retrieval over docs and source.
Progress and "what next" questions are answered directly from those checks, without the model.
Conversations are stored in the browser. Without Ollama it returns a rule-based answer.

## Structure

- `agents/` — parser, feature, anomaly, novelty, triage, correlation, forecast, advisor
- `app/` — FastAPI routes and the DuckDB query layer
- `frontend/` — React (Vite) dashboard
- `core/` — schema, configuration, validators
- `config/` — settings, service aliases, dependencies, requirements
- `tests/` — run with `.venv/bin/python -m pytest`

Anomaly detection details are in [README_ANOMALY.md](README_ANOMALY.md).
