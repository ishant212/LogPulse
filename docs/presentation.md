# LogPulse — 5-minute presentation outline

## Slide 1 — Problem (30 s)
Mixed-format system logs are too large to read, and incidents are found late.
LogPulse turns raw logs into anomalies, correlated incidents and next actions, with the log lines as evidence.

## Slide 2 — Agents (45 s)
| Agent | Input | Output |
|---|---|---|
| Parser | raw log files | one canonical schema |
| Feature | events | per-service 1-minute metrics |
| Anomaly | metrics | scored anomalies with evidence lines |
| Triage (LangGraph) | one anomaly | cause hypothesis and actions |
| Correlation | anomalies | groups, origin service, timeline |
| Advisor (LangGraph) | a question | grounded answer with sources |

Template novelty scoring sits between detection and triage. Everything runs locally with Ollama.

## Slide 3 — Live demo (2 min 30 s)
1. **Telemetry:** the loaded logs and service health.
2. **Anomaly & Evidence:** open a critical incident and show its raw lines. Run triage once *before* presenting; the first run is slow.
3. **Causal Graph:** choose the OpenStack dataset, click `GRP-0001`, show `nova-api -> nova-compute`.
4. **Predictions & Risk:** choose BGL, open a HIGH risk, show why and what next.
5. **Advisor:** ask "What's with my logs?", then a follow-up, then "What should I implement next?". Warm the model with one question beforehand.

## Slide 4 — Honest limits (45 s)
- Detection recall is low on the labelled BGL sample.
- Correlation shows likely, not proven, causes; the dependency map is illustrative.
- The forecast is a trend toward a usual limit, not a failure prediction.
- The logs carry no CPU or memory metrics.

## Slide 5 — Next (30 s)
Real topology and metrics, calibrated failure prediction, and more labelled data.
