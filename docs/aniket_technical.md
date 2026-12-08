# Tab 3 and tab 5 — how they work, in full

For technical questions. Do not recite it.

---

# Tab 3 — Connections & Forecast

## Files
| File | Role |
|---|---|
| `frontend/src/pages/CausalForecast.jsx` | the page and its controls |
| `frontend/src/components/CausalGraph.jsx` | draws the graph in SVG |
| `app/routes/graph.py` | `/api/graph` and `/api/forecast` |
| `agents/correlation_agent.py` | grouping, scoring, origin, timeline |
| `agents/forecast.py` | trend projection |
| `config/service_dependencies.json` | service context and dependencies |

## Request flow

```mermaid
sequenceDiagram
    participant U as Browser (tab 3)
    participant G as /api/graph
    participant F as /api/forecast
    participant C as Correlation agent
    participant T as Forecast

    U->>G: dataset_id, group_id
    G->>G: load or compute anomalies and measurements
    G->>C: run_correlation(anomalies, measurements)
    C-->>G: nodes, edges, groups, timeline
    G-->>U: JSON, draw graph and timeline
    U->>F: dataset_id, as_of, service, metric, horizon
    F->>T: rank_risks and forecast_metric
    T-->>F: risk per service, chart points
    F-->>U: JSON, draw chart
```

## Where the data comes from
- **Loaded data:** the saved `anomalies.json` and `window_features.parquet` from your upload.
- **Another dataset (e.g. OpenStack):** on first click the backend runs the feature and anomaly
  agents on that dataset's parsed file, keeps the result in memory and writes nothing to disk.
  A lock stops two requests computing it at once.
- Correlation is **recalculated on every request**; the page does not read `correlations.json`.

## Correlation agent, step by step
1. **Normalise.** Each anomaly becomes an event: id, dataset, service, time, severity, score,
   reason and evidence line numbers. Events without a readable time are skipped.
2. **Enrich.** Adds `environment`, `version`, `tier`, `depends_on`, `dependents`.
   HDFS class names are mapped to namenode and datanode; unknown services get defaults.
3. **Group.** Sorted by dataset and time. An event joins the group if it starts within 10 minutes
   of the group's **first** event. Datasets are never mixed. Only groups of two or more count.
   A group with one service is labelled `single_service`, otherwise `cross_service`.
4. **Score every pair** in a group:

   `confidence = 0.20 + 0.30 × (1 − gap/600s) + dependency + order`, capped at 0.95

   - dependency: 0.35 direct, 0.20 indirect (found by walking the dependency map)
   - order: 0.15 if the upstream service was not later than the downstream one
5. **Label the link:** `causal_dependency` (upstream first), `dependency_out_of_order`
   (downstream first, negative lag, no order bonus), `temporal` (same time, no dependency).
6. **Merge edges.** Same source, target and type become one edge: highest confidence, its lag,
   and a count of supporting pairs.
7. **Origin.** The earliest service that has no upstream service in the group which moved first.
   A tie goes to the one with more services depending on it.
8. **Group confidence** is the average over its cross-service pairs (70% for OpenStack GRP-0001,
   while the strongest edge is 82%).
9. **Timeline.** All anomalies plus sharp changes near them: error share up by 50 points,
   warnings at least 3 and tripled, volume at least 10 and tripled, latency doubled.
   The page receives at most 300 entries.

**Timing limit:** anomalies are stamped per minute, so order within one minute is unknown.

## Forecast, step by step
1. **Choose "now":** the time you clicked, otherwise the latest anomaly.
2. Take that service's previous **30 minutes**, one value per minute. A minute without logs is
   zero for counts; latency is left empty.
3. Need at least **4 minutes with real data**, otherwise "insufficient data".
4. **Least-squares line:** slope, intercept and R².
5. **95% band:** `1.96 × s × √(1 + 1/n + (x − x̄)² / Σ(x − x̄)²)`, where `s` is the spread of
   the errors. It widens further into the future.
6. **Usual limit:** 95th percentile of the service's values up to "now" (at least 1 for counts).
7. **Time to breach:** first future minute where the line passes the limit, only if the slope is
   positive and R² ≥ 0.3. Already above counts as zero.
8. **Risk:** HIGH if already above with a reliable rising trend, or breach within 5 minutes;
   MEDIUM if above or breaching later; LOW otherwise.
9. **Risk by service:** every service active in the last 30 minutes, showing its worst measure.
10. Values after "now" are drawn in grey and are **never used** in the fit.

## The screen
Boxes are placed left to right by dependency depth, or in a circle when links are only
time-based. Line thickness shows how many pairs support a link. Clicking a group redraws the
graph for that group, sets "now" to its end and forecasts its riskiest service.

---

# Tab 5 — Ask the Advisor

## Files
| File | Role |
|---|---|
| `frontend/src/pages/Advisor.jsx` | chat screen, history, progress |
| `frontend/src/api/client.js` | reads the streamed answer |
| `app/routes/advisor.py` | `/api/advisor/chat`, `/api/advisor/dataset` |
| `agents/advisor_agent.py` | LangGraph routing, report, steps, AI comment |

## Request flow

```mermaid
sequenceDiagram
    participant U as Browser (tab 5)
    participant A as /api/advisor/chat
    participant G as Advisor graph
    participant L as Ollama

    U->>A: message, recent history, progress
    A->>A: read log lines, anomalies, correlations, predictions
    A->>G: question + facts
    G->>G: route
    G-->>U: meta (intent, sources, progress)
    G-->>U: report or next step (instant)
    opt full report about the log
        G->>L: facts + question
        L-->>U: comment, streamed word by word
    end
    G-->>U: done (who answered)
```

## What the browser sends
The question (up to 2,000 characters), recent messages, and **progress**: the current problem,
those done, those skipped and how many times you said "still failing". The server keeps no chat
memory; conversations are stored in the browser.

## Facts, computed fresh for every question
- Reads all ingested lines: file name, line count, time range, errors, warnings, busiest services.
- **Problems:** ERROR, CRITICAL, FATAL and SEVERE lines (warnings if there are none), grouped by
  service and message type, top 10 by count, with first 3 line numbers and the node if it repeats.
- Adds anomalies, cross-service groups, and HIGH or MEDIUM predictions for the same dataset
  (flagged weak below 50% confidence).

## Routing (LangGraph)

```mermaid
flowchart TD
    Q["question"] --> R{"route"}
    R -->|"project words or off topic"| O["out_of_scope:<br/>decline"]
    R -->|"done, still, next, how<br/>and a problem is open"| S["next_step"]
    R -->|"otherwise"| P["log_report"]
```

Routing uses **keyword patterns**, not the AI, so it is instant and predictable.

## Report
- Overview, then up to 4 problems, each with message, line numbers, possible meaning and action.
- **Start here:** the most frequent problem not yet done. A prediction never overrides it.
- Naming a service filters to it. Naming `INC-0001` shows that incident's lines.
- Advice rules cover six fault types: memory or processor, program load, network, access,
  software crash, storage. Anything else gets "no rule for this".

## Next step

| You say | What happens |
|---|---|
| done, fixed, checked | marked done, move to the next problem |
| next, skip | moved on, **not** marked done |
| still failing, did not work | same problem, a different step each time, then "hand to the owner" |
| how, explain, steps | numbered steps for the current problem |

## AI comment
- `llama3.2:3b` on Ollama: temperature 0.1, context 4,096, at most 220 tokens, kept loaded 30 min.
- Told to use only the given facts, state no new numbers and call causes "possible".
- Skipped for: declined questions, step replies, and CPU, RAM or disk-usage questions.
- A free follow-up gets a short reply about the current problem, not the whole report again.
- If Ollama fails, the report is already on screen.

## Safety
Log text has control characters removed and passwords, tokens, keys and e-mail addresses masked,
then is wrapped in "untrusted log evidence" tags so the model treats it as data. This lowers the
risk of instructions hidden in a log; it does not remove it. At most two answers run at once.

---

# Tab 3 and tab 5 in one diagram

```mermaid
flowchart TB
    LOG[/"Ingested log file"/] --> DATA[("Processed data<br/>log lines, per-minute measurements,<br/>anomalies, predictions")]
    DEP[/"Service dependency map"/] --> CORR

    DATA --> CORR["Correlation agent<br/>enrich, group, score,<br/>find likely origin"]

    subgraph T3["TAB 3 — Connections and Forecast"]
        direction TB
        G["Evidence graph<br/>and correlated groups"]
        TL["Event timeline"]
        FC["Trend forecast<br/>line fit on last 30 minutes"]
        RS["Forecast chart<br/>and risk by service"]
        FC --> RS
    end

    CORR --> G
    CORR --> TL
    DATA --> FC

    subgraph T5["TAB 5 — Ask the Advisor"]
        direction TB
        Q["Your question"] --> R{"Advisor agent<br/>LangGraph route"}
        R -->|"about the log"| REP["Report<br/>problems, line numbers, advice"]
        R -->|"done, still failing,<br/>how, next"| STEP["Next step"]
        R -->|"off topic"| NO["Decline"]
        REP --> LLM["Short AI comment<br/>llama3.2 on Ollama"]
        LLM --> ANS["Answer on screen"]
        REP --> ANS
        STEP --> ANS
        NO --> ANS
        ANS -->|"remembers progress"| Q
    end

    DATA -->|"facts"| REP
    DATA -->|"facts"| STEP
    CORR -->|"connected problems"| REP
```
