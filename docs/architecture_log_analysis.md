# LogPulse — log analysis and Day 2 architecture

```mermaid
flowchart TB
    SRC[/"Raw log files<br/>OpenStack, HDFS, BGL, Linux, Apache and more"/]

    subgraph D1["DAY 1 — Log analysis"]
        direction LR
        P["Parse<br/>one common format<br/>Drain3 message types"]
        F["Measure<br/>per service, per minute<br/>volume, errors, warnings, latency"]
        A["Detect<br/>Z-score, gradual drift,<br/>Isolation Forest"]
        N["Confirm<br/>unusual-message score"]
        P --> F --> A --> N
    end

    subgraph D2["DAY 2 — Brain and advisor"]
        direction LR
        C["1. Correlate and enrich<br/>service context, groups,<br/>likely origin, timeline"]
        R["2. Predict and score risk<br/>trend rules<br/>High / Medium / Low"]
        M["3. Recommend<br/>actions, confidence,<br/>impact, recovery estimate"]
        C --> R --> M
    end

    subgraph ASK["On request — local AI"]
        direction LR
        T["Explain an incident<br/>triage agent"]
        V["4. Advisor agent<br/>questions about your log,<br/>answers with evidence"]
    end

    subgraph UI["5. End-to-end dashboard"]
        direction LR
        U1["System Overview"]
        U2["Problems Found"]
        U3["Connections and Forecast"]
        U4["Predictions and Risk"]
        U5["Ask the Advisor"]
    end

    DB[("Parquet and JSON files<br/>queried with DuckDB")]
    LLM{{"Ollama on this computer"}}
    ORC(["LangGraph orchestrator<br/>runs Day 1 and Day 2 in order"])

    SRC --> D1
    ORC -.-> D1
    ORC -.-> D2
    D1 --> D2
    D1 --> DB
    D2 --> DB
    DB --> UI
    DB --> ASK
    ASK <--> LLM
    ASK --> UI
```

## Day 2 items

| Item on the slide | What we built | Limit |
|---|---|---|
| 1. Correlate and enrich events | Groups related anomalies, adds service details, builds a graph and timeline | Service details and dependencies are example values |
| 2. Predict incidents and failures | Risk score and High/Medium/Low from recent trends | Rules, not a trained ML model; accuracy not measured |
| 3. Actionable recommendations | Ranked actions with confidence, impact and recovery time | Recovery time is a preset estimate |
| 4. Advisor agent | Answers questions about the ingested log file | The local model can be wrong |
| 5. End-to-end demonstration | Upload runs the whole pipeline into a five-tab dashboard | AI explanation runs only when asked |
