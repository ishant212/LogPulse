# LogPulse agents

| # | Agent | What it does | Takes | Gives |
|---|---|---|---|---|
| 1 | **Parser** | Reads different log formats and turns them into one common format | raw log file | clean log lines |
| 2 | **Feature** | Measures each service minute by minute: volume, errors, warnings, rare messages, latency | clean log lines | per-minute measurements |
| 3 | **Anomaly** | Finds minutes that behave unlike normal and keeps the log lines as proof | measurements and lines | anomalies with severity |
| 4 | **Correlation** | Groups related anomalies and suggests which service started it | anomalies | groups, graph, timeline |
| 5 | **Prediction** (LangGraph) | Rates each service High, Medium or Low risk and recommends actions (with optional AI analysis) | measurements, anomalies, dependency links | risks and actions |
| 6 | **Triage** (LangGraph) | Explains one incident: likely cause, impact, next steps | one anomaly | AI explanation |
| 7 | **Advisor** (LangGraph) | Answers questions in plain language, with evidence | question and results | answer with sources |

**Orchestrator (LangGraph):** the controller. It runs the agents in order and decides which steps to skip, using fixed rules.

**Supporting steps:** novelty scoring (a second check on each anomaly) and a simple trend forecast for the graph page.

## How they work together

```mermaid
flowchart TB
    LOG[/"Log file"/]
    ORC{{"LangGraph Orchestrator<br/>controls the order"}}

    subgraph AUTO["Runs automatically on upload"]
        direction TB
        P["1. Parser Agent"]
        F["2. Feature Agent"]
        A["3. Anomaly Agent<br/>+ novelty check"]
        C["4. Correlation Agent"]
        R["5. Prediction Agent<br/>LangGraph"]

        P -->|"clean log lines"| F
        P -->|"log lines as proof"| A
        F -->|"per-minute measurements"| A
        A -->|"anomalies"| C
        F -->|"measurements"| C
        C -->|"dependency links"| R
        A -->|"anomalies"| R
        F -->|"measurements"| R
    end

    subgraph ASKED["Runs when you ask"]
        direction LR
        T["6. Triage Agent<br/>LangGraph"]
        V["7. Advisor Agent<br/>LangGraph"]
    end

    UI["Dashboard"]
    LLM[("Ollama<br/>local AI models")]

    LOG --> P
    ORC -.-> AUTO
    A -->|"one anomaly"| T
    A -->|"anomalies"| V
    C -->|"groups"| V
    R -->|"risks"| V

    A -->|"problems"| UI
    C -->|"graph and timeline"| UI
    R -->|"risks and actions"| UI
    UI -->|"Run Qwen Analysis"| R
    UI -->|"Explain with AI"| T
    UI -->|"question"| V
    T -->|"explanation"| UI
    V -->|"answer with evidence"| UI

    R <--> LLM
    T <--> LLM
    V <--> LLM
```

1. You upload a log file.
2. The orchestrator runs Parser, Feature, Anomaly, Correlation and Prediction, each using the earlier results.
3. The dashboard shows what is wrong, how it is connected and what may happen next.
4. When you ask, Prediction runs Qwen risk analysis on a service, Triage explains an incident, and the Advisor answers questions.
