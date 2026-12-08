# Aniket — tab 3 and tab 5

**Speak** the quoted text. Text in *italics* is what to click. Parts marked **[skip if short of time]** can be dropped.

---

## Tab 3 — Connections & Forecast (Day 2, item 1: correlate and enrich)

*Open tab 3. Change **Dataset** to **OpenStack**.*

> "The previous tab showed unusual minutes one by one. In a real outage one fault causes many alerts,
> so the next question is: which of these belong together, and where did it start? That is our
> Correlation agent. Our supercomputer log has no chain between services, so I am showing our cloud
> sample, OpenStack."

*Click **GRP-0001**.*

> "The agent does three things. First, it **correlates**: anomalies that begin within ten minutes of
> each other form a group. Here six anomalies across two services became one incident.
> Second, it **enriches** each one with context: environment, version, tier and what the service
> depends on."

*Hover over the nova-api box.*

> "Third, it works out direction. nova-api had trouble first, and nova-compute, which depends on it
> through the scheduler, followed 60 seconds later. We score that link 82% and mark nova-api as the
> likely origin. Red is the likely source, orange is affected. We say likely, because timing and
> dependencies suggest a cause but do not prove it."

*Scroll to the **Event timeline**.*

> "Here is the same story as a timeline, in order, with the reason for every event."

*Scroll to the **Forecast** chart.* **[skip if short of time]**

> "We also look ahead. This fits a trend to the previous 30 minutes. Solid blue is what happened,
> dashed blue is the projection, the shaded area is the uncertainty and the orange line is the level
> this service rarely exceeds. nova-compute is above it, so it is Medium. The trend is weak, and the
> screen says so. The grey line shows what really happened next: it came back down."

### How tab 3 works

```mermaid
flowchart TD
    D["Dataset chosen on screen"] --> A["Anomalies<br/>(from Anomaly agent)"]
    D --> F["Per-minute measurements<br/>(from Feature agent)"]
    CFG[/"service_dependencies.json<br/>who depends on whom"/] --> E

    subgraph CORR["Correlation agent"]
        direction TB
        E["1. Enrich<br/>environment, version, tier"] --> G["2. Group<br/>within 10 minutes"]
        G --> S["3. Score each pair<br/>time + dependency + order"]
        S --> R["4. Pick likely origin"]
    end

    A --> E
    R --> API1["/api/graph"]
    F --> API1
    API1 --> V1["Evidence graph"]
    API1 --> V2["Correlated groups"]
    API1 --> V3["Event timeline"]

    F --> FC["Trend forecast<br/>line fit on last 30 minutes"]
    FC --> API2["/api/forecast"]
    API2 --> V4["Forecast chart<br/>and risk by service"]
```

### How the 82% is made

```mermaid
flowchart LR
    B["Base<br/>0.20"] --> T["Close in time<br/>60s of 10 min<br/>+0.27"]
    T --> DEP["Indirect dependency<br/>via scheduler<br/>+0.20"]
    DEP --> O["Upstream moved first<br/>+0.15"]
    O --> TOT["Confidence 0.82"]
```

A direct dependency adds 0.35 instead of 0.20. The score is capped at 0.95.

---

## Tab 5 — Ask the Advisor (Day 2, item 4: advisor agent)

*Open tab 5. Click **New conversation**.*

> "During an outage nobody wants to read charts. They want to ask. This is our Advisor agent.
> It answers only about the log file we ingested."

*Click **What should I fix first?***

> "Notice the facts appear immediately. They are computed by code from our file, not written by AI:
> the size, the errors, and the main problems, each with line numbers as evidence, what it possibly
> means and what to do. The priority is 60 memory-translation errors, all from a single node, so
> test that node first. It also brings in the predicted risks. Then a local AI model adds a short
> comment, clearly labelled, and told to use only these facts."

*Wait for it to finish. Type **done, what next?***

> "It remembers the conversation. It marks that one done and moves to the next problem. It is honest
> too: it says it cannot confirm the fix from this file."

*Type **how do I do that?*** then ***it is still failing***

> "I get concrete steps, and if they do not work, it gives a different one instead of repeating itself."

*Type **Why is CPU high?*** **[skip if short of time]**

> "And this is the question from the problem statement. Our logs contain no CPU readings, so it says
> that instead of inventing an answer. Everything runs on this laptop, so no log ever leaves it."

### How tab 5 works

```mermaid
flowchart TD
    Q["Your question<br/>+ where we are in the conversation"] --> API["/api/advisor/chat"]

    subgraph DATA["Facts from the ingested file"]
        direction LR
        L["Log lines"]
        AN["Anomalies"]
        CO["Correlations"]
        PR["Predictions"]
    end

    subgraph ADV["Advisor agent (LangGraph)"]
        direction TB
        RT{"route"}
        RT -->|"about the log"| REP["Report<br/>problems, line numbers, advice"]
        RT -->|"done / still failing / how / next"| STEP["Next step<br/>continue from last problem"]
        RT -->|"not about the log"| NO["Politely decline"]
    end

    API --> RT
    DATA --> REP
    DATA --> STEP
    REP --> LLM["Local AI comment<br/>llama3.2 on Ollama"]
    LLM --> UI["Answer streams to the screen"]
    REP --> UI
    STEP --> UI
    NO --> UI
    UI -->|"browser remembers progress"| Q
```

---

## Likely questions

| Question | Answer |
|---|---|
| How do you know nova-api caused it? | We do not claim certainty. It moved first, nova-compute depends on it, and we show the 82% score. |
| Where do dependencies come from? | A configuration file with example values. In production, a service registry or tracing. |
| Is this graph analysis done by AI? | No. It is rules, so every link can be explained. |
| Why ten minutes? | A practical window for related failures. It is configurable. |
| Does the AI make the facts up? | No. Code produces the facts and advice. The model only comments, and can be wrong. |
| Why does it not answer general questions? | On purpose. It stays on your log so it cannot drift into made-up answers. |
| Why a small model? | It is fast enough on a laptop and keeps data private. |
| What if the model is down? | The full report still appears. Only the comment is missing. |

## Before you go on

- Ingest `BGL_2k.log` before tab 5, because the advisor reads whatever was ingested last.
- Ask the advisor one question before the judges arrive, then click **New conversation**.
- If you are slow on stage, talk through the facts on screen; they are already complete.
