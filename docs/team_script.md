# LogPulse team script

Each person has **Say** (spoken in the demo, about 75 seconds) and **Know** (for judge questions; do not recite it).

| Order | Speaker | Part |
|---|---|---|
| 1 | Arisha | Problem and architecture (diagram) |
| 2 | Ishant | Tab 1 System Overview, tab 2 Problems Found |
| 3 | Aniket | Tab 3 Connections & Forecast |
| 4 | Mahak | Early detection and prediction (tab 4) |
| 5 | Aniket | Tab 5 Ask the Advisor, and close |

All numbers below are for `BGL_2k.log`.

---

## 1. Arisha — problem and architecture

### Say
"When a system fails, the evidence is buried in thousands of log lines, in a different format for every product. LogPulse turns those lines into answers: what is wrong, what is connected, what is at risk and what to do first, always with the log lines as proof. It runs entirely on this laptop, so no log leaves the machine.

Looking at the diagram: we have seven agents. When a log is uploaded, a LangGraph orchestrator runs five of them in order. The Parser turns raw text into one common format. The Feature agent measures every service minute by minute. The Anomaly agent finds minutes that behave unlike normal. The Correlation agent works out which problems are related. The Prediction agent rates each service's risk and recommends actions.

The other two run only when a person asks. The Triage agent explains a single incident, and the Advisor answers questions in plain language. Both use local AI models through Ollama. Behind the dashboard is a FastAPI backend, and results are stored as Parquet and JSON files that we query with DuckDB. Ishant will now show it working."

### Know
**What an agent is here.** Each is a module with one job, a defined input and a defined output. They do not chat with each other. The orchestrator keeps a shared state and passes each result to the next step.

**What LangGraph does.** `agents/orchestrator.py` is a graph of steps: parser, feature engine, anomaly detector, novelty check, optional triage, correlation, prediction. Two decisions are conditional: if nothing is unusual, it skips to correlation; AI triage runs only if switched on (off during upload, so upload takes seconds). The decisions are fixed rules. No AI model chooses which agent runs, so never call it a "supervisor agent". Triage and Advisor are also small LangGraph graphs.

**Why no database server.** The data is written once per upload and then only read, so Parquet files with DuckDB are enough, with nothing to install or administer. For live streaming we would move to a real log store.

**Stack.** Python, pandas, scikit-learn, Drain3, LangGraph, FastAPI, DuckDB, React with Vite, Ollama (`qwen3:8b` for triage, `llama3.2:3b` for the advisor).

---

## 2. Ishant — tab 1 System Overview and tab 2 Problems Found

### Say, tab 1 (after clicking Ingest .log)
"These are 2,000 lines from the Blue Gene/L supercomputer. The upload takes a few seconds. The parser first detects the format from a sample of lines, then extracts the time, service, node, severity and message from each one. Using the Drain3 algorithm it replaces changing parts, such as addresses and numbers, with a placeholder, so thousands of lines collapse into 106 message types. That is why the 10 commonest types cover 76% of all lines.

Here we see 5 components and 395 errors or fatals. On the right is component health, counted over every line: app and mmcs write nothing but errors."

### Say, tab 2 (click CRITICAL, then INC-0055)
"We then cut time into one-minute slices per service and measure each: line count, error share, warning share, number of message types, how rare the messages are, and response time where logged. A slice is flagged by three checks: a sudden jump compared with the previous ten minutes, a slow creeping rise, and an Isolation Forest model that spots an unusual combination.

This critical one has 9 times the usual variation in volume and errors, the model agrees, and the messages are rare. Below are the actual lines, 255 to 257."

### Know

**Data flow.** Upload → file saved to `data/raw` (limit 50 MB) → orchestrator → `clean_logs.parquet` → `window_features.parquet` → `anomalies.json`, `correlations.json`, `predictions.json` → FastAPI → React. Overview counts are SQL queries run by DuckDB on the Parquet file.

**Format detection.** 14 format adapters (OpenStack, BGL, HDFS, Linux, Apache and others) each score a sample of 25 lines; the best wins if it scores at least 0.5, otherwise a generic parser is used. JSON and CSV are accepted by extension. Files are read in chunks of 5,000 lines. Times are converted to UTC, and a missing year is inferred.

**Drain3.** A parse tree (depth 4, similarity threshold 0.5). Request IDs, block IDs, IP addresses, long hex values and numbers are masked first. Output: `template_id` and `template`.

**Features.** One row per service per minute: 2,000 lines give 1,382 rows. `error_rate` counts ERROR, CRITICAL and FATAL. `template_rarity` is −log((count of this message + 1) / (all messages + number of types)), computed only from earlier events, so the future never leaks in.

**Check 1, rolling Z-score.** Compares a minute with the previous 10 minutes of the same service, excluding itself. Needs at least 3 earlier points, otherwise it abstains. Flags at 3 or more. Uses median and median absolute deviation instead of mean and standard deviation when the data is very skewed. A jump in volume alone, with errors normal, is treated as harmless traffic.

**Check 2, gradual drift.** Catches slow rises that never jump: a smoothed average (EWMA), a running sum of small excesses (CUSUM), and a trend line with R² of at least 0.75. A silence over 30 minutes restarts its baseline. **Note for you:** this was changed because it flagged 779 of 1,382 minutes; it now flags far fewer (80 anomalies in total on this file).

**Check 3, Isolation Forest.** 200 trees, fixed random seed, one model per dataset, with median filling and robust scaling. It isolates points with random splits; unusual points need fewer splits. **Where the data has labels, as BGL does, it trains only on windows labelled normal.** Without labels it first trims the most unusual 5% and trains on the rest. Labels are never used as input features.

**Severity.** CRITICAL: both statistical and model checks fire strongly (Z ≥ 5 with model score ≥ 0.70, or error share ≥ 50% with Z ≥ 4). Statistical only: HIGH if Z ≥ 6, else MEDIUM. Drift only: HIGH or MEDIUM by strength. Model only: HIGH ≥ 0.75, MEDIUM ≥ 0.58, else LOW.

**Combined score on screen.** 65% anomaly score plus 35% message novelty (how surprising the messages are, in bits). It is a ranking score, not a probability.

**Evidence.** Up to 3 real lines from that minute, worst severity and rarest message first.

**This file.** 80 flagged minutes: 1 critical, 66 high, 9 medium, 4 low.

**If asked about accuracy.** "Low on this labelled sample. In a fresh run very few flags match a labelled problem. Many normal minutes in BGL already contain fatal lines, which makes one-minute detection hard. Improving this is our first next step."

---

## 3. Aniket — tab 3 Connections & Forecast

### Say (switch Dataset to OpenStack, click GRP-0001)
"Finding anomalies is not enough; an operator needs to know whether they are one problem or many. Our supercomputer log shows no chain between services, so here is our cloud sample.

The Correlation agent groups anomalies that start within ten minutes of each other. It then scores each pair on how close in time they are, whether one service depends on the other, and whether the upstream one moved first. Here nova-api had trouble and nova-compute followed 60 seconds later, which scores 82%. So we mark nova-api as the likely origin. We say likely: timing and dependencies suggest a cause, they do not prove it.

Below is a short forecast. It fits a trend to the last 30 minutes, draws it forward with an uncertainty band, and compares it with the level this service rarely exceeds. The grey line shows what really happened next, so you can judge the projection yourself."

### Know
**Grouping.** Per dataset only. A group starts at an anomaly and takes those within 10 minutes of that first one, so a steady trickle cannot merge into one endless group.

**Confidence.** 0.2 base, up to 0.3 for closeness in time, 0.35 for a direct dependency or 0.2 for an indirect one, 0.15 if the upstream service moved first, capped at 0.95. The 82% is 0.2 + 0.27 (60 of 600 seconds) + 0.2 (indirect, through the scheduler) + 0.15.

**Origin.** The earliest anomalous service that no earlier upstream service explains.

**Dependencies.** From `config/service_dependencies.json`. The values, including versions, are examples. In production they would come from a service registry or tracing.

**Forecast.** A straight-line fit over 30 one-minute points, using only data up to "now". The usual limit is the 95th percentile of the service's past. It needs at least 4 minutes with data, and predicts a crossing only if the fit is reasonable (R² ≥ 0.3). In our backtest 11 of 27 predicted crossings happened, against 9% for moments in general: better than chance, far from reliable.

**Difference from tab 4.** This forecast is a visual aid for one measure. The risk ratings on tab 4 come from the Prediction agent. If they disagree, tab 4 is the official result.

---

## 4. Mahak — early detection and prediction (tab 4, click mmcs)

### Say
"We give early warning in two ways. First, while detecting: the drift check notices a measure creeping upwards before it ever spikes. Second, the Prediction agent looks at every service's recent trend and asks whether it is heading towards trouble.

For each service it measures the slope of error share, warning share, response time, volume and message rarity, and whether the rise is speeding up. If a measure with a limit is still rising, it estimates the minutes until it crosses that limit. It also spreads risk along dependencies, so a service is rated higher when something it relies on is in trouble. All of this becomes a score from 0 to 1: High from 0.70, Medium from 0.40.

Here mmcs is High because its errors jumped. We get ranked actions, the likely impact and a recovery estimate. Notice the confidence is under 50%: this log has little history for this service, and we show that openly. This is a transparent rule-based method, not a trained model."

### Know
**Inputs.** The per-minute measurements, the anomalies, and the dependency-backed links from correlation. It looks back 60 minutes from each service's latest data and never uses later data. The horizon is 15 minutes.

**Trend.** Least-squares slope per minute with R², plus a fast and a slow smoothed average (weights 0.35 and 0.15) to see acceleration.

**Limits.** Error share 25%, warning share 35%, latency 700 ms. Time to breach = (limit − current) / slope. It is blank when the trend is flat or falling, there are fewer than 3 points, or the answer exceeds a day. "Already past limit" means zero minutes.

**Risk patterns.** Errors jumped, warnings piling up, getting slower, running out of resources, and trouble in a dependency. Resource saturation never appears with our data, because logs carry no CPU or memory readings.

**Score.** 68% from the strongest failure signal (errors, latency, resources, recent anomaly) plus 32% from the weighted average of all signals. With no pattern and no anomaly it is capped at 0.35. An older anomaly counts for less (half weight after 2 hours). A troubled upstream service can add up to 0.35, fading over at most 3 hops.

**Confidence.** 35% amount of data, 30% how steady the trend is, 35% how many signals agree.

**Recommendations.** Chosen by rules from the pattern. Recovery time is a preset figure per pattern (10 to 20 minutes), not measured history. An optional AI rewording exists but is off.

**On this file.** app and mmcs High, hardware Medium, discovery and kernel Low. None has a time to breach, because there is too little continuous history. So say "risk rating" for this file, not "we predicted a failure in X minutes".

**If asked "why not machine learning?"** "We have no labelled history of failures to train on. A rule-based method we can explain is more honest than a model we cannot validate."

---

## 5. Aniket — tab 5 Ask the Advisor, and close

### Say (click "What should I fix first?", then type "done, what next?")
"Nobody should have to read charts during an outage, so you can just ask. The advisor looks only at the file you uploaded. Code works out the facts: here, 60 memory-translation errors, all from one node, so test that node first, with the line numbers as proof. A local model then adds a short comment, clearly labelled.

Now I say it is done, and it moves to the next problem. If I say it is still failing, it gives a different step. It remembers where we are, like a colleague would.

To close: seven agents, one pipeline, fully offline. Next we want real service topology, live metrics and labelled incidents, so we can measure and improve accuracy. Thank you."

### Know
**Routing.** A LangGraph graph with three paths: a full report, the next step in the conversation, or a polite refusal for anything not about the log.

**Where facts come from.** Counts, repeated error messages, nodes and line numbers are computed directly from the parsed lines. Advice comes from keyword rules for six kinds of fault; an unknown message gets "no rule for this", not a guess.

**The AI part.** `llama3.2:3b` through Ollama, used only to comment on the facts. It can be wrong, which is why the facts are shown first.

**Safety.** Log text is cleaned, secrets and e-mail addresses are masked, and it is marked as data so instructions hidden in a log are not meant to be obeyed. CPU questions are answered without the model, because the logs have no CPU readings.

---

## Everyone: shared answers

| Question | Answer |
|---|---|
| Is it real time? | It processes an uploaded file in seconds. Live streaming is a next step. |
| How accurate? | Detection accuracy is still low and prediction accuracy is unmeasured. We say so openly. |
| What was hardest? | Many log formats, sparse data, and avoiding claims the data cannot support. |
| Other log types? | Yes, it has been run on 16 LogHub sample types. |

If you do not know an answer, say "I would need to check that", or hand to the person who owns that part.
