# LogPulse demo script (about 5 minutes)

## Before the judges arrive (10 minutes earlier)

1. Open http://localhost:5173 and check all five tabs load.
2. Tab 5: ask "What should I fix first?" once, wait for it to finish, then click **New conversation**. This loads the AI model so it is quick on stage.
3. Close other apps and browser tabs. The AI models need the memory.
4. Keep `BGL_2k.log` where you can pick it quickly (`data/raw/BGL_2k.log`).
5. Set browser zoom so the judges can read it.

If anything is not running, start each in its own terminal from the project folder:

```bash
ollama serve
.venv/bin/uvicorn app.app:app --port 8000
cd frontend && npm run dev
```

## The demo

### 0. Opening (30 s)
> "When a system fails, the answer is buried in thousands of log lines. LogPulse reads them,
> finds the unusual moments, connects them, rates the risk and tells you what to do first,
> with the log lines as proof. Everything runs on this laptop, so no log leaves it."

### 1. Ingest (20 s)
Click **Ingest .log** (top right), choose `BGL_2k.log`. It takes a few seconds.
> "These are 2,000 lines from a Blue Gene/L supercomputer. One upload runs our whole agent
> pipeline: parse, measure, detect, correlate, predict."

### 2. System Overview (40 s)
Point at the top cards, then **Component health** on the right.
> "2,000 lines, 5 components, 395 errors or fatals, about 20%. The kernel writes most of the
> lines, but app and mmcs are worse: every line they write is an error."

### 3. Problems Found (60 s)
Click the **CRITICAL** filter, then **INC-0055**.
> "The system flagged 80 unusual minutes. Here is the critical one. Two independent checks
> agree: the numbers are unusual and the messages are unusual. It says why in plain words,
> and these are the actual lines, 255 to 257, so nobody has to take our word for it."

Do **not** click "Explain with AI" live. It takes over a minute.

### 4. Connections & Forecast (45 s)
Change **Dataset** to **OpenStack**, then click **GRP-0001**.
> "This supercomputer log has no chain between services, so here is our cloud sample.
> Trouble in nova-api was followed 60 seconds later by nova-compute. We rate that link 82%.
> The chart shows what happened, our short projection, and what really happened next."

### 5. Predictions & Risk (45 s)
Click **mmcs** in the list.
> "Each service gets High, Medium or Low. mmcs is High because its errors jumped. It gives
> ranked actions and a recovery estimate. It also shows confidence, here under 50%, because
> this log has little history. We would rather show that than hide it."

### 6. Ask the Advisor (60 s)
Click **What should I fix first?**
> "You do not need to read charts. Just ask."

The facts appear at once; talk through them while the AI comment finishes (about 30 s):
> "Start with 60 memory-translation errors, all from one node. So test that node."

Then type `done, what next?` and then `how do I do that?`
> "It remembers where we are and moves to the next problem, like a colleague would."

### 7. Close (30 s)
> "Seven agents: Parser, Feature, Anomaly, Correlation, Prediction, Triage and Advisor.
> LangGraph controls the order. Next we want real service topology, live metrics and
> labelled incidents to measure and improve accuracy."

## Judge questions

| Question | Answer |
|---|---|
| Which models do you use? | Isolation Forest and statistical checks for detection. Local Qwen and Llama through Ollama for explanations. |
| Is prediction machine learning? | Not yet. It is rules on recent trends. We chose that because we have too little labelled history to train a model honestly. |
| How accurate is it? | Detection accuracy on the labelled sample is still low, and we have not measured prediction accuracy. That is our first next step. |
| How do you know the cause? | We do not claim to. It is a likely link from timing and a dependency map, and we show its confidence. |
| Where do dependencies come from? | A configuration file with example values. In production it would come from the service registry. |
| Why local models? | Logs can hold sensitive data. Nothing leaves the machine, and it works offline. |
| What does LangGraph do? | It runs the agents in order and decides which steps to skip, by fixed rules. |
| Can it handle other logs? | Yes. It has been run on 16 kinds of log from the LogHub samples. |
| What about the AI making things up? | Facts and advice come from code. The model only comments, and is labelled as such. |

## If something goes wrong

| Problem | Do this |
|---|---|
| Advisor is slow | Talk through the facts already on screen. They are complete without the AI. |
| Upload fails | Say the data is already loaded and carry on. |
| A tab looks empty | Press the refresh button at the top right. |
| A judge asks something you do not know | "I would need to check that" is a fine answer. |

## After the demo

`git checkout -- data/processed` puts the project data back as it was.
