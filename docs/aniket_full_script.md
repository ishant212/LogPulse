# Aniket — full technical script, tab 3 and tab 5

Speak the normal text. *Italics* are clicks. Paragraphs marked **(deep)** are the first to drop if time is short, and are good answers if a judge asks.

---

## Tab 3 — Connections & Forecast

### What it is
*Open tab 3. Change **Dataset** to **OpenStack**.*

The previous tab showed unusual minutes one at a time. In a real outage one fault raises many alerts, so the operator needs to know which belong together, which service started it and where it is heading. This tab answers that. Our supercomputer log has no chain between services, so I am showing our cloud sample.

### How the data reaches the screen
**(deep)** The React page calls two FastAPI endpoints, one for the graph and one for the forecast. For a sample dataset like this, the backend runs our feature and anomaly agents on it when first asked and keeps the result in memory. Then the Correlation agent runs live on every request.

### Correlate and enrich
*Click **GRP-0001**.*

The Correlation agent works in four steps. First it **enriches** every anomaly with context from a dependency map: environment, version, tier, what the service depends on and what depends on it.

Second it **groups** them. An anomaly joins a group if it starts within ten minutes of the group's first one. We measure from the first one, not the previous one, so a steady trickle cannot chain into one endless incident. Here six anomalies became one group across two services.

Third it **scores** every pair in the group. Each pair starts at 0.2. It gains up to 0.3 for being close in time, 0.35 for a direct dependency or 0.2 for an indirect one, and 0.15 if the upstream service was not later. We cap it at 0.95, because timing never proves cause.

*Point at the arrow.*

This arrow is 82%: 0.2 base, 0.27 because only 60 seconds separate them, 0.2 because nova-compute depends on nova-api through the scheduler, and 0.15 because nova-api moved first.

Fourth it picks the **likely origin**: the earliest anomalous service that no earlier upstream service explains. That is nova-api, in red, and nova-compute is affected, in orange.

**(deep)** The group card shows 70%, which is the average over all its pairs, while the arrow shows the strongest one. We also separate three kinds of link: upstream first, downstream first, and same time only, so we never present coincidence as cause.

### Timeline
*Scroll to **Event timeline**.*

The same story in time order. It holds every anomaly, plus sharp changes around them, such as warnings tripling, each with its reason.

### Forecast
*Scroll up to the **Forecast** chart.*

Finally we look ahead. We take the previous thirty minutes, one value per minute, and fit a straight line by least squares. The shaded area is a 95% range that widens further into the future. The orange line is the usual limit, the level this service stays under 95% of the time.

If the line would cross that limit, we report the minutes until it does, but only when the trend is reliable, meaning R-squared of at least 0.3. Here nova-compute is above its limit but the trend is weak, so it is Medium, not High, and the screen says so. The grey line is what really happened next: it came back down.

**(deep)** Only data before "now" is used in the fit. In our backtest 11 of 27 predicted crossings happened, against 9% for moments in general: better than chance, not yet reliable. This chart is a visual aid; the official risk ratings are on the Predictions tab.

---

## Tab 5 — Ask the Advisor

### What it is
*Open tab 5. Click **New conversation**.*

During an outage nobody wants to read charts, they want to ask. This is our Advisor agent. It answers only about the log file we ingested, and it runs entirely on this laptop.

### First question
*Click **What should I fix first?***

When I ask, the browser sends my question, the recent messages and which problem we are on. The backend reads the ingested lines, the anomalies, the correlations and the predictions.

The advisor is a LangGraph with three paths: a full report, the next step, or a polite refusal for anything not about the log. It chooses using keyword rules, so routing is instant and predictable.

*Point at the answer.*

These facts appeared immediately because code produced them. It takes every error and fatal line, groups them by service and message type, and ranks them by count. Each problem shows line numbers as evidence, what it possibly means and what to do. The priority here is 60 memory-translation errors, all from one node, so test that node.

A local model, Llama 3.2 through Ollama, then adds a short comment. It is told to use only these facts and to call causes possible, and its text is clearly labelled.

**(deep)** Before any log text reaches the model we mask passwords, tokens and e-mail addresses, and mark it as untrusted data, which lowers the risk of instructions hidden inside a log. If the model is down, the report is still complete.

### Follow-up
*Wait for it to finish. Type **done, what next?***

It marks that problem done and moves to the next one, and it admits it cannot confirm the fix from this file.

*Type **how do I do that?***

Here are numbered steps for this kind of fault.

*Type **it is still failing***

It stays on the same problem and gives a different step, and after those run out it tells me to hand it to the owning team with the evidence.

**(deep)** The server keeps no chat memory. The browser stores the conversation and the progress, and sends it with each question.

### The question from the problem statement
*Type **Why is CPU high?***

Our logs contain no CPU readings, so it says exactly that and shows what the logs do contain. We deliberately keep this question away from the model, because in testing it accepted the question's assumption and invented high CPU usage.

---

## One closing line

Tab 3 shows how problems are connected, and tab 5 turns that into a conversation about what to do. Every number can be traced to a rule or to a log line.
