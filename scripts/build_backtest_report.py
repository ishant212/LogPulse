"""Turn the backtest results into a one-page HTML report.

Run after scripts/backtest_predictions.py:
    .venv/bin/python scripts/build_backtest_report.py
"""

from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

from backtest_predictions import (
    AGENT, AGENT_ANOM, FORECAST, METHODS, OURS, OUT, SEED, load_events,
)
from agents.feature_engine import run_feature_engineering
from agents.prediction_agent import run_prediction


def verify_replay(log: pd.DataFrame, n: int = 40) -> tuple[int, int]:
    """Recompute a random sample through the public run_prediction entry point."""
    events, _ = load_events()
    features, _ = run_feature_engineering(events, parquet_path=None, summary_path=None)
    features["window_start"] = pd.to_datetime(features["window_start"], utc=True).dt.as_unit("ns")
    sample = log[log["task"] == "error_next"].sample(n, random_state=SEED)
    matched = 0
    for row in sample.itertuples(index=False):
        record = dict(zip(sample.columns, row))
        history = features[
            (features["dataset_id"].astype(str) == record["dataset_id"])
            & (features["service"].astype(str) == record["service"])
            & (features["window_start"] <= pd.Timestamp(record["window_start"]))
        ]
        result = run_prediction(history, output_path=None)
        matched += int(np.isclose(result["predictions"][0]["risk_score"], record[AGENT], atol=1e-3))
    return matched, n


def esc(value: object) -> str:
    return html.escape(str(value))


def table(headers: list[str], rows: list[list[object]], mark: set[int] = frozenset()) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        f"<tr{' class=ours' if i in mark else ''}>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>"
        for i, r in enumerate(rows)
    )
    return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def bars(values: dict[str, float]) -> str:
    out = []
    for name, value in sorted(values.items(), key=lambda kv: -kv[1]):
        kind = "ours" if name in OURS else "other"
        out.append(
            f"<div class=row title='{esc(name)}: {value:.3f}'><span class=name>{esc(name)}</span>"
            f"<span class=track><span class='bar {kind}' style='width:{value * 100:.1f}%'></span></span>"
            f"<span class=val>{value:.2f}</span></div>"
        )
    return (
        "<div class=legend><i class=ours></i>LogPulse<i class=other></i>Comparison methods</div>"
        + "".join(out)
    )


def score_table(rows: list[dict]) -> str:
    return table(
        ["Method", "Ranking quality (ROC-AUC)", "Average precision", "Precision, top 10% alerts", "Incidents caught, top 10%"],
        [[r["method"], f"{r['roc_auc']:.3f}", f"{r['avg_precision']:.3f}",
          f"{r['precision_top10pct']:.1%}", f"{r['recall_top10pct']:.1%}"] for r in rows],
        {i for i, r in enumerate(rows) if r["method"] in OURS},
    )


def main() -> None:
    res = json.loads((OUT / "results.json").read_text())
    log = pd.read_csv(OUT / "every_prediction.csv")
    err, alert, meta = res["error_next"], res["alert_next"], res["meta"]
    matched, checked = verify_replay(log)

    auc = {r["method"]: r["roc_auc"] for r in err["overall"]}
    first = err["overall"][0]
    high = next(a for a in err["alert_levels"] if a["method"] == AGENT and a["alert"].startswith("HIGH"))
    best = err["best_other"]
    bgl = next(d for d in err["per_dataset_auc"] if d["dataset"] == "BGL")
    held = log[log["task"] == "error_next"]
    by_ds = held.groupby("dataset_id")["actually_happened"].agg(["size", "sum"]).sort_values("sum", ascending=False)
    quiet_positives = err["early_warning"][0]["positives"]
    quiet_n = err["early_warning"][0]["predictions"]
    low, upp = err["auc_gap_vs_best_other"][AGENT]

    page = f"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>LogPulse prediction backtest</title>
<style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--mute:#52514e;--line:#e4e3df;--ours:#2a78d6;--other:#a5a49e;--tint:#2a78d614}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--ink:#fff;--mute:#c3c2b7;--line:#383835;--ours:#3987e5;--other:#6f6e69;--tint:#3987e526}}}}
body{{background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif;max-width:920px;margin:0 auto;padding:32px 20px 64px}}
h1{{font-size:26px;margin:0 0 4px}}h2{{font-size:18px;margin:36px 0 8px}}p,li{{max-width:75ch}}.mute{{color:var(--mute)}}
.box{{border:1px solid var(--line);border-left:4px solid var(--ours);padding:4px 18px;border-radius:4px}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13.5px;margin:12px 0}}
th,td{{border-bottom:1px solid var(--line);padding:6px 10px;text-align:right;font-variant-numeric:tabular-nums}}
th:first-child,td:first-child{{text-align:left}}tr.ours td{{background:var(--tint)}}
.row{{display:grid;grid-template-columns:minmax(150px,290px) 1fr 40px;gap:10px;align-items:center;margin:2px 0;font-size:13.5px}}
.track{{border-left:1px solid var(--mute)}}.bar{{display:block;height:14px;border-radius:0 4px 4px 0}}
.bar.ours,i.ours{{background:var(--ours)}}.bar.other,i.other{{background:var(--other)}}
.val{{text-align:right;font-variant-numeric:tabular-nums}}
.legend{{font-size:13px;color:var(--mute);margin:8px 0}}i{{display:inline-block;width:10px;height:10px;margin:0 6px 0 14px;border-radius:2px}}
code{{font-size:13px}}
</style>
<h1>LogPulse prediction backtest</h1>
<p class=mute>Run {esc(meta['run_at'])} · commit {esc(meta['git_commit'])} · {meta['log_events']:,} log events ·
{meta['datasets']} datasets · {meta['predictions_replayed']:,} predictions replayed</p>

<div class=box>
<p><b>Result: the LogPulse prediction agent works far better than guessing, but it does not beat simple rules or standard ML.</b></p>
<ul>
<li>Its HIGH alerts were right {high['precision']:.0%} of the time, against {high['base_rate']:.1%} for a random window, and caught {high['recall']:.0%} of incidents.</li>
<li>Ranking quality was {auc[AGENT]:.2f} (0.50 is guessing, 1.00 is perfect). The best comparison method, {esc(best)}, scored {auc[best]:.2f}. A one-line rule counting recent errors scored {auc['Simple rule: errors in last 15 min']:.2f}.</li>
<li>No evidence yet that it warns before the first error: only {quiet_positives} of {quiet_n:,} quiet windows were followed by one.</li>
</ul>
</div>

<h2>How the test works</h2>
<ol>
<li>Step through the historical logs one minute at a time, per service.</li>
<li>Give each method only the logs up to that minute.</li>
<li>Ask: {esc(err['question'])}</li>
<li>Check the answer against what the logs show next.</li>
</ol>
<p>The earliest 60% of each dataset trains the two ML models; every method is scored on the same later {err['test_rows']:,} windows
({first['positives']} incidents).
The agent's code is the shipped code, unmodified. A random sample of {checked} replayed scores was recomputed through its public
<code>run_prediction</code> function: <b>{matched} of {checked} matched</b>.</p>

<h2>Ranking quality: will an error follow within 15 minutes?</h2>
{bars(auc)}
{score_table(err['overall'])}
<p>The 95% interval for the agent minus {esc(best)} is {low:+.3f} to {upp:+.3f}, resampling whole services.
The interval is below zero, so the agent is behind in this test.</p>

<h2>The agent's own alert levels</h2>
{table(["Method", "Alert level", "Alerts raised", "Correct", "Precision", "Incidents caught"],
       [[a["method"], a["alert"], a["alerts"], a["correct"], f"{a['precision']:.1%}", f"{a['recall']:.1%}"] for a in err["alert_levels"]])}

<h2>Where the incidents come from</h2>
<p>The incidents are very unevenly spread. Apache logs an error in almost every window, so any method that remembers which
service is noisy scores well on the pooled numbers above.</p>
{table(["Dataset", "Test windows", "Followed by an error"], [[i, int(r["size"]), int(r["sum"])] for i, r in by_ds.iterrows()])}
<p>BGL is the one dataset with enough of both outcomes to compare fairly on its own. There the methods are much closer:</p>
{table(["Method", "Ranking quality on BGL"], [[m, f"{bgl[m]:.3f}"] for m in METHODS], {i for i, m in enumerate(METHODS) if m in OURS})}

<h2>Expert-labelled alerts (BGL)</h2>
<p>{esc(alert['question'])} Only {alert['overall'][0]['positives']} of {alert['test_rows']:,} test windows qualify,
which is too few to rank methods reliably.</p>
{score_table(alert['overall'])}

<h2>Early warning (no error in the last 15 minutes)</h2>
<p>This is the hardest and most useful case. With {quiet_positives} positive cases out of {quiet_n:,}, no method can be judged.</p>

<h2>What can and cannot be claimed</h2>
<ul>
<li><b>Can:</b> predictions were tested by replaying history without future data, and are reproducible.</li>
<li><b>Can:</b> HIGH alerts are much more likely than a random window to be followed by an error.</li>
<li><b>Can:</b> the agent needs no labelled training data and shows the metrics behind each score. This test did not measure how useful those explanations are.</li>
<li><b>Cannot:</b> that LogPulse predicts more accurately than other approaches.</li>
<li><b>Cannot:</b> anything about commercial tools, which were not tested.</li>
</ul>

<h2>Limits of this test</h2>
<ul>
<li>Public LogHub samples are short and have gaps. They are not a live production system.</li>
<li>"Incident" means an ERROR or FATAL log line, which is a stand-in for a real outage.</li>
<li>Risk spreading between dependent services and the language-model rewrite step were not exercised.</li>
<li>The anomaly detector is fitted on the datasets it scores, so the "+ anomaly detector" row may be optimistic.</li>
<li>The forecast tab was scored on error counts only.</li>
</ul>

<h2>Reproduce it</h2>
<p><code>.venv/bin/python scripts/backtest_predictions.py<br>.venv/bin/python scripts/build_backtest_report.py</code></p>
<p>Every individual prediction and its outcome is in <code>every_prediction.csv</code>; all figures are in <code>results.json</code>.</p>
<p class=mute>Input fingerprints (SHA-256, first 16 characters): {esc(', '.join(f'{k} {v}' for k, v in meta['inputs_sha256'].items()))};
agents/prediction_agent.py {esc(meta['agent_sha256'])}</p>
</html>"""
    (OUT / "report.html").write_text(page, encoding="utf-8")
    print(f"Replay check: {matched}/{checked}. Wrote {OUT / 'report.html'}")


if __name__ == "__main__":
    main()
