import React, { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";

const CARD = "bg-[#121215] border border-[#27272A] rounded-lg p-4";
const STATUS = { ok: "text-emerald-300", fallback: "text-amber-300", error: "text-rose-300" };
const MODEL_LABELS = {
  triage_model: "Explain with AI",
  reasoning_model: "Prediction analysis",
  advisor_model: "Advisor chat",
  embedding_model: "Embeddings",
  ollama_base_url: "Ollama address",
};

const when = (ts) => new Date(ts).toLocaleString();
const seconds = (ms) => (ms == null ? "" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

function Trace({ title, status, time, route, detail, meta, error }) {
  return (
    <div className="p-2.5 rounded-md border border-[#27272A] bg-[#09090B] text-[11px] space-y-1">
      <div className="flex flex-wrap justify-between gap-2 font-mono-tabular">
        <span className="text-zinc-100">{title}</span>
        <span className="text-zinc-500">
          {status && <span className={STATUS[status] || "text-zinc-400"}>{status} </span>}
          {time && when(time)}
        </span>
      </div>
      {route?.length > 0 && <div className="font-mono-tabular text-sky-300">{route.join(" → ")}</div>}
      {detail && <div className="text-zinc-300">{detail}</div>}
      {meta && <div className="text-zinc-500 font-mono-tabular">{meta}</div>}
      {error && <pre className="text-rose-300 whitespace-pre-wrap overflow-x-auto">{error}</pre>}
    </div>
  );
}

function Section({ title, hint, empty, children }) {
  return (
    <div className={CARD}>
      <h3 className="text-xs font-semibold text-zinc-100">{title}</h3>
      <p className="text-[11px] text-zinc-500 mb-3">{hint}</p>
      <div className="space-y-2 max-h-[420px] overflow-y-auto">
        {React.Children.count(children) ? children : <p className="text-[11px] text-zinc-400">{empty}</p>}
      </div>
    </div>
  );
}

export default function Settings() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    setError("");
    api.traces(200).then(setData).catch((err) => setError(err.message));
  }, []);

  useEffect(load, [load]);

  if (error) return <p className="text-xs text-rose-400">{error}</p>;
  if (!data) return <p className="text-xs text-zinc-500">Loading...</p>;

  const pipeline = data.events.filter((e) => e.kind === "pipeline").reverse();
  const asked = data.events.filter((e) => e.kind !== "pipeline");

  return (
    <div className="space-y-4">
      <div className={CARD}>
        <div className="flex justify-between items-center mb-3">
          <h2 className="text-sm font-semibold text-zinc-100">Settings and agent traceback</h2>
          <button onClick={load} className="text-[11px] text-sky-400 underline">
            Refresh
          </button>
        </div>
        <dl className="grid grid-cols-2 lg:grid-cols-5 gap-3 text-[11px]">
          {Object.entries(data.models).map(([key, value]) => (
            <div key={key}>
              <dt className="text-zinc-500">{MODEL_LABELS[key] || key}</dt>
              <dd className="font-mono-tabular text-zinc-200 break-all">{value || "-"}</dd>
            </div>
          ))}
        </dl>
        <p className="text-[10px] text-zinc-500 mt-3">Read-only. Change these in config/settings.json.</p>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <Section
          title="Pipeline run"
          hint="Each agent that ran when a log file was processed, oldest first."
          empty="No run recorded yet. Use Ingest .log to process a file."
        >
          {pipeline.map((e, i) => (
            <Trace
              key={i}
              title={e.agent}
              status={e.status}
              time={e.timestamp}
              detail={e.detail}
              meta={[e.input, seconds(e.duration_ms)].filter(Boolean).join(" · ")}
              error={e.error}
            />
          ))}
        </Section>

        <Section
          title="Explanations and chat"
          hint="Why each answer was produced, newest first."
          empty="Nothing yet. Click Explain with AI on a problem, or ask the Advisor."
        >
          {asked.map((e, i) => (
            <Trace
              key={i}
              title={`${e.agent} · ${e.target}`}
              status={e.status}
              time={e.timestamp}
              route={e.route}
              detail={e.detail}
              meta={[e.model, e.evidence?.join(", ")].filter(Boolean).join(" · ")}
              error={e.error}
            />
          ))}
        </Section>
      </div>

      <Section
        title="Prediction analysis"
        hint="Saved decision trace of each prediction analysed on the Predictions tab."
        empty="No prediction has been analysed with AI yet."
      >
        {data.predictions.map((p) => (
          <Trace
            key={p.prediction_id}
            title={`${p.prediction_id} · ${p.service} · ${p.risk_level}`}
            time={p.analyzed_at}
            route={p.decision_trace.route}
            detail={p.decision_trace.why_chosen}
          />
        ))}
      </Section>
    </div>
  );
}
