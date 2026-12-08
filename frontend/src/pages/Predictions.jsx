import React, { useEffect, useMemo, useState } from "react";
import { Sparkles, Loader2 } from "lucide-react";
import { api } from "../api/client";
import { metricName, patternText } from "../lib/plain";

const CARD = "bg-[#121215] border border-[#27272A] rounded-lg p-4";
const RISK = {
  HIGH: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  MEDIUM: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  LOW: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
};
const LEVELS = ["HIGH", "MEDIUM", "LOW"];

const stamp = (ts) => String(ts || "").slice(0, 16).replace("T", " ");
const words = (text) => String(text || "").replaceAll("_", " ");
const number = (v) => (v == null ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: 3 }));
const breach = (v) => (v == null ? "not estimated" : v === 0 ? "already past limit" : `${number(v)} min`);

function Badge({ level }) {
  return <span className={`px-1.5 py-0.5 rounded border text-[10px] font-mono-tabular ${RISK[level]}`}>{level}</span>;
}

function Stat({ label, value, note }) {
  return (
    <div className="bg-[#09090B] border border-[#27272A] rounded-md p-3">
      <div className="text-[10px] uppercase font-mono-tabular text-zinc-500">{label}</div>
      <div className="text-sm font-semibold font-mono-tabular text-zinc-100 mt-1">{value}</div>
      {note && <div className="text-[10px] text-zinc-500 mt-0.5">{note}</div>}
    </div>
  );
}

function Detail({ item, mapService, onPredictionUpdated, onTokenUsage }) {
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState("");
  const metrics = Object.entries(item.evidence_metrics?.metrics || {}).filter(([, m]) => m.current != null);
  const first = item.recommended_actions?.[0]?.action;

  const runAnalysis = async () => {
    setAnalyzing(true);
    setAnalyzeError("");
    try {
      const updated = await api.analyzePrediction(item.prediction_id);
      onPredictionUpdated?.(updated);
      onTokenUsage?.();
    } catch (err) {
      setAnalyzeError(err.message || "Prediction analysis failed");
    } finally {
      setAnalyzing(false);
    }
  };
  return (
    <div className="space-y-4">
      <p className="text-xs text-sky-200 bg-sky-500/10 border border-sky-500/25 rounded-md p-3 leading-relaxed">
        In short: {mapService(item.service)} is rated {item.risk_level} risk
        {item.risk_patterns?.length ? ` because: ${patternText(item.risk_patterns).toLowerCase()}` : "; no warning pattern was found"}.
        {item.risk_level !== "LOW" && first ? ` First thing to do: ${first.charAt(0).toLowerCase()}${first.slice(1)}.` : ""}
        {item.confidence != null && item.confidence < 0.5 ? " There is little data behind this, so treat it with caution." : ""}
      </p>

      <div className="flex flex-wrap items-center gap-2">
        <Badge level={item.risk_level} />
        <h3 className="text-sm font-semibold text-zinc-100">
          {item.dataset_id} / {mapService(item.service)}
        </h3>
        {item.llm_source && (
          <span className="px-1.5 py-0.5 rounded bg-[#09090B] text-sky-300 font-mono-tabular text-[10px] border border-[#27272A]">
            {item.llm_source}
          </span>
        )}
        {item.token_usage?.total_tokens > 0 && (
          <span className="px-1.5 py-0.5 rounded bg-[#09090B] text-emerald-300 font-mono-tabular text-[10px] border border-[#27272A]">
            {item.token_usage.input_tokens} in / {item.token_usage.output_tokens} out ({item.token_usage.total_tokens} tok)
          </span>
        )}
        <button
          onClick={runAnalysis}
          disabled={analyzing}
          className="ml-auto flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium bg-sky-500/15 hover:bg-sky-500/25 text-sky-300 border border-sky-500/30 rounded transition-colors disabled:opacity-50"
        >
          {analyzing ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
          {analyzing ? "Analyzing..." : item.llm_source?.startsWith("ollama:") ? "Re-run Qwen Analysis" : "Run Qwen Analysis"}
        </button>
        <span className="text-[11px] text-zinc-500 font-mono-tabular">as of {stamp(item.prediction_timestamp)}</span>
      </div>
      {analyzeError && <p className="text-[11px] text-rose-400 font-mono-tabular">{analyzeError}</p>}

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
        <Stat label="Risk score (0 to 1)" value={number(item.risk_score)} note="a rating, not a probability" />
        <Stat label="Time to breach" value={breach(item.time_to_breach_min)} note="until a warning limit is passed" />
        <Stat label="Confidence" value={item.confidence == null ? "—" : `${Math.round(item.confidence * 100)}%`} note="how much data backs it" />
        <Stat
          label="Recovery time"
          value={item.expected_recovery_time_min == null ? "—" : `${number(item.expected_recovery_time_min)} min`}
          note="preset estimate, not measured"
        />
      </div>

      <div>
        <h4 className="text-[11px] font-semibold text-zinc-300 mb-1">Why this rating</h4>
        <p className="text-xs text-zinc-300">
          Warning signs: {patternText(item.risk_patterns) || "none found"}
        </p>
        <p className="text-xs text-zinc-400 mt-1">{item.impact}</p>
        {(item.dependency_contributions || []).map((d, i) => (
          <p key={i} className="text-[11px] text-zinc-500 font-mono-tabular break-all">{JSON.stringify(d)}</p>
        ))}
        {item.decision_trace && (
          <div className="mt-2 bg-[#09090B] border border-[#27272A] rounded-md p-2 text-[10px] font-mono-tabular text-zinc-400 space-y-0.5">
            <div className="text-zinc-500">
              Action Traceback: {(item.decision_trace.route || []).join(" → ")}
            </div>
            <div className="text-zinc-300">{item.decision_trace.why_chosen}</div>
          </div>
        )}
      </div>

      <div>
        <h4 className="text-[11px] font-semibold text-zinc-300 mb-1">What to do next</h4>
        <ol className="space-y-2">
          {(item.recommended_actions || []).map((a) => (
            <li key={a.rank} className="bg-[#09090B] border border-[#27272A] rounded-md p-2.5 text-xs">
              <div className="flex gap-2 text-zinc-100">
                <span className="text-zinc-500">{a.rank}.</span>
                <span className="flex-1">{a.action}</span>
                <span className="text-[10px] font-mono-tabular text-zinc-500">{a.priority}</span>
              </div>
              <p className="text-[11px] text-zinc-400 mt-1 pl-5">{a.rationale}</p>
            </li>
          ))}
        </ol>
      </div>

      <div className="overflow-x-auto">
        <h4 className="text-[11px] font-semibold text-zinc-300 mb-1">The numbers behind it</h4>
        <table className="w-full text-[11px] font-mono-tabular text-zinc-300">
          <thead className="text-zinc-500 text-left">
            <tr>
              {["Measure", "Now", "Change per minute", "Trend reliability (R²)", "Direction", "Warning limit", "Time to limit"].map((h) => (
                <th key={h} className="font-normal py-1 pr-3">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {metrics.map(([name, m]) => (
              <tr key={name} className="border-t border-[#27272A]">
                <td className="py-1 pr-3" title={name}>{metricName(name)}</td>
                <td className="pr-3">{number(m.current)}</td>
                <td className="pr-3">{number(m.ols_slope)}</td>
                <td className="pr-3">{number(m.r_squared)}</td>
                <td className="pr-3">{m.ols_trend === "insufficient_history" ? "not enough history" : words(m.ols_trend) || "—"}</td>
                <td className="pr-3">{number(m.breach_threshold)}</td>
                <td>{m.time_to_breach_min == null ? "—" : breach(m.time_to_breach_min)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function Predictions({ mapService, refreshKey = 0, onTokenUsage }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [level, setLevel] = useState("");
  const [selectedId, setSelectedId] = useState("");

  useEffect(() => {
    api.predictions().then(setData).catch((err) => setError(err.message));
  }, [refreshKey]);

  const inDataset = useMemo(() => data?.predictions || [], [data]);
  const shown = inDataset.filter((p) => !level || p.risk_level === level);
  const selected = shown.find((p) => p.prediction_id === selectedId) || shown[0];

  if (error) return <div className={`${CARD} text-xs text-rose-400`}>{error}</div>;
  if (!data) return <div className={`${CARD} text-xs text-zinc-400`}>Loading predictions…</div>;
  if (!data.available) {
    return (
      <div className={`${CARD} text-xs text-zinc-400`}>
        No predictions yet. Run <code>python -m agents.prediction_agent</code> to create data/processed/predictions.json.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className={`${CARD} flex flex-wrap items-center gap-3 text-xs text-zinc-400`}>
        {["", ...LEVELS].map((l) => (
          <button
            key={l || "ALL"}
            onClick={() => setLevel(l)}
            className={`px-2.5 py-1 rounded-md border font-mono-tabular text-[11px] ${
              level === l ? "border-sky-500/60 bg-sky-500/10 text-zinc-100" : "border-[#27272A]"
            }`}
          >
            {l || "ALL"} {inDataset.filter((p) => !l || p.risk_level === l).length}
          </button>
        ))}
        <span className="ml-auto text-[11px] text-zinc-500">
          Generated from current input logs ({stamp(data.generated_at)} UTC) · {data.horizon_minutes}-minute horizon
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className={`${CARD} lg:col-span-4 space-y-2 max-h-[75vh] overflow-y-auto`}>
          {shown.map((p) => (
            <button
              key={p.prediction_id}
              onClick={() => setSelectedId(p.prediction_id)}
              className={`w-full text-left p-2.5 rounded-md border text-[11px] ${
                p.prediction_id === selected?.prediction_id ? "border-sky-500/60 bg-sky-500/10" : "border-[#27272A] bg-[#09090B]"
              }`}
            >
              <div className="flex justify-between gap-2">
                <span className="font-mono-tabular text-zinc-100 truncate">{mapService(p.service)}</span>
                <Badge level={p.risk_level} />
              </div>
              <div className="text-zinc-400 mt-1">
                {p.dataset_id} · score {number(p.risk_score)} · {patternText(p.risk_patterns) || "no warning signs"}
              </div>
            </button>
          ))}
          {!shown.length && <p className="text-[11px] text-zinc-500">Nothing at this risk level.</p>}
        </div>
        <div className={`${CARD} lg:col-span-8`}>
          {selected ? (
            <Detail
              item={selected}
              mapService={mapService}
              onTokenUsage={onTokenUsage}
              onPredictionUpdated={(updated) =>
                setData((prev) =>
                  prev
                    ? {
                        ...prev,
                        predictions: (prev.predictions || []).map((p) =>
                          p.prediction_id === updated.prediction_id ? updated : p
                        ),
                      }
                    : prev
                )
              }
            />
          ) : (
            <p className="text-xs text-zinc-500">Select a prediction.</p>
          )}
        </div>
      </div>
    </div>
  );
}
