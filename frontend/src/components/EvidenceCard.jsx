import React, { useState } from "react";
import {
  Terminal,
  ShieldAlert,
  BarChart3,
  Copy,
  Check,
  Cpu,
  Sparkles,
  Loader2,
} from "lucide-react";
import { api } from "../api/client";
import { CONSENSUS, explainTrigger, metricName } from "../lib/plain";

function highlightTokens(text) {
  return String(text || "")
    .split(/(<\*>)/g)
    .map((part, i) =>
      part === "<*>" ? (
        <span key={i} className="px-0.5 rounded bg-cyan-500/15 text-cyan-300">
          {"<*>"}
        </span>
      ) : (
        <span key={i}>{part}</span>
      )
    );
}

export default function EvidenceCard({
  incident,
  mapService,
  profile = "raw",
  onIncidentUpdated,
  onTokenUsage,
}) {
  const [copied, setCopied] = useState(false);
  const [triaging, setTriaging] = useState(false);
  const [triageError, setTriageError] = useState(null);

  if (!incident) {
    return (
      <div className="bg-[#121215] border border-[#27272A] rounded-lg p-8 text-center text-xs text-zinc-500">
        Select an unusual minute on the left to see why it was flagged.
      </div>
    );
  }

  const zScores = incident.z_scores || {};
  const evidenceLogs = incident.evidence_logs || [];
  const ensemble = incident.ensemble || null;
  const triage = incident.triage;

  const runTriage = async () => {
    setTriaging(true);
    setTriageError(null);
    try {
      const updated = await api.triageIncident(incident.incident_id, profile);
      onIncidentUpdated?.(updated);
      onTokenUsage?.();
    } catch (err) {
      setTriageError(err.message || "Triage request failed");
    } finally {
      setTriaging(false);
    }
  };

  const copyTrace = () => {
    const text = evidenceLogs.map((e) => `[L#${e.line_id}] ${e.raw_msg}`).join("\n");
    navigator.clipboard?.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="bg-[#121215] border border-[#27272A] rounded-lg flex flex-col h-full">
      <div className="px-4 py-3 border-b border-[#27272A] flex items-center justify-between">
        <div className="flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-rose-400" />
          <span className="text-xs font-semibold text-zinc-100">
            Why was {incident.incident_id} flagged?
          </span>
        </div>
        <span className="text-xs font-mono-tabular text-cyan-400">
          {mapService(incident.service)}
        </span>
      </div>

      <div className="p-4 space-y-4 overflow-y-auto">
        {/* Dual-Detector Ensemble Consensus Box */}
        {ensemble && (
          <div className="bg-[#09090B] border border-[#27272A] rounded-md p-3 space-y-2.5">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <span className="flex items-center gap-1.5 text-[11px] font-semibold text-zinc-200">
                <Cpu className="w-3.5 h-3.5 text-cyan-400" />
                Two independent checks
              </span>
              <span className="px-2 py-0.5 text-[10px] font-mono-tabular rounded-xs bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                {CONSENSUS[ensemble.consensus_status] || ensemble.consensus_status}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2 text-xs font-mono-tabular">
              <div className="bg-[#121215] border border-[#27272A] rounded p-2">
                <span className="text-[10px] text-zinc-500 block">Unusual numbers</span>
                <span className="font-semibold text-zinc-100">
                  {(ensemble.member3_iforest_score * 100).toFixed(0)}%
                </span>
              </div>
              <div className="bg-[#121215] border border-[#27272A] rounded p-2">
                <span className="text-[10px] text-zinc-500 block">Unusual messages</span>
                <span className="font-semibold text-cyan-400">
                  {(ensemble.template_novelty_score * 100).toFixed(0)}% ({ensemble.surprise_bits}b)
                </span>
              </div>
              <div className="bg-[#121215] border border-[#27272A] rounded p-2">
                <span className="text-[10px] text-zinc-500 block">Combined score</span>
                <span className="font-semibold text-rose-400">
                  {(ensemble.calibrated_ensemble_score * 100).toFixed(0)}%
                </span>
              </div>
            </div>
          </div>
        )}

        {/* Trigger Attribution */}
        <div className="bg-[#09090B] border border-[#27272A] rounded-md p-3">
          <div className="text-[10px] font-mono-tabular uppercase text-zinc-500 mb-1">
            In plain words
          </div>
          <p className="text-xs text-zinc-100 leading-relaxed">{explainTrigger(incident.trigger_reason)}.</p>
          <p className="text-[10px] font-mono-tabular text-zinc-500 mt-1.5">Detector output: {incident.trigger_reason}</p>
        </div>

        {/* LangGraph + Qwen3:8b Triage */}
        <div className="bg-[#09090B] border border-[#27272A] rounded-md p-3 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-300">
              <Sparkles className="w-3.5 h-3.5 text-sky-400" />
              <span>AI explanation (suggestion, may be wrong)</span>
              {triage?.source && (
                <span className="px-1.5 py-0.5 rounded bg-[#121215] text-sky-300 font-mono-tabular text-[10px] border border-[#27272A]">
                  {triage.source}
                </span>
              )}
              {triage?.token_usage?.total_tokens > 0 && (
                <span className="px-1.5 py-0.5 rounded bg-[#121215] text-emerald-300 font-mono-tabular text-[10px] border border-[#27272A]">
                  {triage.token_usage.input_tokens} in / {triage.token_usage.output_tokens} out ({triage.token_usage.total_tokens} tok)
                </span>
              )}
            </div>
            <button
              onClick={runTriage}
              disabled={triaging}
              className="flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium bg-sky-500/15 hover:bg-sky-500/25 text-sky-300 border border-sky-500/30 rounded transition-colors disabled:opacity-50"
            >
              {triaging ? (
                <Loader2 className="w-3 h-3 animate-spin" />
              ) : (
                <Sparkles className="w-3 h-3" />
              )}
              {triaging ? "Analyzing..." : triage ? "Explain again" : "Explain with AI"}
            </button>
          </div>
          {triageError && (
            <p className="text-[11px] text-rose-400 font-mono-tabular">{triageError}</p>
          )}
          {triage ? (
            <div className="space-y-1.5 text-xs">
              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono-tabular">
                <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                  {triage.category}
                </span>
                <span className="text-zinc-400">
                  confidence: {Math.round(Number(triage.confidence || 0) * 100)}%
                </span>
              </div>
              <p className="text-zinc-200 leading-relaxed">{triage.root_cause}</p>
              <p className="text-[11px] text-zinc-400">{triage.impact}</p>
              {Array.isArray(triage.recommended_actions) &&
                triage.recommended_actions.length > 0 && (
                  <ul className="list-disc list-inside text-[11px] text-zinc-300 space-y-0.5 pt-1">
                    {triage.recommended_actions.map((act, i) => (
                      <li key={i}>{act}</li>
                    ))}
                  </ul>
                )}
              {triage.decision_trace && (
                <div className="mt-2 pt-2 border-t border-[#27272A] text-[10px] font-mono-tabular text-zinc-400 space-y-0.5">
                  <div className="text-zinc-500">
                    Traceback: {(triage.decision_trace.route || []).join(" → ")}
                  </div>
                  <div className="text-zinc-300">{triage.decision_trace.why_chosen}</div>
                </div>
              )}
            </div>
          ) : (
            <p className="text-[11px] text-zinc-500">
              Click &quot;Explain with AI&quot; for a likely cause and next steps from a model running on this computer. It can take a few minutes.
            </p>
          )}
        </div>

        {/* Rolling Z-Score Bars */}
        {Object.keys(zScores).length > 0 && (
          <div className="space-y-2">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400">
              <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
              <span>How far from normal? (above 3σ is unusual)</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {Object.entries(zScores).map(([metric, val]) => {
                const num = Number(val || 0);
                const pct = Math.min(100, Math.round((Math.abs(num) / 7) * 100));
                const isHigh = Math.abs(num) >= 3.0;
                return (
                  <div
                    key={metric}
                    className="bg-[#09090B] border border-[#27272A] rounded-md p-2.5 space-y-1.5"
                  >
                    <div className="flex items-center justify-between text-xs font-mono-tabular">
                      <span className="text-zinc-400" title={metric}>{metricName(metric)}</span>
                      <span className={isHigh ? "text-rose-400 font-semibold" : "text-zinc-200"}>
                        {num >= 0 ? `+${num.toFixed(2)}σ` : `${num.toFixed(2)}σ`}
                      </span>
                    </div>
                    <div className="w-full h-1.5 bg-[#18181B] rounded-full overflow-hidden">
                      <div
                        className={`h-full ${isHigh ? "bg-rose-500" : "bg-cyan-400"}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Raw Log Evidence Terminal */}
        <div className="space-y-2">
          <div className="flex items-center justify-between text-[11px] font-medium text-zinc-400">
            <div className="flex items-center gap-1.5">
              <Terminal className="w-3.5 h-3.5 text-emerald-400" />
              <span>Proof: the actual log lines ({evidenceLogs.length})</span>
            </div>
            <button
              onClick={copyTrace}
              className="flex items-center gap-1 px-2 py-0.5 text-[10px] font-mono-tabular bg-[#09090B] hover:bg-[#18181B] border border-[#27272A] rounded text-zinc-300 transition-colors"
            >
              {copied ? (
                <Check className="w-3 h-3 text-emerald-400" />
              ) : (
                <Copy className="w-3 h-3" />
              )}
              {copied ? "Copied" : "Copy lines"}
            </button>
          </div>

          <div className="bg-[#050507] border border-[#27272A] rounded-md divide-y divide-[#18181B] font-mono-tabular text-[11px]">
            {evidenceLogs.map((ev, idx) => (
              <div key={ev.line_id ?? idx} className="p-2.5 flex items-start gap-2.5">
                <span className="px-1.5 py-0.5 rounded bg-[#121215] text-cyan-400 text-[10px] shrink-0">
                  L#{ev.line_id}
                </span>
                <span className="text-zinc-300 break-all leading-relaxed">
                  {highlightTokens(ev.raw_msg)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
