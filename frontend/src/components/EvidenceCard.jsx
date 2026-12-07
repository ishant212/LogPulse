import React, { useState } from "react";
import { Terminal, ShieldAlert, BarChart3, Copy, Check, Cpu } from "lucide-react";

export default function EvidenceCard({ incident, mapService }) {
  const [copied, setCopied] = useState(false);

  if (!incident) {
    return (
      <div className="bg-[#121215] border border-[#27272A] rounded-lg p-8 text-center text-xs text-zinc-500">
        Select an anomaly window to inspect dual-model consensus, Z-scores, and raw log evidence.
      </div>
    );
  }

  const zScores = incident.z_scores || {};
  const evidenceLogs = incident.evidence_logs || [];
  const ensemble = incident.ensemble || null;

  const copyTrace = () => {
    const text = evidenceLogs.map((e) => `[L#${e.line_id}] ${e.raw_msg}`).join("\n");
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="bg-[#121215] border border-[#27272A] rounded-lg flex flex-col h-full">
      <div className="px-4 py-3 border-b border-[#27272A] flex items-center justify-between">
        <div className="flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-rose-400" />
          <span className="text-xs font-semibold text-zinc-100">
            Evidence & Consensus Inspector — {incident.incident_id}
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
                Dual-Detector Consensus Engine
              </span>
              <span className="px-2 py-0.5 text-[10px] font-mono-tabular rounded-xs bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                {ensemble.consensus_status}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2 text-xs font-mono-tabular">
              <div className="bg-[#121215] border border-[#27272A] rounded p-2">
                <span className="text-[10px] text-zinc-500 block">M3 IFOREST</span>
                <span className="font-semibold text-zinc-100">
                  {(ensemble.member3_iforest_score * 100).toFixed(0)}%
                </span>
              </div>
              <div className="bg-[#121215] border border-[#27272A] rounded p-2">
                <span className="text-[10px] text-zinc-500 block">TEMPLATE NOVELTY</span>
                <span className="font-semibold text-cyan-400">
                  {(ensemble.template_novelty_score * 100).toFixed(0)}% ({ensemble.surprise_bits}b)
                </span>
              </div>
              <div className="bg-[#121215] border border-[#27272A] rounded p-2">
                <span className="text-[10px] text-zinc-500 block">CALIBRATED SCORE</span>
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
            Detection Trigger Attribution
          </div>
          <p className="text-xs font-mono-tabular text-zinc-200">{incident.trigger_reason}</p>
        </div>

        {/* Rolling Z-Score Bars */}
        {Object.keys(zScores).length > 0 && (
          <div className="space-y-2">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400">
              <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
              <span>Feature Deviation (Rolling Z-Score)</span>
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
                      <span className="text-zinc-400">{metric}</span>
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
              <span>Ground-Truth Raw Log Trace ({evidenceLogs.length} lines)</span>
            </div>
            <button
              onClick={copyTrace}
              className="flex items-center gap-1 px-2 py-0.5 text-[10px] font-mono-tabular bg-[#09090B] hover:bg-[#18181B] border border-[#27272A] rounded text-zinc-300 transition-colors"
            >
              {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
              {copied ? "Copied" : "Copy Trace"}
            </button>
          </div>

          <div className="bg-[#050507] border border-[#27272A] rounded-md divide-y divide-[#18181B] font-mono-tabular text-[11px]">
            {evidenceLogs.map((ev, idx) => (
              <div key={ev.line_id || idx} className="p-2.5 flex items-start gap-2.5">
                <span className="px-1.5 py-0.5 rounded bg-[#121215] text-cyan-400 text-[10px] shrink-0">
                  L#{ev.line_id}
                </span>
                <span className="text-zinc-300 break-all leading-relaxed">{ev.raw_msg}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
