import React, { useState } from "react";
import { Terminal, ShieldAlert, BarChart3, Copy, Check } from "lucide-react";

function highlightTokens(text) {
  return String(text || "")
    .split(/(<\*>)/g)
    .map((part, i) =>
      part === "<*>" ? (
        <span key={i} className="px-0.5 rounded bg-[#007BC0]/20 text-[#4DB3E6]">
          {"<*>"}
        </span>
      ) : (
        <span key={i}>{part}</span>
      )
    );
}

export default function EvidenceCard({ incident, mapService }) {
  const [copied, setCopied] = useState(false);

  if (!incident) {
    return (
      <div className="bg-[#111827] border border-[#1F2937] rounded-lg p-8 text-center text-xs text-zinc-500">
        Select an anomaly window to inspect statistical deviations and raw log evidence.
      </div>
    );
  }

  const zScores = incident.z_scores || {};
  const evidenceLogs = incident.evidence_logs || [];

  const copyTrace = () => {
    const text = evidenceLogs.map((e) => `[L#${e.line_id}] ${e.raw_msg}`).join("\n");
    navigator.clipboard?.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="bg-[#111827] border border-[#1F2937] rounded-lg flex flex-col h-full">
      <div className="px-4 py-3 border-b border-[#1F2937] flex items-center justify-between">
        <div className="flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-[#E20015]" />
          <span className="text-xs font-semibold text-zinc-100">
            Evidence Inspector: {incident.incident_id}
          </span>
        </div>
        <span className="text-xs font-mono-tabular text-[#4DB3E6]">{mapService(incident.service)}</span>
      </div>

      <div className="p-4 space-y-4 overflow-y-auto">
        <div className="bg-[#090D16] border border-[#1F2937] rounded-md p-3">
          <div className="text-[10px] font-mono-tabular uppercase text-zinc-500 mb-1">
            Detection Trigger
          </div>
          <p className="text-xs font-mono-tabular text-zinc-200">{incident.trigger_reason}</p>
        </div>

        {Object.keys(zScores).length > 0 && (
          <div className="space-y-2">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400">
              <BarChart3 className="w-3.5 h-3.5 text-[#007BC0]" />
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
                    className="bg-[#090D16] border border-[#1F2937] rounded-md p-2.5 space-y-1.5"
                  >
                    <div className="flex items-center justify-between text-xs font-mono-tabular">
                      <span className="text-zinc-400">{metric}</span>
                      <span className={isHigh ? "text-[#FF4D5E] font-semibold" : "text-zinc-200"}>
                        {num >= 0 ? `+${num.toFixed(2)}` : num.toFixed(2)}σ
                      </span>
                    </div>
                    <div className="w-full h-1.5 bg-[#1F2937] rounded-full overflow-hidden">
                      <div
                        className={`h-full ${isHigh ? "bg-[#E20015]" : "bg-[#007BC0]"}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        <div className="space-y-2">
          <div className="flex items-center justify-between text-[11px] font-medium text-zinc-400">
            <div className="flex items-center gap-1.5">
              <Terminal className="w-3.5 h-3.5 text-[#00A878]" />
              <span>Raw Log Evidence ({evidenceLogs.length} lines)</span>
            </div>
            <button
              onClick={copyTrace}
              className="flex items-center gap-1 px-2 py-0.5 text-[10px] font-mono-tabular bg-[#090D16] hover:bg-[#1F2937] border border-[#1F2937] rounded text-zinc-300 transition-colors"
            >
              {copied ? <Check className="w-3 h-3 text-[#00A878]" /> : <Copy className="w-3 h-3" />}
              {copied ? "Copied" : "Copy Trace"}
            </button>
          </div>

          <div className="bg-[#05080F] border border-[#1F2937] rounded-md divide-y divide-[#111827] font-mono-tabular text-[11px]">
            {evidenceLogs.map((ev, idx) => (
              <div key={ev.line_id ?? idx} className="p-2.5 flex items-start gap-2.5">
                <span className="px-1.5 py-0.5 rounded bg-[#111827] text-[#4DB3E6] text-[10px] shrink-0">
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