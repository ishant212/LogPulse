import React from "react";
import { ChevronRight } from "lucide-react";
import { CONSENSUS, explainTrigger } from "../lib/plain";

const SEVERITY_STYLES = {
  CRITICAL: "bg-rose-500/15 text-rose-400 border-rose-500/30",
  HIGH: "bg-rose-500/10 text-rose-300 border-rose-500/25",
  MEDIUM: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  LOW: "bg-[#18181B] text-zinc-300 border-[#27272A]",
};

export default function AlertFeed({
  anomalies,
  selectedId,
  onSelect,
  severityFilter,
  onFilterChange,
  mapService,
}) {
  return (
    <div className="bg-[#121215] border border-[#27272A] rounded-lg flex flex-col h-full">
      <div className="px-4 py-3 border-b border-[#27272A] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold text-zinc-100">
            Unusual minutes ({anomalies.length})
          </span>
          <span className="hidden sm:inline text-[10px] font-mono-tabular text-zinc-500">
            [J/K]
          </span>
        </div>
        <div className="flex items-center gap-1 bg-[#09090B] p-0.5 rounded-md border border-[#27272A]">
          {["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"].map((sev) => (
            <button
              key={sev}
              onClick={() => onFilterChange(sev)}
              className={`px-2 py-0.5 text-[10px] font-mono-tabular rounded transition-colors ${
                severityFilter === sev
                  ? "bg-[#27272A] text-zinc-100"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {sev}
            </button>
          ))}
        </div>
      </div>

      <div className="divide-y divide-[#27272A] overflow-y-auto max-h-[480px]">
        {anomalies.map((item) => {
          const isSelected = item.incident_id === selectedId;
          const badge = SEVERITY_STYLES[item.severity_tag] || SEVERITY_STYLES.LOW;
          const consensus = item.ensemble?.consensus_status;
          const ensScore = item.ensemble?.calibrated_ensemble_score ?? item.anomaly_score ?? 0;

          return (
            <button
              key={item.incident_id}
              onClick={() => onSelect(item)}
              className={`w-full text-left p-3.5 transition-colors flex items-start justify-between gap-3 ${
                isSelected
                  ? "bg-cyan-500/10 border-l-2 border-l-cyan-400"
                  : "hover:bg-[#18181B]"
              }`}
            >
              <div className="space-y-1.5 min-w-0">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-xs font-mono-tabular font-semibold text-zinc-100">
                    {item.incident_id}
                  </span>
                  <span className={`px-1.5 py-0.2 text-[10px] font-mono-tabular border rounded ${badge}`}>
                    {item.severity_tag}
                  </span>
                  <span className="text-xs font-mono-tabular text-cyan-400">
                    {mapService(item.service)}
                  </span>
                </div>

                {consensus && (
                  <div className="inline-block px-1.5 py-0.2 text-[10px] font-mono-tabular rounded-xs bg-sky-500/10 text-sky-300 border border-sky-500/25">
                    {CONSENSUS[consensus] || consensus}
                  </div>
                )}

                <p className="text-xs text-zinc-300 line-clamp-2" title={item.trigger_reason}>{explainTrigger(item.trigger_reason)}</p>

                <div className="flex items-center gap-4 text-[11px] font-mono-tabular text-zinc-500">
                  <span>{String(item.timestamp || "").replace("T", " ").slice(0, 19)} UTC</span>
                  <span className="text-zinc-300">
                    Combined score: {(Number(ensScore) * 100).toFixed(0)}%
                  </span>
                </div>
              </div>
              <ChevronRight
                className={`w-4 h-4 shrink-0 mt-1 ${
                  isSelected ? "text-cyan-400" : "text-zinc-600"
                }`}
              />
            </button>
          );
        })}
      </div>
    </div>
  );
}
