import React from "react";
import { ChevronRight } from "lucide-react";

const SEVERITY_STYLES = {
  CRITICAL: "bg-[#E20015]/15 text-[#FF4D5E] border-[#E20015]/40",
  HIGH: "bg-[#E20015]/10 text-[#FF7A87] border-[#E20015]/25",
  MEDIUM: "bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/30",
  LOW: "bg-[#1F2937] text-zinc-300 border-[#1F2937]",
};

export default function AlertFeed({
  anomalies = [],
  selectedId,
  onSelect,
  severityFilter,
  onFilterChange,
  mapService,
}) {
  return (
    <div className="bg-[#111827] border border-[#1F2937] rounded-lg flex flex-col h-full">
      <div className="px-4 py-3 border-b border-[#1F2937] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold text-zinc-100">
            Anomaly Windows ({anomalies.length})
          </span>
          <span className="hidden sm:inline text-[10px] font-mono-tabular text-zinc-500">
            [J/K to navigate]
          </span>
        </div>
        <div className="flex items-center gap-1 bg-[#090D16] p-0.5 rounded-md border border-[#1F2937]">
          {["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"].map((sev) => (
            <button
              key={sev}
              onClick={() => onFilterChange(sev)}
              className={`px-2 py-0.5 text-[10px] font-mono-tabular rounded transition-colors ${
                severityFilter === sev
                  ? "bg-[#007BC0] text-white"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {sev}
            </button>
          ))}
        </div>
      </div>

      <div className="divide-y divide-[#1F2937] overflow-y-auto max-h-[460px]">
        {anomalies.map((item) => {
          const isSelected = item.incident_id === selectedId;
          const badge = SEVERITY_STYLES[item.severity_tag] || SEVERITY_STYLES.LOW;
          return (
            <button
              key={item.incident_id}
              onClick={() => onSelect(item)}
              className={`w-full text-left p-3.5 transition-colors flex items-start justify-between gap-3 border-l-2 ${
                isSelected
                  ? "bg-[#007BC0]/10 border-l-[#007BC0]"
                  : "border-l-transparent hover:bg-[#1F2937]/40"
              }`}
            >
              <div className="space-y-1.5 min-w-0">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-xs font-mono-tabular font-semibold text-zinc-100">
                    {item.incident_id}
                  </span>
                  <span className={`px-1.5 py-0.5 text-[10px] font-mono-tabular border rounded ${badge}`}>
                    {item.severity_tag}
                  </span>
                  <span className="text-xs font-mono-tabular text-[#4DB3E6]">
                    {mapService(item.service)}
                  </span>
                </div>
                <p className="text-xs text-zinc-300 line-clamp-2">{item.trigger_reason}</p>
                <div className="flex items-center gap-4 text-[11px] font-mono-tabular text-zinc-500">
                  <span>{String(item.timestamp || "").replace("T", " ").slice(0, 19)} UTC</span>
                  <span>SCORE: {(Number(item.anomaly_score || 0) * 100).toFixed(0)}%</span>
                </div>
              </div>
              <ChevronRight
                className={`w-4 h-4 shrink-0 mt-1 ${isSelected ? "text-[#007BC0]" : "text-zinc-600"}`}
              />
            </button>
          );
        })}
        {anomalies.length === 0 && (
          <div className="p-6 text-center text-xs text-zinc-500">No anomalies for this filter.</div>
        )}
      </div>
    </div>
  );
}