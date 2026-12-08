import React, { useState, useMemo } from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceArea,
  Brush,
} from "recharts";
import { Search, FilterX, X } from "lucide-react";
import { metricName } from "../lib/plain";

const TICK = { fontSize: 10, fontFamily: "JetBrains Mono" };
const TIP = {
  backgroundColor: "#090D16",
  borderColor: "#1F2937",
  fontSize: "11px",
  fontFamily: "JetBrains Mono",
};

const levelClass = (level) =>
  ["ERROR", "CRITICAL", "FATAL"].includes(level)
    ? "bg-[#E20015]/15 text-[#FF4D5E]"
    : ["WARN", "WARNING"].includes(level)
    ? "bg-[#F59E0B]/15 text-[#F59E0B]"
    : "bg-[#1F2937] text-zinc-300";

function formatShortTime(ts) {
  if (!ts) return "";
  try {
    return new Date(ts).toISOString().substring(11, 16);
  } catch {
    return String(ts).slice(11, 16);
  }
}

function highlightTemplate(tpl) {
  if (!tpl) return "";
  return String(tpl)
    .split(/(<\*>)/g)
    .map((part, idx) =>
      part === "<*>" ? (
        <span
          key={idx}
          className="px-1 mx-0.5 rounded-sm bg-[#007BC0]/15 text-[#4DB3E6] border border-[#007BC0]/30 font-semibold"
        >
          {"<*>"}
        </span>
      ) : (
        <span key={idx}>{part}</span>
      )
    );
}

function Cell({ label, value, sub, valueClass = "text-zinc-100", subClass = "text-zinc-400" }) {
  return (
    <div className="p-3.5">
      <div className="text-[10px] font-mono-tabular uppercase tracking-wider text-zinc-500">
        {label}
      </div>
      <div className={`text-xl font-semibold font-mono-tabular mt-1 ${valueClass}`}>{value}</div>
      <div className={`text-[11px] font-mono-tabular mt-0.5 ${subClass}`}>{sub}</div>
    </div>
  );
}

export default function ExplorerBaselines({
  overview,
  baselines,
  logs = [],
  anomalies = [],
  mapService,
}) {
  const [selectedService, setSelectedService] = useState("ALL");
  const [selectedLevel, setSelectedLevel] = useState("ALL");
  const [selectedTemplateId, setSelectedTemplateId] = useState(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [inspectedLog, setInspectedLog] = useState(null);

  const windows = useMemo(() => {
    const raw = overview?.series || baselines?.windows || [];
    return raw.map((w) => ({
      ...w,
      timeLabel: formatShortTime(w.timestamp),
      errorPct: Number(((w.error_rate || 0) * 100).toFixed(2)),
      avgLatency: w.avg_latency != null ? Number(Number(w.avg_latency).toFixed(1)) : null,
    }));
  }, [baselines, overview]);

  const availableMetrics =
    overview?.available_metrics ||
    baselines?.available_metrics || ["log_volume", "error_rate", "avg_latency"];

  const hasLatency =
    availableMetrics.includes("avg_latency") &&
    windows.some((w) => w.avgLatency !== null && !Number.isNaN(w.avgLatency));

  const anomalyZone = useMemo(() => {
    const high = anomalies.filter((a) => ["CRITICAL", "HIGH"].includes(a.severity_tag));
    if (!high.length || !windows.length) return null;
    const times = high.map((a) => formatShortTime(a.timestamp)).sort();
    const labels = new Set(windows.map((w) => w.timeLabel));
    const start = times.find((t) => labels.has(t));
    const end = [...times].reverse().find((t) => labels.has(t));
    return start && end ? { start, end } : null;
  }, [anomalies, windows]);

  const serviceHealth = useMemo(() => {
    const map = {};
    logs.forEach((l) => {
      const svc = l.service || "unknown";
      if (!map[svc]) map[svc] = { raw: svc, total: 0, errors: 0, warns: 0 };
      map[svc].total += 1;
      const lv = String(l.level).toUpperCase();
      if (["ERROR", "CRITICAL", "FATAL"].includes(lv)) map[svc].errors += 1;
      else if (["WARN", "WARNING"].includes(lv)) map[svc].warns += 1;
    });
    let list = Object.values(map).sort((a, b) => b.total - a.total);
    if (overview?.services?.length) {
      list = overview.services.map((s) => ({
        raw: s.raw || s.service,
        total: s.count || 0,
        errors: s.errors || 0,
        warns: s.warnings || 0,
      }));
    }
    const maxTotal = list[0]?.total || 1;
    return list.map((s) => ({
      ...s,
      errPct: s.total ? ((s.errors / s.total) * 100).toFixed(1) : "0.0",
      barPct: Math.round((s.total / maxTotal) * 100),
    }));
  }, [logs, overview]);

  const topTemplates = useMemo(() => {
    if (overview?.templates?.length) {
      const maxCount = overview.templates[0]?.count || 1;
      return overview.templates.map((t) => {
        const text = String(t.template || "");
        const level =
          t.level ||
          (/ERROR|failed|Timed out/.test(text)
            ? "ERROR"
            : /Reconnecting/.test(text)
            ? "WARNING"
            : "INFO");
        return {
          ...t,
          template_id: String(t.template_id),
          level,
          pct: Math.round((t.count / maxCount) * 100),
        };
      });
    }
    const counts = {};
    logs.forEach((l) => {
      const key = String(l.template_id || "T0");
      if (!counts[key]) {
        counts[key] = {
          template_id: key,
          template: l.template || l.raw_msg,
          level: l.level || "INFO",
          count: 0,
        };
      }
      counts[key].count += 1;
    });
    const list = Object.values(counts).sort((a, b) => b.count - a.count);
    const maxCount = list[0]?.count || 1;
    return list.slice(0, 8).map((i) => ({ ...i, pct: Math.round((i.count / maxCount) * 100) }));
  }, [overview, logs]);

  const filteredLogs = useMemo(() => {
    const q = searchQuery.toLowerCase();
    return logs
      .filter((l) => selectedService === "ALL" || l.service === selectedService)
      .filter((l) => selectedLevel === "ALL" || l.level === selectedLevel)
      .filter((l) => !selectedTemplateId || String(l.template_id) === selectedTemplateId)
      .filter(
        (l) =>
          !q ||
          String(l.raw_msg || "").toLowerCase().includes(q) ||
          String(l.template || "").toLowerCase().includes(q)
      )
      .slice(0, 150);
  }, [logs, selectedService, selectedLevel, selectedTemplateId, searchQuery]);

  const totalLogs = overview?.total_logs ?? logs.length;
  const topShare = totalLogs
    ? `${Math.round((topTemplates.reduce((a, t) => a + t.count, 0) / totalLogs) * 100)}%`
    : "N/A";

  const avgErrRate = useMemo(() => {
    if (!windows.length) return "0.00%";
    const mean = windows.reduce((a, w) => a + (w.error_rate || 0), 0) / windows.length;
    return `${(mean * 100).toFixed(2)}%`;
  }, [windows]);

  const baselineLat = useMemo(() => {
    const stat =
      overview?.baseline?.baseline?.avg_latency?.mean ?? baselines?.baseline?.avg_latency?.mean;
    if (stat != null) return `${Number(stat).toFixed(1)} ms`;
    const valid = windows.filter((w) => w.avgLatency != null);
    if (!valid.length) return "N/A";
    return `${(valid.reduce((a, b) => a + b.avgLatency, 0) / valid.length).toFixed(1)} ms`;
  }, [overview, baselines, windows]);

  return (
    <div className="space-y-4">
      {/* Instrumentation ribbon */}
      <div className="bg-[#111827] border border-[#1F2937] rounded-lg grid grid-cols-2 lg:grid-cols-5 divide-y lg:divide-y-0 lg:divide-x divide-[#1F2937]">
        <Cell
          label="Log lines read"
          value={Number(totalLogs).toLocaleString()}
          sub={`from ${overview?.services?.length || serviceHealth.length} components`}
          subClass="text-[#007BC0]"
        />
        <Cell
          label="Repeated messages"
          value={topShare}
          sub={`of lines are the ${topTemplates.length} commonest kinds`}
        />
        <Cell
          label="Typical response time"
          value={baselineLat}
          valueClass="text-[#00A878]"
          sub={hasLatency ? "from web request logs" : "these logs do not record it"}
        />
        <Cell
          label="Average error share"
          value={avgErrRate}
          valueClass="text-[#FF4D5E]"
          sub="per minute that had logs"
        />
        <div className="p-3.5 col-span-2 lg:col-span-1">
          <div className="text-[10px] font-mono-tabular uppercase tracking-wider text-zinc-500">
            What is being measured
          </div>
          <div className="flex flex-wrap gap-1 mt-1.5">
            {availableMetrics.map((m) => (
              <span
                key={m}
                className="px-1.5 py-0.5 text-[10px] font-mono-tabular rounded-sm bg-[#090D16] text-zinc-300 border border-[#1F2937]"
              >
                {metricName(m)}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Master chart + health matrix */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-8 bg-[#111827] border border-[#1F2937] rounded-lg p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <div className="flex items-center gap-2">
                <span className="w-1.5 h-4 bg-[#007BC0] rounded-sm" />
                <h3 className="text-xs font-semibold tracking-wide text-zinc-100">
                  Activity over time, minute by minute
                </h3>
              </div>
              <p className="text-[11px] text-zinc-400 mt-0.5 pl-3.5">
                Drag the handles under the chart to zoom into a period
              </p>
            </div>
            <div className="flex items-center gap-3 text-[11px] font-mono-tabular">
              <span className="flex items-center gap-1.5 text-[#4DB3E6]">
                <span className="w-2.5 h-2.5 bg-[#007BC0] rounded-sm" /> Log lines
              </span>
              {hasLatency && (
                <span className="flex items-center gap-1.5 text-[#00A878]">
                  <span className="w-2.5 h-0.5 bg-[#00A878]" /> Latency (ms)
                </span>
              )}
              <span className="flex items-center gap-1.5 text-[#FF4D5E]">
                <span className="w-2.5 h-0.5 bg-[#E20015]" /> Share that are errors
              </span>
            </div>
          </div>

          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={windows}>
                <defs>
                  <linearGradient id="volFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#007BC0" stopOpacity={0.28} />
                    <stop offset="95%" stopColor="#007BC0" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="#1F2937" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="timeLabel" stroke="#6B7280" tick={TICK} />
                <YAxis yAxisId="left" stroke="#6B7280" tick={TICK} width={38} />
                <YAxis yAxisId="right" orientation="right" stroke="#6B7280" tick={TICK} width={38} />
                <YAxis yAxisId="err" hide domain={[0, "auto"]} />
                <Tooltip contentStyle={TIP} />
                {anomalyZone && (
                  <ReferenceArea
                    yAxisId="left"
                    x1={anomalyZone.start}
                    x2={anomalyZone.end}
                    fill="#E20015"
                    fillOpacity={0.12}
                    stroke="#E20015"
                    strokeOpacity={0.4}
                    strokeDasharray="3 3"
                  />
                )}
                <Area
                  yAxisId="left"
                  type="monotone"
                  dataKey="log_volume"
                  name="Events/min"
                  stroke="#007BC0"
                  strokeWidth={2}
                  fill="url(#volFill)"
                />
                {hasLatency && (
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="avgLatency"
                    name="Avg Latency (ms)"
                    stroke="#00A878"
                    strokeWidth={2}
                    dot={false}
                    connectNulls
                  />
                )}
                <Line
                  yAxisId="err"
                  type="monotone"
                  dataKey="errorPct"
                  name="Error Rate (%)"
                  stroke="#E20015"
                  strokeWidth={2}
                  dot={false}
                />
                <Brush
                  dataKey="timeLabel"
                  height={20}
                  stroke="#1F2937"
                  fill="#090D16"
                  tickFormatter={() => ""}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="xl:col-span-4 bg-[#111827] border border-[#1F2937] rounded-lg p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-xs font-semibold text-zinc-100">Component health</h3>
            {selectedService !== "ALL" && (
              <button
                onClick={() => setSelectedService("ALL")}
                className="text-[10px] font-mono-tabular text-[#007BC0] hover:underline"
              >
                Reset Filter
              </button>
            )}
          </div>
          <div className="space-y-2 flex-1 overflow-y-auto">
            {serviceHealth.map((svc) => {
              const degraded = Number(svc.errPct) > 5;
              const active = selectedService === svc.raw;
              return (
                <button
                  key={svc.raw}
                  onClick={() => setSelectedService(active ? "ALL" : svc.raw)}
                  className={`w-full text-left p-3 rounded-md border transition-colors space-y-2 ${
                    active
                      ? "bg-[#007BC0]/10 border-[#007BC0]/50"
                      : "bg-[#090D16] border-[#1F2937] hover:border-[#374151]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className={`w-2 h-2 rounded-full shrink-0 ${
                          degraded ? "bg-[#E20015]" : "bg-[#00A878]"
                        }`}
                      />
                      <span className="text-xs font-mono-tabular text-zinc-100 truncate">
                        {mapService(svc.raw)}
                      </span>
                    </div>
                    <span
                      className={`text-[10px] font-mono-tabular px-1.5 py-0.5 rounded-sm ${
                        degraded ? "bg-[#E20015]/15 text-[#FF4D5E]" : "bg-[#00A878]/10 text-[#00A878]"
                      }`}
                    >
                      {svc.errPct}% errors
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[11px] font-mono-tabular text-zinc-400">
                    <span>{svc.total.toLocaleString()} events</span>
                    <span>
                      {svc.errors} errors / {svc.warns} warnings
                    </span>
                  </div>
                  <div className="w-full h-1 bg-[#1F2937] rounded-full overflow-hidden">
                    <div
                      className={`h-full ${degraded ? "bg-[#E20015]" : "bg-[#007BC0]"}`}
                      style={{ width: `${svc.barPct}%` }}
                    />
                  </div>
                </button>
              );
            })}
          </div>
          <div className="text-[10px] font-mono-tabular text-zinc-600 mt-3 text-center">
            Click a component to see only its logs
          </div>
        </div>
      </div>

      {/* Templates + log stream */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 bg-[#111827] border border-[#1F2937] rounded-lg flex flex-col">
          <div className="px-4 py-3 border-b border-[#1F2937] flex items-center justify-between">
            <div>
              <h3 className="text-xs font-semibold text-zinc-100">Most common message types</h3>
              <p className="text-[11px] text-zinc-400">Similar lines grouped together. Click one to filter.</p>
            </div>
            {selectedTemplateId && (
              <button
                onClick={() => setSelectedTemplateId(null)}
                className="flex items-center gap-1 text-[11px] font-mono-tabular text-[#007BC0] hover:text-[#4DB3E6]"
              >
                <FilterX className="w-3 h-3" />
                Clear {selectedTemplateId}
              </button>
            )}
          </div>
          <div className="divide-y divide-[#1F2937] overflow-y-auto max-h-[440px]">
            {topTemplates.map((t) => {
              const isSelected = selectedTemplateId === t.template_id;
              return (
                <button
                  key={t.template_id}
                  onClick={() => setSelectedTemplateId(isSelected ? null : t.template_id)}
                  className={`w-full text-left p-3 transition-colors space-y-1.5 ${
                    isSelected ? "bg-[#007BC0]/10" : "hover:bg-[#1F2937]/40"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-mono-tabular font-semibold text-zinc-100">
                        {t.template_id}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded-sm text-[10px] font-mono-tabular ${levelClass(
                          t.level
                        )}`}
                      >
                        {t.level}
                      </span>
                    </div>
                    <span className="text-[11px] font-mono-tabular text-zinc-400">
                      {Number(t.count).toLocaleString()} times
                    </span>
                  </div>
                  <div className="text-[11px] font-mono-tabular text-zinc-300 break-all leading-relaxed">
                    {highlightTemplate(t.template)}
                  </div>
                  <div className="w-full h-1 bg-[#090D16] rounded-full overflow-hidden">
                    <div className="h-full bg-[#007BC0]" style={{ width: `${t.pct}%` }} />
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-7 bg-[#111827] border border-[#1F2937] rounded-lg flex flex-col relative overflow-hidden">
          <div className="px-4 py-3 border-b border-[#1F2937] flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold text-zinc-100">
              Log lines ({filteredLogs.length} shown, from the first {logs.length} loaded)
            </h3>
            <div className="flex items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search the lines..."
                  className="bg-[#090D16] border border-[#1F2937] focus:border-[#007BC0] outline-none rounded-md pl-8 pr-2.5 py-1 text-xs font-mono-tabular text-zinc-200 w-44"
                />
              </div>
              <select
                value={selectedLevel}
                onChange={(e) => setSelectedLevel(e.target.value)}
                className="bg-[#090D16] border border-[#1F2937] rounded-md px-2 py-1 text-xs font-mono-tabular text-zinc-200"
              >
                <option value="ALL">All Levels</option>
                <option value="INFO">INFO</option>
                <option value="WARNING">WARNING</option>
                <option value="ERROR">ERROR</option>
              </select>
            </div>
          </div>

          <div className="divide-y divide-[#1F2937] overflow-y-auto max-h-[440px] font-mono-tabular text-[11px]">
            {filteredLogs.map((log, idx) => (
              <button
                key={log.line_id ?? idx}
                onClick={() => setInspectedLog(log)}
                className="w-full text-left px-3 py-2 hover:bg-[#1F2937]/30 flex items-start gap-2.5 transition-colors"
              >
                <span className="text-zinc-600 w-12 shrink-0 text-right">{log.line_id}</span>
                <span className={`px-1.5 rounded-sm text-[10px] shrink-0 ${levelClass(log.level)}`}>
                  {log.level}
                </span>
                <span className="text-[#4DB3E6] shrink-0">[{mapService(log.service)}]</span>
                <span className="text-zinc-300 break-all">{log.raw_msg}</span>
              </button>
            ))}
            {filteredLogs.length === 0 && (
              <div className="p-6 text-center text-xs text-zinc-500">No logs match the filters.</div>
            )}
          </div>

          {inspectedLog && (
            <div className="absolute inset-x-0 bottom-0 bg-[#090D16] border-t border-[#007BC0]/50 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-mono-tabular font-semibold text-[#4DB3E6]">
                  Details of line #{inspectedLog.line_id} ({inspectedLog.template_id})
                </span>
                <button
                  onClick={() => setInspectedLog(null)}
                  className="text-zinc-400 hover:text-white"
                  aria-label="Close inspector"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono-tabular">
                {[
                  ["SERVICE", mapService(inspectedLog.service)],
                  ["HOST", inspectedLog.host || "N/A"],
                  [
                    "LATENCY",
                    inspectedLog.latency != null && !Number.isNaN(inspectedLog.latency)
                      ? `${Number(inspectedLog.latency).toFixed(2)} ms`
                      : "N/A",
                  ],
                  ["TIMESTAMP", `${formatShortTime(inspectedLog.timestamp)} UTC`],
                ].map(([k, v]) => (
                  <div key={k}>
                    <div className="text-[10px] text-zinc-500">{k}</div>
                    <div className="text-xs text-zinc-100 truncate">{v}</div>
                  </div>
                ))}
              </div>
              <div>
                <div className="text-[10px] font-mono-tabular text-zinc-500 mb-1">Message type</div>
                <div className="text-[11px] font-mono-tabular text-zinc-300 break-all">
                  {highlightTemplate(inspectedLog.template)}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}