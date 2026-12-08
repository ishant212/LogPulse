import React, { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  ReferenceLine,
} from "recharts";
import { api } from "../api/client";
import CausalGraph from "../components/CausalGraph";
import EvidenceGraph from "../components/EvidenceGraph";
import { explainTrigger, metricName } from "../lib/plain";

const CARD = "bg-[#121215] border border-[#27272A] rounded-lg p-4";
const SELECT = "bg-[#09090B] border border-[#27272A] rounded-md px-2 py-1 text-xs text-zinc-200";
const TICK = { fontSize: 10, fill: "#a1a1aa", fontFamily: "JetBrains Mono" };
const RISK = {
  HIGH: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  MEDIUM: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  LOW: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  INSUFFICIENT_DATA: "bg-zinc-500/15 text-zinc-400 border-zinc-500/30",
};

const clock = (ts) => String(ts || "").slice(11, 16);
const stamp = (ts) => String(ts || "").slice(0, 16).replace("T", " ");

export default function CausalForecast({ mapService }) {
  const [dataset, setDataset] = useState("");
  const [groupId, setGroupId] = useState("");
  const [asOf, setAsOf] = useState("");
  const [service, setService] = useState("");
  const [metric, setMetric] = useState("");
  const [horizon, setHorizon] = useState(15);
  const [graph, setGraph] = useState(null);
  const [forecast, setForecast] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let live = true;
    setError("");
    api
      .graph({ dataset_id: dataset, group_id: groupId })
      .then((res) => live && setGraph(res))
      .catch((err) => live && setError(err.message));
    return () => {
      live = false;
    };
  }, [dataset, groupId]);

  useEffect(() => {
    let live = true;
    api
      .forecast({ dataset_id: dataset, as_of: asOf, service, metric, horizon })
      .then((res) => live && setForecast(res))
      .catch((err) => live && setError(err.message));
    return () => {
      live = false;
    };
  }, [dataset, asOf, service, metric, horizon]);

  const changeDataset = (value) => {
    setDataset(value);
    setGroupId("");
    setAsOf("");
    setService("");
    setMetric("");
    setGraph(null);
    setForecast(null);
  };

  const pickGroup = (group) => {
    const next = group && group.group_id !== groupId ? group : null;
    setGroupId(next ? next.group_id : "");
    setAsOf(next ? next.end_time : "");
    setService("");
    setMetric("");
  };

  const pickService = (name) => {
    setService(name);
    setMetric("");
  };

  const groups = [...(graph?.groups || [])].sort(
    (a, b) => (a.scope === b.scope ? 0 : a.scope === "cross_service" ? -1 : 1)
  );
  const series = forecast?.series;
  const lead = groups.find((g) => g.group_id === groupId) || groups[0];
  const followers = lead?.affected_services.filter((s) => s !== lead.root_service) || [];
  const story = !graph
    ? ""
    : lead?.scope === "cross_service"
    ? `${mapService(lead.root_service)} probably started it, and ${followers.map(mapService).join(", ")} had trouble around the same time.`
    : "no service appears to be dragging another one down in this data.";
  const points = (series?.points || []).map((p) => ({ ...p, time: clock(p.timestamp) }));

  return (
    <div className="space-y-4">
      <div className={`${CARD} flex flex-wrap items-center gap-3 text-xs text-zinc-400`}>
        <label className="flex items-center gap-2">
          Dataset
          <select className={SELECT} value={dataset} onChange={(e) => changeDataset(e.target.value)}>
            <option value="">Loaded data</option>
            {(graph?.datasets || (dataset ? [dataset] : [])).map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </label>
        {graph && (
          <span>
            {graph.summary.total_events} anomalies · {graph.groups.length} correlated groups ·{" "}
            {graph.groups.filter((g) => g.scope === "cross_service").length} cross-service
          </span>
        )}
        {!graph && !error && <span>Analysing… a new dataset can take a few seconds.</span>}
        {error && <span className="text-rose-400">{error}</span>}
      </div>

      {story && <p className="text-xs text-sky-200 px-1">In short: {story}</p>}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className={`${CARD} xl:col-span-8`}>
          <h3 className="text-xs font-semibold text-zinc-100 mb-1">
            Which service affected which? {groupId && `(${groupId})`}
          </h3>
          <p className="text-[11px] text-zinc-500 mb-3">
            Links are hypotheses from timing and the configured dependency map, not proof of cause. Click a node to
            forecast it.
          </p>
          {graph && <CausalGraph nodes={graph.nodes} edges={graph.edges} selected={series?.service} onSelect={pickService} mapService={mapService} />}
          {graph && !graph.edges.length && (
            <p className="text-[11px] text-zinc-400 mt-3">
              No cross-service links here.{" "}
              {dataset !== "OpenStack" && graph.datasets.includes("OpenStack") && (
                <button className="text-sky-400 underline" onClick={() => changeDataset("OpenStack")}>
                  Open the OpenStack dataset
                </button>
              )}
            </p>
          )}
        </div>

        <div className={`${CARD} xl:col-span-4`}>
          <h3 className="text-xs font-semibold text-zinc-100 mb-2">Correlated groups</h3>
          <div className="space-y-2 max-h-[360px] overflow-y-auto">
            {groups.map((g) => (
              <button
                key={g.group_id}
                onClick={() => pickGroup(g)}
                className={`w-full text-left p-2.5 rounded-md border text-[11px] ${
                  g.group_id === groupId ? "border-sky-500/60 bg-sky-500/10" : "border-[#27272A] bg-[#09090B]"
                }`}
              >
                <div className="flex justify-between font-mono-tabular text-zinc-300">
                  <span>
                    {g.group_id} · {g.severity}
                  </span>
                  <span>{Math.round(g.correlation_confidence * 100)}%</span>
                </div>
                <div className="text-zinc-400 mt-1">{g.summary}</div>
                <div className="text-zinc-500 mt-1 font-mono-tabular">{stamp(g.start_time)}</div>
              </button>
            ))}
            {graph && !groups.length && <p className="text-[11px] text-zinc-500">No anomalies close enough in time.</p>}
          </div>
        </div>
      </div>

      <div className={CARD}>
        <h3 className="text-xs font-semibold text-zinc-100 mb-1">Evidence graph {groupId && `(${groupId})`}</h3>
        <p className="text-[11px] text-zinc-500 mb-3">
          Service → unusual minute → the log lines behind it. Shows the 8 strongest. Hover a box for the full text.
        </p>
        {graph && <EvidenceGraph items={graph.evidence || []} mapService={mapService} />}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className={`${CARD} xl:col-span-8 space-y-3`}>
          <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-400">
            <h3 className="text-xs font-semibold text-zinc-100 mr-auto">
              Forecast {series && `— ${mapService(series.service)}`}
            </h3>
            <select className={SELECT} value={series?.metric || ""} onChange={(e) => setMetric(e.target.value)} aria-label="Metric">
              {(forecast?.metrics || []).map((m) => (
                <option key={m} value={m}>
                  {metricName(m)}
                </option>
              ))}
            </select>
            <select className={SELECT} value={horizon} onChange={(e) => setHorizon(Number(e.target.value))} aria-label="Horizon">
              {[5, 15, 30, 60].map((h) => (
                <option key={h} value={h}>
                  next {h} min
                </option>
              ))}
            </select>
          </div>

          {series && (
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <span className={`px-2 py-0.5 rounded border font-mono-tabular ${RISK[series.risk_level]}`}>
                {series.risk_level.replace("_", " ")}
              </span>
              <span className="text-zinc-300">{series.why}</span>
              {series.r_squared != null && (
                <span className="text-zinc-500 font-mono-tabular">
                  trend is {series.r_squared >= 0.7 ? "clear" : series.r_squared >= 0.3 ? "moderate" : "too weak to rely on"} (R² {series.r_squared})
                </span>
              )}
            </div>
          )}
          {series?.next_step && <p className="text-[11px] text-zinc-400">What next: {series.next_step}</p>}

          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={points} margin={{ top: 20, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#27272A" vertical={false} />
                <XAxis dataKey="time" tick={TICK} minTickGap={24} />
                <YAxis tick={TICK} />
                <Tooltip contentStyle={{ backgroundColor: "#09090B", borderColor: "#27272A", fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area dataKey="band" name="95% range" stroke="none" fill="#38bdf8" fillOpacity={0.12} isAnimationActive={false} />
                <Line dataKey="actual" name="Observed" stroke="#38bdf8" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line dataKey="forecast" name="Forecast" stroke="#38bdf8" strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
                <Line dataKey="later_actual" name="What happened next" stroke="#a1a1aa" strokeWidth={2} dot={false} isAnimationActive={false} />
                {series?.threshold != null && (
                  <ReferenceLine y={series.threshold} stroke="#f59e0b" strokeDasharray="3 3" label={{ value: "usual limit (p95)", fill: "#a1a1aa", fontSize: 10, position: "insideTopLeft" }} ifOverflow="extendDomain" />
                )}
                {series && <ReferenceLine x={clock(series.as_of)} stroke="#71717a" label={{ value: "now", fill: "#a1a1aa", fontSize: 10, position: "top" }} />}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <p className="text-[10px] text-zinc-500">
            Linear trend over the previous 30 minutes, as of {stamp(forecast?.as_of)}. Only data up to “now” is used.
          </p>
        </div>

        <div className={`${CARD} xl:col-span-4`}>
          <h3 className="text-xs font-semibold text-zinc-100 mb-2">Risk by service</h3>
          <div className="space-y-2 max-h-[380px] overflow-y-auto">
            {(forecast?.risks || []).map((r) => (
              <button
                key={r.service}
                onClick={() => {
                  setService(r.service);
                  setMetric(r.metric);
                }}
                className={`w-full text-left p-2.5 rounded-md border text-[11px] ${
                  r.service === series?.service ? "border-sky-500/60 bg-sky-500/10" : "border-[#27272A] bg-[#09090B]"
                }`}
              >
                <div className="flex justify-between gap-2">
                  <span className="font-mono-tabular text-zinc-100 truncate">{mapService(r.service)}</span>
                  <span className={`px-1.5 rounded border text-[10px] font-mono-tabular ${RISK[r.risk_level]}`}>
                    {r.risk_level.replace("_", " ")}
                  </span>
                </div>
                <div className="text-zinc-400 mt-1">{r.why}</div>
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className={CARD}>
        <h3 className="text-xs font-semibold text-zinc-100 mb-2">
          Event timeline {graph && `(${graph.timeline.length} of ${graph.timeline_total})`}
        </h3>
        <div className="max-h-64 overflow-y-auto divide-y divide-[#18181B]">
          {(graph?.timeline || []).map((item, i) => (
            <button
              key={`${item.timestamp}-${i}`}
              onClick={() => {
                setAsOf(item.timestamp);
                pickService(item.service);
              }}
              className="w-full text-left py-1.5 flex gap-3 text-[11px] font-mono-tabular hover:bg-[#18181B]"
            >
              <span className="text-zinc-500 shrink-0">{stamp(item.timestamp)}</span>
              <span className="text-sky-300 shrink-0 w-36 truncate">{mapService(item.service)}</span>
              <span className="text-zinc-400 shrink-0 w-20">{item.severity || "metric"}</span>
              <span className="text-zinc-300 truncate" title={item.description}>
                {item.event_type === "anomaly"
                  ? explainTrigger(item.description)
                  : `${metricName(item.metric)} rose from ${item.previous_value} to ${item.value}`}
              </span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
