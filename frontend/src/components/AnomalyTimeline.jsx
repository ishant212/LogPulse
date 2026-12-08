import React from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";

const TICK = { fontSize: 10, fontFamily: "JetBrains Mono" };

export default function AnomalyTimeline({ baselines, overview, anomalies = [], mapService }) {
  const windows = overview?.series || baselines?.windows || [];

  const anomalyMap = {};
  anomalies.forEach((a) => {
    const key = String(a.timestamp || "").slice(0, 16);
    if (!anomalyMap[key] || a.anomaly_score > anomalyMap[key].anomaly_score) {
      anomalyMap[key] = a;
    }
  });

  const data = windows.map((w) => {
    const t = String(w.timestamp || "").slice(11, 16);
    const hit = anomalyMap[String(w.timestamp || "").slice(0, 16)];
    return {
      time: t,
      errorRate: Number(((w.error_rate || 0) * 100).toFixed(2)),
      anomalyScore: hit ? Number((hit.anomaly_score * 100).toFixed(1)) : 0,
      incidentService: hit ? mapService(hit.service) : null,
    };
  });

  return (
    <div className="bg-[#111827] border border-[#1F2937] rounded-lg p-4">
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className="text-xs font-semibold text-zinc-100">
            Anomaly Timeline (Isolation Forest Score vs. Error Rate)
          </h3>
          <p className="text-[11px] text-zinc-400">
            Red bars mark multi-feature anomaly detections; benign traffic bursts are suppressed
          </p>
        </div>
        <div className="flex items-center gap-4 text-[11px] font-mono-tabular">
          <span className="flex items-center gap-1.5 text-[#FF4D5E]">
            <span className="w-2.5 h-2.5 bg-[#E20015] inline-block rounded-sm" /> Anomaly Score (%)
          </span>
          <span className="flex items-center gap-1.5 text-[#4DB3E6]">
            <span className="w-2.5 h-0.5 bg-[#007BC0] inline-block" /> Error Rate (%)
          </span>
        </div>
      </div>

      <div className="h-48">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data}>
            <CartesianGrid stroke="#1F2937" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="time" stroke="#6B7280" tick={TICK} />
            <YAxis stroke="#6B7280" tick={TICK} width={36} />
            <Tooltip
              contentStyle={{
                backgroundColor: "#090D16",
                borderColor: "#1F2937",
                fontSize: "11px",
                fontFamily: "JetBrains Mono",
              }}
            />
            <Bar
              dataKey="anomalyScore"
              name="Anomaly Score (%)"
              fill="#E20015"
              radius={[2, 2, 0, 0]}
              barSize={14}
            />
            <Line
              type="monotone"
              dataKey="errorRate"
              name="Error Rate (%)"
              stroke="#007BC0"
              strokeWidth={2}
              dot={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}