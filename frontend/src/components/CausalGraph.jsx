import React from "react";

const W = 760;
const NODE_W = 150;
const NODE_H = 46;

const STATUS = {
  root_cause: { stroke: "#f43f5e", label: "Likely origin" },
  affected: { stroke: "#f59e0b", label: "Affected" },
  anomalous: { stroke: "#71717a", label: "Anomalous, no link" },
};

const RELATION = {
  causal_dependency: { color: "#38bdf8", dash: "", label: "Dependency, upstream first" },
  dependency_out_of_order: { color: "#a78bfa", dash: "7 4", label: "Dependency, downstream first" },
  temporal: { color: "#71717a", dash: "2 4", label: "Same time only" },
};

/** Layered left-to-right layout along dependency edges; a circle when there are none. */
function layout(nodes, edges) {
  const directed = edges.filter((e) => e.relation !== "temporal");
  if (!directed.length && nodes.length > 2) {
    const radius = Math.min(80 + nodes.length * 14, 230);
    const height = radius * 2 + 100;
    const pos = {};
    nodes.forEach((n, i) => {
      const a = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
      pos[n.id] = { x: W / 2 + radius * 1.4 * Math.cos(a), y: height / 2 + radius * Math.sin(a) };
    });
    return { pos, height };
  }

  const depth = Object.fromEntries(nodes.map((n) => [n.id, 0]));
  for (let i = 0; i < nodes.length; i += 1) {
    directed.forEach((e) => {
      depth[e.target] = Math.min(Math.max(depth[e.target], depth[e.source] + 1), nodes.length - 1);
    });
  }
  const layers = [];
  nodes.forEach((n) => (layers[depth[n.id]] ||= []).push(n.id));
  const columns = layers.filter(Boolean);
  const height = Math.max(220, Math.max(...columns.map((c) => c.length)) * 78 + 30);
  const pos = {};
  columns.forEach((ids, col) => {
    ids.forEach((id, row) => {
      pos[id] = {
        x: ((col + 0.5) * W) / columns.length,
        y: ((row + 0.5) * height) / ids.length,
      };
    });
  });
  return { pos, height };
}

/** Point where the line from the node centre towards (tx, ty) leaves the node box. */
function boxEdge(from, tx, ty) {
  const dx = tx - from.x;
  const dy = ty - from.y;
  const scale = Math.min(NODE_W / 2 / Math.abs(dx || 1e-6), NODE_H / 2 / Math.abs(dy || 1e-6));
  return { x: from.x + dx * scale, y: from.y + dy * scale };
}

export default function CausalGraph({ nodes, edges, selected, onSelect, mapService }) {
  if (!nodes.length) {
    return <p className="text-xs text-zinc-500 py-10 text-center">No anomalies to graph.</p>;
  }
  const { pos, height } = layout(nodes, edges);
  const pairCount = {};

  return (
    <div className="space-y-2">
      <svg viewBox={`0 0 ${W} ${height}`} className="w-full" role="img" aria-label="Service correlation graph">
        <defs>
          {Object.entries(RELATION).map(([key, r]) => (
            <marker key={key} id={`arrow-${key}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M0 0L10 5L0 10z" fill={r.color} />
            </marker>
          ))}
        </defs>

        {edges.map((e) => {
          const a = pos[e.source];
          const b = pos[e.target];
          if (!a || !b) return null;
          const pair = [e.source, e.target].sort().join("|");
          const index = (pairCount[pair] = (pairCount[pair] ?? -1) + 1);
          const bend = index * 34;
          const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
          const mid = {
            x: (a.x + b.x) / 2 - ((b.y - a.y) / len) * bend,
            y: (a.y + b.y) / 2 + ((b.x - a.x) / len) * bend,
          };
          const start = boxEdge(a, mid.x, mid.y);
          const end = boxEdge(b, mid.x, mid.y);
          const style = RELATION[e.relation] || RELATION.temporal;
          const lag = Math.round(Math.abs(e.lag_seconds));
          const info = `${e.source} → ${e.target}: ${style.label}. Confidence ${Math.round(e.confidence * 100)}%, lag ${lag}s, ${e.evidence_count} incident pair(s).`;
          return (
            <g key={`${e.source}-${e.target}-${e.relation}`}>
              <title>{info}</title>
              <path
                d={`M${start.x} ${start.y} Q${mid.x} ${mid.y} ${end.x} ${end.y}`}
                fill="none"
                stroke={style.color}
                strokeWidth={1.5 + Math.min(e.evidence_count, 40) / 20}
                strokeDasharray={style.dash}
                markerEnd={e.relation === "temporal" ? undefined : `url(#arrow-${e.relation})`}
              />
              <path d={`M${start.x} ${start.y} Q${mid.x} ${mid.y} ${end.x} ${end.y}`} fill="none" stroke="transparent" strokeWidth="14" />
              {e.relation !== "temporal" && (
                <text x={(start.x + 2 * mid.x + end.x) / 4} y={(start.y + 2 * mid.y + end.y) / 4 - 6} textAnchor="middle" fontSize="10" fill="#a1a1aa">
                  {Math.round(e.confidence * 100)}% · {lag}s
                </text>
              )}
            </g>
          );
        })}

        {nodes.map((n) => {
          const p = pos[n.id];
          const status = STATUS[n.status] || STATUS.anomalous;
          const name = String(mapService(n.label));
          return (
            <g key={n.id} transform={`translate(${p.x - NODE_W / 2}, ${p.y - NODE_H / 2})`} onClick={() => onSelect(n.label)} className="cursor-pointer">
              <title>{`${name} · ${n.tier} · ${n.environment} ${n.version} · ${n.anomaly_count} anomalies, max ${n.max_severity} · ${status.label}`}</title>
              <rect width={NODE_W} height={NODE_H} rx="8" fill={selected === n.label ? "#1e293b" : "#09090B"} stroke={status.stroke} strokeWidth={n.status === "root_cause" ? 2.5 : 1.5} />
              <text x={NODE_W / 2} y="19" textAnchor="middle" fontSize="11" fill="#fafafa">
                {name.length > 23 ? `${name.slice(0, 22)}…` : name}
              </text>
              <text x={NODE_W / 2} y="35" textAnchor="middle" fontSize="9" fill="#a1a1aa">
                {n.anomaly_count} {n.anomaly_count === 1 ? "anomaly" : "anomalies"} · {n.max_severity}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[10px] text-zinc-400">
        {Object.values(STATUS).map((s) => (
          <span key={s.label} className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm border-2" style={{ borderColor: s.stroke }} />
            {s.label}
          </span>
        ))}
        {Object.values(RELATION).map((r) => (
          <span key={r.label} className="flex items-center gap-1.5">
            <svg width="22" height="4">
              <line x1="0" y1="2" x2="22" y2="2" stroke={r.color} strokeWidth="2" strokeDasharray={r.dash} />
            </svg>
            {r.label}
          </span>
        ))}
      </div>
    </div>
  );
}
