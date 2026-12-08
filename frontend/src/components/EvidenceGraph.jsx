import React from "react";

const W = 1100;
const ROW = 34;
const COLORS = { CRITICAL: "#f43f5e", HIGH: "#f97316", MEDIUM: "#f59e0b", LOW: "#71717a" };

const cut = (text, n) => (String(text).length > n ? `${String(text).slice(0, n - 1)}…` : String(text));

function Box({ x, y, w, stroke, title, children }) {
  return (
    <g transform={`translate(${x}, ${y - 14})`}>
      <title>{title}</title>
      <rect width={w} height="28" rx="6" fill="#09090B" stroke={stroke} />
      {children}
    </g>
  );
}

const link = (x1, y1, x2, y2) => `M${x1} ${y1} C${(x1 + x2) / 2} ${y1} ${(x1 + x2) / 2} ${y2} ${x2} ${y2}`;
const middle = (ys) => (ys[0] + ys[ys.length - 1]) / 2;

/** Three columns: service, unusual minute, log lines that are its evidence. */
export default function EvidenceGraph({ items, mapService }) {
  if (!items.length) {
    return <p className="text-xs text-zinc-500 py-6 text-center">No evidence lines for this selection.</p>;
  }
  const services = [...new Set(items.map((i) => i.service))];
  let row = 0;
  const groups = services.map((service) => {
    const incidents = items
      .filter((i) => i.service === service)
      .map((incident) => {
        const logs = incident.logs.map((log) => ({ ...log, y: ROW * row++ + ROW / 2 }));
        return { ...incident, logs, y: middle(logs.map((l) => l.y)) };
      });
    return { service, incidents, y: middle(incidents.map((i) => i.y)) };
  });

  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${W} ${ROW * row}`} className="w-full min-w-[760px]" role="img" aria-label="Evidence graph">
        {groups.map((g) => (
          <g key={g.service}>
            {g.incidents.map((i) => {
              const color = COLORS[i.severity_tag] || COLORS.LOW;
              return (
                <g key={i.incident_id}>
                  <path d={link(150, g.y, 220, i.y)} fill="none" stroke={color} strokeOpacity="0.7" />
                  {i.logs.map((log) => (
                    <g key={log.line_id}>
                      <path d={link(440, i.y, 500, log.y)} fill="none" stroke="#3f3f46" />
                      <Box x={500} y={log.y} w={W - 502} stroke="#27272A" title={log.raw_msg || log.template}>
                        <text x="10" y="18" fontSize="11" fill="#d4d4d8" fontFamily="JetBrains Mono">
                          {cut(`L${log.line_id} ${log.level || ""}  ${log.template || log.raw_msg}`, 84)}
                        </text>
                      </Box>
                    </g>
                  ))}
                  <Box x={220} y={i.y} w={220} stroke={color} title={`${i.trigger_reason || ""} (${i.timestamp})`}>
                    <text x="10" y="18" fontSize="11" fill="#fafafa">
                      {`${i.incident_id} · ${i.severity_tag} · ${Number(i.anomaly_score || 0).toFixed(2)}`}
                    </text>
                  </Box>
                </g>
              );
            })}
            <Box x={1} y={g.y} w={149} stroke="#38bdf8" title={mapService(g.service)}>
              <text x="75" y="18" textAnchor="middle" fontSize="11" fill="#fafafa">
                {cut(mapService(g.service), 22)}
              </text>
            </Box>
          </g>
        ))}
      </svg>
    </div>
  );
}
