// Plain-language wording for technical values. The raw values stay visible next to it.

const METRICS = {
  log_volume: "Number of log lines",
  error_count: "Errors",
  error_rate: "Share of lines that are errors",
  warning_count: "Warnings",
  warning_rate: "Share of lines that are warnings",
  unique_templates: "Different kinds of message",
  template_rarity: "Rarely seen messages",
  avg_latency: "Average response time",
  p95_latency: "Slowest responses",
  max_latency: "Longest response",
  http_5xx_count: "Server errors",
  http_failure_rate: "Failed web requests",
};

export const metricName = (key) => METRICS[key] || String(key || "").replaceAll("_", " ");

export const CONSENSUS = {
  CONFIRMED_BY_BOTH_MODELS: "Both checks agree",
  METRIC_DRIFT_DOMINANT: "Mainly unusual numbers",
  RARE_TEMPLATE_DOMINANT: "Mainly unusual messages",
  BENIGN_OR_LOW_CONFIDENCE: "Weak signal, may be harmless",
};

export const PATTERNS = {
  error_spike: "Errors jumped",
  warning_escalation: "Warnings are piling up",
  increasing_latency: "It is getting slower",
  resource_saturation: "It is running out of resources",
  cascading_dependency_risk: "A service it depends on is in trouble",
};

export const patternText = (patterns) =>
  (patterns || []).map((p) => PATTERNS[p] || p.replaceAll("_", " ")).join(", ");

/** Turn the detector's trigger string into short sentences. */
export function explainTrigger(reason) {
  return String(reason || "")
    .split("; ")
    .filter(Boolean)
    .map((part) => {
      const z = part.match(/^(\w+) \((?:standard|mad)\) Z-score = ([+-]?[\d.]+)/);
      if (z) {
        const value = Number(z[2]);
        return `${metricName(z[1])}: far ${value >= 0 ? "above" : "below"} normal (${Math.abs(value).toFixed(1)}× the usual variation)`;
      }
      const drift = part.match(/^Gradual drift on (\w+)/);
      if (drift) return `${metricName(drift[1])}: slowly creeping up`;
      if (part.startsWith("Isolation Forest")) return "The overall mix of measurements looks unlike normal";
      if (part.startsWith("Rolling Z-Score unavailable")) return "Not enough earlier data to compare against";
      return part;
    })
    .join(". ");
}
