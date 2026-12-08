export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  (typeof window !== "undefined" && window.location.port === "5173"
    ? `${window.location.protocol}//${window.location.hostname}:8000`
    : "");

const query = (params) =>
  new URLSearchParams(
    Object.entries(params).filter(([, v]) => v !== "" && v != null)
  ).toString();

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE_URL}${path}`, options);
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  health: () => request("/api/health"),
  aliases: () => request("/api/aliases"),
  datasets: () => request("/api/datasets"),
  overview: (profile = "raw") =>
    request(`/api/overview?profile=${encodeURIComponent(profile)}`),
  baselines: (profile = "raw") =>
    request(`/api/baselines?profile=${encodeURIComponent(profile)}`),
  logs: ({ profile = "raw", service = "", level = "", search = "", limit = 150 } = {}) => {
    const params = new URLSearchParams({ profile, limit: String(limit) });
    if (service && service !== "ALL") params.set("service", service);
    if (level && level !== "ALL") params.set("level", level);
    if (search) params.set("q", search);
    return request(`/api/logs?${params.toString()}`);
  },
  anomalies: (profile = "raw") =>
    request(`/api/anomalies?profile=${encodeURIComponent(profile)}&limit=1000`),
  triageIncident: (incidentId, profile = "raw") =>
    request(
      `/api/anomalies/${encodeURIComponent(incidentId)}/triage?profile=${encodeURIComponent(profile)}`,
      { method: "POST" }
    ),
  traces: (limit = 100) => request(`/api/traces?limit=${limit}`),
  graph: (params) => request(`/api/graph?${query(params)}`),
  forecast: (params) => request(`/api/forecast?${query(params)}`),
  predictions: () => request("/api/predictions"),
  advisorDataset: () => request("/api/advisor/dataset"),
  analyzePrediction: (predictionId) =>
    request(`/api/predictions/${encodeURIComponent(predictionId)}/analyze`, {
      method: "POST",
    }),
  advisorStatus: () => request("/api/advisor/status"),
  llmUsage: (limit = 25) => request(`/api/llm/usage?limit=${limit}`),
  advisorChat: async (body, onEvent, signal) => {
    const res = await fetch(`${API_BASE_URL}/api/advisor/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      lines.filter(Boolean).forEach((line) => onEvent(JSON.parse(line)));
    }
  },
  uploadLog: async (file, { asyncJob = true, triageLlm = false } = {}) => {
    const formData = new FormData();
    formData.append("file", file);
    const qs = query({ async_job: asyncJob, triage_llm: triageLlm });
    return request(`/api/upload?${qs}`, { method: "POST", body: formData });
  },
  jobStatus: (jobId) => request(`/api/jobs/${encodeURIComponent(jobId)}`),
};
