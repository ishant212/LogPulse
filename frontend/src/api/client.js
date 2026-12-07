export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  (typeof window !== "undefined" && window.location.port === "5173"
    ? `${window.location.protocol}//${window.location.hostname}:8000`
    : "");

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
    request(`/api/anomalies?profile=${encodeURIComponent(profile)}`),
  triageIncident: (incidentId, profile = "raw") =>
    request(
      `/api/anomalies/${encodeURIComponent(incidentId)}/triage?profile=${encodeURIComponent(profile)}`,
      { method: "POST" }
    ),
  uploadLog: async (file) => {
    const formData = new FormData();
    formData.append("file", file);
    return request("/api/upload", { method: "POST", body: formData });
  },
};
