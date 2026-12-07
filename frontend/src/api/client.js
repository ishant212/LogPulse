export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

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
  overview: (profile = "openstack") =>
    request(`/api/overview?profile=${encodeURIComponent(profile)}`),
  baselines: (profile = "openstack") =>
    request(`/api/baselines?profile=${encodeURIComponent(profile)}`),
  logs: ({ profile = "openstack", service = "", level = "", search = "", limit = 150 } = {}) => {
    const params = new URLSearchParams({ profile, limit: String(limit) });
    if (service && service !== "ALL") params.set("service", service);
    if (level && level !== "ALL") params.set("level", level);
    if (search) params.set("search", search);
    return request(`/api/logs?${params.toString()}`);
  },
  anomalies: (profile = "openstack") =>
    request(`/api/anomalies?profile=${encodeURIComponent(profile)}`),
  uploadLog: async (file) => {
    const formData = new FormData();
    formData.append("file", file);
    return request("/api/upload", { method: "POST", body: formData });
  },
};
