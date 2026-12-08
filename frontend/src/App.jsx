import React, { useState, useEffect, useCallback, lazy, Suspense } from "react";
import {
  Activity,
  ShieldAlert,
  GitFork,
  TerminalSquare,
  TrendingUp,
  Upload,
  RefreshCw,
  Cpu,
  Settings as SettingsIcon,
} from "lucide-react";
import { api } from "./api/client";
import ExplorerBaselines from "./pages/ExplorerBaselines";
import LogUpload from "./components/LogUpload";
import PageGuide from "./components/PageGuide";

const AnomalyEvidence = lazy(() => import("./pages/AnomalyEvidence"));
const CausalForecast = lazy(() => import("./pages/CausalForecast"));
const Predictions = lazy(() => import("./pages/Predictions"));
const Advisor = lazy(() => import("./pages/Advisor"));
const Settings = lazy(() => import("./pages/Settings"));

const TABS = [
  { id: "explore", label: "System Overview", code: "01", icon: Activity },
  { id: "anomalies", label: "Problems Found", code: "02", icon: ShieldAlert },
  { id: "graph", label: "Connections & Forecast", code: "03", icon: GitFork },
  { id: "predictions", label: "Predictions & Risk", code: "04", icon: TrendingUp },
  { id: "advisor", label: "Ask the Advisor", code: "05", icon: TerminalSquare },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("explore");
  const profile = "raw";
  const [uploadOpen, setUploadOpen] = useState(false);
  const [health, setHealth] = useState({ status: "connecting", mock: true });
  const [overview, setOverview] = useState(null);
  const [baselines, setBaselines] = useState(null);
  const [logs, setLogs] = useState([]);
  const [anomalies, setAnomalies] = useState([]);
  const [aliases, setAliases] = useState({});
  const [loading, setLoading] = useState(true);
  const [refreshKey, setRefreshKey] = useState(0);
  const [llmUsage, setLlmUsage] = useState({ total_calls: 0, total_input_tokens: 0, total_output_tokens: 0, total_tokens: 0, by_agent: {}, recent: [] });
  const [usageOpen, setUsageOpen] = useState(false);

  const refreshLlmUsage = useCallback(() => {
    api.llmUsage(10).then(setLlmUsage).catch(() => {});
  }, []);

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [hRes, ovRes, blRes, lgRes, anRes, alRes, usageRes] = await Promise.all([
        api.health().catch(() => ({ status: "ok", mock: true })),
        api.overview(profile),
        api.baselines(profile).catch(() => null),
        api.logs({ profile, limit: 300 }),
        api.anomalies(profile),
        api.aliases().catch(() => ({})),
        api.llmUsage(10).catch(() => null),
      ]);
      setHealth(hRes);
      setOverview(ovRes);
      setBaselines(blRes);
      setLogs(lgRes?.rows || lgRes?.logs || (Array.isArray(lgRes) ? lgRes : []));
      setAnomalies(Array.isArray(anRes) ? anRes : anRes?.anomalies || []);
      setAliases(alRes?.services || alRes || {});
      if (usageRes) setLlmUsage(usageRes);
      setRefreshKey((k) => k + 1);
    } catch (err) {
      console.error("Telemetry fetch error:", err);
    } finally {
      setLoading(false);
    }
  }, [profile]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const mapService = useCallback(
    (svc) => {
      if (profile === "bosch" && aliases && aliases[svc]) {
        return aliases[svc];
      }
      return svc;
    },
    [profile, aliases]
  );

  const criticalCount = anomalies.filter(
    (a) => a.severity_tag === "CRITICAL" || a.severity_tag === "HIGH"
  ).length;

  const count = (level) => anomalies.filter((a) => a.severity_tag === level).length;
  const summaries = {
    explore: overview?.total_logs
      ? `${overview.total_logs.toLocaleString()} log lines from ${overview.services?.length || 0} components; ` +
        `${((overview.error_count / overview.total_logs) * 100).toFixed(1)}% are errors. ` +
        `${overview.services?.[0]?.service || "One component"} writes the most.`
      : "",
    anomalies: anomalies.length
      ? `${anomalies.length} unusual minutes found: ${count("CRITICAL")} critical, ${count("HIGH")} high, ` +
        `${count("MEDIUM")} medium, ${count("LOW")} low. Start with the critical ones.`
      : "",
  };

  return (
    <div className="min-h-screen bg-[#09090B] text-[#FAFAFA] flex flex-col">
      {/* Slim 52px Precision Observability Header */}
      <header className="h-13 bg-[#09090B]/95 backdrop-blur-xs border-b border-[#27272A] px-4 lg:px-6 flex items-center justify-between sticky top-0 z-30">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2.5">
            <span className="w-2 h-2 rounded-full bg-sky-400 shadow-[0_0_8px_rgba(56,189,248,0.6)]" />
            <span className="text-sm font-semibold tracking-tight text-zinc-100">
              LogPulse
            </span>
            <span className="text-[11px] font-mono-tabular text-zinc-500 hidden sm:inline">
              / predictive-incident-engine
            </span>
          </div>

          <div className="hidden md:flex items-center gap-2 pl-4 border-l border-[#27272A] text-[11px] font-mono-tabular text-zinc-400">
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                health.status === "ok" ? "bg-emerald-400" : "bg-amber-400"
              }`}
            />
            <span>{health.mock ? "SAMPLE_STREAM" : "PARQUET_LIVE"}</span>
          </div>
        </div>

        {/* Right Controls */}
        <div className="flex items-center gap-2.5 relative">
          <button
            onClick={() => {
              refreshLlmUsage();
              setUsageOpen((v) => !v);
            }}
            title="LLM Token Utilization"
            className="flex items-center gap-1.5 px-2.5 py-1.5 text-[11px] font-mono-tabular bg-[#121215] hover:bg-[#1C1C21] text-zinc-300 border border-[#27272A] rounded-md transition-colors"
          >
            <Cpu className="w-3.5 h-3.5 text-emerald-400" />
            <span>{(llmUsage.total_tokens || 0).toLocaleString()} tok</span>
          </button>

          {usageOpen && (
            <div className="absolute right-0 top-11 w-80 bg-[#121215] border border-[#27272A] rounded-lg shadow-xl p-3.5 z-50 text-xs space-y-3">
              <div className="flex items-center justify-between border-b border-[#27272A] pb-2">
                <span className="font-semibold text-zinc-100">Tokens since last ingest</span>
                <span className="text-[11px] font-mono-tabular text-zinc-400">
                  {llmUsage.total_calls || 0} calls
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 text-center font-mono-tabular">
                <div className="bg-[#09090B] border border-[#27272A] rounded p-1.5">
                  <div className="text-[10px] text-zinc-500">INPUT</div>
                  <div className="text-zinc-200">{(llmUsage.total_input_tokens || 0).toLocaleString()}</div>
                </div>
                <div className="bg-[#09090B] border border-[#27272A] rounded p-1.5">
                  <div className="text-[10px] text-zinc-500">OUTPUT</div>
                  <div className="text-zinc-200">{(llmUsage.total_output_tokens || 0).toLocaleString()}</div>
                </div>
                <div className="bg-[#09090B] border border-[#27272A] rounded p-1.5">
                  <div className="text-[10px] text-zinc-500">TOTAL</div>
                  <div className="text-emerald-400 font-semibold">{(llmUsage.total_tokens || 0).toLocaleString()}</div>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2 text-center font-mono-tabular">
                {[["TODAY", llmUsage.today], ["LAST 7 DAYS", llmUsage.week]].map(([label, period]) => (
                  <div key={label} className="bg-[#09090B] border border-[#27272A] rounded p-1.5">
                    <div className="text-[10px] text-zinc-500">{label}</div>
                    <div className="text-zinc-200">{(period?.total_tokens || 0).toLocaleString()} tok</div>
                    <div className="text-[10px] text-zinc-500">{period?.calls || 0} calls</div>
                  </div>
                ))}
              </div>
              {Object.keys(llmUsage.by_agent || {}).length > 0 && (
                <div className="space-y-1">
                  <div className="text-[10px] font-mono-tabular uppercase text-zinc-500">By Agent</div>
                  {Object.entries(llmUsage.by_agent).map(([ag, st]) => (
                    <div key={ag} className="flex justify-between text-[11px] font-mono-tabular text-zinc-300">
                      <span>{ag} ({st.calls})</span>
                      <span>{st.input_tokens} in / {st.output_tokens} out</span>
                    </div>
                  ))}
                </div>
              )}
              {(llmUsage.recent || []).length > 0 && (
                <div className="space-y-1 max-h-36 overflow-y-auto border-t border-[#27272A] pt-2">
                  <div className="text-[10px] font-mono-tabular uppercase text-zinc-500">Recent Calls</div>
                  {llmUsage.recent.slice(0, 5).map((r, idx) => (
                    <div key={idx} className="flex justify-between text-[10px] font-mono-tabular text-zinc-400">
                      <span className="truncate">{r.agent}{r.target_id ? ` · ${r.target_id}` : ""}</span>
                      <span className="shrink-0 ml-2">{r.total_tokens} tok{r.duration_ms ? ` · ${Math.round(r.duration_ms)}ms` : ""}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          <button
            onClick={() => setActiveTab("settings")}
            title="Settings and agent traceback"
            className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#121215] hover:bg-[#1C1C21] border rounded-md transition-colors ${
              activeTab === "settings" ? "border-sky-400 text-zinc-100" : "border-[#27272A] text-zinc-200"
            }`}
          >
            <SettingsIcon className="w-3.5 h-3.5 text-sky-400" />
            <span>Settings</span>
          </button>

          <button
            onClick={() => setUploadOpen(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#121215] hover:bg-[#1C1C21] text-zinc-200 border border-[#27272A] rounded-md transition-colors"
          >
            <Upload className="w-3.5 h-3.5 text-sky-400" />
            <span>Ingest .log</span>
          </button>

          <button
            onClick={loadAll}
            title="Sync Artifacts"
            className="p-1.5 text-zinc-400 hover:text-zinc-100 bg-[#121215] border border-[#27272A] rounded-md transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-sky-400" : ""}`} />
          </button>
        </div>
      </header>

      {/* Sub-Navigation Workspace Tabs */}
      <nav className="bg-[#09090B] border-b border-[#27272A] px-4 lg:px-6 flex items-center gap-2 overflow-x-auto">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-3 py-2.5 text-xs font-medium border-b-2 transition-colors whitespace-nowrap ${
                active
                  ? "border-sky-400 text-zinc-100"
                  : "border-transparent text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <span className="font-mono-tabular text-[10px] text-zinc-500">{tab.code}</span>
              <Icon className={`w-3.5 h-3.5 ${active ? "text-sky-400" : "text-zinc-500"}`} />
              <span>{tab.label}</span>
              {tab.id === "anomalies" && criticalCount > 0 && (
                <span className="px-1.5 py-0.2 bg-rose-500/15 text-rose-400 border border-rose-500/30 rounded text-[10px] font-mono-tabular">
                  {criticalCount}
                </span>
              )}
              {tab.badge && (
                <span className="px-1.5 py-0.2 bg-[#18181B] border border-[#27272A] text-zinc-500 rounded text-[9px] font-mono-tabular">
                  {tab.badge}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 lg:px-6 py-5">
        {activeTab !== "settings" && <PageGuide tab={activeTab} summary={summaries[activeTab]} />}
        <Suspense
          fallback={
            <div className="py-12 text-center text-xs font-mono-tabular text-zinc-500">
              Loading view...
            </div>
          }
        >
          {activeTab === "explore" && (
            <ExplorerBaselines
              overview={overview}
              baselines={baselines}
              logs={logs}
              mapService={mapService}
            />
          )}

          {activeTab === "anomalies" && (
            <AnomalyEvidence
              anomalies={anomalies}
              baselines={baselines}
              overview={overview}
              mapService={mapService}
              profile={profile}
              onTokenUsage={refreshLlmUsage}
              onIncidentUpdated={(updated) =>
                setAnomalies((prev) =>
                  prev.map((item) =>
                    item.incident_id === updated.incident_id ? updated : item
                  )
                )
              }
            />
          )}

          {activeTab === "graph" && <CausalForecast mapService={mapService} />}

          {activeTab === "predictions" && <Predictions mapService={mapService} refreshKey={refreshKey} onTokenUsage={refreshLlmUsage} />}

          {activeTab === "advisor" && <Advisor onTokenUsage={refreshLlmUsage} />}

          {activeTab === "settings" && <Settings />}
        </Suspense>
      </main>

      <LogUpload
        isOpen={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onSuccess={loadAll}
      />
    </div>
  );
}
