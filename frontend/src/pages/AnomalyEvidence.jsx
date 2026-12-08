import React, { useState, useMemo, useEffect } from "react";
import AnomalyTimeline from "../components/AnomalyTimeline";
import AlertFeed from "../components/AlertFeed";
import EvidenceCard from "../components/EvidenceCard";

export default function AnomalyEvidence({ anomalies = [], baselines, overview, mapService, profile = "raw", onIncidentUpdated, onTokenUsage }) {
  const [severityFilter, setSeverityFilter] = useState("ALL");
  const [selectedIncident, setSelectedIncident] = useState(null);

  const filtered = useMemo(() => {
    if (severityFilter === "ALL") return anomalies;
    return anomalies.filter((a) => a.severity_tag === severityFilter);
  }, [anomalies, severityFilter]);

  useEffect(() => {
    if (filtered.length > 0) {
      if (!selectedIncident || !filtered.some((f) => f.incident_id === selectedIncident.incident_id)) {
        setSelectedIncident(filtered[0]);
      }
    } else {
      setSelectedIncident(null);
    }
  }, [filtered, selectedIncident]);

  useEffect(() => {
    const handleKey = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (!filtered.length) return;
      const idx = filtered.findIndex((f) => f.incident_id === selectedIncident?.incident_id);
      if (e.key === "j" || e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedIncident(filtered[(idx + 1) % filtered.length]);
      } else if (e.key === "k" || e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedIncident(filtered[(idx - 1 + filtered.length) % filtered.length]);
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [filtered, selectedIncident]);

  return (
    <div className="space-y-4">
      <AnomalyTimeline
        baselines={baselines}
        overview={overview}
        anomalies={anomalies}
        mapService={mapService}
      />
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        <div className="lg:col-span-5">
          <AlertFeed
            anomalies={filtered}
            selectedId={selectedIncident?.incident_id}
            onSelect={setSelectedIncident}
            severityFilter={severityFilter}
            onFilterChange={setSeverityFilter}
            mapService={mapService}
          />
        </div>
        <div className="lg:col-span-7">
          <EvidenceCard
            incident={selectedIncident}
            mapService={mapService}
            profile={profile}
            onTokenUsage={onTokenUsage}
            onIncidentUpdated={(updated) => {
              setSelectedIncident(updated);
              onIncidentUpdated?.(updated);
            }}
          />
        </div>
      </div>
    </div>
  );
}