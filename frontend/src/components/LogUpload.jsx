import React, { useState, useRef, useEffect } from "react";
import { Upload, X, FileText, CheckCircle2, AlertCircle, Loader2 } from "lucide-react";
import { api } from "../api/client";

export default function LogUpload({ isOpen, onClose, onSuccess }) {
  const [file, setFile] = useState(null);
  const [status, setStatus] = useState("idle");
  const [message, setMessage] = useState("");
  const [elapsed, setElapsed] = useState(0);
  const inputRef = useRef(null);
  const pollRef = useRef(null);
  const timerRef = useRef(null);

  const stopPolling = () => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  useEffect(() => {
    if (!isOpen) stopPolling();
    return () => stopPolling();
  }, [isOpen]);

  if (!isOpen) return null;

  const handleFile = (selected) => {
    if (!selected) return;
    setFile(selected);
    setStatus("idle");
    setMessage("");
    setElapsed(0);
  };

  const finishSuccess = (summaryMsg) => {
    stopPolling();
    setStatus("success");
    setMessage(summaryMsg);
    setTimeout(() => {
      onSuccess?.();
      onClose();
      setFile(null);
      setStatus("idle");
      setElapsed(0);
    }, 600);
  };

  const handleSubmit = async () => {
    if (!file) return;
    stopPolling();
    setStatus("uploading");
    setElapsed(0);
    const startedAt = Date.now();
    timerRef.current = setInterval(() => {
      setElapsed(((Date.now() - startedAt) / 1000).toFixed(1));
    }, 200);
    setMessage("Parsing log stream, extracting features, and detecting anomalies...");

    try {
      const res = await api.uploadLog(file, { asyncJob: true, triageLlm: false });
      if (res?.pipeline === "ok") {
        finishSuccess(res?.message || `Ingested ${file.name} successfully.`);
        return;
      }
      if (!res?.job_id) {
        throw new Error(res?.log || "Unexpected pipeline response.");
      }

      const jobId = res.job_id;
      pollRef.current = setInterval(async () => {
        try {
          const job = await api.jobStatus(jobId);
          if (job.pipeline === "running") return;
          if (job.pipeline === "ok") {
            const detail =
              job.total_events != null
                ? `Ingested ${job.total_events} events (${job.total_anomalies ?? 0} anomalies) in ${job.elapsed_s ?? ((Date.now() - startedAt) / 1000).toFixed(1)}s.`
                : `Ingested ${file.name} successfully.`;
            finishSuccess(detail);
          } else {
            stopPolling();
            setStatus("error");
            setMessage(job.log || `Pipeline ${job.pipeline || "failed"}.`);
          }
        } catch (pollErr) {
          stopPolling();
          setStatus("error");
          setMessage(pollErr.message || "Failed to check pipeline status.");
        }
      }, 400);
    } catch (err) {
      stopPolling();
      setStatus("error");
      setMessage(err.message || "Ingestion pipeline failed.");
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-xs p-4">
      <div className="w-full max-w-lg bg-[#121215] border border-[#27272A] rounded-lg overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-[#27272A]">
          <div className="flex items-center gap-2">
            <Upload className="w-4 h-4 text-sky-400" />
            <span className="text-xs font-semibold tracking-wide text-zinc-100">
              Ingest Raw Log Artifact
            </span>
          </div>
          <button
            onClick={onClose}
            className="text-zinc-400 hover:text-zinc-100 p-1 rounded transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <p className="text-xs text-zinc-400 leading-relaxed">
            Drop any raw log stream (<span className="font-mono-tabular text-zinc-200">.log</span>,{" "}
            <span className="font-mono-tabular text-zinc-200">.txt</span>). Schema adapters auto-detect
            OpenStack, HDFS, BGL, Linux, or Apache formats and recompute baselines live.
          </p>

          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleFile(e.dataTransfer.files?.[0]);
            }}
            onClick={() => inputRef.current?.click()}
            className="border border-dashed border-zinc-700 hover:border-sky-500/70 bg-[#09090B] rounded-md p-6 text-center cursor-pointer transition-colors"
          >
            <input
              ref={inputRef}
              type="file"
              accept=".log,.txt,.csv"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <FileText className="w-6 h-6 text-zinc-500 mx-auto mb-2" />
            {file ? (
              <div className="space-y-1">
                <p className="text-sm font-mono-tabular text-zinc-100 font-medium">{file.name}</p>
                <p className="text-xs font-mono-tabular text-zinc-400">
                  {(file.size / 1024).toFixed(1)} KB — Ready
                </p>
              </div>
            ) : (
              <div className="space-y-1">
                <p className="text-xs text-zinc-200 font-medium">
                  Drop log file here or click to browse
                </p>
                <p className="text-[11px] text-zinc-500">
                  Auto-adapts to missing latency or custom host schemas
                </p>
              </div>
            )}
          </div>

          {status !== "idle" && (
            <div
              className={`flex items-start gap-2.5 p-3 rounded border text-xs ${
                status === "uploading"
                  ? "bg-sky-500/10 border-sky-500/30 text-sky-200"
                  : status === "success"
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-200"
                  : "bg-rose-500/10 border-rose-500/30 text-rose-200"
              }`}
            >
              {status === "uploading" && <Loader2 className="w-4 h-4 animate-spin shrink-0 mt-0.5" />}
              {status === "success" && <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-emerald-400" />}
              {status === "error" && <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />}
              <span>{message}</span>
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2.5 px-5 py-3.5 border-t border-[#27272A] bg-[#09090B]/60">
          <button
            onClick={onClose}
            className="px-3.5 py-1.5 text-xs font-medium text-zinc-300 hover:text-white border border-[#27272A] rounded"
          >
            Cancel
          </button>
          <button
            disabled={!file || status === "uploading"}
            onClick={handleSubmit}
            className="px-4 py-1.5 text-xs font-semibold text-zinc-950 bg-sky-400 hover:bg-sky-300 disabled:opacity-40 rounded transition-colors"
          >
            {status === "uploading" ? `Running Pipeline (${elapsed}s)...` : "Run Analysis"}
          </button>
        </div>
      </div>
    </div>
  );
}
