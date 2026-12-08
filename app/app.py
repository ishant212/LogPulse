"""FastAPI backend entry point for the LogPulse React dashboard."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routes import advisor, anomalies, datasets, graph, pipeline, predictions, traces
from core import config as cfg

app = FastAPI(title="LogPulse API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

app.include_router(datasets.router)
app.include_router(anomalies.router)
app.include_router(pipeline.router)
app.include_router(graph.router)
app.include_router(advisor.router)
app.include_router(predictions.router)
app.include_router(traces.router)

if cfg.FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=cfg.FRONTEND_DIST, html=True), name="ui")