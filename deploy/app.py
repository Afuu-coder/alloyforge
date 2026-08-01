"""
FastAPI service for the NSGA-II steel-strength predictor.

Endpoints
---------
GET  /                -> serves the frontend (deploy/frontend/index.html)
GET  /health          -> readiness probe
GET  /api/model-info  -> feature names, targets, cluster count
POST /api/predict     -> predict 3 mechanical properties from 14 inputs

Run:
    uvicorn app:app --reload --port 8000
"""
from __future__ import annotations

import os
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import predict as predictor

HERE = os.path.dirname(__file__)
FRONTEND_DIR = os.path.join(HERE, "frontend")

app = FastAPI(
    title="Steel Strength Predictor",
    description="NSGA-II cluster-wise regression for steel mechanical properties.",
    version="1.0.0",
)

# CORS: open by default so a separately-hosted frontend can call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CompositionRequest(BaseModel):
    """14 elemental composition inputs (weight %/at.% as in training data)."""

    Fe: float = Field(..., description="Iron")
    c: float = Field(..., description="Carbon")
    mn: float = Field(..., description="Manganese")
    si: float = Field(..., description="Silicon")
    cr: float = Field(..., description="Chromium")
    ni: float = Field(..., description="Nickel")
    mo: float = Field(..., description="Molybdenum")
    v: float = Field(..., description="Vanadium")
    n: float = Field(..., description="Nitrogen")
    nb: float = Field(..., description="Niobium")
    co: float = Field(..., description="Cobalt")
    w: float = Field(..., description="Tungsten")
    al: float = Field(..., description="Aluminium")
    ti: float = Field(..., description="Titanium")

    @field_validator("*")
    @classmethod
    def _non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("composition values must be non-negative")
        return v


class PredictionItem(BaseModel):
    key: str
    label: str
    unit: str
    value: float
    confidence_r2: float | None = None
    model: str | None = None


class PredictionResponse(BaseModel):
    cluster: int
    predictions: list[PredictionItem]
    yield_strength: float
    tensile_strength: float
    elongation: float
    selected_model: Dict[str, str] = {}
    out_of_range: Dict[str, Dict[str, float]] = {}


@app.get("/health")
def health():
    try:
        predictor.get_model_info()
        return {"status": "healthy", "model_loaded": True}
    except Exception as exc:  # noqa: BLE001
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


@app.get("/api/model-info")
def model_info():
    try:
        return predictor.get_model_info()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/metrics")
def metrics():
    """Honest cross-validated metrics + feature importances (Insights page)."""
    try:
        return predictor.get_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/ranges")
def ranges():
    """Per-element and per-target dataset ranges (guardrails + charts)."""
    return predictor.get_ranges()


@app.get("/api/samples")
def samples():
    """Real training rows for the 'load a real sample' feature."""
    return predictor.get_samples()


@app.post("/api/predict", response_model=PredictionResponse)
def do_predict(req: CompositionRequest):
    try:
        return predictor.predict(req.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


# Pages served at clean URLs. Both "/" and "/index.html" map to the predictor.
_PAGES = {"index.html", "models.html", "insights.html", "docs.html",
          "notebook.html", "history.html", "about.html"}


def _serve_page(name: str) -> FileResponse:
    p = os.path.join(FRONTEND_DIR, name)
    if os.path.exists(p):
        return FileResponse(p)
    raise HTTPException(status_code=404, detail=f"{name} not found")


@app.get("/")
def index():
    return _serve_page("index.html")


@app.get("/{page}.html")
def page(page: str):
    name = f"{page}.html"
    if name not in _PAGES:
        raise HTTPException(status_code=404, detail=f"Unknown page: {name}")
    return _serve_page(name)


# Serve shared assets (css/js) at /assets so relative page links resolve,
# and keep /static as a general mount for the whole frontend dir.
_ASSETS_DIR = os.path.join(FRONTEND_DIR, "assets")
if os.path.isdir(_ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=_ASSETS_DIR), name="assets")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
