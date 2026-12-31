"""Main FastAPI application entrypoint for local dev and Vercel deployment.

Vercel's Python runtime automatically detects FastAPI when ``fastapi`` is listed
in ``requirements.txt`` and loads the top-level ``app`` object from ``app.py``.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.health import router as health_router
from api.predict import router as predict_router

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"

app = FastAPI(
    title="Loom Fault Classifier API",
    description=(
        "AI-assisted predictive maintenance API that analyzes industrial loom "
        "vibration signals to classify Normal, Bearing Fault, Imbalance, and "
        "Misalignment conditions. Demonstration model trained on synthetic data."
    ),
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Register API routers before mounting static assets
app.include_router(health_router)
app.include_router(predict_router)

if PUBLIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")
