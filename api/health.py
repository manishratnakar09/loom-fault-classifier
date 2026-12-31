"""Health check and model metadata endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter

from src.predict import DEFAULT_MODEL_PATH, load_model_artifact

router = APIRouter(prefix="/api", tags=["health"])

METRICS_PATH = Path(__file__).resolve().parent.parent / "reports" / "metrics.json"


@router.get("/health")
def health_check() -> Dict[str, Any]:
    """Return service status and model readiness."""
    model_loaded = False
    classes = []
    feature_count = 0
    error_detail = None

    try:
        artifact = load_model_artifact(DEFAULT_MODEL_PATH)
        model_loaded = True
        classes = list(artifact.get("classes", []))
        feature_count = len(artifact.get("feature_names", []))
    except FileNotFoundError as exc:
        error_detail = str(exc)

    return {
        "status": "ok" if model_loaded else "degraded",
        "service": "loom-fault-classifier",
        "model_loaded": model_loaded,
        "classes": classes,
        "feature_count": feature_count,
        "data_source": "synthetic_demonstration_data",
        "error": error_detail,
    }


@router.get("/model-info")
def model_info() -> Dict[str, Any]:
    """Return evaluation metrics and training metadata from reports/metrics.json."""
    if not METRICS_PATH.exists():
        return {
            "available": False,
            "message": "Evaluation metrics file not found. Run `python -m src.train`.",
        }

    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    data["available"] = True
    return data
