"""Vibration fault prediction and batch CSV analysis endpoints."""

from __future__ import annotations

import io
from typing import Any, Dict, List

import pandas as pd
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from src.predict import predict_vibration
from src.preprocessing import validate_and_clean_dataframe

router = APIRouter(prefix="/api", tags=["prediction"])


class PredictRequest(BaseModel):
    """Input schema for single vibration window prediction."""

    samples: List[float] = Field(
        ...,
        description="1D array of vibration sensor readings (16 to 100,000 samples).",
        min_length=16,
    )
    sampling_rate_hz: float = Field(
        default=1000.0,
        gt=0,
        le=200_000,
        description="Sensor sampling frequency in Hz.",
    )
    include_fft: bool = Field(
        default=True,
        description="Include FFT frequency-domain features.",
    )
    apply_denoise: bool = Field(
        default=False,
        description="Apply gentle DC detrending and bandpass denoising.",
    )


class BatchCSVRequest(BaseModel):
    """Input schema for batch classification of uploaded CSV text."""

    csv_text: str = Field(
        ...,
        min_length=10,
        description=(
            "CSV string with columns: segment_id, sample_index, sampling_rate_hz, "
            "vibration (machine_state optional)."
        ),
    )
    max_segments: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum number of segments to classify in one batch call.",
    )


@router.post("/predict")
def predict_endpoint(payload: PredictRequest) -> Dict[str, Any]:
    """Classify a single loom vibration signal window."""
    try:
        result = predict_vibration(
            samples=payload.samples,
            sampling_rate_hz=payload.sampling_rate_hz,
            include_fft=payload.include_fft,
            apply_denoise=payload.apply_denoise,
        )
        return result
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive fallback
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {exc}",
        ) from exc


@router.post("/predict-batch")
def predict_batch_endpoint(payload: BatchCSVRequest) -> Dict[str, Any]:
    """Validate an uploaded vibration CSV and classify each segment."""
    try:
        raw_df = pd.read_csv(io.StringIO(payload.csv_text))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to parse CSV content: {exc}",
        ) from exc

    has_labels = "machine_state" in raw_df.columns
    try:
        cleaned_df, prep_report = validate_and_clean_dataframe(
            raw_df, require_labels=has_labels
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    results: List[Dict[str, Any]] = []
    segment_ids = sorted(cleaned_df["segment_id"].astype(str).unique().tolist())
    limited_ids = segment_ids[: payload.max_segments]

    for seg_id in limited_ids:
        group = cleaned_df[cleaned_df["segment_id"].astype(str) == seg_id].sort_values(
            "sample_index"
        )
        samples = group["vibration"].to_numpy(dtype=float).tolist()
        fs = float(group["sampling_rate_hz"].median())
        actual_label = (
            str(group["machine_state"].mode().iloc[0]) if has_labels else None
        )

        try:
            pred = predict_vibration(
                samples=samples,
                sampling_rate_hz=fs,
                include_spectrum=False,
            )
            results.append(
                {
                    "segment_id": seg_id,
                    "actual_state": actual_label,
                    "predicted_class": pred["predicted_class"],
                    "confidence": pred["confidence"],
                    "rms": pred["features"]["rms"],
                    "kurtosis": pred["features"]["kurtosis"],
                    "num_samples": pred["num_samples"],
                    "class_probabilities": pred["class_probabilities"],
                }
            )
        except ValueError as exc:
            results.append(
                {
                    "segment_id": seg_id,
                    "actual_state": actual_label,
                    "error": str(exc),
                }
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    return {
        "total_segments_in_csv": len(segment_ids),
        "analyzed_segments": len(results),
        "preprocessing": {
            "initial_rows": prep_report.initial_rows,
            "missing_values_handled": prep_report.missing_values_handled,
            "duplicates_removed": prep_report.duplicates_removed,
            "invalid_values_removed": prep_report.invalid_values_removed,
            "final_rows": prep_report.final_rows,
            "warnings": prep_report.warnings,
        },
        "results": results,
        "notice": (
            "AI-assisted indications only — not confirmed mechanical diagnoses."
        ),
    }
