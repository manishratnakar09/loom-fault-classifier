"""Inference service for classifying loom vibration signals."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from src.features import compute_fft_spectrum, extract_features
from src.preprocessing import validate_signal_array

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "loom_fault_model.joblib"

_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}

RECOMMENDATIONS: Dict[str, Dict[str, Any]] = {
    "Normal": {
        "severity": "normal",
        "headline": "Nominal vibration pattern detected",
        "actions": [
            "Continue scheduled preventive maintenance intervals.",
            "Log this baseline window to track gradual wear trends over time.",
            "Confirm lubrication schedule and sensor mounting torque during routine checks.",
        ],
    },
    "Bearing Fault": {
        "severity": "high",
        "headline": "Potential impulsive bearing wear indication",
        "actions": [
            "Inspect main shaft and reed drive bearings for spalling, pitting, or abnormal heat.",
            "Check grease/oil condition for metallic particles or contamination.",
            "Schedule acoustic/ultrasound bearing check before next extended weave run.",
        ],
    },
    "Imbalance": {
        "severity": "medium",
        "headline": "Potential 1× rotational mass imbalance indication",
        "actions": [
            "Inspect rotating loom pulleys, flywheels, and cam assemblies for buildup or damage.",
            "Verify dynamic rotor balance and check for loose counterweights.",
            "Tighten baseplate anchor bolts and re-measure vibration RMS after adjustment.",
        ],
    },
    "Misalignment": {
        "severity": "medium",
        "headline": "Potential shaft/coupling misalignment indication",
        "actions": [
            "Verify motor-to-loom shaft alignment using a dial indicator or laser tool.",
            "Inspect flexible couplings, belts, and keyways for uneven wear or backlash.",
            "Check bearing housing seating and thermal growth allowance under load.",
        ],
    },
}


def load_model_artifact(model_path: Path | str = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load and cache the serialized Joblib model artifact.

    Raises:
        FileNotFoundError: If the model file does not exist at ``model_path``.
    """
    resolved = str(Path(model_path).resolve())
    if resolved in _MODEL_CACHE:
        return _MODEL_CACHE[resolved]

    path = Path(resolved)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{path}'. "
            "Train the model first using `python -m src.train`."
        )

    artifact = joblib.load(path)
    _MODEL_CACHE[resolved] = artifact
    return artifact


def clear_model_cache() -> None:
    """Clear in-memory cached model artifacts (useful in automated tests)."""
    _MODEL_CACHE.clear()


def predict_vibration(
    samples: List[float] | np.ndarray,
    sampling_rate_hz: float = 1000.0,
    include_fft: bool = True,
    apply_denoise: bool = False,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    include_spectrum: bool = True,
    max_spectrum_points: int = 128,
) -> Dict[str, Any]:
    """Validate, featurize, and classify a single vibration sample window."""
    if sampling_rate_hz <= 0 or not np.isfinite(sampling_rate_hz):
        raise ValueError("sampling_rate_hz must be a positive finite number.")

    cleaned, prep_stats = validate_signal_array(samples)
    artifact = load_model_artifact(model_path)

    model = artifact["model"]
    feature_names: List[str] = artifact["feature_names"]
    classes: List[str] = list(artifact.get("classes", model.classes_))
    model_uses_fft = bool(artifact.get("include_fft", True))

    features = extract_features(
        samples=cleaned,
        sampling_rate_hz=sampling_rate_hz,
        include_fft=(include_fft or model_uses_fft),
        apply_denoise=apply_denoise,
    )

    vector = np.array([[features[name] for name in feature_names]], dtype=np.float64)
    probs = model.predict_proba(vector)[0]
    best_idx = int(np.argmax(probs))
    predicted_class = str(classes[best_idx])
    confidence = float(probs[best_idx])

    prob_map = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}
    recommendation = RECOMMENDATIONS.get(
        predicted_class,
        {
            "severity": "info",
            "headline": "Inspect machine condition",
            "actions": ["Perform a manual inspection by a qualified technician."],
        },
    )

    response: Dict[str, Any] = {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "class_probabilities": prob_map,
        "features": features,
        "num_samples": int(cleaned.size),
        "sampling_rate_hz": float(sampling_rate_hz),
        "preprocessing": prep_stats,
        "recommendation": recommendation,
        "notice": (
            "AI-assisted indication only — not a confirmed mechanical diagnosis. "
            "Model trained on synthetic demonstration data."
        ),
    }

    if include_spectrum:
        freqs, mags = compute_fft_spectrum(cleaned, sampling_rate_hz)
        if freqs.size > max_spectrum_points:
            step = max(1, freqs.size // max_spectrum_points)
            freqs = freqs[::step]
            mags = mags[::step]
        response["spectrum"] = {
            "frequencies_hz": [round(float(f), 2) for f in freqs],
            "magnitudes": [round(float(m), 5) for m in mags],
        }

    return response


if __name__ == "__main__":
    from src.generate_dataset import simulate_segment

    demo_rng = np.random.default_rng(7)
    sample_sig = simulate_segment("Bearing Fault", demo_rng)
    res = predict_vibration(sample_sig.tolist(), sampling_rate_hz=1000.0)
    print(f"Predicted: {res['predicted_class']} (confidence: {res['confidence']:.2%})")
