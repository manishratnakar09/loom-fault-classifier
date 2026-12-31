"""Unit tests for trained Random Forest model loading and inference."""

from pathlib import Path

import numpy as np
import pytest

from src.generate_dataset import simulate_segment
from src.predict import (
    DEFAULT_MODEL_PATH,
    clear_model_cache,
    load_model_artifact,
    predict_vibration,
)


def test_model_artifact_exists_and_loads():
    assert DEFAULT_MODEL_PATH.exists(), "Run `python -m src.train` before tests."
    artifact = load_model_artifact(DEFAULT_MODEL_PATH)
    assert "model" in artifact
    assert "feature_names" in artifact
    assert set(artifact["classes"]) == {
        "Normal",
        "Bearing Fault",
        "Imbalance",
        "Misalignment",
    }


def test_missing_model_file_raises_file_not_found(tmp_path: Path):
    clear_model_cache()
    missing = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError, match="not found"):
        load_model_artifact(missing)


def test_predict_vibration_returns_valid_structure():
    rng = np.random.default_rng(123)
    for condition in ("Normal", "Bearing Fault", "Imbalance", "Misalignment"):
        sig = simulate_segment(condition, rng)
        result = predict_vibration(sig.tolist(), sampling_rate_hz=1000.0)

        assert result["predicted_class"] in {
            "Normal",
            "Bearing Fault",
            "Imbalance",
            "Misalignment",
        }
        assert 0.0 <= result["confidence"] <= 1.0
        prob_sum = sum(result["class_probabilities"].values())
        assert prob_sum == pytest.approx(1.0, abs=0.01)
        assert result["num_samples"] == 256
        assert "recommendation" in result
        assert "AI-assisted" in result["notice"]
