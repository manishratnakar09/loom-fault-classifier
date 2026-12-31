"""Integration tests for FastAPI backend endpoints."""

import numpy as np
from fastapi.testclient import TestClient

from app import app
from src.generate_dataset import simulate_segment

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["feature_count"] == 15


def test_model_info_endpoint():
    res = client.get("/api/model-info")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is True
    assert "accuracy" in body
    assert body["data_source"] == "synthetic_demonstration_data"


def test_predict_endpoint_valid():
    rng = np.random.default_rng(99)
    sig = simulate_segment("Imbalance", rng).tolist()
    res = client.post(
        "/api/predict",
        json={"samples": sig, "sampling_rate_hz": 1000.0, "include_fft": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["predicted_class"] == "Imbalance"
    assert body["num_samples"] == 256
    assert "features" in body
    assert "spectrum" in body


def test_predict_endpoint_rejects_too_short_signal():
    res = client.post(
        "/api/predict",
        json={"samples": [0.1, 0.2, 0.3], "sampling_rate_hz": 1000.0},
    )
    assert res.status_code == 422


def test_predict_endpoint_rejects_flatline_signal():
    res = client.post(
        "/api/predict",
        json={"samples": [0.5] * 64, "sampling_rate_hz": 1000.0},
    )
    assert res.status_code == 400
    assert "flatline" in res.json()["detail"].lower()


def test_predict_batch_csv_valid_and_invalid():
    rng = np.random.default_rng(5)
    sig = simulate_segment("Normal", rng, n_samples=64)
    rows = ["segment_id,sample_index,sampling_rate_hz,vibration,machine_state"]
    for idx, val in enumerate(sig):
        rows.append(f"NORM_S99_W01,{idx},1000,{val:.5f},Normal")
    csv_text = "\n".join(rows)

    res = client.post("/api/predict-batch", json={"csv_text": csv_text})
    assert res.status_code == 200
    body = res.json()
    assert body["analyzed_segments"] == 1
    assert body["results"][0]["segment_id"] == "NORM_S99_W01"

    bad_res = client.post(
        "/api/predict-batch",
        json={"csv_text": "col_a,col_b\n1,2\n3,4"},
    )
    assert bad_res.status_code == 400
    assert "missing required column" in bad_res.json()["detail"].lower()
