"""Unit tests for preprocessing and feature extraction pipelines."""

import numpy as np
import pandas as pd
import pytest

from src.features import ALL_FEATURES, TIME_DOMAIN_FEATURES, extract_features
from src.preprocessing import (
    denoise_signal,
    normalize_signal,
    segment_signal,
    validate_and_clean_dataframe,
    validate_signal_array,
)


def test_extract_features_all_present_and_finite():
    t = np.linspace(0, 0.256, 256, endpoint=False)
    sig = np.sin(2 * np.pi * 30 * t) + 0.2 * np.sin(2 * np.pi * 60 * t)
    feats = extract_features(sig, sampling_rate_hz=1000.0, include_fft=True)

    for key in ALL_FEATURES:
        assert key in feats
        assert np.isfinite(feats[key])

    assert feats["rms"] == pytest.approx(np.sqrt(np.mean(sig ** 2)), rel=1e-4)
    assert feats["peak_to_peak"] == pytest.approx(np.ptp(sig), rel=1e-4)
    assert 25.0 <= feats["dominant_frequency_hz"] <= 35.0


def test_extract_features_time_domain_only():
    rng = np.random.default_rng(1)
    sig = rng.normal(0.0, 1.0, size=128)
    feats = extract_features(sig, sampling_rate_hz=1000.0, include_fft=False)

    assert set(feats.keys()) == set(TIME_DOMAIN_FEATURES)


def test_validate_signal_rejects_flatline_and_short():
    with pytest.raises(ValueError, match="flatline"):
        validate_signal_array([1.0] * 64)

    with pytest.raises(ValueError, match="below minimum"):
        validate_signal_array([0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="empty"):
        validate_signal_array([])


def test_validate_signal_interpolates_isolated_nan():
    sig = np.sin(np.linspace(0, 6 * np.pi, 64))
    sig[10] = np.nan
    cleaned, stats = validate_signal_array(sig)

    assert cleaned.size == 64
    assert np.all(np.isfinite(cleaned))
    assert stats["invalid_values_handled"] == 1


def test_denoise_normalize_and_segment():
    t = np.linspace(0, 0.512, 512, endpoint=False)
    sig = 2.0 + np.sin(2 * np.pi * 30 * t)
    denoised = denoise_signal(sig, sampling_rate_hz=1000.0)
    assert abs(np.mean(denoised)) < 0.2

    norm = normalize_signal(sig, method="zscore")
    assert np.mean(norm) == pytest.approx(0.0, abs=1e-6)
    assert np.std(norm) == pytest.approx(1.0, abs=1e-6)

    windows = segment_signal(sig, window_size=256, overlap=0.5)
    assert len(windows) == 3
    assert all(w.size == 256 for w in windows)


def test_validate_and_clean_dataframe_handles_missing_and_dupes():
    df = pd.DataFrame(
        {
            "segment_id": ["NORM_S01_W01"] * 4,
            "sample_index": [0, 1, 1, 2],
            "sampling_rate_hz": [1000, 1000, 1000, 1000],
            "vibration": [0.1, np.nan, 0.5, 0.3],
            "machine_state": ["Normal"] * 4,
        }
    )
    cleaned, report = validate_and_clean_dataframe(df, require_labels=True)

    assert report.duplicates_removed == 1
    assert report.missing_values_handled == 1
    assert len(cleaned) == 3
    assert cleaned["vibration"].isna().sum() == 0


def test_validate_dataframe_rejects_missing_columns():
    bad_df = pd.DataFrame({"vibration": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError, match="Missing required column"):
        validate_and_clean_dataframe(bad_df, require_labels=False)
