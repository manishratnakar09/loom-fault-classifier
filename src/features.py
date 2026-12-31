"""Time-domain and FFT frequency-domain feature extraction for vibration data."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from src.preprocessing import denoise_signal, extract_session_id, validate_signal_array

TIME_DOMAIN_FEATURES = [
    "mean",
    "std",
    "rms",
    "peak_amplitude",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "zero_crossing_rate",
]

FREQUENCY_DOMAIN_FEATURES = [
    "dominant_frequency_hz",
    "spectral_centroid_hz",
    "spectral_energy",
    "spectral_entropy",
    "band_energy_low_ratio",
    "band_energy_high_ratio",
]

ALL_FEATURES = TIME_DOMAIN_FEATURES + FREQUENCY_DOMAIN_FEATURES
EPS = 1e-12


def compute_fft_spectrum(
    signal: np.ndarray,
    sampling_rate_hz: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute single-sided FFT frequency bins and amplitude spectrum."""
    sig = np.asarray(signal, dtype=np.float64)
    n = sig.size
    window = np.hanning(n)
    window_norm = np.sum(window) / 2.0 if np.sum(window) > 0 else 1.0
    centered = sig - np.mean(sig)
    fft_vals = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / sampling_rate_hz)
    magnitudes = np.abs(fft_vals) / window_norm
    return freqs, magnitudes


def extract_features(
    samples: List[float] | np.ndarray,
    sampling_rate_hz: float = 1000.0,
    include_fft: bool = True,
    apply_denoise: bool = False,
) -> Dict[str, float]:
    """Extract statistical time-domain and optional FFT features from a signal.

    Args:
        samples: 1D vibration signal array.
        sampling_rate_hz: Sampling frequency in Hz.
        include_fft: Whether to compute FFT frequency-domain features.
        apply_denoise: Whether to apply gentle bandpass denoising first.

    Returns:
        Dictionary mapping feature names to finite float values.
    """
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be a positive number.")

    sig, _ = validate_signal_array(samples)
    if apply_denoise:
        sig = denoise_signal(sig, sampling_rate_hz=sampling_rate_hz)

    mean_val = float(np.mean(sig))
    std_val = float(np.std(sig, ddof=0))
    rms_val = float(np.sqrt(np.mean(np.square(sig))))
    peak_amp = float(np.max(np.abs(sig)))
    ptp_val = float(np.ptp(sig))

    if std_val < EPS:
        kurt_val = 0.0
        skew_val = 0.0
    else:
        kurt_val = float(kurtosis(sig, fisher=True, bias=False))
        skew_val = float(skew(sig, bias=False))

    crest_val = float(peak_amp / (rms_val + EPS))

    centered = sig - mean_val
    signs = np.signbit(centered)
    zcr_val = float(np.sum(signs[:-1] != signs[1:]) / max(1, sig.size - 1))

    features: Dict[str, float] = {
        "mean": mean_val,
        "std": std_val,
        "rms": rms_val,
        "peak_amplitude": peak_amp,
        "peak_to_peak": ptp_val,
        "kurtosis": kurt_val,
        "skewness": skew_val,
        "crest_factor": crest_val,
        "zero_crossing_rate": zcr_val,
    }

    if include_fft:
        freqs, mags = compute_fft_spectrum(sig, sampling_rate_hz)
        power = np.square(mags)
        total_energy = float(np.sum(power)) + EPS

        # Ignore DC bin (index 0) for dominant frequency
        if mags.size > 1:
            dom_idx = int(np.argmax(mags[1:]) + 1)
            dom_freq = float(freqs[dom_idx])
        else:
            dom_freq = 0.0

        spectral_centroid = float(np.sum(freqs * power) / total_energy)

        prob_dist = power / total_energy
        prob_nonzero = prob_dist[prob_dist > EPS]
        spectral_entropy = float(
            -np.sum(prob_nonzero * np.log2(prob_nonzero))
            / max(1.0, np.log2(max(2, power.size)))
        )

        low_band = (freqs >= 10.0) & (freqs <= 85.0)
        high_band = (freqs >= 200.0) & (freqs <= min(500.0, 0.5 * sampling_rate_hz))

        low_ratio = float(np.sum(power[low_band]) / total_energy)
        high_ratio = float(np.sum(power[high_band]) / total_energy)

        features.update(
            {
                "dominant_frequency_hz": dom_freq,
                "spectral_centroid_hz": spectral_centroid,
                "spectral_energy": float(total_energy),
                "spectral_entropy": spectral_entropy,
                "band_energy_low_ratio": low_ratio,
                "band_energy_high_ratio": high_ratio,
            }
        )

    # Guarantee finite JSON-serializable floats
    return {
        k: float(0.0 if not np.isfinite(v) else round(v, 6))
        for k, v in features.items()
    }


def extract_features_from_dataframe(
    df: pd.DataFrame,
    include_fft: bool = True,
    apply_denoise: bool = False,
) -> pd.DataFrame:
    """Extract one feature row per ``segment_id`` from a cleaned dataset."""
    rows: List[Dict[str, object]] = []
    has_label = "machine_state" in df.columns

    for seg_id, group in df.groupby("segment_id", sort=True):
        group_sorted = group.sort_values("sample_index")
        samples = group_sorted["vibration"].to_numpy(dtype=np.float64)
        fs = float(group_sorted["sampling_rate_hz"].median())
        feats = extract_features(
            samples=samples,
            sampling_rate_hz=fs,
            include_fft=include_fft,
            apply_denoise=apply_denoise,
        )
        row: Dict[str, object] = {
            "segment_id": str(seg_id),
            "session_id": extract_session_id(str(seg_id)),
            "sampling_rate_hz": fs,
            "num_samples": int(samples.size),
        }
        row.update(feats)
        if has_label:
            row["machine_state"] = str(group_sorted["machine_state"].mode().iloc[0])
        rows.append(row)

    return pd.DataFrame(rows)
