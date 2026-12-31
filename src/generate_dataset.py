"""Generate a synthetic industrial loom vibration dataset for demonstration.

NOTE: This module creates SYNTHETIC demonstration data modeled on simplified
mechanical vibration signatures. Metrics achieved on this dataset MUST NOT be
presented as real-world industrial loom diagnostic accuracy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.features import extract_features_from_dataframe
from src.preprocessing import validate_and_clean_dataframe

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

STATE_CODES = {
    "Normal": "NORM",
    "Bearing Fault": "BEAR",
    "Imbalance": "IMBL",
    "Misalignment": "MISL",
}


def simulate_segment(
    machine_state: str,
    rng: np.random.Generator,
    n_samples: int = 256,
    sampling_rate_hz: float = 1000.0,
) -> np.ndarray:
    """Simulate a single 1D vibration window for a given loom machine state."""
    t = np.arange(n_samples, dtype=np.float64) / sampling_rate_hz
    shaft_freq = rng.uniform(24.0, 36.0)  # Typical loom main shaft frequency range
    phase = rng.uniform(0.0, 2.0 * np.pi)
    noise_level = rng.uniform(0.14, 0.28)
    severity = rng.uniform(0.70, 1.35)

    # Base healthy weave-cycle vibration (1x + subtle 2x + minor sensor noise)
    signal = (
        0.55 * np.sin(2.0 * np.pi * shaft_freq * t + phase)
        + 0.14 * np.sin(2.0 * np.pi * 2.0 * shaft_freq * t + phase + 0.4)
        + rng.normal(0.0, noise_level, size=n_samples)
    )

    if machine_state == "Normal":
        pass

    elif machine_state == "Bearing Fault":
        # Periodic high-frequency resonant impact bursts (ball-pass-like impulses)
        impact_freq = rng.uniform(14.0, 26.0)
        res_freq = rng.uniform(260.0, 370.0)
        impact_period = max(12, int(sampling_rate_hz / impact_freq))
        offset = int(rng.integers(0, impact_period))
        for center in range(offset, n_samples, impact_period):
            decay = np.exp(-np.maximum(0.0, t - t[center]) * rng.uniform(75.0, 130.0))
            mask = t >= t[center]
            amp = rng.uniform(1.1, 2.3) * severity
            burst = amp * decay * np.sin(2.0 * np.pi * res_freq * (t - t[center]))
            signal[mask] += burst[mask]
        # Slight broadband noise rise from bearing wear
        signal += rng.normal(0.0, 0.08 * severity, size=n_samples)

    elif machine_state == "Imbalance":
        # Dominant 1x shaft-frequency oscillation with elevated RMS
        imbalance_amp = rng.uniform(0.95, 1.85) * severity
        signal += imbalance_amp * np.sin(
            2.0 * np.pi * shaft_freq * t + phase + rng.uniform(-0.15, 0.15)
        )
        signal += 0.10 * np.sin(2.0 * np.pi * 0.5 * shaft_freq * t + phase)

    elif machine_state == "Misalignment":
        # Elevated 2x and 3x shaft harmonics with asymmetric phase coupling
        h2_amp = rng.uniform(0.75, 1.45) * severity
        h3_amp = rng.uniform(0.35, 0.80) * severity
        signal += h2_amp * np.sin(2.0 * np.pi * 2.0 * shaft_freq * t + 2.0 * phase)
        signal += h3_amp * np.sin(2.0 * np.pi * 3.0 * shaft_freq * t + 0.6)
        # Subtle positive-skewed mechanical rub/coupling offset
        signal += 0.16 * severity * np.maximum(
            0.0, np.sin(2.0 * np.pi * shaft_freq * t + phase)
        )

    else:
        raise ValueError(f"Unsupported machine_state: {machine_state}")

    return signal


def generate_datasets(
    sessions_per_class: int = 12,
    windows_per_session: int = 5,
    n_samples: int = 256,
    sampling_rate_hz: float = 1000.0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic raw vibration CSV and extracted feature CSV datasets."""
    rng = np.random.default_rng(seed)
    records = []

    for state, code in STATE_CODES.items():
        for session_idx in range(1, sessions_per_class + 1):
            for win_idx in range(1, windows_per_session + 1):
                seg_id = f"{code}_S{session_idx:02d}_W{win_idx:02d}"
                sig = simulate_segment(
                    machine_state=state,
                    rng=rng,
                    n_samples=n_samples,
                    sampling_rate_hz=sampling_rate_hz,
                )
                for sample_idx, val in enumerate(sig):
                    records.append(
                        {
                            "segment_id": seg_id,
                            "sample_index": sample_idx,
                            "sampling_rate_hz": sampling_rate_hz,
                            "vibration": round(float(val), 6),
                            "machine_state": state,
                        }
                    )

    raw_df = pd.DataFrame(records)
    cleaned_df, _ = validate_and_clean_dataframe(raw_df, require_labels=True)
    feature_df = extract_features_from_dataframe(cleaned_df, include_fft=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(DATA_DIR / "vibration_dataset.csv", index=False)
    feature_df.to_csv(DATA_DIR / "feature_dataset.csv", index=False)
    return raw_df, feature_df


if __name__ == "__main__":
    raw, feats = generate_datasets()
    print(
        f"Generated synthetic vibration_dataset.csv ({len(raw):,} rows) and "
        f"feature_dataset.csv ({len(feats):,} segments x {feats.shape[1]} columns)."
    )
