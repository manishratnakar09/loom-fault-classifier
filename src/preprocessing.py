"""Data preprocessing and validation utilities for loom vibration signals.

Implements missing-value handling, duplicate detection, invalid-signal
filtering, light denoising, optional normalization, segmentation, and CSV
schema validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, detrend

REQUIRED_COLUMNS = (
    "segment_id",
    "sample_index",
    "sampling_rate_hz",
    "vibration",
    "machine_state",
)

VALID_STATES = ("Normal", "Bearing Fault", "Imbalance", "Misalignment")


@dataclass
class PreprocessingReport:
    """Summary metrics produced during signal or dataset preprocessing."""

    initial_rows: int = 0
    missing_values_handled: int = 0
    duplicates_removed: int = 0
    invalid_values_removed: int = 0
    final_rows: int = 0
    warnings: List[str] = field(default_factory=list)


def validate_signal_array(
    samples: List[float] | np.ndarray,
    min_length: int = 16,
    max_length: int = 100_000,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Validate and clean a 1D vibration signal array.

    Args:
        samples: Sequence of vibration amplitude readings.
        min_length: Minimum allowed number of finite samples.
        max_length: Maximum allowed number of samples.

    Returns:
        Tuple of cleaned 1D float64 numpy array and cleaning statistics dict.

    Raises:
        ValueError: If input is empty, non-numeric, too short, too long, or
            contains too few finite values.
    """
    if samples is None:
        raise ValueError("Vibration samples cannot be null.")

    try:
        arr = np.asarray(samples, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Vibration samples must contain only numeric values.") from exc

    if arr.ndim != 1:
        raise ValueError("Vibration samples must be a 1D array of numbers.")

    if arr.size == 0:
        raise ValueError("Vibration samples array cannot be empty.")

    if arr.size > max_length:
        raise ValueError(
            f"Too many samples ({arr.size}). Maximum allowed is {max_length}."
        )

    non_finite_mask = ~np.isfinite(arr)
    invalid_count = int(np.sum(non_finite_mask))

    if invalid_count > 0:
        valid_count = arr.size - invalid_count
        if valid_count < min_length:
            raise ValueError(
                f"Only {valid_count} finite samples remain after removing NaN/Inf; "
                f"at least {min_length} are required."
            )
        # Linearly interpolate isolated invalid samples when safe
        indices = np.arange(arr.size)
        good_mask = ~non_finite_mask
        if invalid_count / arr.size <= 0.10:
            arr[non_finite_mask] = np.interp(
                indices[non_finite_mask], indices[good_mask], arr[good_mask]
            )
        else:
            arr = arr[good_mask]

    if arr.size < min_length:
        raise ValueError(
            f"Signal length ({arr.size}) is below minimum required ({min_length})."
        )

    if np.allclose(arr, arr[0], atol=1e-12):
        raise ValueError(
            "Invalid flatline signal: all vibration samples are identical."
        )

    stats = {
        "original_length": int(len(samples)),
        "invalid_values_handled": invalid_count,
        "cleaned_length": int(arr.size),
    }
    return arr, stats


def denoise_signal(
    signal: np.ndarray,
    sampling_rate_hz: float,
    low_cutoff_hz: float = 2.0,
    high_cutoff_hz: Optional[float] = None,
    order: int = 3,
) -> np.ndarray:
    """Apply DC detrending and gentle Butterworth filtering to reduce noise.

    Falls back cleanly if the signal is too short for zero-phase filtering.
    """
    sig = detrend(np.asarray(signal, dtype=np.float64), type="constant")
    nyquist = 0.5 * sampling_rate_hz

    if sig.size < 32 or sampling_rate_hz <= 0:
        return sig

    if high_cutoff_hz is None:
        high_cutoff_hz = 0.92 * nyquist

    low = max(low_cutoff_hz, 0.5) / nyquist
    high = min(high_cutoff_hz, 0.95 * nyquist) / nyquist

    if not (0.0 < low < high < 1.0):
        return sig

    try:
        b, a = butter(order, [low, high], btype="band")
        padlen = min(3 * max(len(a), len(b)), sig.size - 1)
        if sig.size > padlen + 1:
            return filtfilt(b, a, sig, padlen=padlen)
    except ValueError:
        pass
    return sig


def normalize_signal(signal: np.ndarray, method: str = "zscore") -> np.ndarray:
    """Normalize a 1D vibration signal while guarding against zero variance."""
    sig = np.asarray(signal, dtype=np.float64)
    if method == "none":
        return sig
    if method == "zscore":
        std = float(np.std(sig))
        if std < 1e-12:
            return sig - float(np.mean(sig))
        return (sig - float(np.mean(sig))) / std
    if method == "minmax":
        ptp = float(np.ptp(sig))
        if ptp < 1e-12:
            return np.zeros_like(sig)
        return (sig - float(np.min(sig))) / ptp
    raise ValueError(f"Unsupported normalization method: {method}")


def segment_signal(
    signal: np.ndarray,
    window_size: int = 256,
    overlap: float = 0.0,
) -> List[np.ndarray]:
    """Slice a continuous 1D vibration signal into fixed-length windows."""
    if window_size < 16:
        raise ValueError("window_size must be at least 16 samples.")
    if not (0.0 <= overlap < 1.0):
        raise ValueError("overlap must be in the range [0.0, 1.0).")

    step = max(1, int(window_size * (1.0 - overlap)))
    arr = np.asarray(signal, dtype=np.float64)
    segments: List[np.ndarray] = []

    for start in range(0, arr.size - window_size + 1, step):
        segments.append(arr[start : start + window_size])

    if not segments and arr.size >= 16:
        segments.append(arr)
    return segments


def validate_and_clean_dataframe(
    df: pd.DataFrame,
    require_labels: bool = True,
) -> Tuple[pd.DataFrame, PreprocessingReport]:
    """Validate required CSV schema and clean missing, duplicate, and bad rows.

    Args:
        df: Raw uploaded or loaded DataFrame.
        require_labels: Whether ``machine_state`` column is mandatory.

    Returns:
        Tuple of cleaned DataFrame and ``PreprocessingReport``.
    """
    report = PreprocessingReport(initial_rows=len(df))

    if df.empty:
        raise ValueError("Uploaded CSV dataset is empty.")

    required = list(REQUIRED_COLUMNS) if require_labels else list(REQUIRED_COLUMNS[:-1])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected: {', '.join(required)}."
        )

    cleaned = df.copy()

    # Coerce numeric columns
    for col in ("sample_index", "sampling_rate_hz", "vibration"):
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Replace infinities with NaN before handling
    inf_mask = ~np.isfinite(cleaned["vibration"].fillna(0.0))
    if inf_mask.any():
        report.invalid_values_removed += int(inf_mask.sum())
        cleaned.loc[inf_mask, "vibration"] = np.nan

    # Remove exact duplicate (segment_id, sample_index) rows
    before_dupes = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["segment_id", "sample_index"], keep="first")
    report.duplicates_removed = before_dupes - len(cleaned)

    # Sort properly so interpolation follows time order within each segment
    cleaned = cleaned.sort_values(["segment_id", "sample_index"]).reset_index(drop=True)

    # Count and handle missing vibration values via within-segment interpolation
    missing_vib = int(cleaned["vibration"].isna().sum())
    if missing_vib > 0:
        cleaned["vibration"] = (
            cleaned.groupby("segment_id")["vibration"]
            .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
        )
        # Drop any segment rows that remain NaN (e.g. an entire empty segment)
        remaining_na = int(cleaned["vibration"].isna().sum())
        if remaining_na > 0:
            cleaned = cleaned.dropna(subset=["vibration"])
            report.warnings.append(
                f"Dropped {remaining_na} row(s) whose entire segment lacked valid vibration data."
            )
        report.missing_values_handled += missing_vib

    # Drop invalid sampling rates or sample indices
    invalid_meta = (
        cleaned["sampling_rate_hz"].isna()
        | (cleaned["sampling_rate_hz"] <= 0)
        | cleaned["sample_index"].isna()
        | cleaned["segment_id"].isna()
    )
    if invalid_meta.any():
        report.invalid_values_removed += int(invalid_meta.sum())
        cleaned = cleaned.loc[~invalid_meta].copy()

    if require_labels:
        cleaned["machine_state"] = cleaned["machine_state"].astype(str).str.strip()
        unknown_states = set(cleaned["machine_state"].unique()) - set(VALID_STATES)
        if unknown_states:
            report.warnings.append(
                f"Found unexpected machine_state label(s): {sorted(unknown_states)}"
            )

    cleaned["sample_index"] = cleaned["sample_index"].astype(int)
    cleaned["sampling_rate_hz"] = cleaned["sampling_rate_hz"].astype(float)
    cleaned["vibration"] = cleaned["vibration"].astype(float)

    report.final_rows = len(cleaned)
    if cleaned.empty:
        raise ValueError("No valid vibration rows remain after preprocessing.")

    return cleaned, report


def extract_session_id(segment_id: str) -> str:
    """Derive recording session ID from ``CLASS_SXX_WYY`` style segment IDs.

    Used for group-aware train/test splitting to prevent data leakage across
    adjacent windows from the same simulated loom recording session.
    """
    parts = str(segment_id).split("_")
    if len(parts) >= 2:
        return "_".join(parts[:2])
    return str(segment_id)
