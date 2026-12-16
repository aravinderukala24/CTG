"""Signal quality assessment and preprocessing for CTG FHR traces (Phase 3A).

Thresholds are imported from `src.config` and explicitly documented:
- FHR_MIN_BPM (50.0 bpm) & FHR_MAX_BPM (210.0 bpm):
  Samples outside [50, 210] bpm (including 0 bpm probe dropouts) are marked invalid.
- MAX_SHORT_GAP_SECONDS (15.0 s):
  Bounded gaps <= 15 s are linearly interpolated. Gaps > 15 s (or unbounded
  edge gaps) are NOT interpolated and are flagged as `is_poor_quality`.
- POOR_QUALITY_RECORDING_THRESHOLD_PCT (20.0 %):
  Recordings with more than 20% flagged poor-quality samples trigger a warning flag.
"""

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SAMPLING_RATE_HZ,
    FHR_MAX_BPM,
    FHR_MIN_BPM,
    MAX_SHORT_GAP_SECONDS,
    POOR_QUALITY_RECORDING_THRESHOLD_PCT,
)


def mark_invalid_fhr(
    fhr: pd.Series,
    fhr_min_bpm: float = FHR_MIN_BPM,
    fhr_max_bpm: float = FHR_MAX_BPM,
) -> tuple[pd.Series, pd.Series]:
    """Replace non-physiological FHR values (zeros, spikes, NaNs) with NaN.

    Returns:
        cleaned: Float Series with invalid samples set to NaN.
        is_invalid: Boolean Series marking where samples were invalid.
    """
    numeric_fhr = pd.to_numeric(fhr, errors="coerce").astype("float64")
    is_invalid = (
        numeric_fhr.isna()
        | (numeric_fhr <= 0.0)
        | (numeric_fhr < fhr_min_bpm)
        | (numeric_fhr > fhr_max_bpm)
    )
    cleaned = numeric_fhr.mask(is_invalid, np.nan)
    return cleaned, is_invalid


def find_gap_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Find contiguous True intervals [start, end) inside a 1D boolean array."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    idx = 0

    while idx < n:
        if mask[idx]:
            start = idx
            while idx < n and mask[idx]:
                idx += 1
            runs.append((start, idx))
        else:
            idx += 1

    return runs


def interpolate_short_gaps(
    fhr_masked: pd.Series,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    max_short_gap_seconds: float = MAX_SHORT_GAP_SECONDS,
) -> tuple[pd.Series, pd.Series, pd.Series, int]:
    """Linearly interpolate only short bounded gaps; flag long/edge gaps.

    Args:
        fhr_masked: FHR Series where invalid values are already NaN.
        fs_hz: Sampling rate in Hz (4.0 Hz for CTU-UHB).
        max_short_gap_seconds: Maximum gap duration eligible for interpolation.

    Returns:
        fhr_clean: Series with short bounded gaps interpolated, long gaps kept as NaN.
        is_interpolated: Boolean Series marking samples filled by interpolation.
        is_poor_quality: Boolean Series marking samples in flagged long/edge gaps.
        n_long_gaps: Count of flagged long or unbounded edge gaps.
    """
    if fs_hz <= 0:
        raise ValueError(f"Sampling rate fs_hz must be positive, got {fs_hz}")

    max_short_samples = int(round(max_short_gap_seconds * fs_hz))
    values = fhr_masked.to_numpy(dtype="float64", copy=True)
    n = len(values)

    is_invalid = np.isnan(values)
    is_interpolated = np.zeros(n, dtype=bool)
    is_poor_quality = np.zeros(n, dtype=bool)
    n_long_gaps = 0

    for start, end in find_gap_runs(is_invalid):
        gap_len = end - start
        has_valid_bounds = start > 0 and end < n

        if has_valid_bounds and gap_len <= max_short_samples:
            left_val = values[start - 1]
            right_val = values[end]
            # Linearly space values strictly inside the gap (excluding endpoints).
            values[start:end] = np.linspace(left_val, right_val, gap_len + 2)[1:-1]
            is_interpolated[start:end] = True
        else:
            is_poor_quality[start:end] = True
            n_long_gaps += 1

    index = fhr_masked.index
    return (
        pd.Series(values, index=index, dtype="float64"),
        pd.Series(is_interpolated, index=index, dtype=bool),
        pd.Series(is_poor_quality, index=index, dtype=bool),
        n_long_gaps,
    )


def compute_quality_summary(
    is_invalid_raw: pd.Series,
    is_interpolated: pd.Series,
    is_poor_quality: pd.Series,
    n_long_gaps: int,
    poor_threshold_pct: float = POOR_QUALITY_RECORDING_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Compute recording-level signal quality percentages and warning flag."""
    total_samples = len(is_invalid_raw)
    if total_samples == 0:
        return {
            "total_samples": 0,
            "originally_invalid_pct": 0.0,
            "interpolated_pct": 0.0,
            "poor_quality_pct": 0.0,
            "good_quality_pct": 0.0,
            "n_long_gaps": 0,
            "is_poor_quality_recording": True,
        }

    originally_invalid_pct = float(is_invalid_raw.mean() * 100.0)
    interpolated_pct = float(is_interpolated.mean() * 100.0)
    poor_quality_pct = float(is_poor_quality.mean() * 100.0)
    good_quality_pct = 100.0 - poor_quality_pct

    return {
        "total_samples": int(total_samples),
        "originally_invalid_pct": round(originally_invalid_pct, 2),
        "interpolated_pct": round(interpolated_pct, 2),
        "poor_quality_pct": round(poor_quality_pct, 2),
        "good_quality_pct": round(good_quality_pct, 2),
        "n_long_gaps": int(n_long_gaps),
        "is_poor_quality_recording": poor_quality_pct > poor_threshold_pct,
    }


def preprocess_recording(
    df: pd.DataFrame,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    fhr_min_bpm: float = FHR_MIN_BPM,
    fhr_max_bpm: float = FHR_MAX_BPM,
    max_short_gap_seconds: float = MAX_SHORT_GAP_SECONDS,
    poor_threshold_pct: float = POOR_QUALITY_RECORDING_THRESHOLD_PCT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preprocess a single CTG DataFrame (time_sec, fhr, uc).

    Steps:
    1. Mark zeros and non-physiological FHR values (<50 or >210 bpm) as invalid.
    2. Linearly interpolate only short bounded gaps (<= 15 seconds by default).
    3. Flag long gaps (> 15 seconds) and unbounded edge gaps as poor quality.
    4. Compute recording-level signal quality percentages.
    """
    required_cols = {"time_sec", "fhr", "uc"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

    fhr_masked, is_invalid_raw = mark_invalid_fhr(
        df["fhr"], fhr_min_bpm=fhr_min_bpm, fhr_max_bpm=fhr_max_bpm
    )
    fhr_clean, is_interpolated, is_poor_quality, n_long_gaps = interpolate_short_gaps(
        fhr_masked,
        fs_hz=fs_hz,
        max_short_gap_seconds=max_short_gap_seconds,
    )

    processed_df = pd.DataFrame(
        {
            "time_sec": df["time_sec"].astype("float64"),
            "fhr_raw": df["fhr"].astype("float64"),
            "fhr_clean": fhr_clean,
            "uc": df["uc"].astype("float64"),
            "is_invalid_raw": is_invalid_raw,
            "is_interpolated": is_interpolated,
            "is_poor_quality": is_poor_quality,
        },
        index=df.index,
    )

    summary = compute_quality_summary(
        is_invalid_raw=is_invalid_raw,
        is_interpolated=is_interpolated,
        is_poor_quality=is_poor_quality,
        n_long_gaps=n_long_gaps,
        poor_threshold_pct=poor_threshold_pct,
    )
    summary["thresholds"] = {
        "fs_hz": fs_hz,
        "fhr_min_bpm": fhr_min_bpm,
        "fhr_max_bpm": fhr_max_bpm,
        "max_short_gap_seconds": max_short_gap_seconds,
        "poor_threshold_pct": poor_threshold_pct,
    }
    return processed_df, summary
