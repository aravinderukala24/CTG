"""Interpretable CTG feature extraction (Phase 3B).

Implements the approved protocol in `docs/feature_definitions.md`:
- Configurable analysis window (default: last 60 minutes from signal end)
- Iterative trimmed baseline FHR (excluding accelerations & decelerations)
- Variability decomposition into three distinct measures:
    1. STV (Dawes-Redman 3.75s epoch differences, ms)
    2. LTV (FIGO / SisPorto 1-minute bandwidth, bpm)
    3. Window-based variability (30s sliding-window std mean & std, bpm)
- Acceleration and deceleration event detection (detection only; no
  early/late/variable classification yet)
- Valid coverage (`valid_minutes`), event rates (`events/hour`), `Sig2Birth`,
  and poor-quality signal percentage
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ACCEL_MAX_DURATION_SEC,
    ACCEL_MIN_AMPLITUDE_BPM,
    ACCEL_MIN_DURATION_SEC,
    ANALYSIS_WINDOW_MINUTES,
    BASELINE_SMOOTH_WINDOW_MIN,
    BASELINE_TRIM_BAND_BPM,
    BASELINE_TRIM_ITERATIONS,
    DECEL_MAX_DURATION_SEC,
    DECEL_MIN_DEPTH_BPM,
    DECEL_MIN_DURATION_SEC,
    DEFAULT_SAMPLING_RATE_HZ,
    EVENT_ENTRY_THRESHOLD_BPM,
    EVENTS_OUTPUT_PATH,
    FEATURES_OUTPUT_PATH,
    LTV_WINDOW_SEC,
    MIN_VALID_WINDOW_FRACTION,
    POOR_QUALITY_RECORDING_THRESHOLD_PCT,
    RAW_DATA_DIR,
    STV_EPOCH_COUNT,
    STV_WINDOW_SEC,
    VAR_SLIDING_STEP_SEC,
    VAR_SLIDING_WINDOW_SEC,
    VARIABILITY_EXCLUDE_EVENTS,
)
from src.data_loader import list_available_records, load_recording
from src.preprocessing import find_gap_runs, preprocess_recording


EVENT_COLUMNS = [
    "record_id",
    "event_type",
    "start_sec",
    "end_sec",
    "nadir_or_peak_sec",
    "amplitude_bpm",
    "duration_sec",
]


def slice_analysis_window(
    df: pd.DataFrame,
    window_minutes: float | None = ANALYSIS_WINDOW_MINUTES,
) -> pd.DataFrame:
    """Return the last `window_minutes` of a preprocessed recording.

    If `window_minutes` is None, returns the full DataFrame.
    """
    if df.empty or window_minutes is None:
        return df.copy().reset_index(drop=True)

    if window_minutes <= 0:
        raise ValueError(f"window_minutes must be positive or None, got {window_minutes}")

    t_max = float(df["time_sec"].iloc[-1])
    t_start = max(0.0, t_max - float(window_minutes) * 60.0)
    sliced = df[df["time_sec"] >= t_start - 1e-9].copy().reset_index(drop=True)
    return sliced


def estimate_baseline(
    fhr_clean: pd.Series,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    trim_band_bpm: float = BASELINE_TRIM_BAND_BPM,
    n_iterations: int = BASELINE_TRIM_ITERATIONS,
    smooth_window_min: float = BASELINE_SMOOTH_WINDOW_MIN,
) -> tuple[float, pd.Series]:
    """Estimate baseline FHR by iteratively excluding large excursions.

    Returns:
        baseline_fhr_bpm: Scalar baseline FHR (bpm).
        baseline_series: Local rolling baseline curve aligned to `fhr_clean`.
    """
    values = fhr_clean.to_numpy(dtype="float64")
    finite_mask = np.isfinite(values)

    if not finite_mask.any():
        empty_series = pd.Series(np.nan, index=fhr_clean.index, dtype="float64")
        return float("nan"), empty_series

    baseline = float(np.median(values[finite_mask]))
    in_band = finite_mask.copy()

    for _ in range(n_iterations):
        candidate = finite_mask & (np.abs(values - baseline) <= trim_band_bpm)
        if candidate.any():
            in_band = candidate
            baseline = float(np.mean(values[in_band]))

    # Build a smooth local baseline over stable samples so gentle drift does not
    # distort acceleration/deceleration detection.
    stable = pd.Series(np.where(in_band, values, np.nan), index=fhr_clean.index)
    stable_interp = stable.interpolate(method="linear", limit_area="inside")

    win_samples = max(1, int(round(smooth_window_min * 60.0 * fs_hz)))
    local_baseline = stable_interp.rolling(
        window=win_samples, center=True, min_periods=1
    ).median()
    local_baseline = local_baseline.fillna(baseline)
    return float(baseline), local_baseline


def _extract_excursion_events(
    deviation: np.ndarray,
    time_sec: np.ndarray,
    fs_hz: float,
    record_id: str,
    event_type: str,
    entry_threshold_bpm: float,
    min_amplitude_bpm: float,
    min_duration_sec: float,
    max_duration_sec: float,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Find contiguous excursions exceeding `entry_threshold_bpm` and filter by criteria."""
    active_mask = np.isfinite(deviation) & (deviation > entry_threshold_bpm)
    event_mask = np.zeros(len(deviation), dtype=bool)
    events: list[dict[str, Any]] = []

    for start, end in find_gap_runs(active_mask):
        duration_sec = (end - start) / fs_hz
        if duration_sec < min_duration_sec or duration_sec >= max_duration_sec:
            continue

        segment = deviation[start:end]
        peak_offset = int(np.argmax(segment))
        peak_amp = float(segment[peak_offset])
        if peak_amp < min_amplitude_bpm:
            continue

        event_mask[start:end] = True
        start_sec = float(time_sec[start])
        events.append(
            {
                "record_id": record_id,
                "event_type": event_type,
                "start_sec": round(start_sec, 3),
                "end_sec": round(start_sec + duration_sec, 3),
                "nadir_or_peak_sec": round(float(time_sec[start + peak_offset]), 3),
                "amplitude_bpm": round(peak_amp, 3),
                "duration_sec": round(duration_sec, 3),
            }
        )

    return events, event_mask


def detect_events(
    df: pd.DataFrame,
    baseline_series: pd.Series,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    record_id: str = "",
    entry_threshold_bpm: float = EVENT_ENTRY_THRESHOLD_BPM,
    accel_min_amp_bpm: float = ACCEL_MIN_AMPLITUDE_BPM,
    accel_min_dur_sec: float = ACCEL_MIN_DURATION_SEC,
    accel_max_dur_sec: float = ACCEL_MAX_DURATION_SEC,
    decel_min_depth_bpm: float = DECEL_MIN_DEPTH_BPM,
    decel_min_dur_sec: float = DECEL_MIN_DURATION_SEC,
    decel_max_dur_sec: float = DECEL_MAX_DURATION_SEC,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Detect accelerations and decelerations (detection only, no classification).

    Returns:
        accel_df: DataFrame of detected accelerations.
        decel_df: DataFrame of detected decelerations.
        event_mask: Boolean array marking all samples inside detected events.
    """
    fhr_vals = df["fhr_clean"].to_numpy(dtype="float64")
    base_vals = baseline_series.to_numpy(dtype="float64")
    time_vals = df["time_sec"].to_numpy(dtype="float64")

    accel_events, accel_mask = _extract_excursion_events(
        deviation=fhr_vals - base_vals,
        time_sec=time_vals,
        fs_hz=fs_hz,
        record_id=record_id,
        event_type="acceleration",
        entry_threshold_bpm=entry_threshold_bpm,
        min_amplitude_bpm=accel_min_amp_bpm,
        min_duration_sec=accel_min_dur_sec,
        max_duration_sec=accel_max_dur_sec,
    )

    decel_events, decel_mask = _extract_excursion_events(
        deviation=base_vals - fhr_vals,
        time_sec=time_vals,
        fs_hz=fs_hz,
        record_id=record_id,
        event_type="deceleration",
        entry_threshold_bpm=entry_threshold_bpm,
        min_amplitude_bpm=decel_min_depth_bpm,
        min_duration_sec=decel_min_dur_sec,
        max_duration_sec=decel_max_dur_sec,
    )

    accel_df = pd.DataFrame(accel_events, columns=EVENT_COLUMNS)
    decel_df = pd.DataFrame(decel_events, columns=EVENT_COLUMNS)
    return accel_df, decel_df, accel_mask | decel_mask


def compute_stv_ms(
    fhr_clean: pd.Series,
    valid_mask: np.ndarray,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    window_sec: float = STV_WINDOW_SEC,
    epoch_count: int = STV_EPOCH_COUNT,
    min_valid_fraction: float = MIN_VALID_WINDOW_FRACTION,
) -> float:
    """Compute Dawes-Redman Short-Term Variability (ms) over 3.75s epochs."""
    fhr_vals = fhr_clean.to_numpy(dtype="float64")
    win_samples = int(round(window_sec * fs_hz))
    epoch_samples = win_samples // epoch_count
    if win_samples <= 0 or epoch_samples <= 0 or len(fhr_vals) < win_samples:
        return float("nan")

    min_pairs = int(np.ceil(min_valid_fraction * (epoch_count - 1)))
    stv_values: list[float] = []

    for start in range(0, len(fhr_vals) - win_samples + 1, win_samples):
        end = start + win_samples
        win_valid = valid_mask[start:end]
        if float(np.mean(win_valid)) < min_valid_fraction:
            continue

        epoch_means = np.full(epoch_count, np.nan, dtype="float64")
        for ep in range(epoch_count):
            ep_s = start + ep * epoch_samples
            ep_e = ep_s + epoch_samples
            ep_mask = valid_mask[ep_s:ep_e]
            if ep_mask.any():
                # Convert FHR (bpm) to pulse interval (ms): 60000 / FHR
                intervals_ms = 60000.0 / fhr_vals[ep_s:ep_e][ep_mask]
                epoch_means[ep] = float(np.mean(intervals_ms))

        diffs = np.abs(np.diff(epoch_means))
        valid_diffs = diffs[np.isfinite(diffs)]
        if len(valid_diffs) >= min_pairs:
            stv_values.append(float(np.mean(valid_diffs)))

    return float(np.mean(stv_values)) if stv_values else float("nan")


def compute_ltv_figo_1min_bpm(
    fhr_clean: pd.Series,
    valid_mask: np.ndarray,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    window_sec: float = LTV_WINDOW_SEC,
    min_valid_fraction: float = MIN_VALID_WINDOW_FRACTION,
) -> float:
    """Compute FIGO/SisPorto 1-minute peak-to-peak bandwidth (bpm).

    Note: This differs from Dawes-Redman LTV, which is measured in ms.
    """
    fhr_vals = fhr_clean.to_numpy(dtype="float64")
    win_samples = int(round(window_sec * fs_hz))
    if win_samples <= 0 or len(fhr_vals) < win_samples:
        return float("nan")

    ltv_values: list[float] = []
    for start in range(0, len(fhr_vals) - win_samples + 1, win_samples):
        end = start + win_samples
        win_valid = valid_mask[start:end]
        if float(np.mean(win_valid)) < min_valid_fraction:
            continue

        segment = fhr_vals[start:end][win_valid]
        if len(segment) >= 2:
            ltv_values.append(float(np.max(segment) - np.min(segment)))

    return float(np.mean(ltv_values)) if ltv_values else float("nan")


def compute_window_variability(
    fhr_clean: pd.Series,
    valid_mask: np.ndarray,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    window_sec: float = VAR_SLIDING_WINDOW_SEC,
    step_sec: float = VAR_SLIDING_STEP_SEC,
    min_valid_fraction: float = MIN_VALID_WINDOW_FRACTION,
) -> tuple[float, float]:
    """Compute sliding-window standard deviation (mean & std across windows, bpm)."""
    fhr_vals = fhr_clean.to_numpy(dtype="float64")
    win_samples = int(round(window_sec * fs_hz))
    step_samples = max(1, int(round(step_sec * fs_hz)))
    if win_samples <= 0 or len(fhr_vals) < win_samples:
        return float("nan"), float("nan")

    sigmas: list[float] = []
    for start in range(0, len(fhr_vals) - win_samples + 1, step_samples):
        end = start + win_samples
        win_valid = valid_mask[start:end]
        if float(np.mean(win_valid)) < min_valid_fraction:
            continue

        segment = fhr_vals[start:end][win_valid]
        if len(segment) >= 2:
            sigmas.append(float(np.std(segment, ddof=0)))

    if not sigmas:
        return float("nan"), float("nan")
    return float(np.mean(sigmas)), float(np.std(sigmas, ddof=0))


def extract_recording_features(
    processed_df: pd.DataFrame,
    metadata: dict[str, Any],
    window_minutes: float | None = ANALYSIS_WINDOW_MINUTES,
    decel_min_depth_bpm: float = DECEL_MIN_DEPTH_BPM,
    min_valid_fraction: float = MIN_VALID_WINDOW_FRACTION,
    exclude_events_from_variability: bool = VARIABILITY_EXCLUDE_EVENTS,
    poor_threshold_pct: float = POOR_QUALITY_RECORDING_THRESHOLD_PCT,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Extract all Phase 3B features and event rows for a single preprocessed recording."""
    fs_hz = float(metadata.get("fs_hz", DEFAULT_SAMPLING_RATE_HZ))
    record_id = str(metadata.get("record_id", ""))
    clinical = metadata.get("clinical", {}) or {}
    sig2birth = clinical.get("Sig2Birth", np.nan)

    window_df = slice_analysis_window(processed_df, window_minutes=window_minutes)
    total_samples = len(window_df)
    analyzed_duration_min = total_samples / (60.0 * fs_hz) if fs_hz > 0 else 0.0

    fhr_clean = window_df["fhr_clean"]
    finite_mask = np.isfinite(fhr_clean.to_numpy(dtype="float64"))
    valid_minutes = float(np.sum(finite_mask)) / (60.0 * fs_hz) if fs_hz > 0 else 0.0

    poor_pct = float(window_df["is_poor_quality"].mean() * 100.0) if total_samples else 100.0
    interp_pct = float(window_df["is_interpolated"].mean() * 100.0) if total_samples else 0.0

    baseline_bpm, baseline_series = estimate_baseline(fhr_clean, fs_hz=fs_hz)
    accel_df, decel_df, event_mask = detect_events(
        window_df,
        baseline_series=baseline_series,
        fs_hz=fs_hz,
        record_id=record_id,
        decel_min_depth_bpm=decel_min_depth_bpm,
    )

    var_valid_mask = finite_mask & (~event_mask) if exclude_events_from_variability else finite_mask
    stv_ms = compute_stv_ms(
        fhr_clean, var_valid_mask, fs_hz=fs_hz, min_valid_fraction=min_valid_fraction
    )
    ltv_bpm = compute_ltv_figo_1min_bpm(
        fhr_clean, var_valid_mask, fs_hz=fs_hz, min_valid_fraction=min_valid_fraction
    )
    wvar_mean, wvar_std = compute_window_variability(
        fhr_clean, var_valid_mask, fs_hz=fs_hz, min_valid_fraction=min_valid_fraction
    )

    n_accels = int(len(accel_df))
    n_decels = int(len(decel_df))
    valid_hours = valid_minutes / 60.0
    accel_per_hr = n_accels / valid_hours if valid_hours > 0 else float("nan")
    decel_per_hr = n_decels / valid_hours if valid_hours > 0 else float("nan")

    feature_row = {
        "record_id": record_id,
        "analysis_window_min_cfg": window_minutes if window_minutes is not None else np.nan,
        "analyzed_duration_min": round(analyzed_duration_min, 3),
        "valid_minutes": round(valid_minutes, 3),
        "Sig2Birth": sig2birth if sig2birth is not None else np.nan,
        "baseline_fhr_bpm": round(baseline_bpm, 3) if np.isfinite(baseline_bpm) else np.nan,
        "stv_ms": round(stv_ms, 3) if np.isfinite(stv_ms) else np.nan,
        "ltv_figo_1min_bpm": round(ltv_bpm, 3) if np.isfinite(ltv_bpm) else np.nan,
        "window_var_mean_bpm": round(wvar_mean, 3) if np.isfinite(wvar_mean) else np.nan,
        "window_var_std_bpm": round(wvar_std, 3) if np.isfinite(wvar_std) else np.nan,
        "n_accelerations": n_accels,
        "accel_per_hour": round(accel_per_hr, 3) if np.isfinite(accel_per_hr) else np.nan,
        "n_decelerations": n_decels,
        "decel_per_hour": round(decel_per_hr, 3) if np.isfinite(decel_per_hr) else np.nan,
        "decel_depth_threshold_bpm": float(decel_min_depth_bpm),
        "poor_quality_pct": round(poor_pct, 2),
        "interpolated_pct": round(interp_pct, 2),
        "is_poor_quality_recording": poor_pct > poor_threshold_pct,
    }

    events_frames = [df for df in (accel_df, decel_df) if not df.empty]
    events_df = (
        pd.concat(events_frames, ignore_index=True).sort_values("start_sec").reset_index(drop=True)
        if events_frames
        else pd.DataFrame(columns=EVENT_COLUMNS)
    )
    return feature_row, events_df


def extract_features_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    output_path: Path = FEATURES_OUTPUT_PATH,
    events_output_path: Path = EVENTS_OUTPUT_PATH,
    window_minutes: float | None = ANALYSIS_WINDOW_MINUTES,
    decel_min_depth_bpm: float = DECEL_MIN_DEPTH_BPM,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, preprocess, and extract features across all records in `raw_dir`."""
    record_ids = list_available_records(raw_dir)
    feature_rows: list[dict[str, Any]] = []
    event_tables: list[pd.DataFrame] = []

    for rec_id in record_ids:
        raw_df, meta = load_recording(rec_id, raw_dir=raw_dir)
        processed_df, _ = preprocess_recording(raw_df, fs_hz=meta["fs_hz"])
        row, events_df = extract_recording_features(
            processed_df,
            metadata=meta,
            window_minutes=window_minutes,
            decel_min_depth_bpm=decel_min_depth_bpm,
        )
        feature_rows.append(row)
        if not events_df.empty:
            event_tables.append(events_df)

    features_df = pd.DataFrame(feature_rows)
    all_events_df = (
        pd.concat(event_tables, ignore_index=True)
        if event_tables
        else pd.DataFrame(columns=EVENT_COLUMNS)
    )

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_csv(output_path, index=False)
        all_events_df.to_csv(events_output_path, index=False)

    return features_df, all_events_df


if __name__ == "__main__":
    feats, evts = extract_features_dataset()
    print(f"Extracted features for {len(feats)} recordings -> {FEATURES_OUTPUT_PATH}")
    print(f"Detected {len(evts)} total acceleration/deceleration events -> {EVENTS_OUTPUT_PATH}")
