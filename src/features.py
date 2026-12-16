"""Interpretable CTG feature extraction (Phase 3B).

Implements the approved protocol in `docs/feature_definitions.md`:
- Configurable analysis window (default: last 60 minutes from signal end)
- Two-pass iterative trimmed baseline FHR (10-min rolling window, +/-15 bpm trim,
  preliminary-event masking with +/-10 s margin and logged fallback)
- Variability decomposition into three distinct measures:
    1. STV (Dawes-Redman 3.75s epoch differences, ms)
    2. LTV (FIGO / SisPorto 1-minute bandwidth, bpm)
    3. Window-based variability (30s sliding-window std mean & std, bpm)
- Acceleration and deceleration event detection (detection only; no
  early/late/variable classification yet) with opposite-crossing merge guard,
  overlap resolution, and interpolation/gap artifact safeguards
- Valid coverage (`valid_minutes`), event rates (`events/hour`), `Sig2Birth`,
  and poor-quality signal percentage
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ACCEL_MAX_DURATION_SEC,
    ACCEL_MIN_AMPLITUDE_BPM,
    ACCEL_MIN_DURATION_SEC,
    ANALYSIS_WINDOW_MINUTES,
    BASELINE_EVENT_MASK_MARGIN_SEC,
    BASELINE_MAX_MASKED_FRACTION,
    BASELINE_MAX_PASS_SHIFT_BPM,
    BASELINE_SMOOTH_WINDOW_MIN,
    BASELINE_TRIM_BAND_BPM,
    BASELINE_TRIM_ITERATIONS,
    BASELINE_WINDOW_MIN_VALID_FRAC,
    DECEL_MAX_DURATION_SEC,
    DECEL_MIN_DEPTH_BPM,
    DECEL_MIN_DURATION_SEC,
    DEFAULT_SAMPLING_RATE_HZ,
    EVENT_ENTRY_THRESHOLD_BPM,
    EVENT_MAX_INTERPOLATED_FRACTION,
    EVENT_MERGE_CROSS_TOLERANCE_BPM,
    EVENT_MERGE_GAP_SEC,
    EVENT_POOR_GAP_BUFFER_SEC,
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


logger = logging.getLogger(__name__)

EVENT_COLUMNS = [
    "record_id",
    "event_type",
    "start_sec",
    "end_sec",
    "nadir_or_peak_sec",
    "amplitude_bpm",
    "duration_sec",
    "interpolated_fraction",
    "touches_poor_quality_gap",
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


def _dilate_mask(mask: np.ndarray, margin_samples: int) -> np.ndarray:
    """Expand True regions of a 1D boolean mask by `margin_samples` on both sides."""
    if margin_samples <= 0 or not mask.any():
        return mask.copy()

    dilated = mask.copy()
    n = len(mask)
    for start, end in find_gap_runs(mask):
        dilated[max(0, start - margin_samples) : min(n, end + margin_samples)] = True
    return dilated


def estimate_baseline(
    fhr_clean: pd.Series,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    trim_band_bpm: float = BASELINE_TRIM_BAND_BPM,
    n_iterations: int = BASELINE_TRIM_ITERATIONS,
    smooth_window_min: float = BASELINE_SMOOTH_WINDOW_MIN,
    exclude_mask: np.ndarray | None = None,
    initial_baseline: float | None = None,
    min_window_valid_frac: float = BASELINE_WINDOW_MIN_VALID_FRAC,
    record_id: str = "",
) -> tuple[float, pd.Series]:
    """Estimate scalar and rolling local baseline FHR.

    When `exclude_mask` is supplied (Pass 2), masked samples are excluded from
    both the scalar trimmed mean and the 10-minute rolling median, and
    `initial_baseline` (Pass 1 baseline) is used as the initial +/-15 bpm
    trim anchor instead of median(unmasked). If a rolling window has fewer than
    `min_window_valid_frac` valid unmasked samples, it falls back to the last
    valid rolling baseline (or the global baseline) and logs the fallback.
    """
    values = fhr_clean.to_numpy(dtype="float64")
    finite_mask = np.isfinite(values)

    if not finite_mask.any():
        empty_series = pd.Series(np.nan, index=fhr_clean.index, dtype="float64")
        return float("nan"), empty_series

    if exclude_mask is not None:
        pool_mask = finite_mask & (~exclude_mask)
        if pool_mask.sum() < max(1, int(0.05 * finite_mask.sum())):
            logger.warning(
                "Record %s: <5%% unmasked samples left for baseline Pass 2; "
                "falling back to all finite samples.",
                record_id or "<unknown>",
            )
            pool_mask = finite_mask
    else:
        pool_mask = finite_mask

    if initial_baseline is not None and np.isfinite(initial_baseline):
        baseline = float(initial_baseline)
    else:
        baseline = float(np.median(values[pool_mask]))
    in_band = pool_mask.copy()

    for _ in range(n_iterations):
        candidate = pool_mask & (np.abs(values - baseline) <= trim_band_bpm)
        if candidate.any():
            in_band = candidate
            baseline = float(np.mean(values[in_band]))

    stable = pd.Series(np.where(in_band, values, np.nan), index=fhr_clean.index)
    win_samples = max(1, int(round(smooth_window_min * 60.0 * fs_hz)))
    min_periods = max(1, int(np.ceil(min_window_valid_frac * win_samples)))

    # If the recording itself is shorter than min_periods, adapt so short synthetic
    # traces still get a valid rolling median rather than empty windows.
    effective_min_periods = min(min_periods, max(1, int(in_band.sum())))
    local_baseline = stable.rolling(
        window=win_samples, center=True, min_periods=effective_min_periods
    ).median()

    missing_after_rolling = local_baseline.isna() & pd.Series(finite_mask, index=fhr_clean.index)
    if missing_after_rolling.any():
        logger.info(
            "Record %s: %d samples in heavily masked baseline windows fell back "
            "to last valid / global baseline (%.2f bpm).",
            record_id or "<unknown>",
            int(missing_after_rolling.sum()),
            baseline,
        )

    local_baseline = local_baseline.ffill().fillna(baseline)
    return float(baseline), local_baseline


def _merge_close_runs(
    runs: list[tuple[int, int]],
    deviation: np.ndarray,
    poor_quality_mask: np.ndarray,
    fs_hz: float,
    merge_gap_sec: float,
    cross_tolerance_bpm: float = EVENT_MERGE_CROSS_TOLERANCE_BPM,
) -> list[tuple[int, int]]:
    """Merge consecutive runs separated by <= `merge_gap_sec`.

    Never merges across a poor-quality/NaN gap or when FHR crosses to the
    opposite side of local_baseline by more than `cross_tolerance_bpm`.
    """
    if len(runs) <= 1 or merge_gap_sec <= 0:
        return runs

    merged: list[tuple[int, int]] = [runs[0]]
    for start_next, end_next in runs[1:]:
        start_prev, end_prev = merged[-1]
        gap_sec = (start_next - end_prev) / fs_hz
        gap_slice = slice(end_prev, start_next)

        has_poor_between = bool(poor_quality_mask[gap_slice].any())
        has_nan_between = bool((~np.isfinite(deviation[gap_slice])).any())
        crossed_opposite = bool((deviation[gap_slice] < -cross_tolerance_bpm).any())

        if (
            gap_sec <= merge_gap_sec
            and not has_poor_between
            and not has_nan_between
            and not crossed_opposite
        ):
            merged[-1] = (start_prev, end_next)
        else:
            merged.append((start_next, end_next))

    return merged


def _extract_excursion_events(
    deviation: np.ndarray,
    time_sec: np.ndarray,
    interpolated_mask: np.ndarray,
    poor_quality_mask: np.ndarray,
    fs_hz: float,
    record_id: str,
    event_type: str,
    entry_threshold_bpm: float,
    min_amplitude_bpm: float,
    min_duration_sec: float,
    max_duration_sec: float,
    merge_gap_sec: float,
    cross_tolerance_bpm: float,
    max_interpolated_fraction: float,
    poor_gap_buffer_sec: float,
) -> list[dict[str, Any]]:
    """Find, merge, filter, and record excursion events with sample index bounds."""
    active_mask = np.isfinite(deviation) & (deviation > entry_threshold_bpm)
    raw_runs = find_gap_runs(active_mask)
    merged_runs = _merge_close_runs(
        runs=raw_runs,
        deviation=deviation,
        poor_quality_mask=poor_quality_mask,
        fs_hz=fs_hz,
        merge_gap_sec=merge_gap_sec,
        cross_tolerance_bpm=cross_tolerance_bpm,
    )

    n_samples = len(deviation)
    buffer_samples = max(1, int(round(poor_gap_buffer_sec * fs_hz)))
    events: list[dict[str, Any]] = []

    for start, end in merged_runs:
        duration_sec = (end - start) / fs_hz
        if duration_sec < min_duration_sec or duration_sec >= max_duration_sec:
            continue

        segment = deviation[start:end]
        if not np.isfinite(segment).any():
            continue
        peak_offset = int(np.nanargmax(segment))
        peak_amp = float(segment[peak_offset])
        if peak_amp < min_amplitude_bpm:
            continue

        interp_frac = float(np.mean(interpolated_mask[start:end]))
        if interp_frac >= max_interpolated_fraction:
            continue

        touches_left = bool(poor_quality_mask[max(0, start - buffer_samples) : start].any())
        touches_right = bool(
            poor_quality_mask[end : min(n_samples, end + buffer_samples)].any()
        )
        if touches_left and touches_right:
            continue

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
                "interpolated_fraction": round(interp_frac, 4),
                "touches_poor_quality_gap": bool(touches_left or touches_right),
                "_start_idx": start,
                "_end_idx": end,
            }
        )

    return events


def _resolve_accel_decel_overlaps(
    accel_events: list[dict[str, Any]],
    decel_events: list[dict[str, Any]],
    record_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Guarantee no acceleration overlaps a deceleration; keep larger amplitude."""
    drop_accel: set[int] = set()
    drop_decel: set[int] = set()

    for ai, a in enumerate(accel_events):
        for di, d in enumerate(decel_events):
            if ai in drop_accel or di in drop_decel:
                continue
            overlap_start = max(a["start_sec"], d["start_sec"])
            overlap_end = min(a["end_sec"], d["end_sec"])
            if overlap_end > overlap_start:
                if a["amplitude_bpm"] > d["amplitude_bpm"]:
                    drop_decel.add(di)
                    kept, dropped = "acceleration", "deceleration"
                else:
                    drop_accel.add(ai)
                    kept, dropped = "deceleration", "acceleration"
                logger.warning(
                    "Record %s: resolved %.2fs accel/decel overlap "
                    "(accel %.1f-%.1fs [%.1f bpm] vs decel %.1f-%.1fs [%.1f bpm]); "
                    "kept %s, dropped %s.",
                    record_id or "<unknown>",
                    overlap_end - overlap_start,
                    a["start_sec"],
                    a["end_sec"],
                    a["amplitude_bpm"],
                    d["start_sec"],
                    d["end_sec"],
                    d["amplitude_bpm"],
                    kept,
                    dropped,
                )

    kept_accels = [ev for idx, ev in enumerate(accel_events) if idx not in drop_accel]
    kept_decels = [ev for idx, ev in enumerate(decel_events) if idx not in drop_decel]
    return kept_accels, kept_decels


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
    merge_gap_sec: float = EVENT_MERGE_GAP_SEC,
    cross_tolerance_bpm: float = EVENT_MERGE_CROSS_TOLERANCE_BPM,
    max_interpolated_fraction: float = EVENT_MAX_INTERPOLATED_FRACTION,
    poor_gap_buffer_sec: float = EVENT_POOR_GAP_BUFFER_SEC,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Detect non-overlapping accelerations and decelerations (detection only)."""
    fhr_vals = df["fhr_clean"].to_numpy(dtype="float64")
    base_vals = baseline_series.to_numpy(dtype="float64")
    time_vals = df["time_sec"].to_numpy(dtype="float64")
    interp_mask = (
        df["is_interpolated"].to_numpy(dtype=bool)
        if "is_interpolated" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    poor_mask = (
        df["is_poor_quality"].to_numpy(dtype=bool)
        if "is_poor_quality" in df.columns
        else np.isnan(fhr_vals)
    )

    accel_raw = _extract_excursion_events(
        deviation=fhr_vals - base_vals,
        time_sec=time_vals,
        interpolated_mask=interp_mask,
        poor_quality_mask=poor_mask,
        fs_hz=fs_hz,
        record_id=record_id,
        event_type="acceleration",
        entry_threshold_bpm=entry_threshold_bpm,
        min_amplitude_bpm=accel_min_amp_bpm,
        min_duration_sec=accel_min_dur_sec,
        max_duration_sec=accel_max_dur_sec,
        merge_gap_sec=merge_gap_sec,
        cross_tolerance_bpm=cross_tolerance_bpm,
        max_interpolated_fraction=max_interpolated_fraction,
        poor_gap_buffer_sec=poor_gap_buffer_sec,
    )

    decel_raw = _extract_excursion_events(
        deviation=base_vals - fhr_vals,
        time_sec=time_vals,
        interpolated_mask=interp_mask,
        poor_quality_mask=poor_mask,
        fs_hz=fs_hz,
        record_id=record_id,
        event_type="deceleration",
        entry_threshold_bpm=entry_threshold_bpm,
        min_amplitude_bpm=decel_min_depth_bpm,
        min_duration_sec=decel_min_dur_sec,
        max_duration_sec=decel_max_dur_sec,
        merge_gap_sec=merge_gap_sec,
        cross_tolerance_bpm=cross_tolerance_bpm,
        max_interpolated_fraction=max_interpolated_fraction,
        poor_gap_buffer_sec=poor_gap_buffer_sec,
    )

    accel_kept, decel_kept = _resolve_accel_decel_overlaps(
        accel_raw, decel_raw, record_id=record_id
    )

    event_mask = np.zeros(len(df), dtype=bool)
    for ev in accel_kept + decel_kept:
        event_mask[ev["_start_idx"] : ev["_end_idx"]] = True

    clean_accels = [{k: v for k, v in ev.items() if not k.startswith("_")} for ev in accel_kept]
    clean_decels = [{k: v for k, v in ev.items() if not k.startswith("_")} for ev in decel_kept]

    accel_df = pd.DataFrame(clean_accels, columns=EVENT_COLUMNS)
    decel_df = pd.DataFrame(clean_decels, columns=EVENT_COLUMNS)
    return accel_df, decel_df, event_mask


def compute_two_pass_baseline_and_events(
    window_df: pd.DataFrame,
    fs_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    record_id: str = "",
    decel_min_depth_bpm: float = DECEL_MIN_DEPTH_BPM,
    merge_gap_sec: float = EVENT_MERGE_GAP_SEC,
    cross_tolerance_bpm: float = EVENT_MERGE_CROSS_TOLERANCE_BPM,
    max_interpolated_fraction: float = EVENT_MAX_INTERPOLATED_FRACTION,
    poor_gap_buffer_sec: float = EVENT_POOR_GAP_BUFFER_SEC,
    event_mask_margin_sec: float = BASELINE_EVENT_MASK_MARGIN_SEC,
    max_masked_fraction: float = BASELINE_MAX_MASKED_FRACTION,
    max_pass_shift_bpm: float = BASELINE_MAX_PASS_SHIFT_BPM,
) -> tuple[float, pd.Series, pd.DataFrame, pd.DataFrame, np.ndarray, str]:
    """Run two-pass baseline estimation (anchored to Pass 1) with safety guards.

    Returns:
        (baseline_bpm, local_baseline, accel_df, decel_df, event_mask, baseline_flag)
        where baseline_flag is one of: 'ok', 'heavily_masked', 'pass2_shift_limited'.
    """
    fhr_clean = window_df["fhr_clean"]
    finite_mask = np.isfinite(fhr_clean.to_numpy(dtype="float64"))

    # Pass 1: initial baseline & preliminary event detection
    baseline_1, local_baseline_1 = estimate_baseline(
        fhr_clean, fs_hz=fs_hz, record_id=record_id
    )
    accel_1, decel_1, prelim_event_mask = detect_events(
        window_df,
        baseline_series=local_baseline_1,
        fs_hz=fs_hz,
        record_id=record_id,
        decel_min_depth_bpm=decel_min_depth_bpm,
        merge_gap_sec=merge_gap_sec,
        cross_tolerance_bpm=cross_tolerance_bpm,
        max_interpolated_fraction=max_interpolated_fraction,
        poor_gap_buffer_sec=poor_gap_buffer_sec,
    )

    margin_samples = int(round(event_mask_margin_sec * fs_hz))
    dilated_mask = _dilate_mask(prelim_event_mask, margin_samples=margin_samples)

    n_finite = int(finite_mask.sum())
    masked_fraction = float((finite_mask & dilated_mask).sum() / n_finite) if n_finite > 0 else 0.0
    if masked_fraction > max_masked_fraction:
        logger.warning(
            "Record %s: %.1f%% of valid samples masked (> %.1f%%); keeping Pass 1 baseline (%.2f bpm).",
            record_id or "<unknown>",
            masked_fraction * 100.0,
            max_masked_fraction * 100.0,
            baseline_1,
        )
        return baseline_1, local_baseline_1, accel_1, decel_1, prelim_event_mask, "heavily_masked"

    # Pass 2: anchor +/-15 bpm trim to Pass 1 baseline, mask events +/- margin
    baseline_2, local_baseline_2 = estimate_baseline(
        fhr_clean,
        fs_hz=fs_hz,
        exclude_mask=dilated_mask,
        initial_baseline=baseline_1,
        record_id=record_id,
    )

    if np.isfinite(baseline_1) and np.isfinite(baseline_2) and abs(baseline_2 - baseline_1) > max_pass_shift_bpm:
        logger.warning(
            "Record %s: Pass 2 baseline %.2f bpm shifted > %.1f bpm from Pass 1 %.2f bpm; "
            "keeping Pass 1 baseline.",
            record_id or "<unknown>",
            baseline_2,
            max_pass_shift_bpm,
            baseline_1,
        )
        return baseline_1, local_baseline_1, accel_1, decel_1, prelim_event_mask, "pass2_shift_limited"

    accel_df, decel_df, event_mask = detect_events(
        window_df,
        baseline_series=local_baseline_2,
        fs_hz=fs_hz,
        record_id=record_id,
        decel_min_depth_bpm=decel_min_depth_bpm,
        merge_gap_sec=merge_gap_sec,
        cross_tolerance_bpm=cross_tolerance_bpm,
        max_interpolated_fraction=max_interpolated_fraction,
        poor_gap_buffer_sec=poor_gap_buffer_sec,
    )
    return baseline_2, local_baseline_2, accel_df, decel_df, event_mask, "ok"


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
    merge_gap_sec: float = EVENT_MERGE_GAP_SEC,
    cross_tolerance_bpm: float = EVENT_MERGE_CROSS_TOLERANCE_BPM,
    max_interpolated_fraction: float = EVENT_MAX_INTERPOLATED_FRACTION,
    poor_gap_buffer_sec: float = EVENT_POOR_GAP_BUFFER_SEC,
    event_mask_margin_sec: float = BASELINE_EVENT_MASK_MARGIN_SEC,
    max_masked_fraction: float = BASELINE_MAX_MASKED_FRACTION,
    max_pass_shift_bpm: float = BASELINE_MAX_PASS_SHIFT_BPM,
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

    baseline_bpm, _, accel_df, decel_df, event_mask, baseline_flag = (
        compute_two_pass_baseline_and_events(
            window_df,
            fs_hz=fs_hz,
            record_id=record_id,
            decel_min_depth_bpm=decel_min_depth_bpm,
            merge_gap_sec=merge_gap_sec,
            cross_tolerance_bpm=cross_tolerance_bpm,
            max_interpolated_fraction=max_interpolated_fraction,
            poor_gap_buffer_sec=poor_gap_buffer_sec,
            event_mask_margin_sec=event_mask_margin_sec,
            max_masked_fraction=max_masked_fraction,
            max_pass_shift_bpm=max_pass_shift_bpm,
        )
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
        "baseline_flag": baseline_flag,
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
    merge_gap_sec: float = EVENT_MERGE_GAP_SEC,
    cross_tolerance_bpm: float = EVENT_MERGE_CROSS_TOLERANCE_BPM,
    max_interpolated_fraction: float = EVENT_MAX_INTERPOLATED_FRACTION,
    poor_gap_buffer_sec: float = EVENT_POOR_GAP_BUFFER_SEC,
    event_mask_margin_sec: float = BASELINE_EVENT_MASK_MARGIN_SEC,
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
            merge_gap_sec=merge_gap_sec,
            cross_tolerance_bpm=cross_tolerance_bpm,
            max_interpolated_fraction=max_interpolated_fraction,
            poor_gap_buffer_sec=poor_gap_buffer_sec,
            event_mask_margin_sec=event_mask_margin_sec,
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
