"""Unit tests for Phase 3B feature extraction using synthetic signals."""

import numpy as np
import pandas as pd
import pytest

from src.features import extract_recording_features
from src.preprocessing import preprocess_recording


def _make_preprocessed(
    fhr_values: np.ndarray,
    fs_hz: float = 4.0,
    record_id: str = "syn01",
    sig2birth: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Run Phase 3A preprocessing on a synthetic FHR trace and attach metadata."""
    n = len(fhr_values)
    raw_df = pd.DataFrame(
        {
            "time_sec": np.arange(n, dtype="float64") / fs_hz,
            "fhr": fhr_values.astype("float64"),
            "uc": np.zeros(n, dtype="float64"),
        }
    )
    processed_df, _ = preprocess_recording(raw_df, fs_hz=fs_hz)
    metadata = {
        "record_id": record_id,
        "fs_hz": fs_hz,
        "clinical": {"Sig2Birth": sig2birth},
    }
    return processed_df, metadata


def test_constant_140_bpm_signal() -> None:
    fs = 4.0
    fhr = np.full(int(10 * 60 * fs), 140.0)
    processed, meta = _make_preprocessed(fhr, fs_hz=fs, sig2birth=5)

    row, events = extract_recording_features(processed, meta, window_minutes=60.0)

    assert row["baseline_fhr_bpm"] == pytest.approx(140.0, abs=1e-6)
    assert row["stv_ms"] == pytest.approx(0.0, abs=1e-6)
    assert row["ltv_figo_1min_bpm"] == pytest.approx(0.0, abs=1e-6)
    assert row["window_var_mean_bpm"] == pytest.approx(0.0, abs=1e-6)
    assert row["window_var_std_bpm"] == pytest.approx(0.0, abs=1e-6)
    assert row["n_accelerations"] == 0
    assert row["n_decelerations"] == 0
    assert row["accel_per_hour"] == pytest.approx(0.0, abs=1e-6)
    assert row["decel_per_hour"] == pytest.approx(0.0, abs=1e-6)
    assert row["valid_minutes"] == pytest.approx(10.0, abs=1e-6)
    assert row["Sig2Birth"] == 5
    assert events.empty


def test_inserted_deceleration_dip_detected_and_excluded_from_baseline() -> None:
    fs = 4.0
    fhr = np.full(int(10 * 60 * fs), 140.0)
    # Insert a 30-second -25 bpm dip from t=120s to t=150s
    start_idx = int(120 * fs)
    end_idx = int(150 * fs)
    fhr[start_idx:end_idx] = 115.0

    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    row, events = extract_recording_features(processed, meta, window_minutes=60.0)

    assert row["baseline_fhr_bpm"] == pytest.approx(140.0, abs=1e-6)
    assert row["n_decelerations"] == 1
    assert row["n_accelerations"] == 0
    assert row["decel_per_hour"] == pytest.approx(6.0, abs=1e-6)
    assert row["ltv_figo_1min_bpm"] == pytest.approx(0.0, abs=1e-6)

    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["event_type"] == "deceleration"
    assert ev["start_sec"] == pytest.approx(120.0, abs=1e-3)
    assert ev["end_sec"] == pytest.approx(150.0, abs=1e-3)
    assert ev["duration_sec"] == pytest.approx(30.0, abs=1e-3)
    assert ev["amplitude_bpm"] == pytest.approx(25.0, abs=1e-3)


def test_shallow_dip_sensitivity_threshold() -> None:
    fs = 4.0
    fhr = np.full(int(6 * 60 * fs), 140.0)
    # 12 bpm dip for 30s: missed at 15 bpm, detected at 10 bpm
    fhr[int(120 * fs) : int(150 * fs)] = 128.0
    processed, meta = _make_preprocessed(fhr, fs_hz=fs)

    row_15, _ = extract_recording_features(processed, meta, decel_min_depth_bpm=15.0)
    row_10, events_10 = extract_recording_features(processed, meta, decel_min_depth_bpm=10.0)

    assert row_15["n_decelerations"] == 0
    assert row_10["n_decelerations"] == 1
    assert events_10.iloc[0]["amplitude_bpm"] == pytest.approx(12.0, abs=1e-3)


def test_inserted_acceleration_detected() -> None:
    fs = 4.0
    fhr = np.full(int(10 * 60 * fs), 135.0)
    fhr[int(300 * fs) : int(325 * fs)] = 155.0  # +20 bpm for 25 s
    processed, meta = _make_preprocessed(fhr, fs_hz=fs)

    row, events = extract_recording_features(processed, meta)
    assert row["baseline_fhr_bpm"] == pytest.approx(135.0, abs=1e-6)
    assert row["n_accelerations"] == 1
    assert row["n_decelerations"] == 0
    assert row["accel_per_hour"] == pytest.approx(6.0, abs=1e-6)
    assert events.iloc[0]["event_type"] == "acceleration"
    assert events.iloc[0]["duration_sec"] == pytest.approx(25.0, abs=1e-3)


def test_sine_wave_known_amplitude_variability() -> None:
    fs = 4.0
    t = np.arange(int(5 * 60 * fs), dtype="float64") / fs
    amp = 8.0
    # Period = 10 s (6 cycles per 60 s window; 3 cycles per 30 s sliding window)
    fhr = 140.0 + amp * np.sin(2.0 * np.pi * t / 10.0)
    processed, meta = _make_preprocessed(fhr, fs_hz=fs)

    row, _ = extract_recording_features(processed, meta)

    assert row["baseline_fhr_bpm"] == pytest.approx(140.0, abs=0.2)
    assert row["ltv_figo_1min_bpm"] == pytest.approx(2.0 * amp, abs=0.2)
    assert row["window_var_mean_bpm"] == pytest.approx(amp / np.sqrt(2.0), abs=0.2)
    assert row["stv_ms"] > 0.0


def test_partially_invalid_window_rule_80_percent() -> None:
    fs = 4.0
    # Two 1-minute windows:
    # Minute 1: oscillations +-1 bpm (LTV = 2 bpm), with 10% poor-quality NaN -> INCLUDED (>=80%)
    # Minute 2: oscillations +-10 bpm (LTV = 20 bpm), with 50% poor-quality NaN -> EXCLUDED (<80%)
    samples_per_min = int(60 * fs)
    t1 = np.arange(samples_per_min, dtype="float64") / fs
    m1 = 140.0 + 1.0 * np.sin(2.0 * np.pi * t1 / 10.0)
    m2 = 140.0 + 10.0 * np.sin(2.0 * np.pi * t1 / 10.0)

    # Mark 24 samples (10%) invalid in minute 1? Wait: <=15s would be interpolated by preprocessing,
    # so make a single 16s gap? Wait: 16s > 10% (6s)! Instead inject NaNs directly into fhr_clean
    # or use max_short_gap_seconds=0 when creating test processed_df to test feature window filtering.
    fhr = np.concatenate([m1, m2])
    raw_df = pd.DataFrame(
        {
            "time_sec": np.arange(len(fhr), dtype="float64") / fs,
            "fhr": fhr,
            "uc": np.zeros(len(fhr)),
        }
    )
    processed, _ = preprocess_recording(raw_df, fs_hz=fs, max_short_gap_seconds=0.0)
    # Minute 1: make first 10% (24 samples) invalid -> 90% valid
    processed.loc[:23, "fhr_clean"] = np.nan
    processed.loc[:23, "is_poor_quality"] = True
    # Minute 2: make first 50% (120 samples) invalid -> 50% valid
    processed.loc[samples_per_min : samples_per_min + 119, "fhr_clean"] = np.nan
    processed.loc[samples_per_min : samples_per_min + 119, "is_poor_quality"] = True

    meta = {"record_id": "win_test", "fs_hz": fs, "clinical": {}}
    row, _ = extract_recording_features(processed, meta, min_valid_fraction=0.80)

    # Only Minute 1 (LTV ≈ 2.0 bpm) should contribute
    assert row["ltv_figo_1min_bpm"] == pytest.approx(2.0, abs=0.15)


def test_configurable_last_n_minutes_window() -> None:
    fs = 4.0
    fhr = np.full(int(10 * 60 * fs), 140.0)
    # Deceleration at minute 2 (t=120..150s) -> outside last 5 minutes (t=300..600s)
    fhr[int(120 * fs) : int(150 * fs)] = 115.0
    # Acceleration at minute 7 (t=420..445s) -> inside last 5 minutes
    fhr[int(420 * fs) : int(445 * fs)] = 160.0

    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    row, events = extract_recording_features(processed, meta, window_minutes=5.0)

    assert row["analyzed_duration_min"] == pytest.approx(5.0, abs=0.05)
    assert row["n_decelerations"] == 0
    assert row["n_accelerations"] == 1
    assert len(events) == 1
    assert events.iloc[0]["event_type"] == "acceleration"
