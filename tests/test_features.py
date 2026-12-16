"""Unit tests for Phase 3B feature extraction using synthetic signals."""

import numpy as np
import pandas as pd
import pytest

from src.config import RAW_DATA_DIR
from src.data_loader import list_available_records
from src.features import (
    compute_two_pass_baseline_and_events,
    extract_features_dataset,
    extract_recording_features,
)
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


def test_split_dip_with_brief_jitter_spike_merges_into_one_event() -> None:
    fs = 4.0
    fhr = np.full(int(8 * 60 * fs), 140.0)
    # Single 43-second deceleration (t=120..163s) broken by a 3-second jitter spike at t=140..143s
    fhr[int(120 * fs) : int(140 * fs)] = 115.0
    fhr[int(140 * fs) : int(143 * fs)] = 138.0  # within 5 bpm of baseline for 3s <= 5s
    fhr[int(143 * fs) : int(163 * fs)] = 115.0

    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    row, events = extract_recording_features(processed, meta, merge_gap_sec=5.0)

    assert row["n_decelerations"] == 1
    assert len(events) == 1
    assert events.iloc[0]["start_sec"] == pytest.approx(120.0, abs=1e-3)
    assert events.iloc[0]["end_sec"] == pytest.approx(163.0, abs=1e-3)
    assert events.iloc[0]["duration_sec"] == pytest.approx(43.0, abs=1e-3)


def test_interpolation_dominated_dip_is_rejected() -> None:
    fs = 4.0
    fhr = np.full(int(8 * 60 * fs), 140.0)
    # 20-second dip (t=120..140s), with 12s (60% >= 50%) marked as linear interpolation
    fhr[int(120 * fs) : int(140 * fs)] = 115.0
    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    processed.loc[int(124 * fs) : int(136 * fs) - 1, "is_interpolated"] = True

    row, events = extract_recording_features(processed, meta, max_interpolated_fraction=0.50)

    assert row["n_decelerations"] == 0
    assert events.empty


def test_island_between_two_poor_quality_gaps_is_excluded() -> None:
    fs = 4.0
    fhr = np.full(int(8 * 60 * fs), 140.0)
    # Poor-quality gap before (t=100..120s) and after (t=141..161s), trapping a 20s dip at t=120.5..140.5s
    fhr[int(100 * fs) : int(120 * fs)] = 0.0
    fhr[int(120.5 * fs) : int(140.5 * fs)] = 115.0
    fhr[int(141 * fs) : int(161 * fs)] = 0.0

    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    row, events = extract_recording_features(processed, meta, poor_gap_buffer_sec=2.0)

    assert row["n_decelerations"] == 0
    assert events.empty


def test_one_sided_gap_event_is_kept_and_flagged() -> None:
    fs = 4.0
    fhr = np.full(int(8 * 60 * fs), 140.0)
    # Dip at t=120..145s touching a poor-quality gap ONLY on the right side (t=145.5..170s)
    fhr[int(120 * fs) : int(145 * fs)] = 115.0
    fhr[int(145.5 * fs) : int(170 * fs)] = 0.0

    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    row, events = extract_recording_features(processed, meta, poor_gap_buffer_sec=2.0)

    assert row["n_decelerations"] == 1
    assert len(events) == 1
    assert bool(events.iloc[0]["touches_poor_quality_gap"]) is True
    assert events.iloc[0]["interpolated_fraction"] == pytest.approx(0.0, abs=1e-6)


def test_dip_chain_with_brief_recovery_above_baseline_gives_two_events() -> None:
    fs = 4.0
    fhr = np.full(int(8 * 60 * fs), 140.0)
    # Two 20-second dips (115 bpm) separated by a 3-second recovery ABOVE baseline (144 bpm)
    # Since 144 > 140 + cross_tolerance_bpm (0.0), they must NOT merge into one event.
    fhr[int(120 * fs) : int(140 * fs)] = 115.0
    fhr[int(140 * fs) : int(143 * fs)] = 144.0
    fhr[int(143 * fs) : int(163 * fs)] = 115.0

    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    row, events = extract_recording_features(
        processed, meta, merge_gap_sec=5.0, cross_tolerance_bpm=0.0
    )

    assert row["n_decelerations"] == 2
    assert len(events) == 2
    assert events.iloc[0]["end_sec"] == pytest.approx(140.0, abs=1e-3)
    assert events.iloc[1]["start_sec"] == pytest.approx(143.0, abs=1e-3)


def test_clustered_decelerations_with_shoulders_do_not_drag_local_baseline_down() -> None:
    fs = 4.0
    # 20-minute recording with 150 bpm resting baseline
    fhr = np.full(int(20 * 60 * fs), 150.0)
    # Insert 4 clustered decelerations inside minutes 10..15 with 140 bpm shoulders (within +-15 bpm trim!)
    # Without two-pass event + margin masking, these shoulders would drag the 10-min rolling baseline down.
    for start_s in (600, 675, 750, 825):
        fhr[int(start_s * fs) : int((start_s + 10) * fs)] = 140.0       # entry shoulder
        fhr[int((start_s + 10) * fs) : int((start_s + 35) * fs)] = 115.0  # core dip
        fhr[int((start_s + 35) * fs) : int((start_s + 45) * fs)] = 140.0  # recovery shoulder

    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    baseline_2, local_baseline_2, _, decel_df, _, flag = compute_two_pass_baseline_and_events(
        processed, fs_hz=fs, record_id="cluster_test"
    )

    assert baseline_2 == pytest.approx(150.0, abs=0.5)
    assert np.max(np.abs(local_baseline_2.to_numpy() - 150.0)) <= 1.0
    assert len(decel_df) == 4
    assert flag == "ok"


@pytest.mark.skipif(
    len(list_available_records(RAW_DATA_DIR)) == 0,
    reason="No CTU-UHB recordings present in data/raw/",
)
def test_no_accel_decel_overlap_on_real_recordings() -> None:
    _, events_df = extract_features_dataset(raw_dir=RAW_DATA_DIR, save=False)
    for rec_id, grp in events_df.groupby("record_id"):
        accels = grp[grp["event_type"] == "acceleration"]
        decels = grp[grp["event_type"] == "deceleration"]
        for _, a in accels.iterrows():
            for _, d in decels.iterrows():
                overlap = min(a["end_sec"], d["end_sec"]) - max(a["start_sec"], d["start_sec"])
                assert overlap <= 0.0, (
                    f"Record {rec_id}: accel {a['start_sec']}-{a['end_sec']} overlaps "
                    f"decel {d['start_sec']}-{d['end_sec']} by {overlap}s"
                )


def test_low_shoulders_do_not_shift_anchored_pass2_baseline() -> None:
    fs = 4.0
    # 12-minute (720 s) trace:
    # - 440 s at 155 bpm (resting baseline)
    # - 180 s of 136 bpm recovery shoulders broken into 12s segments (below 15s event duration)
    #   separated by 10s intervals of 155 bpm -> unmasked low-shoulder cluster (-19 bpm from 155)
    # - 100 s deceleration (115 bpm) -> masked in Pass 2 (+20 s margin = 120 s = 16.7% <= 50%)
    # Anchoring Pass 2 +/-15 bpm trim to Pass 1 (155 bpm) keeps the 136 bpm shoulders out.
    fhr = np.full(int(720 * fs), 155.0)
    for start_s in range(40, 260, 22):
        fhr[int(start_s * fs) : int((start_s + 12) * fs)] = 136.0
    fhr[int(450 * fs) : int(550 * fs)] = 115.0

    processed, meta = _make_preprocessed(fhr, fs_hz=fs)
    row, _ = extract_recording_features(processed, meta)

    assert row["baseline_fhr_bpm"] == pytest.approx(155.0, abs=1.0)
    assert row["baseline_flag"] == "ok"


def test_baseline_flag_heavily_masked_and_shift_limited() -> None:
    fs = 4.0
    # 1) Constant trace -> baseline_flag == "ok"
    fhr_ok = np.full(int(6 * 60 * fs), 140.0)
    proc_ok, meta_ok = _make_preprocessed(fhr_ok, fs_hz=fs)
    row_ok, _ = extract_recording_features(proc_ok, meta_ok)
    assert row_ok["baseline_flag"] == "ok"

    # 2) Heavily masked (> 50% of valid samples masked by preliminary events + margin)
    fhr_heavy = np.full(int(6 * 60 * fs), 140.0)
    for s in (20, 110, 200, 290):
        fhr_heavy[int(s * fs) : int((s + 40) * fs)] = 110.0  # 4 * (40s + 20s margin) = 240s / 360s = 66.7%
    proc_heavy, meta_heavy = _make_preprocessed(fhr_heavy, fs_hz=fs)
    row_heavy, _ = extract_recording_features(proc_heavy, meta_heavy, max_masked_fraction=0.50)
    assert row_heavy["baseline_flag"] == "heavily_masked"
    assert row_heavy["baseline_fhr_bpm"] == pytest.approx(140.0, abs=0.5)

    # 3) Shift limited: 162 bpm block is within Pass 1 global +-15 bpm trim (pulling baseline_1 up),
    #    yet > +15 bpm above local_baseline_1 (so detected as an accel and masked in Pass 2).
    #    Masking it drops baseline_2 by > max_pass_shift_bpm=1.0 -> falls back to Pass 1.
    fhr_shift = np.full(int(10 * 60 * fs), 142.0)
    fhr_shift[int(0 * fs) : int(240 * fs)] = 152.0   # raises Pass 1 global baseline ~148 bpm
    fhr_shift[int(360 * fs) : int(480 * fs)] = 162.0  # inside 148+-15, but +20 bpm above 142 local -> masked in Pass 2
    proc_shift, meta_shift = _make_preprocessed(fhr_shift, fs_hz=fs)
    row_shift, _ = extract_recording_features(
        proc_shift, meta_shift, max_masked_fraction=0.50, max_pass_shift_bpm=1.0
    )
    assert row_shift["baseline_flag"] == "pass2_shift_limited"

