"""Unit tests for Phase 3A FHR gap handling and signal quality metrics."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    find_gap_runs,
    mark_invalid_fhr,
    preprocess_recording,
)


def _make_synthetic_df(fhr_values: list[float], fs_hz: float = 4.0) -> pd.DataFrame:
    """Helper to build a synthetic CTG DataFrame at `fs_hz`."""
    n = len(fhr_values)
    return pd.DataFrame(
        {
            "time_sec": np.arange(n, dtype="float64") / fs_hz,
            "fhr": np.array(fhr_values, dtype="float64"),
            "uc": np.zeros(n, dtype="float64"),
        }
    )


def test_mark_invalid_fhr_flags_zeros_out_of_range_and_nans() -> None:
    s = pd.Series([140.0, 0.0, 35.0, 230.0, np.nan, 150.0])
    cleaned, is_invalid = mark_invalid_fhr(s, fhr_min_bpm=50.0, fhr_max_bpm=210.0)

    assert list(is_invalid) == [False, True, True, True, True, False]
    assert cleaned.iloc[0] == 140.0
    assert cleaned.iloc[5] == 150.0
    assert cleaned.iloc[1:5].isna().all()


def test_find_gap_runs_detects_contiguous_segments() -> None:
    mask = np.array([False, True, True, False, True, False])
    assert find_gap_runs(mask) == [(1, 3), (4, 5)]


def test_short_gap_is_linearly_interpolated_and_not_poor_quality() -> None:
    # At 4 Hz, max_short_gap_seconds=1.0 allows up to 4 missing samples.
    # Gap of 3 zeros between 120.0 and 160.0 -> should interpolate to 130, 140, 150.
    fhr = [120.0, 0.0, 0.0, 0.0, 160.0, 160.0]
    df = _make_synthetic_df(fhr, fs_hz=4.0)

    processed, summary = preprocess_recording(
        df, fs_hz=4.0, max_short_gap_seconds=1.0, poor_threshold_pct=20.0
    )

    assert np.allclose(processed["fhr_clean"].iloc[1:4], [130.0, 140.0, 150.0])
    assert list(processed["is_interpolated"]) == [False, True, True, True, False, False]
    assert not processed["is_poor_quality"].any()
    assert summary["originally_invalid_pct"] == 50.0
    assert summary["interpolated_pct"] == 50.0
    assert summary["poor_quality_pct"] == 0.0
    assert summary["n_long_gaps"] == 0
    assert summary["is_poor_quality_recording"] is False


def test_long_gap_is_not_interpolated_and_flagged_poor_quality() -> None:
    # At 4 Hz, max_short_gap_seconds=0.5 allows at most 2 samples.
    # A 4-sample dropout must remain NaN and be flagged as poor quality.
    fhr = [130.0, 132.0, 0.0, 0.0, 0.0, 0.0, 134.0, 136.0]
    df = _make_synthetic_df(fhr, fs_hz=4.0)

    processed, summary = preprocess_recording(
        df, fs_hz=4.0, max_short_gap_seconds=0.5, poor_threshold_pct=20.0
    )

    assert processed["fhr_clean"].iloc[2:6].isna().all()
    assert not processed["is_interpolated"].any()
    assert list(processed["is_poor_quality"]) == [
        False, False, True, True, True, True, False, False
    ]
    assert summary["poor_quality_pct"] == 50.0
    assert summary["good_quality_pct"] == 50.0
    assert summary["n_long_gaps"] == 1
    assert summary["is_poor_quality_recording"] is True


def test_edge_gaps_are_not_extrapolated_and_flagged_poor_quality() -> None:
    # Leading and trailing zeros have only one valid neighbor -> cannot interpolate.
    fhr = [0.0, 140.0, 142.0, 0.0]
    df = _make_synthetic_df(fhr, fs_hz=4.0)

    processed, summary = preprocess_recording(
        df, fs_hz=4.0, max_short_gap_seconds=5.0, poor_threshold_pct=20.0
    )

    assert pd.isna(processed["fhr_clean"].iloc[0])
    assert pd.isna(processed["fhr_clean"].iloc[3])
    assert list(processed["is_poor_quality"]) == [True, False, False, True]
    assert summary["n_long_gaps"] == 2
    assert summary["poor_quality_pct"] == 50.0


def test_invalid_sampling_rate_raises_value_error() -> None:
    df = _make_synthetic_df([140.0, 140.0], fs_hz=4.0)
    with pytest.raises(ValueError):
        preprocess_recording(df, fs_hz=0.0)
