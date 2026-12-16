"""Configuration paths and physiological preprocessing thresholds for Phase 3A.

All thresholds are centralized here so they are transparent, documented,
and easy to adjust during experimentation.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project & Data Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REAL_TEST_DIR = DATA_DIR / "real_test"

# ---------------------------------------------------------------------------
# PhysioNet CTU-UHB Database Settings
# ---------------------------------------------------------------------------
PHYSIONET_DB_NAME = "ctu-uhb-ctgdb"
PHYSIONET_BASE_URL = "https://physionet.org/files/ctu-uhb-ctgdb/1.0.0"
DEFAULT_DOWNLOAD_LIMIT = 20
DEFAULT_SAMPLING_RATE_HZ = 4.0  # CTU-UHB records both FHR and UC at 4 Hz

# ---------------------------------------------------------------------------
# Preprocessing Thresholds (FHR Quality & Gap Handling)
# ---------------------------------------------------------------------------
# Physiological FHR bounds (beats per minute).
# Probe dropouts in CTU-UHB appear as 0 bpm; extreme spikes above 210 bpm
# or drops below 50 bpm are treated as non-physiological artifacts.
FHR_MIN_BPM = 50.0
FHR_MAX_BPM = 210.0

# Gaps strictly at or below this duration (in seconds) are short enough to
# bridge with linear interpolation (e.g., 15s = 60 samples at 4 Hz).
# Longer gaps are left as NaN and flagged as poor-quality segments so we do
# not invent physiological trends across extended signal loss.
MAX_SHORT_GAP_SECONDS = 15.0

# Recording-level quality flag threshold: if more than this percentage of
# samples remain invalid / un-interpolated (or marked invalid originally),
# the recording receives a poor-quality warning flag.
POOR_QUALITY_RECORDING_THRESHOLD_PCT = 20.0

# ---------------------------------------------------------------------------
# Feature Extraction Settings (Phase 3B)
# ---------------------------------------------------------------------------
FEATURES_OUTPUT_PATH = PROCESSED_DATA_DIR / "features.csv"
EVENTS_OUTPUT_PATH = PROCESSED_DATA_DIR / "events.csv"

# Analysis window measured backward from the end of the recording (in minutes).
# Default 60.0 minutes (last hour before recording end / delivery).
# Set to None to analyze the entire available recording.
ANALYSIS_WINDOW_MINUTES: float | None = 60.0

# Baseline estimation (adapted from Mantel et al., 1990 & FIGO 2015).
# Iterative trimming excludes samples deviating by more than +-15 bpm from
# the running baseline anchor so accelerations/decelerations do not skew it.
# Two-pass local baseline masks preliminary events +/- 10 s margin and falls
# back to the last valid / global baseline when a 10-min window is < 10% valid.
BASELINE_TRIM_BAND_BPM = 15.0
BASELINE_TRIM_ITERATIONS = 3
BASELINE_SMOOTH_WINDOW_MIN = 10.0
BASELINE_SMOOTH_WINDOW_SENSITIVITY_MIN = 15.0  # sensitivity option only
BASELINE_EVENT_MASK_MARGIN_SEC = 10.0
BASELINE_WINDOW_MIN_VALID_FRAC = 0.10
BASELINE_MAX_MASKED_FRACTION = 0.50
BASELINE_MAX_PASS_SHIFT_BPM = 15.0

# Partially invalid window rule: a window is included in STV, LTV, or
# window-based variability only if at least 80% of its samples are valid
# (non-NaN and outside excluded events).
MIN_VALID_WINDOW_FRACTION = 0.80
VARIABILITY_EXCLUDE_EVENTS = True

# Short-term variability (Dawes-Redman 60s window = 16 epochs of 3.75 s).
STV_WINDOW_SEC = 60.0
STV_EPOCH_COUNT = 16

# Long-term variability (FIGO / SisPorto 1-minute peak-to-peak bandwidth in bpm).
LTV_WINDOW_SEC = 60.0

# Window-based variability (sliding 30s window, 15s step).
VAR_SLIDING_WINDOW_SEC = 30.0
VAR_SLIDING_STEP_SEC = 15.0

# Event detection thresholds (FIGO 2015).
# Entry threshold defines where an excursion leaves/returns to baseline.
EVENT_ENTRY_THRESHOLD_BPM = 5.0
ACCEL_MIN_AMPLITUDE_BPM = 15.0
ACCEL_MIN_DURATION_SEC = 15.0
ACCEL_MAX_DURATION_SEC = 600.0

# Deceleration depth threshold: default 15.0 bpm (FIGO/ACOG/NICHD standard).
# A 10.0 bpm sensitivity option is provided because 15 bpm can miss shallow
# late decelerations when baseline variability is reduced.
DECEL_MIN_DEPTH_BPM = 15.0
DECEL_SENSITIVITY_DEPTH_BPM = 10.0
DECEL_MIN_DURATION_SEC = 15.0
DECEL_MAX_DURATION_SEC = 600.0

# Event post-processing & artifact safeguards (Phase 3B review):
# - Merge same-type excursions separated by <= 5.0 s (10.0 s sensitivity option),
#   never merging across a poor-quality gap or across the opposite side of
#   local_baseline beyond EVENT_MERGE_CROSS_TOLERANCE_BPM (default 0.0;
#   2.0 to 3.0 bpm documented as a sensitivity option).
# - Reject candidate events with >= 50% linearly interpolated samples.
# - Exclude events trapped between poor-quality gaps on BOTH sides (within 2.0 s);
#   keep one-sided gap-adjacent events and flag them in events.csv.
EVENT_MERGE_GAP_SEC = 5.0
EVENT_MERGE_GAP_SENSITIVITY_SEC = 10.0
EVENT_MERGE_CROSS_TOLERANCE_BPM = 0.0
EVENT_MERGE_CROSS_TOLERANCE_SENSITIVITY_BPM = (2.0, 3.0)
EVENT_MAX_INTERPOLATED_FRACTION = 0.50
EVENT_POOR_GAP_BUFFER_SEC = 2.0
