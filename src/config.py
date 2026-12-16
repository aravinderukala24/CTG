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
