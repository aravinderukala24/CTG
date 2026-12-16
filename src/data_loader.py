"""WFDB data loader for the CTU-UHB Intrapartum Cardiotocography Database.

Provides two clear entry points:
1. `load_recording`: loads a single recording's time-series (time, FHR, UC) and metadata.
2. `load_outcome_table`: loads documented clinical & outcome fields from `.hea` headers.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import wfdb

from src.config import RAW_DATA_DIR


def list_available_records(raw_dir: Path = RAW_DATA_DIR) -> list[str]:
    """Return sorted record IDs that have both `.hea` and `.dat` files in `raw_dir`."""
    if not raw_dir.exists():
        return []

    hea_ids = {p.stem for p in raw_dir.glob("*.hea")}
    dat_ids = {p.stem for p in raw_dir.glob("*.dat")}
    return sorted(hea_ids & dat_ids)


def _coerce_header_value(raw_value: str) -> Any:
    """Convert numeric header comment strings into int or float when possible."""
    if raw_value == "" or raw_value.lower() in {"na", "nan", "none"}:
        return None
    try:
        if "." in raw_value:
            return float(raw_value)
        return int(raw_value)
    except ValueError:
        return raw_value


def parse_header_comments(comments: list[str] | None) -> dict[str, Any]:
    """Parse CTU-UHB `.hea` comment lines into a clean key-value dictionary.

    Section banners such as `-- Outcome measures` or `----- Additional...`
    are ignored; clinical fields are formatted in `.hea` files as:
        #<Field Name>   <Value>
    """
    parsed: dict[str, Any] = {}
    if not comments:
        return parsed

    for line in comments:
        stripped = line.strip()
        if not stripped or stripped.startswith("-"):
            continue

        # Fields and values are separated by multiple spaces or tabs.
        # Split on the last whitespace block when keys contain spaces (e.g. "NICU days").
        parts = stripped.rsplit(maxsplit=1)
        if len(parts) == 2:
            key, val = parts[0].strip(), parts[1].strip()
            parsed[key] = _coerce_header_value(val)
        else:
            parsed[stripped] = None

    return parsed


def load_recording(
    record_id: str,
    raw_dir: Path = RAW_DATA_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one WFDB CTG recording into a DataFrame plus metadata dictionary.

    Returns:
        df: DataFrame with columns ['time_sec', 'fhr', 'uc'].
        metadata: Dictionary containing record_id, sampling rate (fs), units,
                  duration_sec, and parsed header clinical fields.
    """
    record_path = raw_dir / str(record_id)
    record = wfdb.rdrecord(str(record_path))

    signal_names = list(record.sig_name)
    if "FHR" not in signal_names or "UC" not in signal_names:
        raise ValueError(
            f"Record {record_id} missing expected FHR/UC channels. Found: {signal_names}"
        )

    fhr_idx = signal_names.index("FHR")
    uc_idx = signal_names.index("UC")

    fs = float(record.fs)
    n_samples = int(record.sig_len)
    time_sec = pd.Series(range(n_samples), dtype="float64") / fs

    df = pd.DataFrame(
        {
            "time_sec": time_sec,
            "fhr": record.p_signal[:, fhr_idx].astype("float64"),
            "uc": record.p_signal[:, uc_idx].astype("float64"),
        }
    )

    clinical = parse_header_comments(record.comments)
    metadata: dict[str, Any] = {
        "record_id": str(record_id),
        "fs_hz": fs,
        "n_samples": n_samples,
        "duration_sec": n_samples / fs if fs > 0 else 0.0,
        "sig_names": signal_names,
        "units": list(record.units) if record.units else [],
        "clinical": clinical,
    }
    return df, metadata


def load_outcome_table(
    raw_dir: Path = RAW_DATA_DIR,
    record_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Load documented clinical & outcome fields from `.hea` headers into a table.

    Note: In CTU-UHB, neonatology outcome fields (NICU days, Seizures, HIE,
    Intubation, Main diag., Other diag.) are marked '!NotReadyYet!' in the
    official header comments and should be treated with caution.
    """
    ids = record_ids if record_ids is not None else list_available_records(raw_dir)
    rows: list[dict[str, Any]] = []

    for rec_id in ids:
        header = wfdb.rdheader(str(raw_dir / str(rec_id)))
        clinical = parse_header_comments(header.comments)
        row = {
            "record_id": str(rec_id),
            "fs_hz": float(header.fs),
            "n_samples": int(header.sig_len),
            **clinical,
        }
        rows.append(row)

    return pd.DataFrame(rows)
