"""Download a small subset of the CTU-UHB CTG database from PhysioNet.

Usage:
    python -m src.download_data --limit 20
"""

import argparse
from pathlib import Path
import urllib.request

from src.config import DEFAULT_DOWNLOAD_LIMIT, PHYSIONET_BASE_URL, RAW_DATA_DIR


def fetch_record_list(base_url: str = PHYSIONET_BASE_URL) -> list[str]:
    """Fetch the official list of record IDs from PhysioNet's RECORDS file."""
    records_url = f"{base_url}/RECORDS"
    with urllib.request.urlopen(records_url, timeout=30) as response:
        text = response.read().decode("utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def download_file_if_missing(url: str, destination: Path) -> bool:
    """Download a single file to destination unless it already exists.

    Returns True if a download occurred, False if skipped.
    """
    if destination.exists() and destination.stat().st_size > 0:
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, destination)
    return True


def download_subset(
    limit: int = DEFAULT_DOWNLOAD_LIMIT,
    output_dir: Path = RAW_DATA_DIR,
    base_url: str = PHYSIONET_BASE_URL,
) -> list[str]:
    """Download `.hea` and `.dat` files for the first `limit` CTU-UHB records."""
    all_records = fetch_record_list(base_url=base_url)
    selected = all_records[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded_count = 0
    for record_id in selected:
        for ext in ("hea", "dat"):
            filename = f"{record_id}.{ext}"
            url = f"{base_url}/{filename}"
            dest = output_dir / filename
            if download_file_if_missing(url, dest):
                downloaded_count += 1

    print(
        f"Prepared {len(selected)} records in {output_dir} "
        f"({downloaded_count} new files downloaded)."
    )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a subset of CTU-UHB WFDB recordings into data/raw/."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_DOWNLOAD_LIMIT,
        help=f"Number of recordings to download (default: {DEFAULT_DOWNLOAD_LIMIT}).",
    )
    args = parser.parse_args()
    download_subset(limit=args.limit)


if __name__ == "__main__":
    main()
