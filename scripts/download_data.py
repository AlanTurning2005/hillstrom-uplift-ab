"""Download the raw Hillstrom dataset into data/raw/hillstrom.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import urllib.request

import pandas as pd

from uplift_ab.config import DATA_RAW, HILLSTROM_CSV, HILLSTROM_URL
from uplift_ab.data import EXPECTED_COLUMNS, file_sha256, load_hillstrom


def _download_from_url(url: str, dest: Path) -> None:
    """Download CSV directly from the original MineThatData URL."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (uplift-ab data downloader)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if not data:
        raise ValueError("Downloaded empty response from URL.")
    dest.write_bytes(data)
    # Validate schema immediately after download
    load_hillstrom(dest)


def _download_from_sklift(dest: Path) -> None:
    """Fallback downloader using scikit-uplift fetch_hillstrom."""
    from sklift.datasets import fetch_hillstrom

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        bunch_visit = fetch_hillstrom(
            target_col="visit", data_home=tmp_dir, return_X_y_t=False
        )
        bunch_conv = fetch_hillstrom(
            target_col="conversion", data_home=tmp_dir, return_X_y_t=False
        )
        bunch_spend = fetch_hillstrom(
            target_col="spend", data_home=tmp_dir, return_X_y_t=False
        )

    df = bunch_visit.data.copy()
    df["segment"] = bunch_visit.treatment.values
    df["visit"] = bunch_visit.target.values
    df["conversion"] = bunch_conv.target.values
    df["spend"] = bunch_spend.target.values
    df = df[EXPECTED_COLUMNS]
    df.to_csv(dest, index=False)
    load_hillstrom(dest)


def download_hillstrom(force: bool = False) -> tuple[str, int, str]:
    """Ensure Hillstrom CSV exists locally and return (source, n_rows, sha256)."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    if HILLSTROM_CSV.exists() and not force:
        df = load_hillstrom(HILLSTROM_CSV)
        sha = file_sha256(HILLSTROM_CSV)
        return f"cached ({HILLSTROM_CSV})", len(df), sha

    source = HILLSTROM_URL
    try:
        _download_from_url(HILLSTROM_URL, HILLSTROM_CSV)
    except Exception as url_exc:  # noqa: BLE001
        print(f"Primary URL download failed: {type(url_exc).__name__}: {url_exc}")
        print("Falling back to sklift.datasets.fetch_hillstrom...")
        try:
            _download_from_sklift(HILLSTROM_CSV)
            source = "sklift.datasets.fetch_hillstrom"
        except Exception as sk_exc:  # noqa: BLE001
            if HILLSTROM_CSV.exists():
                HILLSTROM_CSV.unlink(missing_ok=True)
            raise RuntimeError(
                f"Both primary URL ({url_exc}) and sklift fallback ({sk_exc}) failed."
            ) from sk_exc

    df = load_hillstrom(HILLSTROM_CSV)
    sha = file_sha256(HILLSTROM_CSV)
    return source, len(df), sha


def main() -> int:
    """CLI entrypoint for downloading the Hillstrom dataset."""
    parser = argparse.ArgumentParser(description="Download Hillstrom dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if data/raw/hillstrom.csv already exists.",
    )
    args = parser.parse_args()

    source, n_rows, sha = download_hillstrom(force=args.force)
    print(f"Source:  {source}")
    print(f"Path:    {HILLSTROM_CSV}")
    print(f"Rows:    {n_rows}")
    print(f"SHA-256: {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
