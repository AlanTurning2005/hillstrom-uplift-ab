"""Data loading and integrity utilities for the Hillstrom dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from uplift_ab.config import HILLSTROM_CSV

EXPECTED_COLUMNS: list[str] = [
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
    "segment",
    "visit",
    "conversion",
    "spend",
]

ARMS: tuple[str, str, str] = ("Mens E-Mail", "Womens E-Mail", "No E-Mail")

_INT8_COLUMNS: tuple[str, ...] = ("recency", "visit", "conversion", "mens", "womens", "newbie")
_FLOAT64_COLUMNS: tuple[str, ...] = ("spend", "history")
_CATEGORY_COLUMNS: tuple[str, ...] = (
    "history_segment",
    "zip_code",
    "channel",
    "segment",
)


def load_hillstrom(path: Path | None = None) -> pd.DataFrame:
    """Read raw Hillstrom CSV, validate schema, and enforce column dtypes.

    Args:
        path: Optional path to the Hillstrom CSV file. Defaults to ``HILLSTROM_CSV``.

    Returns:
        DataFrame with columns ordered as ``EXPECTED_COLUMNS`` and enforced dtypes:
        ``recency``, ``visit``, ``conversion``, ``mens``, ``womens``, ``newbie`` as ``int8``;
        ``spend``, ``history`` as ``float64``; remaining columns as ``category``.
        No rows are filtered or dropped.

    Raises:
        FileNotFoundError: If the target CSV file does not exist.
        ValueError: If required columns are missing or unexpected columns are present.
    """
    target_path = HILLSTROM_CSV if path is None else Path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"Hillstrom CSV not found at: {target_path}")

    df = pd.read_csv(target_path)

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {target_path}: {missing}")

    extra = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    if extra:
        raise ValueError(f"Unexpected columns in {target_path}: {extra}")

    df = df[EXPECTED_COLUMNS].copy()

    for col in _INT8_COLUMNS:
        df[col] = df[col].astype("int8")
    for col in _FLOAT64_COLUMNS:
        df[col] = df[col].astype("float64")
    for col in _CATEGORY_COLUMNS:
        df[col] = df[col].astype("category")

    return df


def file_sha256(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file.

    Args:
        path: Path to the file to hash.

    Returns:
        Lowercase hexadecimal SHA-256 string.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    target_path = Path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {target_path}")

    digest = hashlib.sha256()
    with target_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
