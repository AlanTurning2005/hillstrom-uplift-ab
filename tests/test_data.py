"""Tests for Hillstrom dataset loading, schema, and data integrity."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from uplift_ab.data import ARMS, EXPECTED_COLUMNS, file_sha256, load_hillstrom


def test_file_sha256(tmp_path: Path) -> None:
    """Verify SHA-256 helper against the NIST FIPS 180-4 test vector for b'abc'."""
    sample = tmp_path / "sample.txt"
    sample.write_bytes(b"abc")
    assert (
        file_sha256(sample)
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_load_hillstrom_missing_columns_raises(tmp_path: Path) -> None:
    """Verify load_hillstrom raises a clear ValueError when columns are missing."""
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"recency": [1], "visit": [0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_hillstrom(bad_csv)


def test_hillstrom_columns_and_arms(hillstrom_df: pd.DataFrame) -> None:
    """Check exact 12 expected columns and valid treatment arms."""
    assert list(hillstrom_df.columns) == EXPECTED_COLUMNS
    assert len(hillstrom_df.columns) == 12
    assert set(hillstrom_df["segment"].unique()) == set(ARMS)


def test_hillstrom_outcomes_and_spend_consistency(hillstrom_df: pd.DataFrame) -> None:
    """Check binary outcomes in {0, 1}, non-negative spend, and zero spend when no conversion."""
    assert set(hillstrom_df["visit"].unique()).issubset({0, 1})
    assert set(hillstrom_df["conversion"].unique()).issubset({0, 1})
    assert (hillstrom_df["spend"] >= 0).all()

    violations = hillstrom_df[(hillstrom_df["conversion"] == 0) & (hillstrom_df["spend"] != 0)]
    if len(violations) > 0:
        print(f"Rows with conversion==0 and spend!=0: {len(violations)}")
    assert len(violations) == 0


def test_hillstrom_recency_int_and_range(hillstrom_df: pd.DataFrame) -> None:
    """Verify recency has an integer dtype and all values lie within [1, 12]."""
    assert pd.api.types.is_integer_dtype(hillstrom_df["recency"])
    assert hillstrom_df["recency"].dtype == "int8"
    assert hillstrom_df["recency"].between(1, 12).all()
