"""Shared pytest fixtures for uplift_ab tests."""

from __future__ import annotations

import pandas as pd
import pytest

from uplift_ab.config import HILLSTROM_CSV
from uplift_ab.data import load_hillstrom


@pytest.fixture(scope="session")
def hillstrom_df() -> pd.DataFrame:
    """Load the raw Hillstrom DataFrame, skipping if not yet downloaded."""
    if not HILLSTROM_CSV.exists():
        pytest.skip(f"Hillstrom CSV not found at {HILLSTROM_CSV}; run download_data.py first.")
    return load_hillstrom(HILLSTROM_CSV)
