"""Unit tests for stratified splitting, test-set lock guard, pair filtering, and features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uplift_ab.config import SEED
from uplift_ab.features import FEATURES, make_X
from uplift_ab.split import SPLITS, load_split_frame, make_split, pair_frame


def test_make_split_counts_uniqueness_and_stratification(hillstrom_df: pd.DataFrame) -> None:
    """Verify 64k coverage, 60/20/20 proportions, and segment balance across splits."""
    split_df = make_split(hillstrom_df, seed=SEED)

    assert list(split_df.columns) == ["row_id", "segment", "split"]
    assert len(split_df) == 64_000
    assert np.array_equal(split_df["row_id"].to_numpy(), np.arange(64_000))
    assert set(split_df["split"].unique()) == set(SPLITS)

    expected_props = {"train": 0.6, "valid": 0.2, "test": 0.2}
    actual_props = split_df["split"].value_counts(normalize=True).to_dict()
    for split_name, target_prop in expected_props.items():
        assert abs(actual_props[split_name] - target_prop) <= 0.005

    overall_seg_props = hillstrom_df["segment"].astype(str).value_counts(normalize=True).to_dict()
    for split_name in SPLITS:
        sub = split_df.loc[split_df["split"] == split_name]
        sub_seg_props = sub["segment"].astype(str).value_counts(normalize=True).to_dict()
        for seg_name, overall_prop in overall_seg_props.items():
            assert abs(sub_seg_props[seg_name] - overall_prop) <= 0.005


def test_make_split_reproducible(hillstrom_df: pd.DataFrame) -> None:
    """Verify same seed yields identical split and different seed yields different split."""
    s1 = make_split(hillstrom_df, seed=SEED)
    s2 = make_split(hillstrom_df, seed=SEED)
    s3 = make_split(hillstrom_df, seed=SEED + 1)

    pd.testing.assert_frame_equal(s1, s2)
    assert not s1["split"].equals(s3["split"])


def test_load_split_frame_locks_test_unless_allowed(
    hillstrom_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify PermissionError on test without allow_test=True and successful unlock with it."""
    with pytest.raises(PermissionError, match="locked until T-007"):
        load_split_frame("test")

    split_df = make_split(hillstrom_df, seed=SEED)
    tmp_split_csv = tmp_path / "split.csv"
    split_df.to_csv(tmp_split_csv, index=False)

    with pytest.raises(PermissionError, match="locked until T-007"):
        load_split_frame("test", split_path=tmp_split_csv)

    train_df = load_split_frame("train", split_path=tmp_split_csv)
    valid_df = load_split_frame("valid", split_path=tmp_split_csv)
    test_df = load_split_frame("test", allow_test=True, split_path=tmp_split_csv)

    assert len(train_df) + len(valid_df) + len(test_df) == 64_000
    all_idx = np.concatenate(
        [train_df.index.to_numpy(), valid_df.index.to_numpy(), test_df.index.to_numpy()]
    )
    assert np.array_equal(np.sort(all_idx), np.arange(64_000))


def test_pair_frame_and_make_X(hillstrom_df: pd.DataFrame) -> None:
    """Verify two-arm filtering, binary treatment mapping, and feature matrix dtypes."""
    pair_df = pair_frame(hillstrom_df.iloc[:600], treated_arm="Womens E-Mail")
    assert set(pair_df["segment"].astype(str).unique()) == {"Womens E-Mail", "No E-Mail"}
    assert set(pair_df["treatment"].unique()) == {0, 1}
    assert np.array_equal(
        pair_df["treatment"].to_numpy(),
        (pair_df["segment"].astype(str) == "Womens E-Mail").astype(np.int8).to_numpy(),
    )

    X = make_X(pair_df)
    assert list(X.columns) == FEATURES
    assert "history_segment" not in X.columns
    assert isinstance(X["zip_code"].dtype, pd.CategoricalDtype)
    assert isinstance(X["channel"].dtype, pd.CategoricalDtype)
