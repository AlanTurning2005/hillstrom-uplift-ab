"""Train/valid/test splitting, test-set lock guard, and arm-pair filtering."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from uplift_ab.config import DATA_PROCESSED, SEED
from uplift_ab.data import load_hillstrom

SPLITS: tuple[str, str, str] = ("train", "valid", "test")
SPLIT_CSV: Path = DATA_PROCESSED / "split.csv"


def _validate_seed(seed: int) -> int:
    """Validate that ``seed`` is a non-boolean integer."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {type(seed).__name__}.")
    return int(seed)


def _validate_sizes(sizes: tuple[float, float, float]) -> tuple[float, float, float]:
    """Validate train/valid/test proportions."""
    if len(sizes) != 3:
        raise ValueError(f"sizes must have length 3 (train, valid, test), got {len(sizes)}.")
    vals = tuple(float(s) for s in sizes)
    if any((not math.isfinite(s)) or s <= 0.0 for s in vals):
        raise ValueError(f"All split sizes must be finite and > 0, got {sizes}.")
    if not math.isclose(sum(vals), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Split sizes must sum to 1.0, got {sum(vals)} ({sizes}).")
    return vals  # type: ignore[return-value]


def make_split(
    df: pd.DataFrame,
    seed: int = SEED,
    sizes: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> pd.DataFrame:
    """Create a fixed, stratified train/valid/test split across all three arms.

    Why three sets (train / valid / test):
        - ``train`` fits model parameters.
        - ``valid`` compares models, chooses stopping iterations (early stopping), and selects
          targeting policies/thresholds.
        - ``test`` is held out and scored **exactly once** at the very end (T-007).
          Separating ``valid`` from ``test`` prevents winner's curse / selection optimism from
          leaking into the final evaluation.

    Why stratify by ``segment x visit``:
        Because ``visit`` is relatively rare (~10-18%), purely random splitting could introduce
        imbalance in arm sizes or visit rates across smaller splits (``valid`` and ``test``).
        Stratifying on the joint key ``segment x visit`` preserves both arm proportions and
        baseline visit rates in every split.

    Why split all three arms together:
        Per ``DECISIONS.md`` (D-007), both the pre-registered primary pair
        (``Womens E-Mail vs No E-Mail``) and the exploratory sensitivity pair
        (``Mens E-Mail vs No E-Mail``) share the exact same ``No E-Mail`` control customers
        within each split.

    Formula / algorithm (via ``sklearn.model_selection.train_test_split``):
        1. Let ``row_id = 0, 1, ..., n - 1`` be the zero-based row indices of the raw CSV.
        2. Define stratification stratum ``s_i = segment_i + "__" + str(visit_i)``.
        3. Two-step stratified holdout with ``random_state = seed``:
           - Step 1: split ``row_id`` into ``train`` (fraction ``sizes[0]``) vs ``temp``
             (fraction ``sizes[1] + sizes[2]``), stratified by ``s``.
           - Step 2: split ``temp`` into ``valid`` vs ``test`` with test fraction
             ``sizes[2] / (sizes[1] + sizes[2])``, stratified by ``s[temp]``.

    Variant:
        Uses a fixed two-step stratified holdout (60/20/20) rather than k-fold cross-validation
        or unstratified random splitting, matching ``docs/analysis_plan.md`` Section 4.

    Assumptions:
        Independent customer rows and at least two observations in every ``segment x visit``
        stratum in both splitting steps.

    Chosen parameters:
        ``sizes = (0.6, 0.2, 0.2)`` and ``seed = SEED = 42`` per ``docs/analysis_plan.md`` Section 4.

    References:
        - Hastie, Tibshirani & Friedman (2009), *The Elements of Statistical Learning*, Ch. 7.
        - ``docs/analysis_plan.md`` Section 4; ``DECISIONS.md`` D-007.

    Args:
        df: Raw Hillstrom DataFrame containing ``segment`` and ``visit`` columns.
        seed: Random seed passed to ``train_test_split``. Defaults to ``SEED`` (42).
        sizes: Proportions ``(train, valid, test)`` summing to 1.0. Defaults to ``(0.6, 0.2, 0.2)``.

    Returns:
        DataFrame with columns ``["row_id", "segment", "split"]`` ordered by ``row_id``
        (``0 .. len(df) - 1``).

    Raises:
        ValueError: If required columns are missing, ``seed`` is invalid, or ``sizes`` are invalid.
    """
    required = {"segment", "visit"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"df is missing required columns: {sorted(missing)}")

    seed_val = _validate_seed(seed)
    train_frac, valid_frac, test_frac = _validate_sizes(sizes)

    n = len(df)
    if n < 3:
        raise ValueError(f"df must contain at least 3 rows, got {n}.")

    row_ids = np.arange(n, dtype=np.int64)
    segments = df["segment"].astype(str).to_numpy()
    strat = np.array([f"{seg}__{vis}" for seg, vis in zip(segments, df["visit"].to_numpy())])

    train_ids, temp_ids, _, temp_strat = train_test_split(
        row_ids,
        strat,
        train_size=train_frac,
        test_size=valid_frac + test_frac,
        stratify=strat,
        random_state=seed_val,
    )
    test_ratio_in_temp = test_frac / (valid_frac + test_frac)
    valid_ids, test_ids = train_test_split(
        temp_ids,
        test_size=test_ratio_in_temp,
        stratify=temp_strat,
        random_state=seed_val,
    )

    split_labels = np.empty(n, dtype=object)
    split_labels[train_ids] = "train"
    split_labels[valid_ids] = "valid"
    split_labels[test_ids] = "test"

    return pd.DataFrame(
        {
            "row_id": row_ids,
            "segment": pd.Series(segments, dtype="string"),
            "split": pd.Series(split_labels, dtype="string"),
        }
    )


def load_split_frame(
    split: str,
    allow_test: bool = False,
    split_path: Path | None = None,
    data_path: Path | None = None,
) -> pd.DataFrame:
    """Load rows belonging to ``split`` using the persisted ``split.csv`` index mapping.

    Args:
        split: Target split name in ``("train", "valid", "test")``.
        allow_test: Explicit unlock flag required to read ``split == "test"``.
            Must remain ``False`` in all code prior to T-007.
        split_path: Optional path to ``split.csv``. Defaults to ``SPLIT_CSV``.
        data_path: Optional path to raw Hillstrom CSV. Defaults to ``HILLSTROM_CSV``.

    Returns:
        DataFrame containing the Hillstrom rows assigned to ``split`` (preserving original
        ``row_id`` as index or reset? Preserves original ``row_id`` in the index).

    Raises:
        PermissionError: If ``split == "test"`` and ``allow_test`` is ``False``.
        ValueError: If ``split`` is invalid or ``split.csv`` does not align with the dataset.
        FileNotFoundError: If ``split_path`` or raw CSV does not exist.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}.")
    if split == "test" and not allow_test:
        raise PermissionError("Test set is locked until T-007 (docs/analysis_plan.md, section 6)")

    target_split_path = SPLIT_CSV if split_path is None else Path(split_path)
    if not target_split_path.exists():
        raise FileNotFoundError(
            f"Split index file not found at {target_split_path}; run scripts/make_split.py first."
        )

    raw_df = load_hillstrom(data_path)
    split_df = pd.read_csv(target_split_path)

    expected_cols = {"row_id", "segment", "split"}
    if not expected_cols.issubset(split_df.columns):
        raise ValueError(f"split.csv missing required columns: {sorted(expected_cols - set(split_df.columns))}")
    if len(split_df) != len(raw_df):
        raise ValueError(f"split.csv length ({len(split_df)}) does not match dataset ({len(raw_df)}).")

    split_df = split_df.sort_values("row_id").reset_index(drop=True)
    expected_ids = np.arange(len(raw_df), dtype=np.int64)
    if not np.array_equal(split_df["row_id"].to_numpy(dtype=np.int64), expected_ids):
        raise ValueError("split.csv row_id values must cover 0..N-1 exactly once.")
    if not np.array_equal(split_df["segment"].astype(str).to_numpy(), raw_df["segment"].astype(str).to_numpy()):
        raise ValueError("split.csv segment column does not match raw Hillstrom data.")

    mask = split_df["split"].astype(str).to_numpy() == split
    selected_ids = split_df.loc[mask, "row_id"].to_numpy(dtype=np.int64)
    return raw_df.iloc[selected_ids].copy()


def pair_frame(
    df: pd.DataFrame,
    treated_arm: str,
    control_arm: str = "No E-Mail",
) -> pd.DataFrame:
    """Filter DataFrame to two arms and attach binary ``treatment`` indicator column.

    Args:
        df: DataFrame containing a ``segment`` column.
        treated_arm: Name of the treatment arm (mapped to ``treatment = 1``).
        control_arm: Name of the control arm (mapped to ``treatment = 0``).
            Defaults to ``"No E-Mail"``.

    Returns:
        Filtered copy of ``df`` with an added ``treatment`` column (``int8``, ``1`` for
        ``treated_arm``, ``0`` for ``control_arm``).

    Raises:
        ValueError: If ``segment`` is missing, ``treated_arm == control_arm``, or either
            arm is absent from ``df``.
    """
    if "segment" not in df.columns:
        raise ValueError("df must contain a 'segment' column.")
    if treated_arm == control_arm:
        raise ValueError("treated_arm and control_arm must be distinct.")

    seg_str = df["segment"].astype(str)
    available = set(seg_str.unique())
    if treated_arm not in available:
        raise ValueError(f"treated_arm {treated_arm!r} not found in segment values: {sorted(available)}")
    if control_arm not in available:
        raise ValueError(f"control_arm {control_arm!r} not found in segment values: {sorted(available)}")

    mask = seg_str.isin([treated_arm, control_arm])
    out = df.loc[mask].copy()
    out["treatment"] = (out["segment"].astype(str) == treated_arm).astype("int8")
    return out.reset_index(drop=True)
