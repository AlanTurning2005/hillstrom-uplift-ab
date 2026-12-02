"""Feature definitions and matrix construction for uplift and baseline models."""

from __future__ import annotations

import pandas as pd

FEATURES: list[str] = [
    "recency",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
]

CATEGORICAL_FEATURES: tuple[str, ...] = ("zip_code", "channel")


def make_X(df: pd.DataFrame) -> pd.DataFrame:
    """Build the pre-treatment feature matrix ``X`` per ``docs/analysis_plan.md`` Section 4.

    Selects the 7 pre-treatment covariates ``FEATURES`` (excluding ``history_segment``,
    which is a binned version of ``history``) and casts ``zip_code`` and ``channel`` to
    ``category`` dtype so LightGBM handles categorical splits natively.

    Args:
        df: DataFrame containing all columns listed in ``FEATURES``.

    Returns:
        Copied DataFrame containing only ``FEATURES`` in canonical order.

    Raises:
        ValueError: If any required feature column is missing from ``df``.
    """
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    X = df[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        if not isinstance(X[col].dtype, pd.CategoricalDtype):
            X[col] = X[col].astype("category")
    return X
