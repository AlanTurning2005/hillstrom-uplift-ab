"""Baseline ranking models for uplift evaluation: random targeting and response model."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from uplift_ab.config import SEED
from uplift_ab.features import make_X


def _validate_int_count(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def random_scores(n: int, seed: int = SEED) -> np.ndarray:
    """Generate reproducible uniform ``[0, 1)`` random ranking scores.

    Args:
        n: Number of observations (``n >= 1``).
        seed: Random seed passed to ``np.random.default_rng``. Defaults to ``SEED`` (42).

    Returns:
        1D ``np.ndarray`` of length ``n`` with float64 scores in ``[0, 1)``.

    Raises:
        ValueError: If ``n < 1`` or ``seed`` is not an integer.
    """
    n_val = _validate_int_count(n, "n")
    seed_val = _validate_int_count(seed, "seed")
    if n_val < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    rng = np.random.default_rng(seed_val)
    return rng.random(n_val)


def fit_response_model(
    X_tr: pd.DataFrame | np.ndarray,
    y_tr: pd.Series | np.ndarray,
    X_va: pd.DataFrame | np.ndarray,
    y_va: pd.Series | np.ndarray,
    seed: int = SEED,
) -> lgb.LGBMClassifier:
    """Fit a LightGBM response model estimating ``P(visit = 1 | x, T = 1)``.

    Important conceptual distinction (``T-005`` K4):
        This model is trained **only on treated rows** (``T = 1``) of ``train`` and
        early-stopped on treated rows of ``valid``. Therefore its predicted probability
        estimates ``P(visit | x, T = 1)`` — identifying customers likely to visit if
        emailed — **not** the causal uplift ``tau(x) = P(visit | x, T = 1) - P(visit | x, T = 0)``.
        It conflates *persuadables* (who visit because of the email) with *sure things*
        (who would visit regardless). It serves strictly as a baseline benchmark that a
        true uplift model in T-006 must beat.

    Fixed hyperparameters (per ``docs/analysis_plan.md`` Section 4):
        - ``learning_rate=0.05``
        - ``num_leaves=15``
        - ``min_child_samples=100``
        - ``n_estimators=2000`` (upper cap, with 50-round early stopping on ``(X_va, y_va)``)
        - ``subsample=0.8``, ``subsample_freq=1``, ``colsample_bytree=0.8``
        - ``random_state=seed``, ``verbose=-1``

    Args:
        X_tr: Feature matrix containing **only treated** training observations.
        y_tr: Binary outcome array/Series for ``X_tr``.
        X_va: Feature matrix containing **only treated** validation observations.
        y_va: Binary outcome array/Series for ``X_va``.
        seed: Random seed passed to ``LGBMClassifier(random_state=seed)``. Defaults to ``SEED``.

    Returns:
        Fitted ``lightgbm.LGBMClassifier`` with ``best_iteration_`` selected by early stopping.

    Raises:
        ValueError: If sample counts mismatch, arrays are empty, or targets are not binary.
    """
    seed_val = _validate_int_count(seed, "seed")
    y_tr_arr = np.asarray(y_tr)
    y_va_arr = np.asarray(y_va)

    if len(X_tr) == 0 or len(X_va) == 0:
        raise ValueError("X_tr and X_va must both be non-empty.")
    if len(X_tr) != y_tr_arr.size:
        raise ValueError(f"X_tr ({len(X_tr)}) and y_tr ({y_tr_arr.size}) length mismatch.")
    if len(X_va) != y_va_arr.size:
        raise ValueError(f"X_va ({len(X_va)}) and y_va ({y_va_arr.size}) length mismatch.")
    if not np.all(np.isin(y_tr_arr, [0, 1])) or not np.all(np.isin(y_va_arr, [0, 1])):
        raise ValueError("y_tr and y_va must be binary (values in {0, 1}).")

    model = lgb.LGBMClassifier(
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=100,
        n_estimators=2000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed_val,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr_arr,
        eval_X=X_va,
        eval_y=y_va_arr,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return model


def fit_pair_response_model(
    train_pair: pd.DataFrame,
    valid_pair: pd.DataFrame,
    outcome: str = "visit",
    seed: int = SEED,
) -> tuple[lgb.LGBMClassifier, int, int]:
    """Filter ``train_pair`` and ``valid_pair`` to ``treatment == 1`` and fit response model.

    Args:
        train_pair: Two-arm training DataFrame produced by ``pair_frame`` (with ``treatment``).
        valid_pair: Two-arm validation DataFrame produced by ``pair_frame`` (with ``treatment``).
        outcome: Binary target column name. Defaults to ``"visit"``.
        seed: Random seed passed to ``fit_response_model``. Defaults to ``SEED``.

    Returns:
        Tuple ``(model, n_train_treated, n_valid_treated)``.

    Raises:
        ValueError: If ``treatment`` or ``outcome`` is missing or no treated rows exist.
    """
    for name, frame in (("train_pair", train_pair), ("valid_pair", valid_pair)):
        if "treatment" not in frame.columns or outcome not in frame.columns:
            raise ValueError(f"{name} must contain 'treatment' and {outcome!r} columns.")

    tr_treated = train_pair.loc[train_pair["treatment"] == 1]
    va_treated = valid_pair.loc[valid_pair["treatment"] == 1]
    if len(tr_treated) == 0 or len(va_treated) == 0:
        raise ValueError("Both train_pair and valid_pair must contain treated rows (treatment == 1).")

    X_tr = make_X(tr_treated)
    y_tr = tr_treated[outcome].to_numpy(dtype=np.int8)
    X_va = make_X(va_treated)
    y_va = va_treated[outcome].to_numpy(dtype=np.int8)

    model = fit_response_model(X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va, seed=seed)
    return model, len(tr_treated), len(va_treated)
