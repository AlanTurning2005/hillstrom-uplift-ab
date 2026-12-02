"""Meta-learners for CATE estimation (S, T, X-learner) and CV-tuned LightGBM helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from uplift_ab.config import SEED
from uplift_ab.features import make_X

FitFn = Callable[[pd.DataFrame, np.ndarray], Any]

LGB_PARAMS: dict[str, Any] = dict(
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=100,
    n_estimators=2000,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
)
N_FOLDS: int = 5
EARLY_STOPPING_ROUNDS: int = 50


def _validate_int_count(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def _median_iteration(fold_iterations: Sequence[int]) -> int:
    """Compute the integer median of fold best iterations, rounding down for even counts.

    Uses ``int(np.median(fold_iterations))``. When ``len(fold_iterations)`` is even,
    ``np.median`` averages the two middle sorted values and ``int(...)`` truncates
    downward (floor for positive tree counts) to an integer number of trees.

    Args:
        fold_iterations: Non-empty sequence of positive per-fold tree counts.

    Returns:
        Integer median number of trees (at least 1).

    Raises:
        ValueError: If ``fold_iterations`` is empty or contains non-positive counts.
    """
    if len(fold_iterations) == 0:
        raise ValueError("fold_iterations must be non-empty.")
    arr = np.asarray(fold_iterations, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 1):
        raise ValueError("All fold_iterations must be finite integers >= 1.")
    return int(np.median(arr))


def _slice_rows(X: pd.DataFrame | np.ndarray, idx: np.ndarray) -> pd.DataFrame | np.ndarray:
    """Index rows consistently for both DataFrames and NumPy arrays."""
    if isinstance(X, pd.DataFrame):
        return X.iloc[idx]
    return X[idx]


def _prepare_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Extract feature matrix via ``make_X(df)`` or explicit ``feature_cols``."""
    if feature_cols is None:
        return make_X(df)
    cols = list(feature_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return df[cols].copy()


def _align_categories(
    X_pred: pd.DataFrame,
    cat_categories: dict[str, pd.Index],
) -> pd.DataFrame:
    """Align categorical column levels at prediction time to match training categories."""
    if not cat_categories:
        return X_pred
    out = X_pred.copy()
    for col, cats in cat_categories.items():
        if col in out.columns:
            out[col] = pd.Categorical(out[col], categories=cats)
    return out


def _extract_cat_categories(X: pd.DataFrame) -> dict[str, pd.Index]:
    """Record category indexes for any ``category`` dtype columns in ``X``."""
    return {
        col: X[col].cat.categories
        for col in X.columns
        if isinstance(X[col].dtype, pd.CategoricalDtype)
    }


def _predict_positive_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Return predicted probability for class ``1`` from a fitted binary classifier."""
    proba = np.asarray(model.predict_proba(X), dtype=float)
    if proba.ndim == 1:
        return proba
    classes = getattr(model, "classes_", None)
    if classes is not None:
        classes_arr = np.asarray(classes)
        matches = np.flatnonzero(classes_arr == 1)
        if matches.size == 1:
            return proba[:, int(matches[0])]
        if classes_arr.size == 1:
            return np.full(len(X), 1.0 if classes_arr[0] == 1 else 0.0, dtype=float)
    if proba.shape[1] >= 2:
        return proba[:, 1]
    return proba[:, 0]


def cv_best_iteration(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    kind: Literal["classifier", "regressor"],
    seed: int = SEED,
    n_folds: int = N_FOLDS,
) -> dict[str, Any]:
    """Select the number of LightGBM boosting trees via K-fold CV inside training data.

    Implements ``DECISIONS.md`` D-011 (``T-006`` K6) so the validation split is kept
    strictly untouched during tree-count selection:

    1. Partition ``(X, y)`` into ``K = n_folds`` folds (default ``5``):
       - ``kind == "classifier"``: ``StratifiedKFold(n_folds, shuffle=True, random_state=seed)``
         stratified on binary target ``y`` so each fold preserves the outcome base rate.
       - ``kind == "regressor"``: ``KFold(n_folds, shuffle=True, random_state=seed)``
         for continuous pseudo-outcomes (e.g. X-learner imputed effects ``D^1, D^0``).
    2. For each fold ``j = 1, ..., K``, fit ``LGBMClassifier`` or ``LGBMRegressor`` with
       ``LGB_PARAMS`` and ``random_state=seed`` on the ``K - 1`` training folds, using
       ``EARLY_STOPPING_ROUNDS = 50`` on the held-out fold (default LightGBM metric:
       ``binary_logloss`` for classification, ``l2`` for regression) and record ``b_j = best_iteration_``.
    3. Aggregate across folds via the integer median:
       ``b = int(np.median([b_1, ..., b_K]))`` (for even ``K``, ``int(np.median(...))``
       rounds down to an integer).

    Why ``K = 5``:
        Each fold trains on 80% of the data (close to the 100% full-train refit) while
        providing 5 independent early-stopping estimates.

    Why median rather than mean:
        Robust to a single fold stopping unusually early or late due to fold variance.

    Why refit on 100% of ``(X, y)`` afterward (in ``lgb_*_fit``):
        Cross-validation selects only the scalar hyperparameter ``b``; the final model
        is refit on all available training rows with ``n_estimators=b`` so no training
        observations are wasted.

    References:
        - Hastie, Tibshirani & Friedman (2009), *The Elements of Statistical Learning*, Ch. 7.
        - ``DECISIONS.md`` D-011; ``T-006`` spec K6.

    Args:
        X: Training feature matrix.
        y: Target array (binary ``{0, 1}`` for ``classifier``, finite float for ``regressor``).
        kind: Either ``"classifier"`` or ``"regressor"``.
        seed: Random seed for both fold splitting and LightGBM. Defaults to ``SEED``.
        n_folds: Number of CV folds (``>= 2``). Defaults to ``N_FOLDS = 5``.

    Returns:
        Dictionary ``{"best_iteration": int, "fold_iterations": list[int], "hit_cap": bool}``
        where ``hit_cap`` is ``True`` if any fold reached ``LGB_PARAMS["n_estimators"]`` (2000).

    Raises:
        ValueError: If ``kind`` is invalid, ``seed``/``n_folds`` are invalid, lengths
            mismatch, or targets do not match ``kind``.
    """
    seed_val = _validate_int_count(seed, "seed")
    n_folds_val = _validate_int_count(n_folds, "n_folds")
    if kind not in ("classifier", "regressor"):
        raise ValueError(f"kind must be 'classifier' or 'regressor', got {kind!r}.")
    if n_folds_val < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")

    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError("y must be a 1D array.")
    if len(X) != y_arr.size:
        raise ValueError(f"X ({len(X)}) and y ({y_arr.size}) length mismatch.")
    if len(X) < n_folds_val:
        raise ValueError(f"Number of rows ({len(X)}) must be >= n_folds ({n_folds_val}).")

    if kind == "classifier":
        if not np.all(np.isin(y_arr, [0, 1])):
            raise ValueError("y must be binary ({0, 1}) when kind='classifier'.")
        y_clean = y_arr.astype(np.int8, copy=False)
        splitter = StratifiedKFold(n_splits=n_folds_val, shuffle=True, random_state=seed_val)
        split_iter = splitter.split(X, y_clean)
        model_cls: type[lgb.LGBMClassifier] | type[lgb.LGBMRegressor] = lgb.LGBMClassifier
    else:
        y_clean = y_arr.astype(float, copy=False)
        if not np.all(np.isfinite(y_clean)):
            raise ValueError("y must contain only finite values when kind='regressor'.")
        splitter = KFold(n_splits=n_folds_val, shuffle=True, random_state=seed_val)
        split_iter = splitter.split(X)
        model_cls = lgb.LGBMRegressor

    cap = int(LGB_PARAMS["n_estimators"])
    fold_iterations: list[int] = []
    for tr_idx, va_idx in split_iter:
        X_tr_f = _slice_rows(X, tr_idx)
        y_tr_f = y_clean[tr_idx]
        X_va_f = _slice_rows(X, va_idx)
        y_va_f = y_clean[va_idx]

        model = model_cls(**LGB_PARAMS, random_state=seed_val)
        model.fit(
            X_tr_f,
            y_tr_f,
            eval_X=X_va_f,
            eval_y=y_va_f,
            callbacks=[lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        best_it = int(model.best_iteration_) if getattr(model, "best_iteration_", None) else cap
        fold_iterations.append(best_it)

    best_iteration = _median_iteration(fold_iterations)
    hit_cap = any(it >= cap for it in fold_iterations)
    return {
        "best_iteration": best_iteration,
        "fold_iterations": fold_iterations,
        "hit_cap": hit_cap,
    }


def lgb_classifier_fit(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    seed: int = SEED,
) -> lgb.LGBMClassifier:
    """Select tree count via 5-fold CV and refit ``LGBMClassifier`` on full ``(X, y)``.

    Args:
        X: Training feature matrix.
        y: Binary target array (``{0, 1}``).
        seed: Random seed passed to CV and final model. Defaults to ``SEED``.

    Returns:
        Fitted ``LGBMClassifier`` with ``cv_info_`` attribute attached.
    """
    seed_val = _validate_int_count(seed, "seed")
    y_arr = np.asarray(y, dtype=np.int8)
    cv_info = cv_best_iteration(X, y_arr, kind="classifier", seed=seed_val, n_folds=N_FOLDS)

    params = dict(LGB_PARAMS)
    params["n_estimators"] = cv_info["best_iteration"]
    model = lgb.LGBMClassifier(**params, random_state=seed_val)
    model.fit(X, y_arr)
    model.cv_info_ = cv_info
    return model


def lgb_regressor_fit(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    seed: int = SEED,
) -> lgb.LGBMRegressor:
    """Select tree count via 5-fold CV and refit ``LGBMRegressor`` on full ``(X, y)``.

    Args:
        X: Training feature matrix.
        y: Continuous finite target array.
        seed: Random seed passed to CV and final model. Defaults to ``SEED``.

    Returns:
        Fitted ``LGBMRegressor`` with ``cv_info_`` attribute attached.
    """
    seed_val = _validate_int_count(seed, "seed")
    y_arr = np.asarray(y, dtype=float)
    cv_info = cv_best_iteration(X, y_arr, kind="regressor", seed=seed_val, n_folds=N_FOLDS)

    params = dict(LGB_PARAMS)
    params["n_estimators"] = cv_info["best_iteration"]
    model = lgb.LGBMRegressor(**params, random_state=seed_val)
    model.fit(X, y_arr)
    model.cv_info_ = cv_info
    return model


@dataclass
class FittedLearner:
    """Container for a fitted uplift meta-learner or CV-tuned baseline model."""

    name: str
    predict_tau: Callable[[pd.DataFrame], np.ndarray]
    cv_info: dict[str, dict[str, Any]]
    propensity: float | None


def _validate_train_pair(train_pair: pd.DataFrame, outcome: str) -> tuple[np.ndarray, np.ndarray]:
    """Validate ``train_pair`` has ``treatment`` and binary ``outcome`` with both arms."""
    if "treatment" not in train_pair.columns or outcome not in train_pair.columns:
        raise ValueError(f"train_pair must contain 'treatment' and {outcome!r} columns.")
    t_arr = train_pair["treatment"].to_numpy()
    y_arr = train_pair[outcome].to_numpy()
    if not np.all(np.isin(t_arr, [0, 1])):
        raise ValueError("treatment must be binary ({0, 1}).")
    if not np.all(np.isin(y_arr, [0, 1])):
        raise ValueError(f"{outcome} must be binary ({{0, 1}}).")
    t_bin = t_arr.astype(np.int8, copy=False)
    y_bin = y_arr.astype(np.int8, copy=False)
    if not (np.any(t_bin == 1) and np.any(t_bin == 0)):
        raise ValueError("train_pair must contain both treatment=1 and treatment=0 rows.")
    return y_bin, t_bin


def combine_x(
    tau0: np.ndarray | float,
    tau1: np.ndarray | float,
    e: float,
) -> np.ndarray | float:
    """Combine X-learner stage-2 estimators using constant propensity weight ``e``.

    Formula (Kunzel et al., 2019, Section 2.1 with constant weighting ``g(x) = e``):
        ``tau(x) = e * tau0(x) + (1 - e) * tau1(x)``

    where ``e = P(T = 1)`` is the treatment propensity, ``tau0`` is trained on control
    imputed effects ``D^0 = mu_hat_1(x) - Y``, and ``tau1`` is trained on treated imputed
    effects ``D^1 = Y - mu_hat_0(x)``. Intuitively, when ``e`` is large (many treated
    units), ``mu_hat_1`` is estimated more accurately, making ``tau0`` more reliable, so
    ``tau0`` receives weight ``e``.

    Args:
        tau0: Predicted CATE from control stage-2 regressor (scalar or array).
        tau1: Predicted CATE from treated stage-2 regressor (scalar or array).
        e: Propensity score in ``[0, 1]``.

    Returns:
        Combined CATE estimate(s) as ``float`` (for scalar inputs) or ``np.ndarray``.

    Raises:
        ValueError: If ``e`` is not finite or outside ``[0, 1]``.
    """
    e_val = float(e)
    if not np.isfinite(e_val) or not (0.0 <= e_val <= 1.0):
        raise ValueError(f"Propensity e must be in [0, 1], got {e}.")
    t0 = np.asarray(tau0, dtype=float)
    t1 = np.asarray(tau1, dtype=float)
    combined = e_val * t0 + (1.0 - e_val) * t1
    if np.ndim(tau0) == 0 and np.ndim(tau1) == 0:
        return float(combined)
    return np.asarray(combined, dtype=float)


def fit_s_learner(
    train_pair: pd.DataFrame,
    outcome: str = "visit",
    seed: int = SEED,
    fit_clf: FitFn | None = None,
    feature_cols: Sequence[str] | None = None,
) -> FittedLearner:
    """Fit an S-learner (Single-model meta-learner) on ``train_pair``.

    Formula (Kunzel et al., 2019; Facure, *Causal Inference for the Brave and True*):
        Train a single classifier ``mu_hat(x, t) ~= P(Y = 1 | X = x, T = t)`` on pooled
        treated and control observations, appending ``treatment`` as the 8th feature
        after ``make_X(train_pair)``. Predict individual uplift by toggling ``T``:

        ``tau_hat(x) = mu_hat(x, 1) - mu_hat(x, 0)``

    Variant & regularization caveat (``T-006`` K2):
        Uses a single LightGBM classifier with tree count chosen by 5-fold CV inside
        ``train_pair`` (D-011). Because tree learners are regularized (``num_leaves=15``,
        ``min_child_samples=100``) and the treatment effect (~4.5 pp on Hillstrom) is
        smaller than baseline covariate variation (``history``, ``channel``), splits on
        ``treatment`` can be sparse or absent in parts of feature space, shrinking
        ``tau_hat(x)`` toward zero (*shrinkage / bias toward 0*).

    Assumptions:
        Unconfoundedness and positivity (satisfied by RCT randomization in Hillstrom).

    Chosen parameters:
        ``LGB_PARAMS`` with 5-fold CV early stopping (50 rounds) when ``fit_clf is None``,
        or caller-provided ``fit_clf(X, y)`` (e.g. saturated decision tree for unit tests).

    References:
        - Kunzel, Sekhon, Bickel & Yu (2019), *PNAS* 116(10):4156-4165.
        - Facure, *Causal Inference for the Brave and True*, Ch. "Meta Learners".

    Args:
        train_pair: Two-arm training DataFrame from ``pair_frame``.
        outcome: Binary target column name. Defaults to ``"visit"``.
        seed: Random seed passed to ``lgb_classifier_fit``. Defaults to ``SEED``.
        fit_clf: Optional classifier fitter ``(X, y) -> model``. Defaults to CV LightGBM.
        feature_cols: Optional feature subset override (used for synthetic unit tests);
            defaults to ``None`` (uses canonical ``make_X``).

    Returns:
        ``FittedLearner(name="s_learner", ...)``.
    """
    seed_val = _validate_int_count(seed, "seed")
    y_bin, t_bin = _validate_train_pair(train_pair, outcome)
    X_base = _prepare_features(train_pair, feature_cols)
    cat_cats = _extract_cat_categories(X_base)

    X_train = X_base.copy()
    X_train["treatment"] = t_bin

    clf_fn: FitFn = (lambda X, y: lgb_classifier_fit(X, y, seed=seed_val)) if fit_clf is None else fit_clf
    model = clf_fn(X_train, y_bin)
    cv_info = {"mu": dict(model.cv_info_)} if hasattr(model, "cv_info_") else {}

    def _predict_tau(df_or_X: pd.DataFrame) -> np.ndarray:
        X_feat = _align_categories(_prepare_features(df_or_X, feature_cols), cat_cats)
        X_1 = X_feat.copy()
        X_1["treatment"] = np.ones(len(X_feat), dtype=np.int8)
        X_0 = X_feat.copy()
        X_0["treatment"] = np.zeros(len(X_feat), dtype=np.int8)
        p1 = _predict_positive_proba(model, X_1)
        p0 = _predict_positive_proba(model, X_0)
        return np.asarray(p1 - p0, dtype=float)

    return FittedLearner(
        name="s_learner",
        predict_tau=_predict_tau,
        cv_info=cv_info,
        propensity=None,
    )


def fit_t_learner(
    train_pair: pd.DataFrame,
    outcome: str = "visit",
    seed: int = SEED,
    fit_clf: FitFn | None = None,
    feature_cols: Sequence[str] | None = None,
) -> FittedLearner:
    """Fit a T-learner (Two-model meta-learner) on ``train_pair``.

    Formula (Kunzel et al., 2019; Facure, *Causal Inference for the Brave and True*):
        Fit two separate response classifiers on each arm using ``make_X`` features:
        - ``mu_hat_1(x) ~= P(Y = 1 | X = x, T = 1)`` on treated rows (``T = 1``).
        - ``mu_hat_0(x) ~= P(Y = 1 | X = x, T = 0)`` on control rows (``T = 0``).

        Predict uplift as their difference:
        ``tau_hat(x) = mu_hat_1(x) - mu_hat_0(x)``

    Variant & variance caveat (``T-006`` K3):
        Unlike S-learner, T-learner avoids zero-shrinkage of the treatment indicator,
        but estimation errors from ``mu_hat_1`` and ``mu_hat_0`` add up (difference of two
        independent noisy predictions) and differing split structures across arms can induce
        spurious uplift heterogeneity when true CATE is small relative to baseline rates.

    Assumptions:
        RCT unconfoundedness and positivity.

    Chosen parameters:
        Separate 5-fold CV LightGBM classifiers per arm when ``fit_clf is None``.

    References:
        - Kunzel, Sekhon, Bickel & Yu (2019), *PNAS* 116(10):4156-4165.
        - Facure, *Causal Inference for the Brave and True*, Ch. "Meta Learners".

    Args:
        train_pair: Two-arm training DataFrame from ``pair_frame``.
        outcome: Binary target column name. Defaults to ``"visit"``.
        seed: Random seed passed to ``lgb_classifier_fit``. Defaults to ``SEED``.
        fit_clf: Optional classifier fitter ``(X, y) -> model``. Defaults to CV LightGBM.
        feature_cols: Optional feature subset override for synthetic tests; defaults to ``None``.

    Returns:
        ``FittedLearner(name="t_learner", ...)``.
    """
    seed_val = _validate_int_count(seed, "seed")
    y_bin, t_bin = _validate_train_pair(train_pair, outcome)
    X_base = _prepare_features(train_pair, feature_cols)
    cat_cats = _extract_cat_categories(X_base)

    t_mask = t_bin == 1
    c_mask = ~t_mask

    clf_fn: FitFn = (lambda X, y: lgb_classifier_fit(X, y, seed=seed_val)) if fit_clf is None else fit_clf
    mu0 = clf_fn(X_base.loc[c_mask], y_bin[c_mask])
    mu1 = clf_fn(X_base.loc[t_mask], y_bin[t_mask])

    cv_info: dict[str, dict[str, Any]] = {}
    if hasattr(mu0, "cv_info_"):
        cv_info["mu0"] = dict(mu0.cv_info_)
    if hasattr(mu1, "cv_info_"):
        cv_info["mu1"] = dict(mu1.cv_info_)

    def _predict_tau(df_or_X: pd.DataFrame) -> np.ndarray:
        X_feat = _align_categories(_prepare_features(df_or_X, feature_cols), cat_cats)
        p1 = _predict_positive_proba(mu1, X_feat)
        p0 = _predict_positive_proba(mu0, X_feat)
        return np.asarray(p1 - p0, dtype=float)

    return FittedLearner(
        name="t_learner",
        predict_tau=_predict_tau,
        cv_info=cv_info,
        propensity=None,
    )


def fit_x_learner(
    train_pair: pd.DataFrame,
    outcome: str = "visit",
    seed: int = SEED,
    fit_clf: FitFn | None = None,
    fit_reg: FitFn | None = None,
    feature_cols: Sequence[str] | None = None,
) -> FittedLearner:
    """Fit an X-learner (Kunzel et al., 2019) with constant RCT propensity ``g(x) = e``.

    Algorithm & formula:
        1. **Stage 1 (outcome models, classification):**
           Fit ``mu_hat_1(x)`` on treated rows (``T = 1``) and ``mu_hat_0(x)`` on control
           rows (``T = 0``), exactly as in T-learner.
        2. **Stage 2 (imputed treatment effects, regression):**
           Compute in-sample imputed individual effects (no cross-fitting):
           - On treated rows (``T = 1``): ``D^1_i = Y_i - mu_hat_0(x_i)`` in ``[-1, 1]``
           - On control rows (``T = 0``): ``D^0_i = mu_hat_1(x_i) - Y_i`` in ``[-1, 1]``
           Fit regressors ``tau_hat_1(x)`` on ``(X_treated, D^1)`` and ``tau_hat_0(x)``
           on ``(X_control, D^0)`` (regression is required because ``D^1, D^0`` are continuous).
        3. **Stage 3 (propensity-weighted combination):**
           Compute constant RCT propensity ``e = n_T / (n_T + n_C)`` on ``train_pair`` and
           combine via:
           ``tau_hat(x) = e * tau_hat_0(x) + (1 - e) * tau_hat_1(x)``

    Variant & design notes (``T-006`` spec):
        - Uses constant ``g(x) = e = n_T / (n_T + n_C)`` from ``train_pair`` per
          ``docs/analysis_plan.md`` Section 4 (no propensity model needed in an RCT).
        - Uses **in-sample** ``mu_hat_0, mu_hat_1`` predictions when forming ``D^1, D^0``
          (without cross-fitting), matching Kunzel et al. (2019) Algorithm 1; noted as a
          limitation in ``docs/uplift_models.md``.
        - In balanced RCTs like Hillstrom (``e ~= 0.5``), X-learner's advantage over
          T-learner is expected to be modest compared with strongly imbalanced designs.

    Assumptions:
        RCT unconfoundedness and positivity.

    References:
        - Kunzel, Sekhon, Bickel & Yu (2019), *PNAS* 116(10):4156-4165.
        - ``docs/analysis_plan.md`` Section 4; ``T-006`` spec K4.

    Args:
        train_pair: Two-arm training DataFrame from ``pair_frame``.
        outcome: Binary target column name. Defaults to ``"visit"``.
        seed: Random seed passed to CV LightGBM helpers. Defaults to ``SEED``.
        fit_clf: Optional classifier fitter ``(X, y) -> model`` for Stage 1.
        fit_reg: Optional regressor fitter ``(X, y) -> model`` for Stage 2.
        feature_cols: Optional feature subset override for synthetic tests; defaults to ``None``.

    Returns:
        ``FittedLearner(name="x_learner", ..., propensity=e)``.
    """
    seed_val = _validate_int_count(seed, "seed")
    y_bin, t_bin = _validate_train_pair(train_pair, outcome)
    X_base = _prepare_features(train_pair, feature_cols)
    cat_cats = _extract_cat_categories(X_base)

    t_mask = t_bin == 1
    c_mask = ~t_mask
    n_t = int(np.sum(t_mask))
    n_c = int(np.sum(c_mask))
    propensity = float(n_t / (n_t + n_c))

    clf_fn: FitFn = (lambda X, y: lgb_classifier_fit(X, y, seed=seed_val)) if fit_clf is None else fit_clf
    reg_fn: FitFn = (lambda X, y: lgb_regressor_fit(X, y, seed=seed_val)) if fit_reg is None else fit_reg

    X_c = X_base.loc[c_mask]
    X_t = X_base.loc[t_mask]
    y_c = y_bin[c_mask]
    y_t = y_bin[t_mask]

    mu0 = clf_fn(X_c, y_c)
    mu1 = clf_fn(X_t, y_t)

    d1 = y_t.astype(float) - _predict_positive_proba(mu0, X_t)
    d0 = _predict_positive_proba(mu1, X_c) - y_c.astype(float)

    tau1 = reg_fn(X_t, d1)
    tau0 = reg_fn(X_c, d0)

    cv_info: dict[str, dict[str, Any]] = {}
    for key, mdl in (("mu0", mu0), ("mu1", mu1), ("tau0", tau0), ("tau1", tau1)):
        if hasattr(mdl, "cv_info_"):
            cv_info[key] = dict(mdl.cv_info_)

    def _predict_tau(df_or_X: pd.DataFrame) -> np.ndarray:
        X_feat = _align_categories(_prepare_features(df_or_X, feature_cols), cat_cats)
        pred_tau0 = np.asarray(tau0.predict(X_feat), dtype=float)
        pred_tau1 = np.asarray(tau1.predict(X_feat), dtype=float)
        return np.asarray(combine_x(pred_tau0, pred_tau1, propensity), dtype=float)

    return FittedLearner(
        name="x_learner",
        predict_tau=_predict_tau,
        cv_info=cv_info,
        propensity=propensity,
    )


def fit_response_cv(
    train_pair: pd.DataFrame,
    outcome: str = "visit",
    seed: int = SEED,
    fit_clf: FitFn | None = None,
    feature_cols: Sequence[str] | None = None,
) -> FittedLearner:
    """Fit a CV-tuned response baseline ``P(visit | x, T = 1)`` on treated train rows.

    Follows ``DECISIONS.md`` D-011 so the response baseline uses the exact same
    5-fold CV tree-count selection and full-train refit protocol as the meta-learners,
    without touching ``valid`` during training. Note that ``predict_tau`` returns
    ``P(Y = 1 | x, T = 1)`` (not an uplift estimate; ``T-005`` K4).

    Args:
        train_pair: Two-arm training DataFrame from ``pair_frame``.
        outcome: Binary target column name. Defaults to ``"visit"``.
        seed: Random seed passed to ``lgb_classifier_fit``. Defaults to ``SEED``.
        fit_clf: Optional classifier fitter ``(X, y) -> model``.
        feature_cols: Optional feature subset override; defaults to ``None``.

    Returns:
        ``FittedLearner(name="response_cv", ..., propensity=None)``.
    """
    seed_val = _validate_int_count(seed, "seed")
    y_bin, t_bin = _validate_train_pair(train_pair, outcome)
    X_base = _prepare_features(train_pair, feature_cols)
    cat_cats = _extract_cat_categories(X_base)

    t_mask = t_bin == 1
    clf_fn: FitFn = (lambda X, y: lgb_classifier_fit(X, y, seed=seed_val)) if fit_clf is None else fit_clf
    mu1 = clf_fn(X_base.loc[t_mask], y_bin[t_mask])
    cv_info = {"mu1": dict(mu1.cv_info_)} if hasattr(mu1, "cv_info_") else {}

    def _predict_response(df_or_X: pd.DataFrame) -> np.ndarray:
        X_feat = _align_categories(_prepare_features(df_or_X, feature_cols), cat_cats)
        return _predict_positive_proba(mu1, X_feat)

    return FittedLearner(
        name="response_cv",
        predict_tau=_predict_response,
        cv_info=cv_info,
        propensity=None,
    )
