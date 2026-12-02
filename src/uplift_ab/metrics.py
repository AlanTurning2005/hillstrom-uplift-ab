"""Uplift evaluation metrics: Qini curve, Qini coefficient, decile uplift, and bootstrap CI."""

from __future__ import annotations

import math
import warnings

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from sklift.metrics import qini_auc_score as _sklift_qini_auc_score
from sklift.metrics import qini_curve as _sklift_qini_curve

from uplift_ab.config import SEED


def _validate_int_count(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def _validate_alpha(alpha: float) -> float:
    """Validate that significance level ``alpha`` lies strictly in ``(0, 1)``."""
    val = float(alpha)
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    return val


def _validate_uplift_inputs(
    y: ArrayLike,
    treatment: ArrayLike,
    score: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and convert ``y``, ``treatment``, and ``score`` to 1D NumPy arrays."""
    y_arr = np.asarray(y)
    t_arr = np.asarray(treatment)
    s_arr = np.asarray(score, dtype=float)

    if y_arr.ndim != 1 or t_arr.ndim != 1 or s_arr.ndim != 1:
        raise ValueError("y, treatment, and score must all be 1D arrays.")
    if not (y_arr.size == t_arr.size == s_arr.size):
        raise ValueError(
            f"y, treatment, and score must have equal length, got "
            f"{y_arr.size}, {t_arr.size}, {s_arr.size}."
        )
    if y_arr.size < 2:
        raise ValueError(f"At least 2 observations are required, got {y_arr.size}.")
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("score must contain only finite values.")

    if not np.all(np.isin(y_arr, [0, 1])):
        raise ValueError("y must be binary (values in {0, 1}).")
    if not np.all(np.isin(t_arr, [0, 1])):
        raise ValueError("treatment must be binary (values in {0, 1}).")

    y_bin = y_arr.astype(np.int8, copy=False)
    t_bin = t_arr.astype(np.int8, copy=False)
    if not (np.any(t_bin == 1) and np.any(t_bin == 0)):
        raise ValueError("Both treatment=1 and treatment=0 arms must be present.")

    return y_bin, t_bin, s_arr


def qini_curve(
    y: ArrayLike,
    treatment: ArrayLike,
    score: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the empirical Qini curve via ``sklift.metrics.qini_curve``.

    Formula (Radcliffe, 2007):
        Sort observations in descending order of ``score`` (``kind="mergesort"``, grouping
        tied scores at the last index of each distinct score value and prepending ``(0, 0)``).
        At the top ``k`` targeted customers:

        ``Q(k) = Y_T(k) - Y_C(k) * (N_T(k) / N_C(k))``  for ``N_C(k) > 0``,

        with the convention that the control correction term equals ``0`` when ``N_C(k) == 0``
        (i.e. ``Q(k) = Y_T(k)`` when no control units appear in the top ``k``).
        Here ``N_T(k), N_C(k)`` are the numbers of treated and control units in the top ``k``,
        and ``Y_T(k), Y_C(k)`` are their respective positive outcome counts.

    Axes & interpretation:
        - ``x`` (horizontal axis): cumulative number of targeted customers ``k in [0, n]``.
        - ``y`` (vertical axis): ``Q(k)``, the estimated **incremental positive outcomes**
          (e.g. incremental visits) gained by targeting only the top ``k`` customers compared
          with targeting no one. Multiplying ``Y_C(k)`` by ``N_T(k) / N_C(k)`` scales control
          outcomes to the treated group size before subtracting.

    Variant:
        Uses ``sklift.metrics.qini_curve`` (unnormalized incremental Qini gains) rather than
        the uplift curve ``(rate_T(k) - rate_C(k)) * k``. Note that ``sklift`` takes
        arguments ``(y_true, uplift, treatment)``, so this wrapper maps ``score -> uplift``.

    Assumptions:
        Binary outcome ``y in {0, 1}``, binary treatment ``treatment in {0, 1}``, and
        randomized assignment (RCT) so treated and control units within any top-``k`` slice
        remain exchangeable.

    References:
        - Radcliffe (2007), *Using control groups to target on predicted lift: Building and
          assessing uplift models*, Direct Marketing Analytics Journal, (3):14-21.
        - Gutierrez & Gerardy (2017), *Causal Inference and Uplift Modelling: A Review of
          the Literature*, PMLR 67.
        - ``scikit-uplift`` API documentation: ``sklift.metrics.qini_curve``.

    Args:
        y: Binary outcome array (``0`` / ``1``).
        treatment: Binary treatment indicator array (``1`` = treated, ``0`` = control).
        score: Predicted uplift (or ranking) scores; higher scores are targeted first.

    Returns:
        Tuple ``(x, q)`` of 1D NumPy arrays representing targeted counts ``k`` and Qini
        curve values ``Q(k)``, starting at ``(0, 0)``.
    """
    y_arr, t_arr, s_arr = _validate_uplift_inputs(y, treatment, score)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Function stable_cumsum is deprecated.*",
            category=FutureWarning,
        )
        x_pts, q_pts = _sklift_qini_curve(y_true=y_arr, uplift=s_arr, treatment=t_arr)
    return np.asarray(x_pts, dtype=np.int64), np.asarray(q_pts, dtype=float)


def qini_coefficient(
    y: ArrayLike,
    treatment: ArrayLike,
    score: ArrayLike,
) -> float:
    """Compute the normalized Qini coefficient via ``sklift.metrics.qini_auc_score``.

    Formula:
        ``Qini = (AUC(Q_model) - AUC(Q_random)) / (AUC(Q_perfect) - AUC(Q_random))``

        where ``AUC(.)`` is the trapezoidal area under the Qini curve over ``k in [0, n]``,
        ``Q_random`` is the straight diagonal from ``(0, 0)`` to ``(n, Q(n))``, and
        ``Q_perfect`` is the in-sample oracle curve ``sklift.metrics.perfect_qini_curve``
        with ``negative_effect=True`` (ranking by ``y * T - y * (1 - T)``).

        - ``0.0`` means performance equal to random targeting.
        - ``1.0`` means matching the in-sample oracle curve.
        - ``< 0.0`` means worse than random targeting.

    Variant & why ``negative_effect=True``:
        Uses ``sklift.metrics.qini_auc_score(..., negative_effect=True)`` per
        ``docs/analysis_plan.md`` Section 4 and ``T-005`` spec. With ``negative_effect=True``, the
        perfect curve explicitly accounts for *sleeping dogs* (``y = 1, T = 0``) placed at the
        bottom of the ranking. Crucially, when the overall net effect ``Q(n) = 0`` (e.g. the
        8-customer hand-worked test case), ``negative_effect=False`` collapses the denominator
        ``AUC(Q_perfect) - AUC(Q_random)`` to zero and causes division by zero, whereas
        ``negative_effect=True`` stays well-defined.

    Assumptions:
        Binary outcome and treatment in an RCT; in-sample oracle normalization depends on
        the observed sample's treatment/outcome counts, so coefficients should be compared
        on the same evaluation sample (or accompanied by bootstrap CIs).

    References:
        - Radcliffe (2007), *Direct Marketing Analytics Journal*, (3):14-21.
        - Devriendt, Guns & Verbeke (2020), *Learning to rank for uplift modeling*.
        - ``scikit-uplift`` API documentation: ``sklift.metrics.qini_auc_score``.

    Args:
        y: Binary outcome array (``0`` / ``1``).
        treatment: Binary treatment indicator array (``1`` = treated, ``0`` = control).
        score: Predicted uplift (or ranking) scores.

    Returns:
        Normalized Qini coefficient as a ``float``.

    Raises:
        ValueError: If inputs are invalid or the oracle denominator is zero.
    """
    y_arr, t_arr, s_arr = _validate_uplift_inputs(y, treatment, score)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Function stable_cumsum is deprecated.*",
            category=FutureWarning,
        )
        coef = float(
            _sklift_qini_auc_score(
                y_true=y_arr,
                uplift=s_arr,
                treatment=t_arr,
                negative_effect=True,
            )
        )
    if not math.isfinite(coef):
        raise ValueError("Qini coefficient is undefined (degenerate oracle denominator).")
    return coef


def uplift_by_decile(
    y: ArrayLike,
    treatment: ArrayLike,
    score: ArrayLike,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute empirical treatment/control rates and uplift across descending score bins.

    Observations are sorted in descending order of ``score`` (stable mergesort) and
    partitioned into ``n_bins`` near-equal bins via ``np.array_split`` (``bin = 1`` has
    the highest scores; ``bin = n_bins`` has the lowest scores). Using rank-based equal
    splits ensures exactly ``n_bins`` bins even when ``score`` contains many ties (e.g.
    step-function ground-truth CATEs).

    Args:
        y: Binary outcome array (``0`` / ``1``).
        treatment: Binary treatment indicator array (``1`` = treated, ``0`` = control).
        score: Ranking score array.
        n_bins: Number of quantile/rank bins. Defaults to ``10`` (deciles).

    Returns:
        DataFrame indexed ``0 .. n_bins - 1`` with columns:
        ``["bin", "n_t", "n_c", "rate_t", "rate_c", "uplift"]``, where
        ``uplift = rate_t - rate_c``.

    Raises:
        ValueError: If ``n_bins < 1`` or ``n_bins > len(y)``, or inputs are invalid.
    """
    bins_val = _validate_int_count(n_bins, "n_bins")
    y_arr, t_arr, s_arr = _validate_uplift_inputs(y, treatment, score)
    if bins_val < 1 or bins_val > y_arr.size:
        raise ValueError(f"n_bins must be between 1 and {y_arr.size}, got {n_bins}.")

    order = np.argsort(-s_arr, kind="mergesort")
    chunks = np.array_split(order, bins_val)

    rows: list[dict[str, int | float]] = []
    for bin_idx, idx in enumerate(chunks, start=1):
        t_bin = t_arr[idx]
        y_bin = y_arr[idx]
        t_mask = t_bin == 1
        c_mask = ~t_mask

        n_t = int(np.sum(t_mask))
        n_c = int(np.sum(c_mask))
        rate_t = float(np.mean(y_bin[t_mask])) if n_t > 0 else float("nan")
        rate_c = float(np.mean(y_bin[c_mask])) if n_c > 0 else float("nan")
        uplift = rate_t - rate_c if (n_t > 0 and n_c > 0) else float("nan")

        rows.append(
            {
                "bin": bin_idx,
                "n_t": n_t,
                "n_c": n_c,
                "rate_t": rate_t,
                "rate_c": rate_c,
                "uplift": uplift,
            }
        )

    return pd.DataFrame(rows)


def bootstrap_qini_ci(
    y: ArrayLike,
    treatment: ArrayLike,
    score: ArrayLike,
    n_boot: int = 1000,
    seed: int = SEED,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Estimate a stratified within-arm percentile bootstrap CI for the Qini coefficient.

    Formula & resampling scheme:
        1. Compute the point estimate ``qini = qini_coefficient(y, treatment, score)``.
        2. Partition indices into treated (``T = 1``, size ``n_t``) and control
           (``T = 0``, size ``n_c``).
        3. For ``b = 1, ..., n_boot`` using ``rng = np.random.default_rng(seed)``:
           independently sample ``n_t`` indices with replacement from ``T = 1`` and
           ``n_c`` indices with replacement from ``T = 0``, form the combined sample
           ``(y_b*, t_b*, score_b*)``, and evaluate ``qini_b* = qini_coefficient(...)``.
        4. Take empirical percentiles at ``100 * (alpha / 2)`` and
           ``100 * (1 - alpha / 2)`` for ``ci_low`` and ``ci_high``.

    Variant:
        Uses **within-arm (stratified) percentile bootstrap** rather than unstratified
        resampling or BCa bootstrap, preserving fixed arm sizes ``(n_t, n_c)`` consistently
        with ``uplift_ab.ab.diff_mean_welch_bootstrap`` in T-003.

    Assumptions:
        Independent customer observations within each treatment arm; sample size large
        enough that the empirical bootstrap distribution approximates the sampling
        distribution of the Qini coefficient.

    Chosen parameters:
        ``n_boot = 1000``, ``seed = SEED = 42``, ``alpha = 0.05`` per ``docs/analysis_plan.md``
        Section 4.

    References:
        - Efron & Tibshirani (1993), *An Introduction to the Bootstrap*, Ch. 13.
        - Gutierrez & Gerardy (2017), *Causal Inference and Uplift Modelling*, PMLR 67.
        - ``docs/analysis_plan.md`` Section 4.

    Args:
        y: Binary outcome array (``0`` / ``1``).
        treatment: Binary treatment indicator array (``1`` = treated, ``0`` = control).
        score: Predicted uplift (or ranking) scores.
        n_boot: Number of bootstrap replicates. Defaults to ``1000``.
        seed: Random seed passed to ``np.random.default_rng``. Defaults to ``SEED``.
        alpha: Two-sided significance level for the percentile CI. Defaults to ``0.05``.

    Returns:
        Dictionary with keys ``qini``, ``ci_low``, ``ci_high``, ``n_boot``, ``seed``.

    Raises:
        ValueError: If inputs are invalid, ``n_boot < 1``, or ``alpha`` is outside ``(0, 1)``.
    """
    n_boot_val = _validate_int_count(n_boot, "n_boot")
    seed_val = _validate_int_count(seed, "seed")
    alpha_val = _validate_alpha(alpha)
    if n_boot_val < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")

    y_arr, t_arr, s_arr = _validate_uplift_inputs(y, treatment, score)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Function stable_cumsum is deprecated.*",
            category=FutureWarning,
        )
        qini = float(
            _sklift_qini_auc_score(
                y_true=y_arr,
                uplift=s_arr,
                treatment=t_arr,
                negative_effect=True,
            )
        )
        if not math.isfinite(qini):
            raise ValueError("Qini coefficient is undefined on the input data.")

        t_idx = np.flatnonzero(t_arr == 1)
        c_idx = np.flatnonzero(t_arr == 0)
        n_t = t_idx.size
        n_c = c_idx.size

        rng = np.random.default_rng(seed_val)
        boot_qinis = np.empty(n_boot_val, dtype=float)
        for b in range(n_boot_val):
            draw_t = t_idx[rng.integers(0, n_t, size=n_t)]
            draw_c = c_idx[rng.integers(0, n_c, size=n_c)]
            draw = np.concatenate([draw_t, draw_c])
            boot_val = float(
                _sklift_qini_auc_score(
                    y_true=y_arr[draw],
                    uplift=s_arr[draw],
                    treatment=t_arr[draw],
                    negative_effect=True,
                )
            )
            boot_qinis[b] = boot_val

    if not np.all(np.isfinite(boot_qinis)):
        raise ValueError("One or more bootstrap replicates produced an undefined Qini coefficient.")

    ci_low, ci_high = np.percentile(
        boot_qinis,
        [100.0 * (alpha_val / 2.0), 100.0 * (1.0 - alpha_val / 2.0)],
    )
    return {
        "qini": qini,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_boot": n_boot_val,
        "seed": seed_val,
    }


def paired_bootstrap_qini_diff(
    y: ArrayLike,
    treatment: ArrayLike,
    score_a: ArrayLike,
    score_b: ArrayLike,
    n_boot: int = 1000,
    seed: int = SEED,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Estimate a paired stratified bootstrap CI for ``qini(score_a) - qini(score_b)``.

    Formula & paired resampling scheme:
        1. Compute point estimates ``Q_A = qini_coefficient(y, treatment, score_a)`` and
           ``Q_B = qini_coefficient(y, treatment, score_b)``, and ``diff = Q_A - Q_B``.
        2. Partition observation indices into treated (``T = 1``, size ``n_t``) and
           control (``T = 0``, size ``n_c``).
        3. For each replicate ``b = 1, ..., n_boot`` using ``rng = np.random.default_rng(seed)``:
           draw one within-arm stratified bootstrap index vector ``draw`` and evaluate
           **both** models on the **exact same** resampled customers:
           ``diff_b* = qini_coefficient(y[draw], treatment[draw], score_a[draw])
                     - qini_coefficient(y[draw], treatment[draw], score_b[draw])``.
        4. Take empirical percentiles of ``diff_b*`` at ``100 * (alpha / 2)`` and
           ``100 * (1 - alpha / 2)``.

    Why paired bootstrap (``T-006`` K5):
        Comparing whether model A's standalone CI overlaps model B's CI ignores the strong
        positive correlation between ``Q_A`` and ``Q_B`` evaluated on the same finite
        validation sample (both share the same lucky/unlucky customers). Because
        ``Var(Q_A - Q_B) = Var(Q_A) + Var(Q_B) - 2 * Cov(Q_A, Q_B)``, pairing cancels out
        the common sampling variance of which customers landed in the evaluation split,
        yielding a substantially tighter and properly calibrated CI for the difference.

    Variant:
        Within-arm stratified paired percentile bootstrap (matching ``bootstrap_qini_ci``),
        with ``negative_effect=True`` on ``sklift.metrics.qini_auc_score``.

    Assumptions:
        Independent customer observations within each RCT arm; large enough sample size
        for empirical bootstrap quantiles to approximate the sampling distribution.

    Chosen parameters:
        ``n_boot = 1000``, ``seed = SEED = 42``, ``alpha = 0.05`` matching
        ``bootstrap_qini_ci`` and ``docs/analysis_plan.md`` Section 4.

    References:
        - Efron & Tibshirani (1993), *An Introduction to the Bootstrap*, Ch. 13 & paired comparisons.
        - ``T-006`` spec K5.

    Args:
        y: Binary outcome array (``0`` / ``1``).
        treatment: Binary treatment indicator array (``1`` = treated, ``0`` = control).
        score_a: First ranking score array (minuend).
        score_b: Second ranking score array (subtrahend).
        n_boot: Number of bootstrap replicates. Defaults to ``1000``.
        seed: Random seed passed to ``np.random.default_rng``. Defaults to ``SEED``.
        alpha: Two-sided significance level for the percentile CI. Defaults to ``0.05``.

    Returns:
        Dictionary with keys ``diff``, ``ci_low``, ``ci_high``, ``n_boot``, ``seed``.

    Raises:
        ValueError: If inputs are invalid, lengths mismatch, ``n_boot < 1``, or ``alpha``
            is outside ``(0, 1)``.
    """
    n_boot_val = _validate_int_count(n_boot, "n_boot")
    seed_val = _validate_int_count(seed, "seed")
    alpha_val = _validate_alpha(alpha)
    if n_boot_val < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")

    y_arr, t_arr, s_a = _validate_uplift_inputs(y, treatment, score_a)
    y_b, t_b, s_b = _validate_uplift_inputs(y, treatment, score_b)
    if y_arr.size != y_b.size or not np.array_equal(t_arr, t_b):
        raise ValueError("score_a and score_b must align to the same y and treatment arrays.")

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Function stable_cumsum is deprecated.*",
            category=FutureWarning,
        )
        q_a = float(
            _sklift_qini_auc_score(
                y_true=y_arr,
                uplift=s_a,
                treatment=t_arr,
                negative_effect=True,
            )
        )
        q_b = float(
            _sklift_qini_auc_score(
                y_true=y_arr,
                uplift=s_b,
                treatment=t_arr,
                negative_effect=True,
            )
        )
        if not (math.isfinite(q_a) and math.isfinite(q_b)):
            raise ValueError("Qini coefficient is undefined on the input data.")
        diff = q_a - q_b

        t_idx = np.flatnonzero(t_arr == 1)
        c_idx = np.flatnonzero(t_arr == 0)
        n_t = t_idx.size
        n_c = c_idx.size

        rng = np.random.default_rng(seed_val)
        boot_diffs = np.empty(n_boot_val, dtype=float)
        for b in range(n_boot_val):
            draw_t = t_idx[rng.integers(0, n_t, size=n_t)]
            draw_c = c_idx[rng.integers(0, n_c, size=n_c)]
            draw = np.concatenate([draw_t, draw_c])
            qa_b = float(
                _sklift_qini_auc_score(
                    y_true=y_arr[draw],
                    uplift=s_a[draw],
                    treatment=t_arr[draw],
                    negative_effect=True,
                )
            )
            qb_b = float(
                _sklift_qini_auc_score(
                    y_true=y_arr[draw],
                    uplift=s_b[draw],
                    treatment=t_arr[draw],
                    negative_effect=True,
                )
            )
            boot_diffs[b] = qa_b - qb_b

    if not np.all(np.isfinite(boot_diffs)):
        raise ValueError("One or more bootstrap replicates produced an undefined Qini difference.")

    ci_low, ci_high = np.percentile(
        boot_diffs,
        [100.0 * (alpha_val / 2.0), 100.0 * (1.0 - alpha_val / 2.0)],
    )
    return {
        "diff": float(diff),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_boot": n_boot_val,
        "seed": seed_val,
    }
