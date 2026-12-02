"""Sequential peeking A/A simulation and Pocock constant calibration."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from uplift_ab.config import SEED

Z: float = float(norm.ppf(0.975))


def _validate_int_count(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def _validate_prob(value: float, name: str) -> float:
    """Validate that probability ``value`` is finite and in ``[0, 1]``."""
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value}.")
    return val


def _validate_alpha(alpha: float) -> float:
    """Validate that significance level ``alpha`` lies strictly in ``(0, 1)``."""
    val = float(alpha)
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    return val


def split_batches(n_per_arm: int, k_looks: int) -> np.ndarray:
    """Split ``n_per_arm`` observations into ``k_looks`` batches, remainder in the last batch.

    Args:
        n_per_arm: Total sample size per arm (must satisfy ``n_per_arm >= k_looks``).
        k_looks: Number of sequential looks (``k_looks >= 1``).

    Returns:
        1D ``np.ndarray`` of length ``k_looks`` with integer batch sizes summing to ``n_per_arm``.

    Raises:
        ValueError: If ``k_looks < 1`` or ``n_per_arm < k_looks``.
    """
    n_val = _validate_int_count(n_per_arm, "n_per_arm")
    k_val = _validate_int_count(k_looks, "k_looks")
    if k_val < 1:
        raise ValueError(f"k_looks must be >= 1, got {k_looks}.")
    if n_val < k_val:
        raise ValueError(
            f"n_per_arm ({n_val}) must be >= k_looks ({k_val}) so each look has >= 1 sample."
        )

    base, remainder = divmod(n_val, k_val)
    batches = np.full(k_val, base, dtype=np.int64)
    batches[-1] += remainder
    return batches


def z_unpooled(
    x_t: ArrayLike,
    n_t: ArrayLike,
    x_c: ArrayLike,
    n_c: ArrayLike,
) -> np.ndarray:
    """Compute vectorized two-sample unpooled z-statistics for proportions.

    Computes ``z = (p_t - p_c) / SE_unpooled`` where
    ``SE_unpooled = sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)``,
    matching the unpooled test statistic used in ``uplift_ab.ab.diff_prop_ci``.
    Whenever ``SE_unpooled == 0``, ``z`` is defined as ``0.0``.

    Args:
        x_t: Success counts in the treatment arm (scalar or array-like).
        n_t: Sample sizes in the treatment arm (scalar or array-like).
        x_c: Success counts in the control arm (scalar or array-like).
        n_c: Sample sizes in the control arm (scalar or array-like).

    Returns:
        ``np.ndarray`` of unpooled z-statistics (float64) with broadcasted shape.

    Raises:
        ValueError: If values are non-finite, sample sizes are ``<= 0``, or counts fall
            outside ``[0, n]``.
    """
    xt = np.asarray(x_t, dtype=float)
    nt = np.asarray(n_t, dtype=float)
    xc = np.asarray(x_c, dtype=float)
    nc = np.asarray(n_c, dtype=float)

    for name, arr in (("x_t", xt), ("n_t", nt), ("x_c", xc), ("n_c", nc)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values.")
    if np.any(nt <= 0.0) or np.any(nc <= 0.0):
        raise ValueError("n_t and n_c must be positive.")
    if np.any((xt < 0.0) | (xt > nt)) or np.any((xc < 0.0) | (xc > nc)):
        raise ValueError("Success counts must satisfy 0 <= x_t <= n_t and 0 <= x_c <= n_c.")

    p_t = xt / nt
    p_c = xc / nc
    var_unpooled = p_t * (1.0 - p_t) / nt + p_c * (1.0 - p_c) / nc
    se = np.sqrt(np.maximum(var_unpooled, 0.0))
    return np.divide(p_t - p_c, se, out=np.zeros_like(se, dtype=float), where=se > 0.0)


def simulate_z_paths(
    p: float,
    n_per_arm: int,
    k_looks: int,
    n_sims: int,
    seed: int = SEED,
) -> np.ndarray:
    """Simulate cumulative A/A unpooled z-statistic trajectories across ``k_looks`` looks.

    Splits ``n_per_arm`` into ``k_looks`` near-equal batches (with the remainder placed in
    the final batch), draws independent ``Binomial(n_batch, p)`` increments for both arms
    using ``np.random.default_rng(seed)``, takes cumulative sums across looks, and computes
    the unpooled z-statistic at every look in a single vectorized NumPy pass.

    Args:
        p: Common baseline conversion/visit probability shared by both arms.
        n_per_arm: Total sample size per arm at the final look.
        k_looks: Number of sequential interim/final looks.
        n_sims: Number of Monte Carlo A/A simulation replications.
        seed: Random seed passed to ``np.random.default_rng``. Defaults to ``SEED``.

    Returns:
        2D ``np.ndarray`` of shape ``(n_sims, k_looks)`` containing cumulative z-statistics.

    Raises:
        ValueError: If ``p`` is outside ``[0, 1]``, ``n_sims < 1``, ``k_looks < 1``, or
            ``n_per_arm < k_looks``.
    """
    p_val = _validate_prob(p, "p")
    sims_val = _validate_int_count(n_sims, "n_sims")
    seed_val = _validate_int_count(seed, "seed")
    if sims_val < 1:
        raise ValueError(f"n_sims must be >= 1, got {n_sims}.")

    batches = split_batches(n_per_arm=n_per_arm, k_looks=k_looks)
    k_val = int(batches.size)

    rng = np.random.default_rng(seed_val)
    inc_t = rng.binomial(n=batches, p=p_val, size=(sims_val, k_val))
    inc_c = rng.binomial(n=batches, p=p_val, size=(sims_val, k_val))

    cum_x_t = np.cumsum(inc_t, axis=1)
    cum_x_c = np.cumsum(inc_c, axis=1)
    cum_n = np.cumsum(batches)
    return z_unpooled(cum_x_t, cum_n, cum_x_c, cum_n)


def simulate_peeking(
    p: float,
    n_per_arm: int,
    k_looks: int,
    n_sims: int,
    seed: int = SEED,
    z_crit: float = Z,
) -> dict[str, float | int]:
    """Estimate false positive rate (FPR) under repeated peeking in an A/A experiment.

    Definition of A/A simulation & why every rejection is a false positive:
        Both arms are generated from identical ``Bernoulli(p)`` distributions so the null
        hypothesis ``H0: p_T = p_C`` is true by construction. Consequently, every simulated
        experiment that crosses the stopping boundary represents a Type I error (false
        alarm). Under sequential peeking at ``K = k_looks`` equally spaced cumulative
        checkpoints with early stopping on the first ``|z_k| > z_crit``, later looks
        accumulate data from earlier looks (``Corr(z_j, z_k) = sqrt(t_j / t_k)``) and
        stopped runs never revert, inflating FPR from nominal 5% (at ``K = 1``) up to
        ~19.3% (``K = 10``) and ~24.8% (``K = 20``) when ``z_crit = 1.96``.

    Formulas (computed via ``numpy`` vectorized operations and ``scipy.stats.norm.ppf``):
        - Rejection event for replication ``r``: ``I(max_{k=1..K} |z_{r,k}| > z_crit)``.
        - ``fpr = (1 / R) * sum_{r=1}^R I(max_k |z_{r,k}| > z_crit)``, where ``R = n_sims``.
        - Monte Carlo standard error: ``mc_se = sqrt(fpr * (1 - fpr) / R)``.
        - 95% Monte Carlo CI: ``fpr +/- Z * mc_se``, where ``Z = norm.ppf(0.975) ~= 1.96``.

    Variant:
        Uses a constant two-sided boundary ``z_crit`` across all ``K`` looks with the
        unpooled two-proportion z-statistic and equal-batch cumulative looks (remainder in
        the final batch), matching ``uplift_ab.ab.diff_prop_ci``.

    Assumptions:
        Independent Bernoulli outcomes across users and arms under ``H0: p_T = p_C = p``,
        fixed total sample size ``n_per_arm`` split across ``k_looks`` checkpoints, and
        normal approximation validity for the unpooled z-test and Monte Carlo CI.

    Chosen parameters:
        ``z_crit = Z = norm.ppf(0.975)`` (two-sided ``alpha = 0.05`` baseline) or a
        calibrated Pocock constant ``c``; ``n_sims = 10_000`` (``mc_se ~= 0.002`` near
        ``fpr = 0.05``) and ``seed = 42`` (or ``43`` for independent verification) per
        ``docs/analysis_plan.md`` Section 3.

    References:
        - Armitage, McPherson & Rowe (1969), *Repeated significance tests on accumulating
          data*, JRSS Series A, 132(2), 235-244.
        - Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, Ch. 17.
        - Evan Miller (2010), *How Not To Run an A/B Test*.

    Args:
        p: Common baseline success probability for both A/A arms.
        n_per_arm: Total sample size per arm.
        k_looks: Number of sequential looks.
        n_sims: Number of Monte Carlo simulation runs.
        seed: Random seed passed to ``np.random.default_rng``. Defaults to ``SEED``.
        z_crit: Two-sided rejection boundary ``|z_k| > z_crit``. Defaults to ``Z``.

    Returns:
        Dictionary with keys ``k_looks``, ``n_sims``, ``seed``, ``z_crit``, ``fpr``,
        ``mc_se``, ``ci_low``, ``ci_high``.

    Raises:
        ValueError: If ``z_crit`` is negative/non-finite or simulation parameters are invalid.
    """
    z_crit_val = float(z_crit)
    if not math.isfinite(z_crit_val) or z_crit_val < 0.0:
        raise ValueError(f"z_crit must be finite and non-negative, got {z_crit}.")

    seed_val = _validate_int_count(seed, "seed")
    z_paths = simulate_z_paths(
        p=p,
        n_per_arm=n_per_arm,
        k_looks=k_looks,
        n_sims=n_sims,
        seed=seed_val,
    )
    rejected = np.any(np.abs(z_paths) > z_crit_val, axis=1)
    fpr = float(np.mean(rejected))
    sims_val = int(z_paths.shape[0])
    mc_se = float(math.sqrt(fpr * (1.0 - fpr) / sims_val))
    ci_half = Z * mc_se

    return {
        "k_looks": int(z_paths.shape[1]),
        "n_sims": sims_val,
        "seed": seed_val,
        "z_crit": z_crit_val,
        "fpr": fpr,
        "mc_se": mc_se,
        "ci_low": float(fpr - ci_half),
        "ci_high": float(fpr + ci_half),
    }


def calibrate_pocock_constant(
    p: float,
    n_per_arm: int,
    k_looks: int,
    n_sims: int,
    seed: int = SEED,
    alpha: float = 0.05,
) -> float:
    """Calibrate a constant Pocock critical boundary ``c`` via Monte Carlo A/A simulation.

    Why the ``(1 - alpha)`` quantile of ``max_k |z_k|`` controls FWER at ``alpha``:
        An experiment makes a false discovery at some look ``k in {1, ..., K}`` if and only
        if the trajectory maximum exceeds the constant boundary:
        ``(exists k: |z_k| > c)  <=>  (max_{k=1..K} |z_k| > c)``.
        Defining ``M_r = max_{k=1..K} |z_{r,k}|`` under the A/A null distribution and setting
        ``c = quantile(M, 1 - alpha)`` ensures ``P_{H0}(max_k |z_k| > c) = alpha``.

    Formula (computed via ``numpy.quantile`` with default linear interpolation):
        ``M_r = max_{k=1..K} |z_{r,k}|`` for ``r = 1, ..., n_sims``,
        ``c = np.quantile(M, 1 - alpha)``.

    Variant & verification requirement:
        Computes a **constant** Pocock-style boundary across all ``K`` looks via Monte Carlo
        simulation (rather than O'Brien-Fleming increasing early boundaries, Lan-DeMets
        alpha-spending, or always-valid mSPRT). Because ``c`` is fitted on the calibration
        simulation (``seed = 42``), evaluating FPR on that same seed is circular; ``c`` MUST
        be verified on an independent simulation with a different seed (e.g., ``seed = 43``).

    Assumptions:
        Known baseline rate ``p``, pre-specified fixed number of equally spaced looks
        ``k_looks``, and ``n_sims`` large enough that the empirical ``(1 - alpha)`` quantile
        has negligible Monte Carlo variance.

    Chosen parameters:
        ``alpha = 0.05`` (two-sided FWER), ``k_looks = 10``, ``n_sims = 10_000``,
        ``seed = 42`` for calibration per ``docs/analysis_plan.md`` Section 3.

    References:
        - Pocock (1977), *Group sequential methods in the design and analysis of clinical
          trials*, Biometrika, 64(2), 191-199 (Table 1 reference values for two-sided
          ``alpha = 0.05``: ``K = 2 -> 2.178``, ``K = 5 -> 2.413``, ``K = 10 -> 2.555``).
        - Jennison & Turnbull (2000), *Group Sequential Methods with Applications to Clinical
          Trials*, Ch. 2.

    Args:
        p: Common baseline success probability for both A/A arms.
        n_per_arm: Total sample size per arm.
        k_looks: Pre-specified number of sequential looks.
        n_sims: Number of Monte Carlo calibration runs.
        seed: Random seed passed to ``np.random.default_rng``. Defaults to ``SEED``.
        alpha: Target two-sided family-wise Type I error rate. Defaults to ``0.05``.

    Returns:
        Calibrated constant two-sided z-threshold ``c``.

    Raises:
        ValueError: If ``alpha`` is outside ``(0, 1)`` or simulation parameters are invalid.
    """
    alpha_val = _validate_alpha(alpha)
    z_paths = simulate_z_paths(
        p=p,
        n_per_arm=n_per_arm,
        k_looks=k_looks,
        n_sims=n_sims,
        seed=seed,
    )
    max_abs_z = np.max(np.abs(z_paths), axis=1)
    return float(np.quantile(max_abs_z, 1.0 - alpha_val))
