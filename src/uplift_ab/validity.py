"""Experiment validity diagnostics: Sample Ratio Mismatch (SRM) and covariate SMD."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class SRMResult:
    """Result of a Pearson chi-square Sample Ratio Mismatch test."""

    observed: dict[str, int]
    expected: dict[str, float]
    chi2: float
    df: int
    p_value: float
    alpha: float
    alarm: bool


def srm_test(
    counts: Mapping[str, int],
    ratios: Mapping[str, float],
    alpha: float = 0.001,
) -> SRMResult:
    """Run a Pearson chi-square goodness-of-fit test for Sample Ratio Mismatch (SRM).

    Formula (via ``scipy.stats.chisquare(f_obs, f_exp, ddof=0)``):
        ``chi2 = sum_{k=1}^{K} (O_k - E_k)^2 / E_k``, where ``E_k = N * pi_k`` and
        ``N = sum_k O_k``.

    Variant:
        Uses Pearson's chi-square statistic (not the log-likelihood G-test) with
        ``ddof=0`` because expected counts come from fixed design ratios rather than
        estimated parameters.

    Hypotheses & degrees of freedom:
        ``H0``: arm counts follow ``Multinomial(N, pi_1, ..., pi_K)``.
        Under ``H0``, ``chi2 ~ chi2_{df}`` with ``df = K - 1`` (one degree of freedom is
        lost because the total sample size ``N`` is fixed).

    Assumptions:
        Independent observations and sufficiently large expected cell counts
        (typically ``E_k >= 5``) for the asymptotic chi-square distribution to hold.

    Parameters & rationale:
        ``alpha = 0.001`` (default) is much stricter than ``0.05`` because SRM is checked
        on every experiment: ``0.05`` would raise false alarms in 1 out of 20 healthy
        experiments, whereas real randomization/logging bugs create large imbalances.

    References:
        - Fabijan et al. (KDD 2019), *Diagnosing Sample Ratio Mismatch in Online Controlled
          Experiments*, Sections 1-3.
        - Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, Chapter 21.

    Args:
        counts: Mapping from arm name to observed non-negative integer count.
        ratios: Mapping from arm name to designed allocation ratio (must sum to 1 within 1e-9).
        alpha: Significance threshold for raising an SRM alarm. Defaults to ``0.001``.

    Returns:
        ``SRMResult`` containing observed/expected counts, chi-square statistic, df, p-value,
        alpha, and boolean ``alarm`` (``p_value < alpha``).

    Raises:
        ValueError: If keys differ, inputs are empty, counts are negative, total is 0,
            any ratio is non-positive, ratios do not sum to 1 (tol 1e-9), or ``alpha`` is
            not in ``(0, 1)``.
    """
    if not counts or set(counts.keys()) != set(ratios.keys()):
        raise ValueError("counts and ratios must be non-empty and share the exact same keys.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    keys = list(counts.keys())
    observed: dict[str, int] = {}
    ratio_vals: list[float] = []
    for key in keys:
        count_val = counts[key]
        if isinstance(count_val, bool) or int(count_val) != count_val or int(count_val) < 0:
            raise ValueError(f"Observed count for '{key}' must be a non-negative integer.")
        ratio_val = float(ratios[key])
        if not math.isfinite(ratio_val) or ratio_val <= 0.0:
            raise ValueError(f"Allocation ratio for '{key}' must be positive and finite.")
        observed[key] = int(count_val)
        ratio_vals.append(ratio_val)

    ratio_sum = math.fsum(ratio_vals)
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError(f"Allocation ratios must sum to 1.0 (tol 1e-9), got {ratio_sum}.")

    total = sum(observed.values())
    if total <= 0:
        raise ValueError("Total observed count across all arms must be positive.")

    expected = {key: float(total * ratios[key]) for key in keys}
    f_obs = np.array([observed[key] for key in keys], dtype=float)
    f_exp = np.array([expected[key] for key in keys], dtype=float)

    res = stats.chisquare(f_obs=f_obs, f_exp=f_exp)
    chi2 = float(res.statistic)
    p_value = float(res.pvalue)
    df = len(keys) - 1

    return SRMResult(
        observed=observed,
        expected=expected,
        chi2=chi2,
        df=df,
        p_value=p_value,
        alpha=float(alpha),
        alarm=bool(p_value < alpha),
    )


def _smd_from_moments(mean_t: float, var_t: float, mean_c: float, var_c: float) -> float:
    """Compute Standardized Mean Difference from group means and variances."""
    diff = float(mean_t) - float(mean_c)
    pooled_var = 0.5 * (float(var_t) + float(var_c))
    if pooled_var == 0.0:
        return 0.0 if diff == 0.0 else float("inf")
    return float(diff / math.sqrt(pooled_var))


def smd(x_t: np.ndarray, x_c: np.ndarray, binary: bool) -> float:
    """Compute the Standardized Mean Difference (SMD) between treated and control arrays.

    Formulas:
        - Continuous (``binary=False``):
          ``d = (mean(x_t) - mean(x_c)) / sqrt((s_t^2 + s_c^2) / 2)``,
          where ``s_t^2`` and ``s_c^2`` are sample variances with ``ddof = 1``
          (``np.var(..., ddof=1)``).
        - Binary or one-hot indicator (``binary=True``):
          ``d = (p_t - p_c) / sqrt((p_t * (1 - p_t) + p_c * (1 - p_c)) / 2)``,
          where ``p_t = mean(x_t)`` and ``p_c = mean(x_c)``.

    Variant:
        Uses the unweighted average of the two group variances (Austin 2009), rather than
        sample-size-weighted Cohen's d or control-only Glass's delta. This keeps SMD
        invariant to relative group sizes.

    Assumptions & edge cases:
        Inputs are finite numeric 1D arrays. Continuous mode requires at least 2 observations
        per group (for ``ddof = 1``); binary mode requires values in ``{0, 1}``. When the
        denominator is zero (both groups constant), returns ``0.0`` if the numerator is zero
        and ``inf`` otherwise.

    Chosen parameters:
        ``ddof=1`` for unbiased sample variance on continuous covariates; standard balance
        threshold convention is ``|SMD| < 0.1``.

    Reference:
        - Austin (2009), *Balance diagnostics for comparing the distribution of baseline
          covariates between treatment groups in propensity-score matched samples*,
          Statistics in Medicine, 28(25), 3083-3107.

    Args:
        x_t: Treated-arm covariate array.
        x_c: Control-arm covariate array.
        binary: ``True`` for binary/one-hot variables, ``False`` for continuous variables.

    Returns:
        Signed SMD value (``float``), ``0.0``, or ``inf`` when denominator is 0 and means differ.

    Raises:
        ValueError: If arrays are empty, contain non-finite values, have fewer than 2 elements
            in continuous mode, or contain non-``{0, 1}`` values in binary mode.
    """
    arr_t = np.asarray(x_t, dtype=float).ravel()
    arr_c = np.asarray(x_c, dtype=float).ravel()
    if arr_t.size == 0 or arr_c.size == 0:
        raise ValueError("x_t and x_c must be non-empty.")
    if not (np.all(np.isfinite(arr_t)) and np.all(np.isfinite(arr_c))):
        raise ValueError("x_t and x_c must contain only finite values.")

    if binary:
        if not (np.all(np.isin(arr_t, [0.0, 1.0])) and np.all(np.isin(arr_c, [0.0, 1.0]))):
            raise ValueError("Binary SMD inputs must contain only 0 and 1.")
        p_t = float(np.mean(arr_t))
        p_c = float(np.mean(arr_c))
        return _smd_from_moments(p_t, p_t * (1.0 - p_t), p_c, p_c * (1.0 - p_c))

    if arr_t.size < 2 or arr_c.size < 2:
        raise ValueError("Continuous SMD requires at least 2 observations per group (ddof=1).")
    mean_t = float(np.mean(arr_t))
    mean_c = float(np.mean(arr_c))
    var_t = float(np.var(arr_t, ddof=1))
    var_c = float(np.var(arr_c, ddof=1))
    return _smd_from_moments(mean_t, var_t, mean_c, var_c)


def balance_table(
    summary: pd.DataFrame,
    treated: str,
    control: str,
    n: Mapping[str, int],
) -> pd.DataFrame:
    """Compute covariate SMD balance diagnostics for a ``(treated, control)`` pair.

    Args:
        summary: Output DataFrame from ``02_covariate_summary_by_arm.sql`` containing a
            ``segment`` column, ``<cov>_mean`` + ``<cov>_var_samp`` pairs for continuous
            covariates (``var_samp`` matches ``ddof = 1``), and binary proportion columns.
        treated: Treated arm name matching ``summary["segment"]``.
        control: Control arm name matching ``summary["segment"]``.
        n: Mapping from arm name to sample count (validated to contain positive counts
            for both ``treated`` and ``control``).

    Returns:
        DataFrame with columns: ``comparison``, ``covariate``, ``kind``, ``mean_treated``,
        ``mean_control``, ``smd``, ``abs_smd_ge_0_1``.

    Raises:
        ValueError: If ``treated`` or ``control`` is missing from ``summary`` or ``n``, or
            if counts are non-positive.
    """
    if "segment" not in summary.columns:
        raise ValueError("summary DataFrame must contain a 'segment' column.")
    if treated not in n or control not in n:
        raise ValueError(f"Arm counts n must include both '{treated}' and '{control}'.")
    if n[treated] <= 0 or n[control] <= 0:
        raise ValueError("Arm sample counts for treated and control must be positive.")

    indexed = summary.set_index("segment")
    if treated not in indexed.index or control not in indexed.index:
        raise ValueError(f"summary must contain rows for both '{treated}' and '{control}'.")

    row_t = indexed.loc[treated]
    row_c = indexed.loc[control]
    comparison = f"{treated} vs {control}"

    cols = [col for col in summary.columns if col != "segment"]
    var_cols = {col[: -len("_var_samp")]: col for col in cols if col.endswith("_var_samp")}

    rows: list[dict[str, object]] = []
    for col in cols:
        if col.endswith("_var_samp"):
            continue

        if col.endswith("_mean") and col[: -len("_mean")] in var_cols:
            cov_name = col[: -len("_mean")]
            var_col = var_cols[cov_name]
            mean_t = float(row_t[col])
            mean_c = float(row_c[col])
            var_t = float(row_t[var_col])
            var_c = float(row_c[var_col])
            smd_val = _smd_from_moments(mean_t, var_t, mean_c, var_c)
            kind = "continuous"
        else:
            cov_name = col
            mean_t = float(row_t[col])
            mean_c = float(row_c[col])
            smd_val = _smd_from_moments(
                mean_t,
                mean_t * (1.0 - mean_t),
                mean_c,
                mean_c * (1.0 - mean_c),
            )
            kind = "binary"

        rows.append(
            {
                "comparison": comparison,
                "covariate": cov_name,
                "kind": kind,
                "mean_treated": mean_t,
                "mean_control": mean_c,
                "smd": smd_val,
                "abs_smd_ge_0_1": bool(abs(smd_val) >= 0.1),
            }
        )

    return pd.DataFrame(rows)
