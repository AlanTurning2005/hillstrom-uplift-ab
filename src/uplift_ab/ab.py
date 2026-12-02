"""Core A/B testing inference, power/MDE, multiple-testing, and Lin regression adjustment."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, test_proportions_2indep

from uplift_ab.config import SEED

Z: float = float(norm.ppf(0.975))


def _validate_int_count(value: int, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def _validate_alpha(alpha: float) -> float:
    """Validate that significance level ``alpha`` lies strictly in (0, 1)."""
    val = float(alpha)
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    return val


def diff_prop_ci(
    x_t: int,
    n_t: int,
    x_c: int,
    n_c: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Estimate difference in two proportions with unpooled Wald CI and two-sided z-test.

    Formulas (computed via ``statsmodels.stats.proportion.confint_proportions_2indep``
    and ``test_proportions_2indep`` with ``method="wald"``, ``compare="diff"``):
        - ``p_t = x_t / n_t``, ``p_c = x_c / n_c``, ``diff = p_t - p_c``.
        - Unpooled standard error:
          ``SE = sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)``.
        - Two-sided ``(1 - alpha)`` Wald CI: ``diff +/- z_{1 - alpha / 2} * SE``.
        - Test statistic and p-value: ``z = diff / SE``, ``p_value = 2 * (1 - Phi(|z|))``.

    Variant:
        Uses the **unpooled** SE for both the confidence interval and the z-test
        (unlike the pooled-proportion score/z-test under H0: p_T = p_C or Newcombe
        score intervals), guaranteeing exact equivalence between ``0 not in [ci_low, ci_high]``
        and ``p_value < alpha``.

    Assumptions:
        Independent Bernoulli observations within and across arms, with normal
        approximation holding (rule of thumb: ``n * p >= 10`` and ``n * (1 - p) >= 10``
        in both arms).

    Chosen parameters:
        ``alpha = 0.05`` (two-sided) per ``docs/analysis_plan.md`` Section 2.3.

    References:
        - Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, Ch. 17.
        - Agresti & Coull (1998), *Approximate Is Better than "Exact" for Interval
          Estimation of Binomial Proportions*.

    Args:
        x_t: Number of successes in the treatment arm.
        n_t: Total observations in the treatment arm.
        x_c: Number of successes in the control arm.
        n_c: Total observations in the control arm.
        alpha: Two-sided significance level. Defaults to ``0.05``.

    Returns:
        Dictionary with keys ``p_t``, ``p_c``, ``diff``, ``se``, ``ci_low``, ``ci_high``,
        ``z``, ``p_value``.

    Raises:
        ValueError: If counts are invalid, sample sizes are non-positive, or ``alpha``
            is outside ``(0, 1)``.
    """
    xt = _validate_int_count(x_t, "x_t")
    nt = _validate_int_count(n_t, "n_t")
    xc = _validate_int_count(x_c, "x_c")
    nc = _validate_int_count(n_c, "n_c")
    alpha_val = _validate_alpha(alpha)

    if nt <= 0 or nc <= 0:
        raise ValueError("n_t and n_c must be positive.")
    if not (0 <= xt <= nt) or not (0 <= xc <= nc):
        raise ValueError("Success counts must satisfy 0 <= x_t <= n_t and 0 <= x_c <= n_c.")

    p_t = xt / nt
    p_c = xc / nc
    diff = p_t - p_c
    var_unpooled = p_t * (1.0 - p_t) / nt + p_c * (1.0 - p_c) / nc

    if var_unpooled == 0.0:
        z_stat = 0.0 if diff == 0.0 else math.copysign(float("inf"), diff)
        p_value = 1.0 if diff == 0.0 else 0.0
        return {
            "p_t": p_t,
            "p_c": p_c,
            "diff": diff,
            "se": 0.0,
            "ci_low": diff,
            "ci_high": diff,
            "z": z_stat,
            "p_value": p_value,
        }

    ci_low, ci_high = confint_proportions_2indep(
        count1=xt,
        nobs1=nt,
        count2=xc,
        nobs2=nc,
        method="wald",
        compare="diff",
        alpha=alpha_val,
    )
    test_res = test_proportions_2indep(
        count1=xt,
        nobs1=nt,
        count2=xc,
        nobs2=nc,
        value=0.0,
        compare="diff",
        method="wald",
        alternative="two-sided",
    )

    return {
        "p_t": float(p_t),
        "p_c": float(p_c),
        "diff": float(test_res.diff),
        "se": float(math.sqrt(test_res.variance)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "z": float(test_res.statistic),
        "p_value": float(test_res.pvalue),
    }


def rel_lift_ci(
    x_t: int,
    n_t: int,
    x_c: int,
    n_c: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Estimate relative lift ``(p_t - p_c) / p_c`` and its first-order delta-method CI.

    Formulas (using ``scipy.stats.norm.ppf`` for the normal quantile):
        - ``lift = p_t / p_c - 1``.
        - By first-order Taylor expansion of ``g(a, b) = a / b`` with independent arms
          (``Cov(p_t, p_c) = 0``):
          ``Var(p_t / p_c) ~= (1 / p_c^2) * Var(p_t) + (p_t^2 / p_c^4) * Var(p_c)``,
          where ``Var(p_t) = p_t * (1 - p_t) / n_t`` and ``Var(p_c) = p_c * (1 - p_c) / n_c``.
        - ``SE = sqrt(Var(p_t / p_c))``, ``CI = lift +/- z_{1 - alpha / 2} * SE``.

    Variant:
        Uses the linear first-order delta-method Wald interval directly on ``p_t / p_c - 1``
        (rather than a log-transformed ratio interval or Fieller's theorem). Symmetric around
        ``lift`` and matches ``docs/analysis_plan.md`` Section 2.3.

    Assumptions:
        Independent Bernoulli arms, ``p_c > 0``, and sample sizes large enough that the
        linearization of ``p_t / p_c`` is accurate (coefficient of variation of ``p_c`` small).

    Chosen parameters:
        ``alpha = 0.05`` (two-sided) per ``docs/analysis_plan.md``.

    References:
        - Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, Ch. 17.
        - Deng, Knoblich & Lu (2018), *Applying the Delta Method in Metric Analytics*.

    Args:
        x_t: Number of successes in the treatment arm.
        n_t: Total observations in the treatment arm.
        x_c: Number of successes in the control arm (must be ``>= 1``).
        n_c: Total observations in the control arm.
        alpha: Two-sided significance level. Defaults to ``0.05``.

    Returns:
        Dictionary with keys ``lift``, ``se``, ``ci_low``, ``ci_high``.

    Raises:
        ValueError: If counts are invalid, ``x_c == 0`` (control rate zero), or ``alpha``
            is outside ``(0, 1)``.
    """
    xt = _validate_int_count(x_t, "x_t")
    nt = _validate_int_count(n_t, "n_t")
    xc = _validate_int_count(x_c, "x_c")
    nc = _validate_int_count(n_c, "n_c")
    alpha_val = _validate_alpha(alpha)

    if nt <= 0 or nc <= 0:
        raise ValueError("n_t and n_c must be positive.")
    if not (0 <= xt <= nt) or not (0 <= xc <= nc):
        raise ValueError("Success counts must satisfy 0 <= x_t <= n_t and 0 <= x_c <= n_c.")
    if xc == 0:
        raise ValueError("Control successes x_c must be > 0 to compute relative lift.")

    p_t = xt / nt
    p_c = xc / nc
    lift = p_t / p_c - 1.0

    var_t = p_t * (1.0 - p_t) / nt
    var_c = p_c * (1.0 - p_c) / nc
    var_ratio = var_t / (p_c**2) + ((p_t**2) / (p_c**4)) * var_c
    se = math.sqrt(var_ratio)

    z_crit = Z if alpha_val == 0.05 else float(norm.ppf(1.0 - alpha_val / 2.0))
    return {
        "lift": float(lift),
        "se": float(se),
        "ci_low": float(lift - z_crit * se),
        "ci_high": float(lift + z_crit * se),
    }


def diff_mean_welch_bootstrap(
    y_t: np.ndarray,
    y_c: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Estimate difference in means using Welch's t-test and within-arm percentile bootstrap CI.

    Formulas (using ``scipy.stats.ttest_ind(..., equal_var=False)`` and
    ``np.random.default_rng(seed)``):
        - ``diff = mean(y_t) - mean(y_c)``.
        - Welch t-statistic: ``t = diff / sqrt(s_t^2 / n_t + s_c^2 / n_c)`` with
          Welch-Satterthwaite degrees of freedom ``welch_df``.
        - Within-arm percentile bootstrap: for ``b = 1, ..., n_boot``, independently draw
          ``n_t`` samples with replacement from ``y_t`` and ``n_c`` samples with replacement
          from ``y_c``, compute ``diff_b = mean(y_t*) - mean(y_c*)``, and take the
          ``alpha / 2`` and ``1 - alpha / 2`` empirical quantiles of ``{diff_b}``.

    Variant:
        Uses **stratified (within-arm) percentile bootstrap** rather than normal/t intervals,
        pooled resampling, or BCa bootstrap. Within-arm resampling mirrors fixed-arm-size
        assignment; percentile CI avoids normality assumptions on zero-inflated skewed ``spend``.

    Assumptions:
        Independent, identically distributed observations within each arm, finite variance,
        and sample sizes large enough for bootstrap empirical distribution to approximate
        the sampling distribution of ``diff``.

    Chosen parameters:
        ``n_boot = 2000``, ``seed = SEED`` (42), ``alpha = 0.05`` per ``docs/analysis_plan.md``
        Section 2.3.

    References:
        - Welch (1947), *The generalization of "Student's" problem when several different
          population variances are involved*.
        - Efron & Tibshirani (1993), *An Introduction to the Bootstrap*, Ch. 13.

    Args:
        y_t: 1D array of treatment-arm outcomes.
        y_c: 1D array of control-arm outcomes.
        n_boot: Number of bootstrap replicates. Defaults to ``2000``.
        seed: Random seed passed to ``np.random.default_rng``. Defaults to ``SEED``.
        alpha: Two-sided significance level for the CI. Defaults to ``0.05``.

    Returns:
        Dictionary with keys ``mean_t``, ``mean_c``, ``diff``, ``welch_t``, ``welch_df``,
        ``p_value``, ``ci_low``, ``ci_high``, ``n_boot``, ``seed``.

    Raises:
        ValueError: If arrays have fewer than 2 observations, contain non-finite values,
            ``n_boot < 1``, or ``alpha`` is outside ``(0, 1)``.
    """
    arr_t = np.asarray(y_t, dtype=float).ravel()
    arr_c = np.asarray(y_c, dtype=float).ravel()
    alpha_val = _validate_alpha(alpha)
    n_boot_val = _validate_int_count(n_boot, "n_boot")
    seed_val = _validate_int_count(seed, "seed")

    if arr_t.size < 2 or arr_c.size < 2:
        raise ValueError("y_t and y_c must each contain at least 2 observations.")
    if not (np.all(np.isfinite(arr_t)) and np.all(np.isfinite(arr_c))):
        raise ValueError("y_t and y_c must contain only finite values.")
    if n_boot_val < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")

    mean_t = float(np.mean(arr_t))
    mean_c = float(np.mean(arr_c))
    diff = mean_t - mean_c

    ttest_res = stats.ttest_ind(arr_t, arr_c, equal_var=False, alternative="two-sided")

    rng = np.random.default_rng(seed_val)
    n_t = arr_t.size
    n_c = arr_c.size
    boot_diffs = np.empty(n_boot_val, dtype=float)
    for idx in range(n_boot_val):
        idx_t = rng.integers(0, n_t, size=n_t)
        idx_c = rng.integers(0, n_c, size=n_c)
        boot_diffs[idx] = arr_t[idx_t].mean() - arr_c[idx_c].mean()

    ci_low, ci_high = np.percentile(
        boot_diffs,
        [100.0 * (alpha_val / 2.0), 100.0 * (1.0 - alpha_val / 2.0)],
    )

    return {
        "mean_t": mean_t,
        "mean_c": mean_c,
        "diff": diff,
        "welch_t": float(ttest_res.statistic),
        "welch_df": float(ttest_res.df),
        "p_value": float(ttest_res.pvalue),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_boot": n_boot_val,
        "seed": seed_val,
    }


def adjust_pvalues(
    pvals: Sequence[float],
    method: Literal["holm", "fdr_bh"],
) -> np.ndarray:
    """Adjust p-values for multiple testing via Holm (FWER) or Benjamini-Hochberg (FDR).

    Formulas (via ``statsmodels.stats.multitest.multipletests``):
        Let ``p_(1) <= p_(2) <= ... <= p_(m)`` be the sorted raw p-values:
        - **Holm step-down (``method="holm"``)**:
          ``p_adj_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j))``.
          Controls Family-Wise Error Rate ``P(V >= 1) <= alpha`` under **arbitrary**
          dependence across hypotheses.
        - **Benjamini-Hochberg step-up (``method="fdr_bh"``)**:
          ``p_adj_(i) = min_{j >= i} min(1, (m / j) * p_(j))``.
          Controls False Discovery Rate ``E[V / max(R, 1)] <= alpha`` under
          independence or Positive Regression Dependence on a Subset (PRDS), which holds
          when multiple treatment arms are compared against a shared control arm.

    Variant:
        Step-down Holm (uniformly more powerful than single-step Bonferroni) and
        linear step-up Benjamini-Hochberg (rather than more conservative BY for arbitrary
        dependence).

    Assumptions:
        Valid raw p-values in ``[0, 1]``; BH requires independence or PRDS.

    Chosen parameters:
        ``holm`` for the primary family (``{C1, C2} x {visit}``) and ``fdr_bh`` for the
        secondary exploratory family (``{C1, C2} x {conversion, spend}``) per
        ``docs/analysis_plan.md`` Section 2.5.

    References:
        - Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*.
        - Benjamini & Hochberg (1995), *Controlling the False Discovery Rate: A Practical
          and Powerful Approach to Multiple Testing*, Sections 1-3.

    Args:
        pvals: Sequence of raw p-values in ``[0, 1]``.
        method: Adjustment method, either ``"holm"`` or ``"fdr_bh"``.

    Returns:
        1D ``np.ndarray`` of adjusted p-values in the original input order.

    Raises:
        ValueError: If ``pvals`` is empty, contains values outside ``[0, 1]`` or non-finite,
            or ``method`` is not ``"holm"`` or ``"fdr_bh"``.
    """
    if method not in ("holm", "fdr_bh"):
        raise ValueError(f"method must be 'holm' or 'fdr_bh', got {method!r}.")

    arr = np.asarray(pvals, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("pvals must be a non-empty 1D sequence of probabilities.")
    if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("All p-values must be finite and lie in [0, 1].")

    _, p_adj, _, _ = multipletests(arr, alpha=0.05, method=method)
    return np.asarray(p_adj, dtype=float)


def mde_two_sample(
    var: float,
    n_t: int,
    n_c: int,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Compute two-sample Minimum Detectable Effect (MDE) under normal approximation.

    Formula (using ``scipy.stats.norm.ppf``):
        ``MDE = (z_{1 - alpha / 2} + z_{power}) * sqrt(var * (1 / n_t + 1 / n_c))``.
        Here ``z_{1 - alpha / 2} = norm.ppf(1 - alpha / 2)`` and
        ``z_{power} = norm.ppf(power)`` (note ``z_{1 - beta} = z_{power}``; for
        ``alpha = 0.05`` and ``power = 0.8``, ``z_{0.975} + z_{0.8} ~= 2.801585``).

    Variant:
        Uses a common baseline outcome variance ``var`` (``p_C * (1 - p_C)`` for binary
        outcomes, ``s_C^2`` for continuous outcomes) and normal two-sided test quantiles,
        matching the standard pre-experiment planning formula rather than exact t/non-central
        distributions or unequal-variance alternative approximations.

    Assumptions:
        Two-sided test, equal baseline variance under H0 and local alternatives, normal
        approximation for the difference-in-means/proportions test statistic. MDE is a
        design property independent of observed treatment effects (no observed power).

    Chosen parameters:
        ``alpha = 0.05`` (two-sided), ``power = 0.8`` per ``docs/analysis_plan.md`` Section 2.6.

    References:
        - Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, Ch. 17.
        - Hoenig & Heisey (2001), *The Abuse of Power*.

    Args:
        var: Baseline outcome variance (``p_c * (1 - p_c)`` or control sample variance).
        n_t: Sample size of the treatment arm.
        n_c: Sample size of the control arm.
        alpha: Two-sided significance level. Defaults to ``0.05``.
        power: Target statistical power ``1 - beta``. Defaults to ``0.8``.

    Returns:
        Absolute Minimum Detectable Effect in outcome units.

    Raises:
        ValueError: If ``var < 0``, sample sizes are non-positive, or ``alpha``/``power``
            are outside ``(0, 1)``.
    """
    var_val = float(var)
    nt = _validate_int_count(n_t, "n_t")
    nc = _validate_int_count(n_c, "n_c")
    alpha_val = _validate_alpha(alpha)
    power_val = float(power)

    if not math.isfinite(var_val) or var_val < 0.0:
        raise ValueError(f"var must be finite and non-negative, got {var}.")
    if nt <= 0 or nc <= 0:
        raise ValueError("n_t and n_c must be positive.")
    if not math.isfinite(power_val) or not (0.0 < power_val < 1.0):
        raise ValueError(f"power must be in (0, 1), got {power}.")

    z_alpha = Z if alpha_val == 0.05 else float(norm.ppf(1.0 - alpha_val / 2.0))
    z_power = float(norm.ppf(power_val))
    return float((z_alpha + z_power) * math.sqrt(var_val * (1.0 / nt + 1.0 / nc)))


def n_per_arm_for_effect(
    var: float,
    delta: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Compute required sample size per arm (equal allocation, rounded up) for target MDE ``delta``.

    Formula:
        ``n = ceil(((z_{1 - alpha / 2} + z_{power})^2 * 2 * var) / delta^2)``.

    Args:
        var: Baseline outcome variance.
        delta: Target absolute effect size (non-zero).
        alpha: Two-sided significance level. Defaults to ``0.05``.
        power: Target statistical power ``1 - beta``. Defaults to ``0.8``.

    Returns:
        Required integer sample size per arm (ceiling).

    Raises:
        ValueError: If ``var <= 0``, ``delta == 0``, or ``alpha``/``power`` are outside ``(0, 1)``.
    """
    var_val = float(var)
    delta_val = float(delta)
    alpha_val = _validate_alpha(alpha)
    power_val = float(power)

    if not math.isfinite(var_val) or var_val <= 0.0:
        raise ValueError(f"var must be finite and positive, got {var}.")
    if not math.isfinite(delta_val) or delta_val == 0.0:
        raise ValueError(f"delta must be finite and non-zero, got {delta}.")
    if not math.isfinite(power_val) or not (0.0 < power_val < 1.0):
        raise ValueError(f"power must be in (0, 1), got {power}.")

    z_alpha = Z if alpha_val == 0.05 else float(norm.ppf(1.0 - alpha_val / 2.0))
    z_power = float(norm.ppf(power_val))
    n_exact = ((z_alpha + z_power) ** 2) * 2.0 * var_val / (delta_val**2)
    return int(math.ceil(n_exact))


def lin_adjusted_effect(
    df: pd.DataFrame,
    outcome: str,
    treat_col: str,
    covariates: list[str],
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Estimate covariate-adjusted ATE using Lin's (2013) OLS regression with HC2 SE.

    Formula (via ``statsmodels.api.OLS(...).fit(cov_type="HC2")``):
        ``Y = alpha_0 + tau * T + beta^T * X_c + gamma^T * (T * X_c) + eps``,
        where ``X_c = X - mean(X)`` centers all numeric and one-hot dummy covariates
        (``drop_first=True`` for categorical variables) at their full-pair sample means.
        The coefficient ``tau`` on ``T`` estimates the Average Treatment Effect (ATE).

    Variant:
        Lin's (2013) interacted regression adjustment with **HC2** heteroskedasticity-consistent
        standard errors (rather than ANCOVA without ``T * X_c`` interactions or homoskedastic
        OLS SEs). Centering covariates ensures ``tau`` remains the marginal ATE over the
        pair's covariate distribution, and including ``T * X_c`` with HC2 guarantees
        asymptotic variance is never larger than the unadjusted estimator even under
        model misspecification.

    Assumptions:
        Randomized treatment assignment (unconfoundedness holds by design, as verified in
        T-002), finite fourth moments for HC2 asymptotic validity, and full column rank
        in the design matrix.

    Chosen parameters:
        ``cov_type="HC2"`` and baseline covariates ``recency``, ``history``, ``mens``,
        ``womens``, ``newbie``, ``zip_code``, ``channel`` (omitting ``history_segment``
        as a discretization of ``history``) per ``docs/analysis_plan.md`` Section 2.4 & 4.

    References:
        - Lin (2013), *Agnostic notes on regression adjustments to experimental data*,
          Annals of Applied Statistics, 7(1), 295-318, Theorem 1.
        - Kohavi, Tang & Xu (2020), Ch. 22 (CUPED variance reduction).

    Args:
        df: DataFrame containing only the two arms being compared.
        outcome: Name of the outcome column.
        treat_col: Name of the binary 0/1 treatment indicator column.
        covariates: List of pre-treatment covariate column names to adjust for.
        alpha: Two-sided significance level for the confidence interval. Defaults to ``0.05``.

    Returns:
        Dictionary with keys ``tau``, ``se``, ``ci_low``, ``ci_high``, ``p_value``, ``n``.

    Raises:
        ValueError: If required columns are missing, ``df`` is empty, ``treat_col`` is not
            binary ``{0, 1}`` with both groups present, or values are missing/non-finite.
    """
    alpha_val = _validate_alpha(alpha)
    if df.empty:
        raise ValueError("Input DataFrame df must be non-empty.")

    required = [outcome, treat_col, *covariates]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in df: {missing}")

    sub = df[required].copy()
    if sub.isna().any().any():
        raise ValueError("Input columns for Lin adjustment must not contain missing values.")

    y = sub[outcome].astype(float)
    t_vals = sub[treat_col].astype(float)
    unique_t = set(t_vals.unique().tolist())
    if unique_t != {0.0, 1.0}:
        raise ValueError(f"{treat_col} must contain both 0 and 1 only, got {sorted(unique_t)}.")

    if covariates:
        x_dummies = pd.get_dummies(sub[covariates], drop_first=True, dtype=float)
        x_centered = x_dummies - x_dummies.mean(axis=0)
        interactions = x_centered.mul(t_vals, axis=0)
        interactions.columns = [f"{treat_col}:{col}" for col in x_centered.columns]
        design = pd.concat([t_vals.rename(treat_col), x_centered, interactions], axis=1)
    else:
        design = t_vals.rename(treat_col).to_frame()

    design = sm.add_constant(design, has_constant="add")
    fit = sm.OLS(y, design).fit(cov_type="HC2")

    ci_df = fit.conf_int(alpha=alpha_val)
    return {
        "tau": float(fit.params[treat_col]),
        "se": float(fit.bse[treat_col]),
        "ci_low": float(ci_df.loc[treat_col, 0]),
        "ci_high": float(ci_df.loc[treat_col, 1]),
        "p_value": float(fit.pvalues[treat_col]),
        "n": int(fit.nobs),
    }
