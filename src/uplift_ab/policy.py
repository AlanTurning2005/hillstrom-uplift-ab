"""Top-k targeting policies, IPW policy value estimation, and paired bootstrap CIs."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from uplift_ab.config import SEED

K_GRID: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50, 1.00)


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


def _validate_k(k: float) -> float:
    """Validate targeting fraction ``k`` in ``[0, 1]``."""
    k_val = float(k)
    if not math.isfinite(k_val) or not (0.0 <= k_val <= 1.0):
        raise ValueError(f"k must be finite and in [0, 1], got {k}.")
    return k_val


def _validate_treatment(treatment: ArrayLike) -> np.ndarray:
    """Validate binary treatment array containing both arms."""
    t_arr = np.asarray(treatment)
    if t_arr.ndim != 1:
        raise ValueError("treatment must be a 1D array.")
    if t_arr.size < 1:
        raise ValueError("treatment must be non-empty.")
    if not np.all(np.isin(t_arr, [0, 1])):
        raise ValueError("treatment must be binary (values in {0, 1}).")
    t_bin = t_arr.astype(np.int8, copy=False)
    if not (np.any(t_bin == 1) and np.any(t_bin == 0)):
        raise ValueError("Both treatment=1 and treatment=0 arms must be present.")
    return t_bin


def _validate_policy_array(pi: ArrayLike, n: int, name: str = "pi") -> np.ndarray:
    """Validate 1D policy indicator/weight array of length ``n`` with values in ``[0, 1]``."""
    pi_arr = np.asarray(pi, dtype=float)
    if pi_arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array.")
    if pi_arr.size != n:
        raise ValueError(f"{name} length ({pi_arr.size}) must match n ({n}).")
    if not np.all(np.isfinite(pi_arr)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any((pi_arr < 0.0) | (pi_arr > 1.0)):
        raise ValueError(f"{name} values must lie in [0, 1].")
    return pi_arr


def top_k_policy(score: ArrayLike, k: float) -> np.ndarray:
    """Select the top ``k`` fraction of customers ranked by ``score`` (``T-007`` K1).

    Algorithm & formula:
        Let ``n = len(score)`` and ``m = ceil(k * n)`` (with ``m = n`` when ``k == 1.0``
        and ``m = 0`` when ``k == 0.0``). Sort indices in descending order of ``score``
        using stable mergesort (``order = np.argsort(-score, kind="mergesort")``) and set:

        ``pi[i] = 1`` if ``i`` is among ``order[:m]``, else ``0``.

        Targeting policies constructed this way differ solely by the ranking ``score``:
        - Random targeting: arbitrary uniform scores.
        - Response model: ``P(visit | X = x, T = 1)`` — prioritizes customers with high
          post-email visit probability (*sure things* + *persuadables*).
        - Uplift model: ``tau_hat(x)`` — prioritizes customers with the largest estimated
          incremental treatment effect (*persuadables*).
        When ``k = 1.0``, all three strategies target 100% of customers (``pi = 1``).

    Variant:
        Uses **empirical rank-based top-k** within the evaluation split (exactly
        ``ceil(k * n)`` units via stable descending ``mergesort``) rather than applying
        a fixed score threshold learned on another split. In a balanced randomized split,
        both approaches are closely aligned, and rank-based selection guarantees exact
        budget parity across competing scoring rules.

    Assumptions:
        Higher ``score`` indicates higher targeting priority; scores are finite.

    Chosen parameters:
        Evaluated on ``K_GRID = (0.10, 0.20, 0.30, 0.50, 1.00)`` pre-registered in
        ``T-007`` spec and ``DECISIONS.md`` D-013.

    References:
        - Radcliffe (2007), *Using control groups to target on predicted lift*.
        - Facure, *Causal Inference for the Brave and True*, Part II (Cumulative Gain).
        - ``T-007`` spec K1.

    Args:
        score: 1D array of finite ranking scores.
        k: Target fraction in ``[0.0, 1.0]``.

    Returns:
        1D ``np.ndarray`` of ``int8`` binary policy indicators (``1`` = send, ``0`` = hold).

    Raises:
        ValueError: If ``score`` is empty, non-1D, or non-finite, or ``k`` is outside ``[0, 1]``.
    """
    s_arr = np.asarray(score, dtype=float)
    if s_arr.ndim != 1 or s_arr.size < 1:
        raise ValueError("score must be a non-empty 1D array.")
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("score must contain only finite values.")
    k_val = _validate_k(k)

    n = s_arr.size
    if k_val == 1.0:
        return np.ones(n, dtype=np.int8)
    if k_val == 0.0:
        return np.zeros(n, dtype=np.int8)

    m = min(n, max(0, int(math.ceil(k_val * n))))
    order = np.argsort(-s_arr, kind="mergesort")
    pi = np.zeros(n, dtype=np.int8)
    if m > 0:
        pi[order[:m]] = 1
    return pi


def ipw_policy_value(
    y: ArrayLike,
    treatment: ArrayLike,
    pi: ArrayLike,
    e: float | None = None,
) -> float:
    """Estimate incremental policy value per customer via Inverse Propensity Weighting (``T-007`` K2).

    Formula (Horvitz-Thompson / IPW incremental policy value relative to sending no one):
        ``Delta_hat(pi) = (1 / n) * sum_{i=1..n} pi_i * [ T_i * Y_i / e - (1 - T_i) * Y_i / (1 - e) ]``

    Why weight by ``1 / e`` and ``1 / (1 - e)``:
        In a randomized trial where every unit has known treatment assignment probability
        ``e = P(T = 1)``, only a fraction ``e`` of policy-selected customers (``pi_i = 1``)
        actually received treatment, and a fraction ``1 - e`` landed in control. Weighting
        each treated outcome by ``1 / e`` scales the observed treated outcomes to represent
        the counterfactual "everyone selected by ``pi`` receives email", while ``1 / (1 - e)``
        scales control outcomes to represent "nobody selected by ``pi`` receives email".
        Their difference divided by ``n`` is an unbiased estimator of the incremental gain
        per evaluated customer from deploying policy ``pi`` instead of targeting no one.

    Intuition check (send-all policy ``pi = 1``):
        When ``pi_i = 1`` for all ``i`` and ``e = n_T / n`` (with ``1 - e = n_C / n``):
        ``Delta_hat(1) = (1 / n) * [ (n / n_T) * sum_{T=1} Y_i - (n / n_C) * sum_{T=0} Y_i ]``
        ``             = mean(Y | T = 1) - mean(Y | T = 0)``,
        which equals the standard two-arm ATE exactly.

    Variant:
        Uses the **Horvitz-Thompson IPW** estimator with constant known RCT propensity ``e``
        rather than Hajek self-normalized weighting or Doubly Robust (AIPW) estimation,
        matching ``docs/analysis_plan.md`` Section 5 and ``T-007`` spec K2.

    Assumptions:
        Unconfoundedness / random treatment assignment, positivity (``0 < e < 1``), and
        SUTVA (no interference across customers).

    Chosen parameters:
        ``e`` defaults to ``mean(treatment)`` on the evaluated sample (constant RCT arm
        ratio, ~0.5 for each Hillstrom pair).

    References:
        - Facure, *Causal Inference for the Brave and True*, Ch. "Propensity Score".
        - Hernan & Robins (2020), *Causal Inference: What If*, Ch. 2 (IP Weighting).
        - ``T-007`` spec K2.

    Args:
        y: 1D outcome array (e.g., ``visit`` in ``{0, 1}`` or ``spend >= 0``).
        treatment: 1D binary treatment indicator array (``1`` = treated, ``0`` = control).
        pi: 1D policy indicator/weight array in ``[0, 1]`` (typically ``{0, 1}``).
        e: Known treatment propensity in ``(0, 1)``. Defaults to ``mean(treatment)``.

    Returns:
        Estimated incremental outcome per customer in the evaluation set as a ``float``.

    Raises:
        ValueError: If array shapes mismatch, inputs are non-finite, ``treatment`` lacks
            both arms, ``pi`` is outside ``[0, 1]``, or ``e`` is outside ``(0, 1)``.
    """
    y_arr = np.asarray(y, dtype=float)
    if y_arr.ndim != 1 or y_arr.size < 1:
        raise ValueError("y must be a non-empty 1D array.")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y must contain only finite values.")

    t_bin = _validate_treatment(treatment)
    if t_bin.size != y_arr.size:
        raise ValueError(f"y ({y_arr.size}) and treatment ({t_bin.size}) length mismatch.")

    pi_arr = _validate_policy_array(pi, y_arr.size, name="pi")

    if e is None:
        e_val = float(np.mean(t_bin))
    else:
        e_val = float(e)
    if not math.isfinite(e_val) or not (0.0 < e_val < 1.0):
        raise ValueError(f"Propensity e must be finite and strictly in (0, 1), got {e}.")

    t_float = t_bin.astype(float)
    contrib = pi_arr * ((t_float * y_arr) / e_val - ((1.0 - t_float) * y_arr) / (1.0 - e_val))
    return float(np.mean(contrib))


def random_policy_value(value_all: float, k: float) -> float:
    """Compute the expected IPW value of targeting a uniform random ``k`` fraction.

    Args:
        value_all: Estimated incremental value per customer under send-all (``k = 1.0``).
        k: Target fraction in ``[0.0, 1.0]``.

    Returns:
        Expected incremental value ``k * value_all`` as a ``float``.

    Raises:
        ValueError: If ``value_all`` is non-finite or ``k`` is outside ``[0, 1]``.
    """
    val = float(value_all)
    if not math.isfinite(val):
        raise ValueError(f"value_all must be finite, got {value_all}.")
    k_val = _validate_k(k)
    return float(k_val * val)


def bootstrap_policy_ci(
    y_visit: ArrayLike,
    y_spend: ArrayLike,
    treatment: ArrayLike,
    pis: dict[str, ArrayLike],
    pairs: list[tuple[str, str]] | None = None,
    n_boot: int = 1000,
    seed: int = SEED,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Estimate stratified within-arm paired bootstrap CIs for IPW policy values and contrasts.

    Resampling scheme & formula (``T-007`` Tầng 2):
        1. Compute point estimates ``Delta_hat_visit(pi)`` and ``Delta_hat_spend(pi)`` for
           every policy ``pi`` in ``pis`` using ``e = mean(treatment)`` of the sample.
           (Each customer's policy indicator ``pi_i`` stays fixed; only the evaluation sample
           is resampled, since the ranking models were already fit on ``train``.)
        2. Partition observation indices into treated (``T = 1``, size ``n_t``) and control
           (``T = 0``, size ``n_c``).
        3. For ``b = 1, ..., n_boot`` using ``rng = np.random.default_rng(seed)``:
           sample ``n_t`` treated indices and ``n_c`` control indices with replacement,
           forming one common index vector ``draw`` shared across **all** policies in ``pis``
           and both outcomes (``visit`` and ``spend``). Note that stratified resampling keeps
           ``e = n_t / (n_t + n_c)`` invariant across every replicate.
        4. For each policy, compute ``Delta_hat_b*(pi)`` for ``visit`` and ``spend``. For
           each pair ``(a, b_name)`` in ``pairs``, compute the paired replicate difference
           ``Delta_hat_b*(a) - Delta_hat_b*(b_name)`` on the **same** ``draw``.
        5. Form two-sided ``(1 - alpha)`` CIs from the ``100 * (alpha / 2)`` and
           ``100 * (1 - alpha / 2)`` empirical percentiles.

    Variant:
        Uses **within-arm (stratified) paired percentile bootstrap** (matching
        ``bootstrap_qini_ci`` and ``paired_bootstrap_qini_diff`` in ``metrics.py``) rather
        than unstratified resampling, normal approximations, or BCa intervals. Within-arm
        resampling preserves RCT arm counts; percentile CIs avoid normality assumptions on
        zero-inflated, heavy-tailed ``spend``; pairing cancels shared customer sampling
        variance when comparing two policies at the same budget ``k``.

    Assumptions:
        Independent customer observations within each arm, fixed pre-trained policies ``pis``,
        and large enough sample size for bootstrap percentiles to approximate the sampling
        distribution.

    Chosen parameters:
        ``n_boot = 1000``, ``seed = SEED = 42``, ``alpha = 0.05`` matching ``T-006`` and
        ``T-007`` spec.

    References:
        - Efron & Tibshirani (1993), *An Introduction to the Bootstrap*, Ch. 13.
        - ``T-007`` spec Tầng 2; ``T-006`` spec K5.

    Args:
        y_visit: 1D outcome array for ``visit``.
        y_spend: 1D outcome array for ``spend``.
        treatment: 1D binary treatment indicator array (``1`` = treated, ``0`` = control).
        pis: Mapping ``{policy_name: pi_array}`` of policies to evaluate.
        pairs: Optional list of ``(policy_a, policy_b)`` tuples to compute paired
            differences ``policy_a - policy_b``.
        n_boot: Number of bootstrap replicates (``>= 1``). Defaults to ``1000``.
        seed: Random seed passed to ``np.random.default_rng``. Defaults to ``SEED``.
        alpha: Two-sided significance level in ``(0, 1)``. Defaults to ``0.05``.

    Returns:
        DataFrame with columns ``["name", "metric", "estimate", "ci_low", "ci_high"]``,
        where ``metric`` is in ``{"visit", "spend"}``, containing rows for every policy
        in ``pis`` followed by every pair in ``pairs`` (named ``f"{a} - {b}"``).

    Raises:
        ValueError: If inputs are invalid, ``pis`` is empty, ``pairs`` references missing
            policy names, ``n_boot < 1``, or ``alpha`` is outside ``(0, 1)``.
    """
    n_boot_val = _validate_int_count(n_boot, "n_boot")
    seed_val = _validate_int_count(seed, "seed")
    alpha_val = _validate_alpha(alpha)
    if n_boot_val < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if not pis:
        raise ValueError("pis must be a non-empty dictionary of policies.")

    yv = np.asarray(y_visit, dtype=float)
    ys = np.asarray(y_spend, dtype=float)
    if yv.ndim != 1 or ys.ndim != 1 or yv.size < 1:
        raise ValueError("y_visit and y_spend must be non-empty 1D arrays.")
    if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(ys))):
        raise ValueError("y_visit and y_spend must contain only finite values.")

    t_bin = _validate_treatment(treatment)
    n = t_bin.size
    if yv.size != n or ys.size != n:
        raise ValueError("y_visit, y_spend, and treatment must have equal length.")

    policy_names = list(pis.keys())
    pi_cols: list[np.ndarray] = []
    for name in policy_names:
        pi_cols.append(_validate_policy_array(pis[name], n, name=f"pis[{name!r}]"))
    pi_matrix = np.column_stack(pi_cols)  # shape (n, P)
    name_to_col = {name: idx for idx, name in enumerate(policy_names)}

    pair_list = list(pairs) if pairs is not None else []
    for a_name, b_name in pair_list:
        if a_name not in name_to_col or b_name not in name_to_col:
            raise ValueError(f"Pair ({a_name!r}, {b_name!r}) references unknown policy name.")

    t_idx = np.flatnonzero(t_bin == 1)
    c_idx = np.flatnonzero(t_bin == 0)
    n_t = t_idx.size
    n_c = c_idx.size
    e_val = float(n_t / n)

    t_float = t_bin.astype(float)
    ipw_weight = t_float / e_val - (1.0 - t_float) / (1.0 - e_val)
    psi_visit = ipw_weight * yv
    psi_spend = ipw_weight * ys

    est_visit = {
        name: ipw_policy_value(yv, t_bin, pi_cols[idx], e=e_val)
        for idx, name in enumerate(policy_names)
    }
    est_spend = {
        name: ipw_policy_value(ys, t_bin, pi_cols[idx], e=e_val)
        for idx, name in enumerate(policy_names)
    }

    n_policies = len(policy_names)
    boot_visit = np.empty((n_boot_val, n_policies), dtype=float)
    boot_spend = np.empty((n_boot_val, n_policies), dtype=float)

    rng = np.random.default_rng(seed_val)
    for b in range(n_boot_val):
        draw_t = t_idx[rng.integers(0, n_t, size=n_t)]
        draw_c = c_idx[rng.integers(0, n_c, size=n_c)]
        counts = np.bincount(np.concatenate([draw_t, draw_c]), minlength=n).astype(float)
        boot_visit[b] = ((counts * psi_visit) @ pi_matrix) / n
        boot_spend[b] = ((counts * psi_spend) @ pi_matrix) / n

    q_levels = [100.0 * (alpha_val / 2.0), 100.0 * (1.0 - alpha_val / 2.0)]
    rows: list[dict[str, str | float]] = []

    for idx, name in enumerate(policy_names):
        for metric_name, est_val, samples in (
            ("visit", est_visit[name], boot_visit[:, idx]),
            ("spend", est_spend[name], boot_spend[:, idx]),
        ):
            lo, hi = np.percentile(samples, q_levels)
            rows.append(
                {
                    "name": name,
                    "metric": metric_name,
                    "estimate": float(est_val),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                }
            )

    for a_name, b_name in pair_list:
        ia = name_to_col[a_name]
        ib = name_to_col[b_name]
        pair_label = f"{a_name} - {b_name}"
        for metric_name, est_dict, boot_mat in (
            ("visit", est_visit, boot_visit),
            ("spend", est_spend, boot_spend),
        ):
            est_diff = float(est_dict[a_name] - est_dict[b_name])
            diff_samples = boot_mat[:, ia] - boot_mat[:, ib]
            lo, hi = np.percentile(diff_samples, q_levels)
            rows.append(
                {
                    "name": pair_label,
                    "metric": metric_name,
                    "estimate": est_diff,
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                }
            )

    return pd.DataFrame(rows, columns=["name", "metric", "estimate", "ci_low", "ci_high"])


def check_test_lock(lock_path: Path, rerun: bool = False) -> None:
    """Enforce the one-time test evaluation lock unless ``rerun=True`` is explicitly passed.

    Args:
        lock_path: Path to the lock file (e.g., ``reports/tables/TEST_OPENED.txt``).
        rerun: Whether to allow proceeding when ``lock_path`` already exists.

    Raises:
        RuntimeError: If ``lock_path`` already exists and ``rerun`` is ``False``.
    """
    path = Path(lock_path)
    if path.exists() and not rerun:
        raise RuntimeError(
            f"Test set was already opened ({path}). "
            "Pass --rerun only to reproduce a technical run."
        )


def record_test_opened(lock_path: Path, note: str = "") -> str:
    """Append an ISO-8601 local timestamp line to ``lock_path`` and flush to disk."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().astimezone().isoformat(timespec="seconds")
    line = f"{ts} | {note}" if note else ts
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
    return line
