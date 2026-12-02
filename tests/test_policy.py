"""Unit tests for top-k targeting policies, IPW policy value, bootstrap CIs, and test lock."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uplift_ab.config import SEED
from uplift_ab.policy import (
    K_GRID,
    bootstrap_policy_ci,
    check_test_lock,
    ipw_policy_value,
    random_policy_value,
    record_test_opened,
    top_k_policy,
)


def test_ipw_policy_value_hand_worked_8_customers() -> None:
    """Verify exact match against hand-worked 8-customer IPW example (T-007 K2).

    Data:
        T = [1, 0, 1, 0, 1, 0, 1, 0], e = 0.5
        Y = [10, 4, 0, 0, 6, 2, 0, 8]
    Top 50% (first 4 customers):
        contribs = [+10/0.5, -4/0.5, 0, 0, 0, 0, 0, 0] = [20, -8, 0, 0, 0, 0, 0, 0]
        mean = 12 / 8 = 1.5
    Send all (pi = 1 for all 8):
        contribs = [20, -8, 0, 0, +12, -4, 0, -16] -> sum = 4 -> mean = 0.5
        Matches treated mean (16/4 = 4.0) - control mean (14/4 = 3.5) = 0.5.
    """
    t = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int8)
    y = np.array([10.0, 4.0, 0.0, 0.0, 6.0, 2.0, 0.0, 8.0])
    pi_top50 = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
    pi_all = np.ones(8, dtype=np.int8)

    val_top50 = ipw_policy_value(y, t, pi_top50, e=0.5)
    val_all = ipw_policy_value(y, t, pi_all, e=0.5)

    assert val_top50 == pytest.approx(1.5, abs=1e-12)
    assert val_all == pytest.approx(0.5, abs=1e-12)


def test_ipw_send_all_equals_ate_and_zero_policy_equals_zero() -> None:
    """Verify send-all IPW equals ATE when e = mean(T), and pi = 0 returns 0.0."""
    rng = np.random.default_rng(7)
    n = 500
    t = rng.binomial(1, 0.43, size=n).astype(np.int8)
    y = rng.exponential(scale=2.0, size=n) * rng.binomial(1, 0.25 + 0.1 * t, size=n)

    pi_all = np.ones(n, dtype=np.int8)
    pi_none = np.zeros(n, dtype=np.int8)

    ate = float(np.mean(y[t == 1]) - np.mean(y[t == 0]))
    assert ipw_policy_value(y, t, pi_all) == pytest.approx(ate, abs=1e-12)
    assert ipw_policy_value(y, t, pi_none) == pytest.approx(0.0, abs=1e-12)


def test_top_k_policy_selection_and_send_all() -> None:
    """Verify top_k_policy selects ceil(k*n) highest-scoring units and all 1s for k=1."""
    score = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.0])
    pi_30 = top_k_policy(score, 0.3)
    assert pi_30.dtype == np.int8
    assert int(np.sum(pi_30)) == 3
    # Top 3 scores are at indices 1 (0.9), 3 (0.8), 5 (0.7)
    assert np.array_equal(np.flatnonzero(pi_30 == 1), np.array([1, 3, 5]))

    pi_all = top_k_policy(score, 1.0)
    assert np.array_equal(pi_all, np.ones(10, dtype=np.int8))

    pi_zero = top_k_policy(score, 0.0)
    assert np.array_equal(pi_zero, np.zeros(10, dtype=np.int8))


def test_random_policy_value_and_k_grid() -> None:
    """Verify expected random policy scaling and pre-registered K_GRID."""
    assert random_policy_value(2.0, 0.3) == pytest.approx(0.6, abs=1e-12)
    assert K_GRID == (0.10, 0.20, 0.30, 0.50, 1.00)


def test_bootstrap_policy_ci_reproducible_self_diff_zero_and_brackets() -> None:
    """Verify bootstrap_policy_ci determinism, zero self-difference CI, and bracketing."""
    rng = np.random.default_rng(123)
    n = 400
    score_a = rng.normal(size=n)
    score_b = rng.normal(size=n)
    t = rng.binomial(1, 0.5, size=n).astype(np.int8)
    y_visit = rng.binomial(1, np.clip(0.10 + 0.06 * t + 0.03 * t * (score_a > 0), 0.0, 1.0))
    y_spend = y_visit * rng.exponential(scale=50.0, size=n)

    pis = {
        "a_30": top_k_policy(score_a, 0.30),
        "b_30": top_k_policy(score_b, 0.30),
        "rand_30": np.full(n, 0.30),
        "all": np.ones(n, dtype=np.int8),
    }
    pairs = [("a_30", "a_30"), ("a_30", "b_30"), ("a_30", "rand_30")]

    df1 = bootstrap_policy_ci(y_visit, y_spend, t, pis=pis, pairs=pairs, n_boot=100, seed=SEED)
    df2 = bootstrap_policy_ci(y_visit, y_spend, t, pis=pis, pairs=pairs, n_boot=100, seed=SEED)
    assert df1.equals(df2)
    assert list(df1.columns) == ["name", "metric", "estimate", "ci_low", "ci_high"]
    assert set(df1["metric"]) == {"visit", "spend"}

    # Check ci_low <= estimate <= ci_high everywhere
    assert np.all(df1["ci_low"] <= df1["estimate"] + 1e-12)
    assert np.all(df1["estimate"] <= df1["ci_high"] + 1e-12)

    # Self-difference must have estimate == 0 and CI == [0, 0]
    self_rows = df1.loc[df1["name"] == "a_30 - a_30"]
    assert len(self_rows) == 2
    assert np.allclose(self_rows["estimate"], 0.0, atol=1e-15)
    assert np.allclose(self_rows["ci_low"], 0.0, atol=1e-15)
    assert np.allclose(self_rows["ci_high"], 0.0, atol=1e-15)

    # rand_30 estimate must equal 0.30 * all estimate
    for metric in ("visit", "spend"):
        v_all = float(df1.loc[(df1["name"] == "all") & (df1["metric"] == metric), "estimate"].iloc[0])
        v_r30 = float(df1.loc[(df1["name"] == "rand_30") & (df1["metric"] == metric), "estimate"].iloc[0])
        assert v_r30 == pytest.approx(random_policy_value(v_all, 0.30), abs=1e-12)


def test_test_lock_prevents_rerun_without_flag_and_appends_lines(tmp_path: Path) -> None:
    """Verify check_test_lock raises when TEST_OPENED.txt exists unless rerun=True."""
    lock_file = tmp_path / "TEST_OPENED.txt"

    # Before creation: allowed without rerun
    check_test_lock(lock_file, rerun=False)

    line1 = record_test_opened(lock_file, note="initial")
    assert lock_file.exists()

    # Now exists: must fail without rerun=True
    with pytest.raises(RuntimeError, match="TEST_OPENED.txt"):
        check_test_lock(lock_file, rerun=False)

    # Allowed with rerun=True and appends a second line
    check_test_lock(lock_file, rerun=True)
    line2 = record_test_opened(lock_file, note="rerun")

    lines = lock_file.read_text(encoding="utf-8").splitlines()
    assert lines == [line1, line2]
