"""Unit tests for Qini curve, Qini coefficient, decile uplift, and bootstrap CI."""

from __future__ import annotations

import numpy as np
import pytest

from uplift_ab.config import SEED
from uplift_ab.metrics import (
    bootstrap_qini_ci,
    paired_bootstrap_qini_diff,
    qini_coefficient,
    qini_curve,
    uplift_by_decile,
)


def test_qini_curve_and_coefficient_hand_worked_8_customers() -> None:
    """Verify exact match against hand-worked 8-customer Q(k) and Qini coefficient (T-005 K3).

    Sorted descending by score, (T, Y) pairs are:
        (1,1), (1,1), (0,0), (1,0), (0,1), (0,0), (1,0), (0,1)
    Hand-worked Q(k) values for k = 0..8:
        k=0: 0
        k=1: N_T=1, Y_T=1, N_C=0, Y_C=0 -> 1.0
        k=2: N_T=2, Y_T=2, N_C=0, Y_C=0 -> 2.0
        k=3: N_T=2, Y_T=2, N_C=1, Y_C=0 -> 2 - 0*(2/1) = 2.0
        k=4: N_T=3, Y_T=2, N_C=1, Y_C=0 -> 2 - 0*(3/1) = 2.0
        k=5: N_T=3, Y_T=2, N_C=2, Y_C=1 -> 2 - 1*(3/2) = 0.5
        k=6: N_T=3, Y_T=2, N_C=3, Y_C=1 -> 2 - 1*(3/3) = 1.0
        k=7: N_T=4, Y_T=2, N_C=3, Y_C=1 -> 2 - 1*(4/3) = 0.666667
        k=8: N_T=4, Y_T=2, N_C=4, Y_C=2 -> 2 - 2*(4/4) = 0.0
    Normalized Qini AUC (negative_effect=True): 0.763889.
    """
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1], dtype=np.int8)
    treatment = np.array([1, 1, 0, 1, 0, 0, 1, 0], dtype=np.int8)
    score = np.array([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

    x, q = qini_curve(y, treatment, score)
    expected_x = np.arange(0, 9, dtype=np.int64)
    expected_q = np.array([0.0, 1.0, 2.0, 2.0, 2.0, 0.5, 1.0, 2.0 / 3.0, 0.0])

    assert np.array_equal(x, expected_x)
    assert np.allclose(q, expected_q, atol=1e-4)

    coef = qini_coefficient(y, treatment, score)
    assert coef == pytest.approx(0.763889, abs=1e-6)


def test_uplift_by_decile_hand_worked_two_bins() -> None:
    """Verify two-bin uplift calculation matches hand-computed rates.

    Bin 1 (top 4 scores: 8,7,6,5):
        (T=1,Y=1), (T=1,Y=1), (T=0,Y=0), (T=1,Y=0)
        -> n_t=3, rate_t=2/3; n_c=1, rate_c=0.0; uplift=2/3
    Bin 2 (bottom 4 scores: 4,3,2,1):
        (T=0,Y=1), (T=0,Y=0), (T=1,Y=0), (T=0,Y=1)
        -> n_t=1, rate_t=0.0; n_c=3, rate_c=2/3; uplift=-2/3
    """
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1], dtype=np.int8)
    treatment = np.array([1, 1, 0, 1, 0, 0, 1, 0], dtype=np.int8)
    score = np.array([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

    dec_df = uplift_by_decile(y, treatment, score, n_bins=2)
    assert list(dec_df.columns) == ["bin", "n_t", "n_c", "rate_t", "rate_c", "uplift"]
    assert len(dec_df) == 2

    assert dec_df.loc[0, "bin"] == 1
    assert dec_df.loc[0, "n_t"] == 3
    assert dec_df.loc[0, "n_c"] == 1
    assert dec_df.loc[0, "rate_t"] == pytest.approx(2.0 / 3.0)
    assert dec_df.loc[0, "rate_c"] == pytest.approx(0.0)
    assert dec_df.loc[0, "uplift"] == pytest.approx(2.0 / 3.0)

    assert dec_df.loc[1, "bin"] == 2
    assert dec_df.loc[1, "n_t"] == 1
    assert dec_df.loc[1, "n_c"] == 3
    assert dec_df.loc[1, "rate_t"] == pytest.approx(0.0)
    assert dec_df.loc[1, "rate_c"] == pytest.approx(2.0 / 3.0)
    assert dec_df.loc[1, "uplift"] == pytest.approx(-2.0 / 3.0)


def test_bootstrap_qini_ci_reproducible_and_brackets_estimate() -> None:
    """Verify bootstrap Qini CI is deterministic per seed and brackets the point estimate."""
    rng = np.random.default_rng(123)
    n = 1_000
    x_sig = rng.normal(size=n)
    tau = 0.25 * (x_sig > 0.0) - 0.05 * (x_sig <= 0.0)
    p0 = np.full(n, 0.20)
    t = rng.binomial(1, 0.5, size=n)
    y = rng.binomial(1, np.clip(p0 + t * tau, 0.0, 1.0))

    res1 = bootstrap_qini_ci(y, t, tau, n_boot=100, seed=SEED)
    res2 = bootstrap_qini_ci(y, t, tau, n_boot=100, seed=SEED)
    assert res1 == res2
    assert res1["n_boot"] == 100
    assert res1["seed"] == SEED
    assert res1["ci_low"] <= res1["qini"] <= res1["ci_high"]
    assert res1["ci_low"] > 0.0


def test_semisynthetic_ranking_ordering() -> None:
    """Verify Qini ordering on a n=20,000 semi-synthetic simulation: true > noisy > random > reverse."""
    rng = np.random.default_rng(SEED)
    n = 20_000
    womens = rng.binomial(1, 0.5, size=n)
    recency = rng.integers(1, 13, size=n)
    newbie = rng.binomial(1, 0.5, size=n)
    is_phone = rng.binomial(1, 0.4, size=n)
    is_web = (1 - is_phone) * rng.binomial(1, 0.7, size=n)
    high_hist = rng.binomial(1, 0.25, size=n)

    tau_true = 0.10 * ((womens == 1) & (recency <= 4)) - 0.04 * ((newbie == 1) & (is_phone == 1))
    p0 = 0.06 + 0.08 * is_web + 0.04 * high_hist

    t = rng.binomial(1, 0.5, size=n)
    y = rng.binomial(1, np.clip(p0 + t * tau_true, 0.0, 1.0))

    tau_noisy = tau_true + rng.normal(0.0, 0.05, size=n)
    rand_score = rng.random(n)
    tau_reverse = -tau_true

    q_true = qini_coefficient(y, t, tau_true)
    q_noisy = qini_coefficient(y, t, tau_noisy)
    q_rand = qini_coefficient(y, t, rand_score)
    q_rev = qini_coefficient(y, t, tau_reverse)

    assert q_true > q_noisy > q_rand > q_rev
    assert abs(q_rand) < 0.1


def test_paired_bootstrap_qini_diff_identity_point_and_seed() -> None:
    """Verify paired bootstrap diff: zero for identical scores, exact point diff, seed-reproducible."""
    rng = np.random.default_rng(123)
    n = 1_000
    x_sig = rng.normal(size=n)
    tau = 0.25 * (x_sig > 0.0) - 0.05 * (x_sig <= 0.0)
    p0 = np.full(n, 0.20)
    t = rng.binomial(1, 0.5, size=n)
    y = rng.binomial(1, np.clip(p0 + t * tau, 0.0, 1.0))

    score_a = tau + rng.normal(0.0, 0.02, size=n)
    score_b = rng.random(n)

    same = paired_bootstrap_qini_diff(y, t, score_a, score_a, n_boot=100, seed=SEED)
    assert same["diff"] == 0.0
    assert same["ci_low"] == 0.0
    assert same["ci_high"] == 0.0

    res1 = paired_bootstrap_qini_diff(y, t, score_a, score_b, n_boot=100, seed=SEED)
    res2 = paired_bootstrap_qini_diff(y, t, score_a, score_b, n_boot=100, seed=SEED)
    assert res1 == res2

    expected_diff = qini_coefficient(y, t, score_a) - qini_coefficient(y, t, score_b)
    assert res1["diff"] == pytest.approx(expected_diff, abs=1e-12)
    assert res1["ci_low"] <= res1["diff"] <= res1["ci_high"]
    assert res1["ci_low"] > 0.0
