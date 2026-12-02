"""Unit tests for sequential peeking simulation and Pocock boundary calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from uplift_ab.config import SEED
from uplift_ab.peeking import (
    Z,
    calibrate_pocock_constant,
    simulate_peeking,
    simulate_z_paths,
    split_batches,
    z_unpooled,
)


def test_z_unpooled_hand_calculated_and_edge_cases() -> None:
    """Verify z_unpooled matches T-003 hand calculation, equal arms, SE=0, and 2D arrays."""
    # Hand calculation: p_t = 0.60, p_c = 0.50 -> diff = 0.10;
    # SE = sqrt(0.6*0.4/100 + 0.5*0.5/100) = 0.07 -> z = 0.10 / 0.07 = 1.4285714285714286.
    z_scalar = z_unpooled(60, 100, 50, 100)
    assert isinstance(z_scalar, np.ndarray)
    assert z_scalar == pytest.approx(0.1 / 0.07, abs=1e-12)
    assert z_scalar == pytest.approx(1.428571, abs=1e-6)

    # Equal arms -> z = 0
    assert z_unpooled(25, 100, 25, 100) == pytest.approx(0.0, abs=1e-12)

    # Zero standard error cases -> z = 0
    assert z_unpooled(0, 100, 0, 100) == pytest.approx(0.0, abs=1e-12)
    assert z_unpooled(100, 100, 100, 100) == pytest.approx(0.0, abs=1e-12)
    assert z_unpooled(100, 100, 0, 100) == pytest.approx(0.0, abs=1e-12)

    # Vectorized 2D array with broadcasted sample sizes
    x_t = np.array([[60, 0], [50, 100]])
    x_c = np.array([[50, 0], [50, 0]])
    n = np.array([100, 100])
    z_arr = z_unpooled(x_t, n, x_c, n)
    assert z_arr.shape == (2, 2)
    assert z_arr[0, 0] == pytest.approx(0.1 / 0.07, abs=1e-12)
    assert z_arr[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert z_arr[1, 0] == pytest.approx(0.0, abs=1e-12)
    assert z_arr[1, 1] == pytest.approx(0.0, abs=1e-12)


def test_split_batches_sums_to_n_and_puts_remainder_last() -> None:
    """Verify split_batches sums exactly to n_per_arm and puts remainder in the last batch."""
    batches = split_batches(n_per_arm=21306, k_looks=10)
    assert batches.shape == (10,)
    assert int(batches.sum()) == 21306
    assert batches[:-1].tolist() == [2130] * 9
    assert int(batches[-1]) == 2136

    batches_exact = split_batches(n_per_arm=100, k_looks=5)
    assert int(batches_exact.sum()) == 100
    assert batches_exact.tolist() == [20, 20, 20, 20, 20]


def test_simulate_z_paths_shape_and_seed_reproducibility() -> None:
    """Verify simulate_z_paths output shape, batch total, and seed determinism."""
    paths_a = simulate_z_paths(p=0.1, n_per_arm=1003, k_looks=5, n_sims=50, seed=123)
    paths_b = simulate_z_paths(p=0.1, n_per_arm=1003, k_looks=5, n_sims=50, seed=123)
    paths_c = simulate_z_paths(p=0.1, n_per_arm=1003, k_looks=5, n_sims=50, seed=124)

    assert paths_a.shape == (50, 5)
    assert int(split_batches(1003, 5).sum()) == 1003
    np.testing.assert_array_equal(paths_a, paths_b)
    assert not np.allclose(paths_a, paths_c)


def test_core_functions_hand_calculated_small_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify simulate_peeking and calibrate_pocock_constant against hand calculations.

    Hand-crafted z_paths (4 simulations x 3 looks):
        Row 0: [ 0.5, -1.0,  0.8] -> max|z| = 1.0
        Row 1: [-2.0,  1.2,  0.3] -> max|z| = 2.0
        Row 2: [ 1.1,  3.0, -0.5] -> max|z| = 3.0
        Row 3: [ 0.2, -0.4, -4.0] -> max|z| = 4.0

    1) simulate_peeking with z_crit = 2.5:
        Rows exceeding 2.5: Row 2 (3.0) and Row 3 (4.0) -> 2 / 4 = 0.50.
        MC SE = sqrt(0.5 * 0.5 / 4) = sqrt(0.0625) = 0.25.
        95% MC CI = 0.50 +/- Z * 0.25.
    2) calibrate_pocock_constant with alpha = 0.25:
        Sorted max|z| = [1.0, 2.0, 3.0, 4.0], q = 1 - alpha = 0.75.
        Type-7 linear quantile index = (4 - 1) * 0.75 = 2.25 ->
        3.0 + 0.25 * (4.0 - 3.0) = 3.25.
    """
    toy_paths = np.array(
        [
            [0.5, -1.0, 0.8],
            [-2.0, 1.2, 0.3],
            [1.1, 3.0, -0.5],
            [0.2, -0.4, -4.0],
        ],
        dtype=float,
    )
    monkeypatch.setattr("uplift_ab.peeking.simulate_z_paths", lambda **_: toy_paths)

    res = simulate_peeking(p=0.1, n_per_arm=30, k_looks=3, n_sims=4, seed=SEED, z_crit=2.5)
    assert res["k_looks"] == 3
    assert res["n_sims"] == 4
    assert res["seed"] == SEED
    assert res["z_crit"] == 2.5
    assert res["fpr"] == pytest.approx(0.5, abs=1e-12)
    assert res["mc_se"] == pytest.approx(0.25, abs=1e-12)
    assert res["ci_low"] == pytest.approx(0.5 - Z * 0.25, abs=1e-12)
    assert res["ci_high"] == pytest.approx(0.5 + Z * 0.25, abs=1e-12)

    c_val = calibrate_pocock_constant(
        p=0.1, n_per_arm=30, k_looks=3, n_sims=4, seed=SEED, alpha=0.25
    )
    assert c_val == pytest.approx(3.25, abs=1e-12)


def test_simulate_peeking_k1_nominal_level() -> None:
    """Verify K=1 FPR lies within 0.05 +/- 3*MC_SE ([0.044, 0.056]) for n_sims=20_000."""
    res = simulate_peeking(p=0.106, n_per_arm=20_000, k_looks=1, n_sims=20_000, seed=1)
    assert 0.044 <= res["fpr"] <= 0.056
    expected_se = math.sqrt(res["fpr"] * (1.0 - res["fpr"]) / 20_000)
    assert res["mc_se"] == pytest.approx(expected_se, abs=1e-12)


def test_simulate_peeking_fpr_increases_with_k() -> None:
    """Verify FPR increases monotonically across K in {1, 2, 5, 10, 20} with same seed."""
    ks = [1, 2, 5, 10, 20]
    fprs = [
        simulate_peeking(p=0.1, n_per_arm=20_000, k_looks=k, n_sims=10_000, seed=SEED)["fpr"]
        for k in ks
    ]
    for earlier, later in zip(fprs, fprs[1:]):
        assert earlier < later


def test_simulate_peeking_matches_armitage_reference() -> None:
    """Verify K=5 and K=10 FPR match Armitage (1969) reference ranges for large n_per_arm."""
    res_k5 = simulate_peeking(p=0.1, n_per_arm=20_000, k_looks=5, n_sims=20_000, seed=SEED)
    res_k10 = simulate_peeking(p=0.1, n_per_arm=20_000, k_looks=10, n_sims=20_000, seed=SEED)
    assert 0.130 <= res_k5["fpr"] <= 0.155
    assert 0.180 <= res_k10["fpr"] <= 0.207


def test_calibrate_pocock_constant_and_independent_verification() -> None:
    """Verify Pocock K=10 threshold lies in [2.50, 2.61] and verifies in [0.043, 0.057]."""
    c = calibrate_pocock_constant(p=0.1, n_per_arm=20_000, k_looks=10, n_sims=20_000, seed=SEED)
    assert 2.50 <= c <= 2.61

    verify = simulate_peeking(
        p=0.1, n_per_arm=20_000, k_looks=10, n_sims=20_000, seed=SEED + 1, z_crit=c
    )
    assert 0.043 <= verify["fpr"] <= 0.057


def test_peeking_input_validation() -> None:
    """Verify invalid arguments raise ValueError."""
    with pytest.raises(ValueError):
        z_unpooled(5, 0, 5, 10)
    with pytest.raises(ValueError):
        z_unpooled(11, 10, 5, 10)
    with pytest.raises(ValueError):
        split_batches(n_per_arm=4, k_looks=5)
    with pytest.raises(ValueError):
        simulate_z_paths(p=1.2, n_per_arm=100, k_looks=5, n_sims=10, seed=SEED)
    with pytest.raises(ValueError):
        simulate_peeking(p=0.1, n_per_arm=100, k_looks=5, n_sims=10, seed=SEED, z_crit=-1.0)
    with pytest.raises(ValueError):
        calibrate_pocock_constant(
            p=0.1, n_per_arm=100, k_looks=5, n_sims=10, seed=SEED, alpha=1.0
        )
