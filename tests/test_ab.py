"""Unit tests for core A/B testing functions and SQL 03_outcome_by_arm."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from uplift_ab.ab import (
    Z,
    adjust_pvalues,
    diff_mean_welch_bootstrap,
    diff_prop_ci,
    lin_adjusted_effect,
    mde_two_sample,
    n_per_arm_for_effect,
    rel_lift_ci,
)
from uplift_ab.config import HILLSTROM_CSV, SEED
from uplift_ab.data import load_hillstrom
from uplift_ab.db import connect, run_sql_file


def test_diff_prop_ci_hand_calculated() -> None:
    """Verify diff_prop_ci matches hand calculation for (60/100 vs 50/100).

    Hand calculation:
        p_t = 0.60, p_c = 0.50 -> diff = 0.10.
        SE = sqrt(0.6*0.4/100 + 0.5*0.5/100) = sqrt(0.0024 + 0.0025) = sqrt(0.0049) = 0.07.
        Z = norm.ppf(0.975) ~= 1.959964.
        CI = 0.10 +/- 1.959964 * 0.07 = [-0.037197, 0.237197].
        z = 0.10 / 0.07 = 1.428571...
        p_value = 2 * (1 - Phi(|z|)) ~= 0.153127.
    """
    res = diff_prop_ci(60, 100, 50, 100)
    assert res["p_t"] == pytest.approx(0.6, abs=1e-12)
    assert res["p_c"] == pytest.approx(0.5, abs=1e-12)
    assert res["diff"] == pytest.approx(0.1, abs=1e-12)
    assert res["se"] == pytest.approx(0.07, abs=1e-12)
    assert res["ci_low"] == pytest.approx(0.1 - Z * 0.07, abs=1e-6)
    assert res["ci_high"] == pytest.approx(0.1 + Z * 0.07, abs=1e-6)
    assert res["ci_low"] == pytest.approx(-0.037197, abs=1e-6)
    assert res["ci_high"] == pytest.approx(0.237197, abs=1e-6)
    assert res["z"] == pytest.approx(1.428571, abs=1e-6)
    assert res["p_value"] == pytest.approx(0.153127, abs=1e-6)


def test_rel_lift_ci_hand_calculated() -> None:
    """Verify rel_lift_ci matches hand delta-method calculation for (60/100 vs 50/100).

    Hand calculation:
        lift = 0.6 / 0.5 - 1 = 0.2.
        Var = (1 / 0.25) * 0.0024 + (0.36 / 0.0625) * 0.0025 = 0.0096 + 0.0144 = 0.024.
        SE = sqrt(0.024) ~= 0.154919.
        CI = 0.2 +/- 1.959964 * 0.154919 ~= [-0.103636, 0.503636].
    """
    res = rel_lift_ci(60, 100, 50, 100)
    expected_se = math.sqrt(0.024)
    assert res["lift"] == pytest.approx(0.2, abs=1e-12)
    assert res["se"] == pytest.approx(expected_se, abs=1e-12)
    assert res["se"] == pytest.approx(0.154919, abs=1e-6)
    assert res["ci_low"] == pytest.approx(-0.103636, abs=1e-6)
    assert res["ci_high"] == pytest.approx(0.503636, abs=1e-6)


def test_mde_two_sample_hand_calculated() -> None:
    """Verify mde_two_sample matches hand calculation.

    Hand calculation:
        var = 0.25, n_t = 100, n_c = 100, alpha = 0.05, power = 0.8.
        (z_0.975 + z_0.8) * sqrt(0.25 * (1/100 + 1/100))
        = 2.8015852 * sqrt(0.005) ~= 0.198102.
    """
    mde = mde_two_sample(var=0.25, n_t=100, n_c=100)
    assert mde == pytest.approx(0.198102, abs=1e-6)


def test_n_per_arm_for_effect_hand_calculated() -> None:
    """Verify n_per_arm_for_effect matches hand calculation for conversion delta = 0.001.

    Hand calculation:
        var = 0.01 * 0.99 = 0.0099, delta = 0.001.
        n_exact = 2.8015852^2 * 2 * 0.0099 / 1e-6 = 155407.8... -> ceil = 155408.
    """
    n_req = n_per_arm_for_effect(var=0.01 * 0.99, delta=0.001)
    assert n_req == 155408


def test_adjust_pvalues_holm_and_bh_hand_calculated() -> None:
    """Verify Holm and Benjamini-Hochberg adjustments match hand calculations."""
    # Holm: 0.01*2 = 0.02; max(0.02, 0.04*1) = 0.04
    holm_adj = adjust_pvalues([0.01, 0.04], method="holm")
    assert holm_adj == pytest.approx([0.02, 0.04], abs=1e-12)

    # BH: 0.01*4/1=0.04, 0.02*4/2=0.04, 0.03*4/3=0.04, 0.5*4/4=0.5 -> cummin from right
    bh_adj = adjust_pvalues([0.01, 0.02, 0.03, 0.5], method="fdr_bh")
    assert bh_adj == pytest.approx([0.04, 0.04, 0.04, 0.5], abs=1e-12)

    # Check unsorted input preserves original order
    bh_unsorted = adjust_pvalues([0.5, 0.02, 0.01, 0.03], method="fdr_bh")
    assert bh_unsorted == pytest.approx([0.5, 0.04, 0.04, 0.04], abs=1e-12)


def test_diff_mean_welch_bootstrap_reproducible_and_shift() -> None:
    """Verify bootstrap reproducibility with seed and exact location-shift behavior."""
    rng = np.random.default_rng(SEED)
    y_c = rng.exponential(scale=2.0, size=200)
    y_t = y_c + 1.0

    res1 = diff_mean_welch_bootstrap(y_t, y_c, n_boot=500, seed=SEED)
    res2 = diff_mean_welch_bootstrap(y_t, y_c, n_boot=500, seed=SEED)

    assert res1["diff"] == pytest.approx(1.0, abs=1e-12)
    assert res1["ci_low"] == pytest.approx(res2["ci_low"], abs=1e-12)
    assert res1["ci_high"] == pytest.approx(res2["ci_high"], abs=1e-12)
    assert res1["ci_low"] <= 1.0 <= res1["ci_high"]
    assert res1["n_boot"] == 500
    assert res1["seed"] == SEED


def test_lin_adjusted_effect_reduces_se_and_recovers_tau() -> None:
    """Verify Lin adjustment recovers tau ~= 2 and reduces SE vs unadjusted diff in means."""
    rng = np.random.default_rng(SEED)
    n = 2000
    x = rng.normal(loc=5.0, scale=2.0, size=n)
    t = rng.binomial(n=1, p=0.5, size=n)
    noise = rng.normal(loc=0.0, scale=1.0, size=n)
    y = 2.0 * t + 3.0 * x + noise

    df = pd.DataFrame({"y": y, "t": t, "x": x})
    res = lin_adjusted_effect(df, outcome="y", treat_col="t", covariates=["x"])

    assert res["n"] == n
    assert res["ci_low"] <= 2.0 <= res["ci_high"]
    assert res["tau"] == pytest.approx(2.0, abs=0.15)

    y_t = df.loc[df["t"] == 1, "y"].to_numpy()
    y_c = df.loc[df["t"] == 0, "y"].to_numpy()
    se_unadj = math.sqrt(np.var(y_t, ddof=1) / len(y_t) + np.var(y_c, ddof=1) / len(y_c))
    assert res["se"] < se_unadj


def test_lin_adjusted_effect_with_categorical_covariates() -> None:
    """Verify lin_adjusted_effect handles categorical covariates via drop-first dummies."""
    rng = np.random.default_rng(SEED)
    n = 300
    cat = pd.Categorical(rng.choice(["A", "B", "C"], size=n))
    t = rng.binomial(n=1, p=0.5, size=n)
    cat_effect = np.where(cat == "B", 2.0, np.where(cat == "C", -2.0, 0.0))
    y = 1.5 * t + cat_effect + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame({"y": y, "t": t, "cat": cat})

    res = lin_adjusted_effect(df, outcome="y", treat_col="t", covariates=["cat"])
    assert res["n"] == n
    assert res["ci_low"] <= 1.5 <= res["ci_high"]


def test_sql_03_outcome_by_arm_matches_pandas() -> None:
    """Verify sql/03_outcome_by_arm.sql matches pandas aggregations within 1e-9."""
    if not HILLSTROM_CSV.exists():
        pytest.skip(f"Hillstrom CSV not found at {HILLSTROM_CSV}; run download_data.py first.")

    df = load_hillstrom(HILLSTROM_CSV)
    con = connect(HILLSTROM_CSV)
    try:
        sql_df = run_sql_file(con, "03_outcome_by_arm.sql")
    finally:
        con.close()

    pd_grouped = df.groupby("segment", observed=True)
    pd_n = pd_grouped.size()
    pd_visits = pd_grouped["visit"].sum()
    pd_conversions = pd_grouped["conversion"].sum()
    pd_spend_mean = pd_grouped["spend"].mean()
    pd_spend_var = pd_grouped["spend"].var(ddof=1)

    assert len(sql_df) == 3
    for _, row in sql_df.iterrows():
        seg = row["segment"]
        assert int(row["n"]) == int(pd_n[seg])
        assert int(row["visits"]) == int(pd_visits[seg])
        assert int(row["conversions"]) == int(pd_conversions[seg])
        assert float(row["spend_mean"]) == pytest.approx(float(pd_spend_mean[seg]), abs=1e-9)
        assert float(row["spend_var_samp"]) == pytest.approx(float(pd_spend_var[seg]), abs=1e-9)
