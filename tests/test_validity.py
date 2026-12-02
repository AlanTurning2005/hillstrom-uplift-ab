"""Hand-calculated unit tests for SRM and SMD validity diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from uplift_ab.validity import balance_table, smd, srm_test


def test_srm_hand_calculated_case() -> None:
    """Verify srm_test matches hand calculation for counts {A: 10, B: 20, C: 30}.

    Hand calculation:
        N = 10 + 20 + 30 = 60; ratios = 1/3 each -> E = 20 per arm.
        chi2 = (10 - 20)^2 / 20 + (20 - 20)^2 / 20 + (30 - 20)^2 / 20
             = (100 + 0 + 100) / 20 = 10.0.
        df = 3 - 1 = 2.
        For df = 2, P(chi2_2 >= x) = exp(-x / 2), so p = exp(-10 / 2) = exp(-5) ~= 0.006737947.
        With alpha = 0.001 -> alarm is False; with alpha = 0.01 -> alarm is True.
    """
    counts = {"A": 10, "B": 20, "C": 30}
    ratios = {"A": 1.0 / 3.0, "B": 1.0 / 3.0, "C": 1.0 / 3.0}

    res_strict = srm_test(counts, ratios, alpha=0.001)
    assert res_strict.observed == counts
    assert res_strict.expected == pytest.approx({"A": 20.0, "B": 20.0, "C": 20.0}, abs=1e-12)
    assert res_strict.chi2 == pytest.approx(10.0, abs=1e-12)
    assert res_strict.df == 2
    assert res_strict.p_value == pytest.approx(math.exp(-5.0), abs=1e-9)
    assert res_strict.alarm is False

    res_loose = srm_test(counts, ratios, alpha=0.01)
    assert res_loose.alarm is True


def test_srm_invalid_inputs_raise() -> None:
    """Verify srm_test raises ValueError when ratios do not sum to 1 or keys mismatch."""
    with pytest.raises(ValueError, match="sum to 1.0"):
        srm_test({"A": 10, "B": 20}, {"A": 0.5, "B": 0.6})

    with pytest.raises(ValueError, match="same keys"):
        srm_test({"A": 10, "B": 20}, {"A": 0.5, "C": 0.5})


def test_smd_continuous_hand_calculated() -> None:
    """Verify continuous SMD matches hand calculation with ddof=1.

    Hand calculation:
        x_t = [1, 2, 3] -> mean = 2, s_t^2 = ((1-2)^2 + 0 + (3-2)^2) / (3 - 1) = 1.0.
        x_c = [2, 3, 4] -> mean = 3, s_c^2 = ((2-3)^2 + 0 + (4-3)^2) / (3 - 1) = 1.0.
        d = (2 - 3) / sqrt((1.0 + 1.0) / 2) = -1.0 / 1.0 = -1.0.
    """
    x_t = np.array([1.0, 2.0, 3.0])
    x_c = np.array([2.0, 3.0, 4.0])
    assert smd(x_t, x_c, binary=False) == pytest.approx(-1.0, abs=1e-12)


def test_smd_binary_hand_calculated() -> None:
    """Verify binary SMD matches hand calculation using Bernoulli variances.

    Hand calculation:
        x_t = [1, 0, 1, 0] -> p_T = 0.5, p_T*(1 - p_T) = 0.25.
        x_c = [1, 0, 0, 0] -> p_C = 0.25, p_C*(1 - p_C) = 0.1875.
        d = (0.5 - 0.25) / sqrt((0.25 + 0.1875) / 2) = 0.25 / sqrt(0.21875) ~= 0.5345224838.
    """
    x_t = np.array([1, 0, 1, 0])
    x_c = np.array([1, 0, 0, 0])
    expected = 0.25 / math.sqrt(0.21875)
    assert smd(x_t, x_c, binary=True) == pytest.approx(expected, abs=1e-9)


def test_smd_constant_groups_edge_cases() -> None:
    """Verify zero-denominator handling when both groups are constant."""
    assert smd(np.array([5.0, 5.0, 5.0]), np.array([5.0, 5.0, 5.0]), binary=False) == 0.0
    assert smd(np.array([1, 1]), np.array([1, 1]), binary=True) == 0.0
    assert math.isinf(smd(np.array([1, 1]), np.array([0, 0]), binary=True))
    assert math.isinf(smd(np.array([2.0, 2.0]), np.array([3.0, 3.0]), binary=False))


def test_balance_table_hand_calculated() -> None:
    """Verify balance_table computes expected schema and values on a small summary table."""
    summary = pd.DataFrame(
        [
            {"segment": "T", "x_mean": 2.0, "x_var_samp": 1.0, "b": 0.5},
            {"segment": "C", "x_mean": 3.0, "x_var_samp": 1.0, "b": 0.25},
        ]
    )
    out = balance_table(summary, treated="T", control="C", n={"T": 3, "C": 4})
    assert list(out.columns) == [
        "comparison",
        "covariate",
        "kind",
        "mean_treated",
        "mean_control",
        "smd",
        "abs_smd_ge_0_1",
    ]
    assert out["comparison"].tolist() == ["T vs C", "T vs C"]
    assert out["covariate"].tolist() == ["x", "b"]
    assert out["kind"].tolist() == ["continuous", "binary"]
    assert float(out.loc[0, "smd"]) == pytest.approx(-1.0, abs=1e-12)
    assert float(out.loc[1, "smd"]) == pytest.approx(0.25 / math.sqrt(0.21875), abs=1e-9)
    assert out["abs_smd_ge_0_1"].tolist() == [True, True]
