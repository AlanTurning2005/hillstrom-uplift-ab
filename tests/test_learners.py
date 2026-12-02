"""Unit tests for S/T/X meta-learners, CV tree-count selection, and response_cv."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from uplift_ab.config import SEED
from uplift_ab.learners import (
    _median_iteration,
    combine_x,
    cv_best_iteration,
    fit_response_cv,
    fit_s_learner,
    fit_t_learner,
    fit_x_learner,
    lgb_classifier_fit,
)
from uplift_ab.metrics import qini_coefficient


def _make_16_customer_df() -> pd.DataFrame:
    """Build the 16-customer hand-worked dataset from T-006 Layer 2."""
    rows = [
        # x=0, T=1 -> mean Y = 2/4 = 0.50
        (0, 1, 1),
        (0, 1, 1),
        (0, 1, 0),
        (0, 1, 0),
        # x=0, T=0 -> mean Y = 1/4 = 0.25
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 1),
        # x=1, T=1 -> mean Y = 3/4 = 0.75
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 0),
        # x=1, T=0 -> mean Y = 1/4 = 0.25
        (1, 0, 1),
        (1, 0, 0),
        (1, 0, 0),
        (1, 0, 0),
    ]
    return pd.DataFrame(rows, columns=["x", "treatment", "visit"])


def test_16_customer_hand_worked_s_t_x_learners() -> None:
    """Verify S, T, and X learners match exact hand calculation on 16 customers (T-006 Layer 2).

    Hand-worked table (16 customers, x in {0, 1}, 4 customers per (x, T) cell):
        | x | T | Y          | mean |
        |---|---|------------|------|
        | 0 | 1 | 1, 1, 0, 0 | 0.50 |
        | 0 | 0 | 0, 0, 0, 1 | 0.25 |
        | 1 | 1 | 1, 1, 1, 0 | 0.75 |
        | 1 | 0 | 1, 0, 0, 0 | 0.25 |

    With saturated unregularized decision trees predicting exact cell means:
        - S-learner:
            tau(0) = f(0, 1) - f(0, 0) = 0.50 - 0.25 = 0.25
            tau(1) = f(1, 1) - f(1, 0) = 0.75 - 0.25 = 0.50
        - T-learner:
            tau(0) = mu1(0) - mu0(0) = 0.50 - 0.25 = 0.25
            tau(1) = mu1(1) - mu0(1) = 0.75 - 0.25 = 0.50
        - X-learner (propensity e = 8/16 = 0.5):
            At x=0:
                D^1 on treated = [1-0.25, 1-0.25, 0-0.25, 0-0.25] -> mean = 0.25 -> tau1(0) = 0.25
                D^0 on control = [0.50-0, 0.50-0, 0.50-0, 0.50-1] -> mean = 0.25 -> tau0(0) = 0.25
                tau(0) = 0.5 * 0.25 + 0.5 * 0.25 = 0.25
            At x=1:
                D^1 on treated = [1-0.25, 1-0.25, 1-0.25, 0-0.25] -> mean = 0.50 -> tau1(1) = 0.50
                D^0 on control = [0.75-1, 0.75-0, 0.75-0, 0.75-0] -> mean = 0.50 -> tau0(1) = 0.50
                tau(1) = 0.5 * 0.50 + 0.5 * 0.50 = 0.50
    """
    df16 = _make_16_customer_df()
    eval_df = pd.DataFrame({"x": [0, 1]})

    fit_clf = lambda X, y: DecisionTreeClassifier(random_state=0).fit(X, y)
    fit_reg = lambda X, y: DecisionTreeRegressor(random_state=0).fit(X, y)

    s_model = fit_s_learner(df16, outcome="visit", fit_clf=fit_clf, feature_cols=["x"])
    t_model = fit_t_learner(df16, outcome="visit", fit_clf=fit_clf, feature_cols=["x"])
    x_model = fit_x_learner(df16, outcome="visit", fit_clf=fit_clf, fit_reg=fit_reg, feature_cols=["x"])

    expected = np.array([0.25, 0.50])
    assert np.allclose(s_model.predict_tau(eval_df), expected, atol=1e-9)
    assert np.allclose(t_model.predict_tau(eval_df), expected, atol=1e-9)
    assert np.allclose(x_model.predict_tau(eval_df), expected, atol=1e-9)
    assert x_model.propensity == pytest.approx(0.5, abs=1e-12)
    assert s_model.propensity is None
    assert t_model.propensity is None


def test_combine_x_hand_worked() -> None:
    """Verify X-learner propensity weighting e*tau0 + (1-e)*tau1 on scalar and array inputs."""
    assert combine_x(tau0=0.2, tau1=0.6, e=0.25) == pytest.approx(0.5, abs=1e-12)

    arr = combine_x(tau0=np.array([0.2, 0.0]), tau1=np.array([0.6, 0.4]), e=0.25)
    assert np.allclose(arr, np.array([0.5, 0.3]), atol=1e-12)


def test_s_learner_includes_and_toggles_treatment_column() -> None:
    """Verify S-learner adds 'treatment' during fit and toggles it to 1 then 0 at predict."""
    df16 = _make_16_customer_df()
    seen_fit_cols: list[list[str]] = []
    seen_pred_treatments: list[np.ndarray] = []

    class _SpyClassifier:
        classes_ = np.array([0, 1])

        def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_SpyClassifier":
            seen_fit_cols.append(list(X.columns))
            assert np.array_equal(X["treatment"].to_numpy(), df16["treatment"].to_numpy())
            return self

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            seen_pred_treatments.append(X["treatment"].to_numpy().copy())
            p1 = 0.1 + 0.2 * X["treatment"].to_numpy(dtype=float)
            return np.column_stack([1.0 - p1, p1])

    s_model = fit_s_learner(
        df16,
        outcome="visit",
        fit_clf=lambda X, y: _SpyClassifier().fit(X, y),
        feature_cols=["x"],
    )
    assert seen_fit_cols == [["x", "treatment"]]

    eval_df = pd.DataFrame({"x": [0, 1, 0]})
    tau_hat = s_model.predict_tau(eval_df)
    assert len(seen_pred_treatments) == 2
    assert np.array_equal(seen_pred_treatments[0], np.ones(3, dtype=np.int8))
    assert np.array_equal(seen_pred_treatments[1], np.zeros(3, dtype=np.int8))
    assert np.allclose(tau_hat, 0.2)


def test_t_and_x_learners_train_submodels_on_correct_arms() -> None:
    """Verify mu1/tau1 see only treated rows and mu0/tau0 see only control rows."""
    df16 = _make_16_customer_df()
    # Make arm sizes unequal (10 treated, 8 control) to verify exact row counts.
    extra_treated = df16.loc[df16["treatment"] == 1].iloc[:2].copy()
    unbalanced_df = pd.concat([df16, extra_treated], ignore_index=True)

    clf_counts: list[int] = []
    reg_counts: list[int] = []

    def spy_clf(X: pd.DataFrame, y: np.ndarray) -> DecisionTreeClassifier:
        clf_counts.append(len(X))
        return DecisionTreeClassifier(random_state=0).fit(X, y)

    def spy_reg(X: pd.DataFrame, y: np.ndarray) -> DecisionTreeRegressor:
        reg_counts.append(len(X))
        return DecisionTreeRegressor(random_state=0).fit(X, y)

    fit_t_learner(unbalanced_df, outcome="visit", fit_clf=spy_clf, feature_cols=["x"])
    assert clf_counts == [8, 10]  # mu0 on 8 control rows, mu1 on 10 treated rows

    clf_counts.clear()
    x_model = fit_x_learner(
        unbalanced_df,
        outcome="visit",
        fit_clf=spy_clf,
        fit_reg=spy_reg,
        feature_cols=["x"],
    )
    assert clf_counts == [8, 10]  # mu0 on control, mu1 on treated
    assert reg_counts == [10, 8]  # tau1 on treated, tau0 on control
    assert x_model.propensity == pytest.approx(10.0 / 18.0, abs=1e-12)


def test_median_iteration_hand_worked() -> None:
    """Verify hand-worked median rule including even-fold downward rounding."""
    assert _median_iteration([3, 5, 4, 10, 6]) == 5
    assert _median_iteration([2, 5]) == 3


def test_cv_best_iteration_disjoint_folds_cover_all_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CV folds partition all rows disjointly and deterministically by seed."""
    rng = np.random.default_rng(10)
    n = 100
    X = pd.DataFrame({"x1": rng.random(n), "x2": rng.random(n)})
    y = rng.binomial(1, 0.3, size=n)

    seen_eval_indices: list[np.ndarray] = []

    class _FakeLGBM:
        def __init__(self, **kwargs: object) -> None:
            self.best_iteration_ = 7

        def fit(
            self,
            X_tr: pd.DataFrame,
            y_tr: np.ndarray,
            eval_X: pd.DataFrame | None = None,
            eval_y: np.ndarray | None = None,
            callbacks: object = None,
        ) -> "_FakeLGBM":
            assert eval_X is not None
            assert len(X_tr) + len(eval_X) == n
            assert set(X_tr.index).isdisjoint(set(eval_X.index))
            seen_eval_indices.append(eval_X.index.to_numpy())
            return self

    monkeypatch.setattr("uplift_ab.learners.lgb.LGBMClassifier", _FakeLGBM)

    res1 = cv_best_iteration(X, y, kind="classifier", seed=SEED, n_folds=5)
    assert len(seen_eval_indices) == 5
    all_val = np.concatenate(seen_eval_indices)
    assert len(all_val) == n
    assert np.array_equal(np.sort(all_val), np.arange(n))
    assert res1["best_iteration"] == 7
    assert res1["fold_iterations"] == [7, 7, 7, 7, 7]
    assert res1["hit_cap"] is False

    seen_eval_indices.clear()
    res2 = cv_best_iteration(X, y, kind="classifier", seed=SEED, n_folds=5)
    assert res1 == res2


def test_cv_best_iteration_noise_vs_signal_intuition() -> None:
    """Verify random noise stops early (<= 20 trees) while signal trains longer."""
    rng = np.random.default_rng(SEED)
    n = 12_800
    X = pd.DataFrame({f"x{i}": rng.random(n) for i in range(1, 6)})

    y_noise = rng.binomial(1, 0.15, size=n).astype(np.int8)
    p_sig = np.clip(0.05 + 0.3 * X["x1"].to_numpy(), 0.0, 1.0)
    y_sig = rng.binomial(1, p_sig).astype(np.int8)

    res_noise_1 = cv_best_iteration(X, y_noise, kind="classifier", seed=SEED)
    res_noise_2 = cv_best_iteration(X, y_noise, kind="classifier", seed=SEED)
    res_sig = cv_best_iteration(X, y_sig, kind="classifier", seed=SEED)

    assert res_noise_1 == res_noise_2
    assert res_noise_1["best_iteration"] <= 20
    assert res_sig["best_iteration"] > res_noise_1["best_iteration"]


def test_lgb_classifier_fit_refits_full_rows_with_median_trees() -> None:
    """Verify lgb_classifier_fit refits on all rows with n_estimators == best_iteration."""
    rng = np.random.default_rng(7)
    n = 1_500
    X = pd.DataFrame({"x1": rng.random(n), "x2": rng.random(n)})
    y = rng.binomial(1, 0.1 + 0.3 * X["x1"].to_numpy()).astype(np.int8)

    model = lgb_classifier_fit(X, y, seed=SEED)
    assert hasattr(model, "cv_info_")
    expected_trees = model.cv_info_["best_iteration"]
    assert model.get_params()["n_estimators"] == expected_trees
    assert model.booster_.num_trees() == expected_trees
    assert model.n_features_in_ == 2


def test_learners_recover_signal_and_are_reproducible() -> None:
    """Verify T and X learners achieve corr(tau_hat, tau) > 0.5 and beat random Qini."""
    rng = np.random.default_rng(SEED)
    n = 20_000
    x1 = rng.binomial(1, 0.5, size=n)
    x2 = rng.random(n)
    t = rng.binomial(1, 0.5, size=n).astype(np.int8)
    p0 = 0.1 + 0.1 * x2
    tau_true = 0.15 * x1
    y = rng.binomial(1, np.clip(p0 + t * tau_true, 0.0, 1.0)).astype(np.int8)

    df = pd.DataFrame({"x1": x1, "x2": x2, "treatment": t, "visit": y})
    train_df = df.iloc[:14_000].reset_index(drop=True)
    eval_df = df.iloc[14_000:].reset_index(drop=True)
    tau_eval = tau_true[14_000:]
    y_eval = eval_df["visit"].to_numpy()
    t_eval = eval_df["treatment"].to_numpy()

    s_1 = fit_s_learner(train_df, outcome="visit", seed=SEED, feature_cols=["x1", "x2"])
    s_2 = fit_s_learner(train_df, outcome="visit", seed=SEED, feature_cols=["x1", "x2"])
    t_1 = fit_t_learner(train_df, outcome="visit", seed=SEED, feature_cols=["x1", "x2"])
    x_1 = fit_x_learner(train_df, outcome="visit", seed=SEED, feature_cols=["x1", "x2"])
    r_1 = fit_response_cv(train_df, outcome="visit", seed=SEED, feature_cols=["x1", "x2"])

    tau_s1 = s_1.predict_tau(eval_df)
    tau_s2 = s_2.predict_tau(eval_df)
    tau_t = t_1.predict_tau(eval_df)
    tau_x = x_1.predict_tau(eval_df)
    score_r = r_1.predict_tau(eval_df)

    assert np.array_equal(tau_s1, tau_s2)
    assert score_r.shape == (len(eval_df),)

    rand_scores = rng.random(len(eval_df))
    q_rand = qini_coefficient(y_eval, t_eval, rand_scores)

    for tau_hat in (tau_t, tau_x):
        corr = float(np.corrcoef(tau_hat, tau_eval)[0, 1])
        q_val = qini_coefficient(y_eval, t_eval, tau_hat)
        assert corr > 0.5
        assert q_val > q_rand
