"""Unit tests for random baseline and treated-only LightGBM response model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uplift_ab.baselines import fit_pair_response_model, fit_response_model, random_scores
import uplift_ab.baselines as baselines_mod
from uplift_ab.config import SEED


def test_random_scores_reproducible_and_bounded() -> None:
    """Verify random_scores is deterministic for same seed and differs across seeds."""
    s1 = random_scores(500, seed=SEED)
    s2 = random_scores(500, seed=SEED)
    s3 = random_scores(500, seed=SEED + 1)

    assert s1.shape == (500,)
    assert np.all((s1 >= 0.0) & (s1 < 1.0))
    assert np.array_equal(s1, s2)
    assert not np.array_equal(s1, s3)


def test_fit_pair_response_model_uses_only_treated_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify response model trains and early-stops strictly on treatment == 1 rows."""
    rng = np.random.default_rng(SEED)
    n_tr, n_va = 600, 300

    def _make_pair(n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "recency": rng.integers(1, 13, size=n, dtype=np.int8),
                "history": rng.uniform(30.0, 500.0, size=n),
                "mens": rng.integers(0, 2, size=n, dtype=np.int8),
                "womens": rng.integers(0, 2, size=n, dtype=np.int8),
                "zip_code": pd.Categorical(rng.choice(["Urban", "Suburban", "Rural"], size=n)),
                "newbie": rng.integers(0, 2, size=n, dtype=np.int8),
                "channel": pd.Categorical(rng.choice(["Phone", "Web", "Multichannel"], size=n)),
                "treatment": rng.integers(0, 2, size=n, dtype=np.int8),
                "visit": rng.integers(0, 2, size=n, dtype=np.int8),
            }
        )

    tr_df = _make_pair(n_tr)
    va_df = _make_pair(n_va)

    observed_counts: dict[str, int] = {}
    orig_fit = fit_response_model

    def _spy_fit(X_tr, y_tr, X_va, y_va, seed=SEED):
        observed_counts["n_tr_seen"] = len(X_tr)
        observed_counts["n_va_seen"] = len(X_va)
        return orig_fit(X_tr, y_tr, X_va, y_va, seed=seed)

    monkeypatch.setattr(baselines_mod, "fit_response_model", _spy_fit)

    model, n_tr_treated, n_va_treated = fit_pair_response_model(tr_df, va_df, outcome="visit", seed=SEED)

    expected_tr = int((tr_df["treatment"] == 1).sum())
    expected_va = int((va_df["treatment"] == 1).sum())
    assert n_tr_treated == expected_tr
    assert n_va_treated == expected_va
    assert observed_counts["n_tr_seen"] == expected_tr
    assert observed_counts["n_va_seen"] == expected_va
    assert expected_tr < len(tr_df)
    assert expected_va < len(va_df)
    assert model.best_iteration_ >= 1


def test_fit_response_model_predictions_valid_and_reproducible() -> None:
    """Verify fitted LightGBM outputs valid probabilities in [0, 1] and reproduces by seed."""
    rng = np.random.default_rng(7)
    X_tr = pd.DataFrame(
        {
            "recency": rng.integers(1, 13, size=400),
            "history": rng.uniform(30.0, 500.0, size=400),
            "mens": rng.integers(0, 2, size=400),
            "womens": rng.integers(0, 2, size=400),
            "zip_code": pd.Categorical(rng.choice(["Urban", "Rural"], size=400)),
            "newbie": rng.integers(0, 2, size=400),
            "channel": pd.Categorical(rng.choice(["Phone", "Web"], size=400)),
        }
    )
    y_tr = (X_tr["recency"] <= 4).astype(np.int8).to_numpy()
    X_va = X_tr.iloc[:150].copy()
    y_va = y_tr[:150].copy()

    m1 = fit_response_model(X_tr, y_tr, X_va, y_va, seed=SEED)
    m2 = fit_response_model(X_tr, y_tr, X_va, y_va, seed=SEED)

    p1 = m1.predict_proba(X_va)[:, 1]
    p2 = m2.predict_proba(X_va)[:, 1]

    assert p1.shape == (150,)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    assert np.allclose(p1, p2)
