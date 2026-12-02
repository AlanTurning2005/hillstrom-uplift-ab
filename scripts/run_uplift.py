"""Train S/T/X meta-learners with CV tree-count selection and evaluate on valid split."""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uplift_ab.baselines import fit_pair_response_model, random_scores
from uplift_ab.config import REPORTS, SEED
from uplift_ab.features import FEATURES, make_X
from uplift_ab.learners import (
    FittedLearner,
    fit_response_cv,
    fit_s_learner,
    fit_t_learner,
    fit_x_learner,
)
from uplift_ab.metrics import (
    bootstrap_qini_ci,
    paired_bootstrap_qini_diff,
    qini_coefficient,
    qini_curve,
    uplift_by_decile,
)
from uplift_ab.split import load_split_frame, pair_frame

N_BOOT: int = 1000
LEARNER_NAMES: tuple[str, ...] = ("s_learner", "t_learner", "x_learner")
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Womens E-Mail vs No E-Mail", "Womens E-Mail", "primary"),
    ("Mens E-Mail vs No E-Mail", "Mens E-Mail", "exploratory"),
)
SELECTION_RULE: str = "highest_valid_qini_among_s_t_x_learners"


def _run_semisynthetic_learners(train_df: pd.DataFrame) -> pd.DataFrame:
    """Validate S/T/X learners on semi-synthetic train features (70/30 split, SEED+1)."""
    X_feat = make_X(train_df)
    n = len(X_feat)

    womens = train_df["womens"].to_numpy(dtype=np.int8)
    recency = train_df["recency"].to_numpy(dtype=np.int8)
    newbie = train_df["newbie"].to_numpy(dtype=np.int8)
    channel = X_feat["channel"].astype(str).to_numpy()
    history = X_feat["history"].to_numpy(dtype=float)

    tau = (
        0.10 * ((womens == 1) & (recency <= 4))
        - 0.04 * ((newbie == 1) & (channel == "Phone"))
    )
    p0 = 0.06 + 0.08 * (channel == "Web") + 0.04 * (history > 300.0)

    # Same DGP rng stream and draw order as T-005 (run_baselines.py)
    dgp_rng = np.random.default_rng(SEED)
    t_sim = dgp_rng.binomial(1, 0.5, size=n).astype(np.int8)
    y_prob = np.clip(p0 + t_sim * tau, 0.0, 1.0)
    y_sim = dgp_rng.binomial(1, y_prob).astype(np.int8)

    sim_df = train_df[FEATURES].copy()
    sim_df["treatment"] = t_sim
    sim_df["visit"] = y_sim

    # Independent RNG stream for 70/30 split inside train features
    split_rng = np.random.default_rng(SEED + 1)
    perm = split_rng.permutation(n)
    n_tr = int(0.7 * n)
    tr_idx = perm[:n_tr]
    ev_idx = perm[n_tr:]

    sim_tr = sim_df.iloc[tr_idx].reset_index(drop=True)
    sim_ev = sim_df.iloc[ev_idx].reset_index(drop=True)
    tau_ev = tau[ev_idx]
    y_ev = sim_ev["visit"].to_numpy(dtype=np.int8)
    t_ev = sim_ev["treatment"].to_numpy(dtype=np.int8)

    rows: list[dict[str, object]] = [
        {
            "model": "tau_true",
            "qini": qini_coefficient(y_ev, t_ev, tau_ev),
            "corr_tau": 1.0,
            "rmse_tau": 0.0,
            "tau_hat_mean": float(np.mean(tau_ev)),
            "tau_hat_sd": float(np.std(tau_ev, ddof=1)),
        }
    ]

    fitters = (
        fit_s_learner(sim_tr, outcome="visit", seed=SEED),
        fit_t_learner(sim_tr, outcome="visit", seed=SEED),
        fit_x_learner(sim_tr, outcome="visit", seed=SEED),
    )
    for learner in fitters:
        tau_hat = learner.predict_tau(sim_ev)
        corr_val = (
            float(np.corrcoef(tau_hat, tau_ev)[0, 1])
            if np.std(tau_hat) > 0.0
            else float("nan")
        )
        rmse_val = float(np.sqrt(np.mean((tau_hat - tau_ev) ** 2)))
        rows.append(
            {
                "model": learner.name,
                "qini": qini_coefficient(y_ev, t_ev, tau_hat),
                "corr_tau": corr_val,
                "rmse_tau": rmse_val,
                "tau_hat_mean": float(np.mean(tau_hat)),
                "tau_hat_sd": float(np.std(tau_hat, ddof=1)),
            }
        )

    return pd.DataFrame(rows)


def _build_top_profile(
    va_pair: pd.DataFrame,
    tau_hat: np.ndarray,
) -> pd.DataFrame:
    """Compare covariate profile of top 10% predicted uplift vs remaining 90%."""
    order = np.argsort(-tau_hat, kind="mergesort")
    chunks = np.array_split(order, 10)
    top_idx = chunks[0]
    rest_idx = np.concatenate(chunks[1:])

    channels = sorted(va_pair["channel"].astype(str).unique().tolist())
    zips = sorted(va_pair["zip_code"].astype(str).unique().tolist())

    rows: list[dict[str, object]] = []
    for grp_name, idx in (("top_10pct", top_idx), ("rest_90pct", rest_idx)):
        sub = va_pair.iloc[idx]
        row: dict[str, object] = {
            "group": grp_name,
            "n": int(len(sub)),
            "mean_recency": float(sub["recency"].mean()),
            "mean_history": float(sub["history"].mean()),
            "share_mens": float(sub["mens"].mean()),
            "share_womens": float(sub["womens"].mean()),
            "share_newbie": float(sub["newbie"].mean()),
        }
        ch_vals = sub["channel"].astype(str)
        for ch in channels:
            row[f"share_channel_{ch}"] = float((ch_vals == ch).mean())
        zp_vals = sub["zip_code"].astype(str)
        for zp in zips:
            row[f"share_zip_{zp}"] = float((zp_vals == zp).mean())
        rows.append(row)

    return pd.DataFrame(rows)


def _save_qini_models_plot(
    models_df: pd.DataFrame,
    panel_curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    output_path: Path,
) -> None:
    """Plot 2-panel Qini curves on valid split (Primary Womens vs Exploratory Mens)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), sharey=False)

    styles = {
        "s_learner": ("#9467bd", "-", 2.0, "S-learner"),
        "t_learner": ("#ff7f0e", "-", 2.0, "T-learner"),
        "x_learner": ("#d62728", "-", 2.1, "X-learner"),
        "response_cv": ("#1f77b4", "-.", 1.9, "Response (CV)"),
        "random": ("#7f7f7f", "-", 1.3, "Random score"),
    }

    for ax, (pair_name, _, pair_role) in zip(axes, PAIRS):
        curves = panel_curves[pair_name]
        sub_q = models_df.loc[models_df["pair"] == pair_name].set_index("model")

        n_end = 0
        q_end = 0.0
        for model_name in ("s_learner", "t_learner", "x_learner", "response_cv", "random"):
            x_pts, q_pts = curves[model_name]
            color, ls, lw, base_label = styles[model_name]
            q_val = float(sub_q.loc[model_name, "qini"])
            ax.plot(
                x_pts,
                q_pts,
                color=color,
                linestyle=ls,
                linewidth=lw,
                label=f"{base_label} (Qini = {q_val:.4f})",
            )
            n_end = int(x_pts[-1])
            q_end = float(q_pts[-1])

        ax.plot(
            [0, n_end],
            [0.0, q_end],
            color="#222222",
            linestyle="--",
            linewidth=1.2,
            label="Random diagonal",
        )

        role_tag = "Primary" if pair_role == "primary" else "exploratory (D-007)"
        ax.set_title(f"{pair_name}\n[{role_tag}]", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Customers Targeted (k, Valid Split)", fontsize=9.5)
        ax.set_ylabel("Incremental Visits Q(k)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", frameon=True, fontsize=8.2)

    fig.suptitle(
        "Hillstrom Valid Split: S/T/X Meta-Learners vs Response (CV) and Random",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_tau_hist_plot(
    primary_tau: dict[str, np.ndarray],
    observed_ate: float,
    output_path: Path,
) -> None:
    """Plot stacked histograms of valid tau_hat for S, T, X on primary pair with shared x-axis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_vals = np.concatenate([primary_tau[m] for m in LEARNER_NAMES])
    lo, hi = float(np.min(all_vals)), float(np.max(all_vals))
    pad = 0.05 * max(hi - lo, 1e-4)
    bins = np.linspace(lo - pad, hi + pad, 60)

    fig, axes = plt.subplots(3, 1, figsize=(8.8, 7.6), sharex=True)
    meta = (
        ("s_learner", "S-learner", "#9467bd"),
        ("t_learner", "T-learner", "#ff7f0e"),
        ("x_learner", "X-learner", "#d62728"),
    )
    for ax, (key, title, color) in zip(axes, meta):
        vals = primary_tau[key]
        mean_val = float(np.mean(vals))
        sd_val = float(np.std(vals, ddof=1))
        ax.hist(vals, bins=bins, color=color, alpha=0.72, edgecolor="white", linewidth=0.4)
        ax.axvline(
            observed_ate,
            color="#111111",
            linestyle="--",
            linewidth=1.6,
            label=f"Observed ATE = {observed_ate:.4f}",
        )
        ax.axvline(
            0.0,
            color="#666666",
            linestyle=":",
            linewidth=1.1,
            label="Zero uplift (0.0)",
        )
        ax.set_ylabel("Customers", fontsize=9.2)
        ax.set_title(
            f"{title} (mean = {mean_val:.4f}, sd = {sd_val:.4f})",
            fontsize=10.0,
            fontweight="bold",
            loc="left",
        )
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="upper right", frameon=True, fontsize=8.3)

    axes[-1].set_xlabel(r"Predicted CATE $\hat{\tau}(x)$ (Womens E-Mail vs No E-Mail, Valid)", fontsize=9.8)
    fig.suptitle(
        "Distribution of Predicted Uplift on Valid Split (Primary Pair)",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    """Run semi-synthetic learner check and valid-set Hillstrom evaluation/selection."""
    train_df = load_split_frame("train")
    valid_df = load_split_frame("valid")

    semisynth_df = _run_semisynthetic_learners(train_df)

    model_rows: list[dict[str, object]] = []
    cv_rows: list[dict[str, object]] = []
    diff_rows: list[dict[str, object]] = []
    decile_frames: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    panel_curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    primary_tau: dict[str, np.ndarray] = {}
    primary_ate: float = 0.0
    primary_va_pair: pd.DataFrame | None = None
    primary_chosen: str = ""

    for pair_name, treated_arm, pair_role in PAIRS:
        tr_pair = pair_frame(train_df, treated_arm=treated_arm, control_arm="No E-Mail")
        va_pair = pair_frame(valid_df, treated_arm=treated_arm, control_arm="No E-Mail")

        y_va = va_pair["visit"].to_numpy(dtype=np.int8)
        t_va = va_pair["treatment"].to_numpy(dtype=np.int8)
        X_va = make_X(va_pair)

        observed_ate = float(np.mean(y_va[t_va == 1]) - np.mean(y_va[t_va == 0]))

        # Baselines: random, response_es_valid (T-005 check only), response_cv (D-011)
        rand_scores = random_scores(len(va_pair), seed=SEED)
        resp_es_model, _, _ = fit_pair_response_model(tr_pair, va_pair, outcome="visit", seed=SEED)
        resp_es_scores = resp_es_model.predict_proba(X_va)[:, 1]
        resp_cv_learner = fit_response_cv(tr_pair, outcome="visit", seed=SEED)
        resp_cv_scores = resp_cv_learner.predict_tau(X_va)

        # Meta-learners (D-011: CV inside train only)
        fitted_learners: dict[str, FittedLearner] = {
            "s_learner": fit_s_learner(tr_pair, outcome="visit", seed=SEED),
            "t_learner": fit_t_learner(tr_pair, outcome="visit", seed=SEED),
            "x_learner": fit_x_learner(tr_pair, outcome="visit", seed=SEED),
        }

        all_scores: dict[str, np.ndarray] = {
            "random": rand_scores,
            "response_es_valid": resp_es_scores,
            "response_cv": resp_cv_scores,
        }
        for name, lrn in fitted_learners.items():
            all_scores[name] = lrn.predict_tau(X_va)

        if pair_role == "primary":
            primary_va_pair = va_pair
            primary_ate = observed_ate
            for name in LEARNER_NAMES:
                primary_tau[name] = all_scores[name]

        # Record CV iterations for D-011 models
        for mdl_obj in (
            resp_cv_learner,
            fitted_learners["s_learner"],
            fitted_learners["t_learner"],
            fitted_learners["x_learner"],
        ):
            for submodel_name, info in mdl_obj.cv_info.items():
                cv_rows.append(
                    {
                        "pair": pair_name,
                        "pair_role": pair_role,
                        "model": mdl_obj.name,
                        "submodel": submodel_name,
                        "best_iteration": int(info["best_iteration"]),
                        "fold_iterations": str(info["fold_iterations"]),
                        "hit_cap": bool(info["hit_cap"]),
                    }
                )

        # Evaluate Qini + CIs on valid
        learner_qinis: dict[str, float] = {}
        for mdl_name in (
            "random",
            "response_es_valid",
            "response_cv",
            "s_learner",
            "t_learner",
            "x_learner",
        ):
            sc = all_scores[mdl_name]
            ci = bootstrap_qini_ci(y_va, t_va, sc, n_boot=N_BOOT, seed=SEED)
            is_learner = mdl_name in LEARNER_NAMES
            if is_learner:
                learner_qinis[mdl_name] = float(ci["qini"])
                tau_mean = float(np.mean(sc))
                tau_sd = float(np.std(sc, ddof=1))
                share_neg = float(np.mean(sc < 0.0))
                prop = (
                    fitted_learners[mdl_name].propensity
                    if mdl_name == "x_learner"
                    else np.nan
                )
            else:
                tau_mean = np.nan
                tau_sd = np.nan
                share_neg = np.nan
                prop = np.nan

            model_rows.append(
                {
                    "pair": pair_name,
                    "pair_role": pair_role,
                    "model": mdl_name,
                    "qini": ci["qini"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "tau_mean": tau_mean,
                    "tau_sd": tau_sd,
                    "share_neg": share_neg,
                    "propensity": prop,
                }
            )

        model_rows.append(
            {
                "pair": pair_name,
                "pair_role": pair_role,
                "model": "observed_ate",
                "qini": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "tau_mean": observed_ate,
                "tau_sd": np.nan,
                "share_neg": np.nan,
                "propensity": np.nan,
            }
        )

        # Paired bootstrap Qini differences and decile tables for S/T/X
        beats_resp_lookup: dict[str, bool] = {}
        for lrn_name in LEARNER_NAMES:
            for versus_name in ("response_cv", "random"):
                d_res = paired_bootstrap_qini_diff(
                    y_va,
                    t_va,
                    all_scores[lrn_name],
                    all_scores[versus_name],
                    n_boot=N_BOOT,
                    seed=SEED,
                )
                diff_rows.append(
                    {
                        "pair": pair_name,
                        "pair_role": pair_role,
                        "model": lrn_name,
                        "versus": versus_name,
                        "diff": d_res["diff"],
                        "ci_low": d_res["ci_low"],
                        "ci_high": d_res["ci_high"],
                    }
                )
                if versus_name == "response_cv":
                    beats_resp_lookup[lrn_name] = bool(d_res["ci_low"] > 0.0)

            dec_df = uplift_by_decile(y_va, t_va, all_scores[lrn_name], n_bins=10)
            dec_df.insert(0, "model", lrn_name)
            dec_df.insert(0, "pair_role", pair_role)
            dec_df.insert(0, "pair", pair_name)
            decile_frames.append(dec_df)

        # Pre-registered selection rule: max valid Qini among {s_learner, t_learner, x_learner}
        chosen_model = max(LEARNER_NAMES, key=lambda m: learner_qinis[m])
        if pair_role == "primary":
            primary_chosen = chosen_model
        selection_rows.append(
            {
                "pair": pair_name,
                "pair_role": pair_role,
                "chosen_model": chosen_model,
                "valid_qini": learner_qinis[chosen_model],
                "rule": SELECTION_RULE,
                "beats_response_ci": beats_resp_lookup[chosen_model],
            }
        )

        panel_curves[pair_name] = {
            mdl_name: qini_curve(y_va, t_va, all_scores[mdl_name])
            for mdl_name in ("s_learner", "t_learner", "x_learner", "response_cv", "random")
        }

    assert primary_va_pair is not None
    top_profile_df = _build_top_profile(primary_va_pair, primary_tau[primary_chosen])

    models_df = pd.DataFrame(model_rows)
    cv_df = pd.DataFrame(cv_rows)
    diff_df = pd.DataFrame(diff_rows)
    deciles_df = pd.concat(decile_frames, ignore_index=True)
    selection_df = pd.DataFrame(selection_rows)

    tables_dir = REPORTS / "tables"
    figures_dir = REPORTS / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    semisynth_csv = tables_dir / "semisynth_learners.csv"
    models_csv = tables_dir / "uplift_models_valid.csv"
    cv_csv = tables_dir / "cv_iterations.csv"
    diff_csv = tables_dir / "qini_diff_valid.csv"
    deciles_csv = tables_dir / "uplift_decile_models_valid.csv"
    selection_csv = tables_dir / "model_selection.csv"
    profile_csv = tables_dir / "uplift_top_profile_valid.csv"
    qini_png = figures_dir / "qini_models_valid.png"
    hist_png = figures_dir / "tau_hist_valid.png"

    semisynth_df.to_csv(semisynth_csv, index=False)
    models_df.to_csv(models_csv, index=False)
    cv_df.to_csv(cv_csv, index=False)
    diff_df.to_csv(diff_csv, index=False)
    deciles_df.to_csv(deciles_csv, index=False)
    selection_df.to_csv(selection_csv, index=False)
    top_profile_df.to_csv(profile_csv, index=False)

    _save_qini_models_plot(models_df, panel_curves, qini_png)
    _save_tau_hist_plot(primary_tau, primary_ate, hist_png)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)

    print("=== Semi-Synthetic Learners Check (Train 70/30, SEED+1 split) ===")
    print(semisynth_df.to_string(index=False))
    print("\n=== Hillstrom Valid Qini & Tau Summary (B=1000, seed=42) ===")
    print(models_df.to_string(index=False))
    print("\n=== Paired Bootstrap Qini Differences on Valid (B=1000, seed=42) ===")
    print(diff_df.to_string(index=False))
    print("\n=== CV Selected Tree Counts (D-011, 5-fold inside Train) ===")
    print(cv_df.to_string(index=False))
    print("\n=== Model Selection on Valid (Pre-registered Rule) ===")
    print(selection_df.to_string(index=False))
    print(f"\n=== Top 10% Uplift Profile on Valid (Primary: {primary_chosen}) ===")
    print(top_profile_df.to_string(index=False))

    print(f"\nSaved: {semisynth_csv}")
    print(f"Saved: {models_csv}")
    print(f"Saved: {cv_csv}")
    print(f"Saved: {diff_csv}")
    print(f"Saved: {deciles_csv}")
    print(f"Saved: {selection_csv}")
    print(f"Saved: {profile_csv}")
    print(f"Saved: {qini_png}")
    print(f"Saved: {hist_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
