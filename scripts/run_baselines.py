"""Verify Qini metrics on a semi-synthetic benchmark and evaluate valid-set baselines."""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklift.metrics import perfect_qini_curve

from uplift_ab.baselines import fit_pair_response_model, random_scores
from uplift_ab.config import REPORTS, SEED
from uplift_ab.features import make_X
from uplift_ab.metrics import bootstrap_qini_ci, qini_curve, uplift_by_decile
from uplift_ab.split import load_split_frame, pair_frame

N_BOOT: int = 1000
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Womens E-Mail vs No E-Mail", "Womens E-Mail", "primary"),
    ("Mens E-Mail vs No E-Mail", "Mens E-Mail", "exploratory"),
)


def _run_semisynthetic(train_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Run semi-synthetic validation using only train features (never observed visit)."""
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

    rng = np.random.default_rng(SEED)
    t_sim = rng.binomial(1, 0.5, size=n).astype(np.int8)
    y_prob = np.clip(p0 + t_sim * tau, 0.0, 1.0)
    y_sim = rng.binomial(1, y_prob).astype(np.int8)

    tau_noisy = tau + rng.normal(0.0, 0.05, size=n)
    rand_score = rng.random(n)
    tau_reverse = -tau
    response_score = p0 + tau

    scores: list[tuple[str, np.ndarray]] = [
        ("tau_true", tau),
        ("tau_noisy", tau_noisy),
        ("response", response_score),
        ("random", rand_score),
        ("tau_reverse", tau_reverse),
    ]

    rows: list[dict[str, object]] = []
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for score_name, score_vals in scores:
        ci = bootstrap_qini_ci(y_sim, t_sim, score_vals, n_boot=N_BOOT, seed=SEED)
        rows.append(
            {
                "score_name": score_name,
                "qini": ci["qini"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
            }
        )
        curves[score_name] = qini_curve(y_sim, t_sim, score_vals)

    return pd.DataFrame(rows), curves


def _save_semisynth_plot(
    summary_df: pd.DataFrame,
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot the 5 semi-synthetic Qini curves alongside the random diagonal."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 5.6))

    style_map = {
        "tau_true": ("#1f77b4", "-", 2.2, "True CATE (tau)"),
        "tau_noisy": ("#ff7f0e", "-", 1.9, "Noisy CATE (tau + N(0, 0.05))"),
        "response": ("#2ca02c", "-.", 1.9, "Oracle Response (p0 + tau)"),
        "random": ("#7f7f7f", "-", 1.4, "Random Score"),
        "tau_reverse": ("#d62728", "-", 2.0, "Reversed CATE (-tau)"),
    }
    qini_lookup = summary_df.set_index("score_name")["qini"].to_dict()

    n_end = 0
    q_end = 0.0
    for score_name, (x_pts, q_pts) in curves.items():
        color, ls, lw, base_label = style_map[score_name]
        q_val = float(qini_lookup[score_name])
        ax.plot(
            x_pts,
            q_pts,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{base_label} (Qini = {q_val:.3f})",
        )
        n_end = int(x_pts[-1])
        q_end = float(q_pts[-1])

    ax.plot(
        [0, n_end],
        [0.0, q_end],
        color="#222222",
        linestyle="--",
        linewidth=1.3,
        label="Random diagonal",
    )

    ax.set_xlabel("Customers Targeted (k, Train Features Semi-Synthetic)", fontsize=10)
    ax.set_ylabel("Incremental Visits Q(k)", fontsize=10)
    ax.set_title(
        "Semi-Synthetic Metric Verification: Qini Ordering Matches Ground Truth (n = 38,400)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, fontsize=8.8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _run_valid_baselines(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    """Evaluate random and treated-only response baselines on Hillstrom valid split."""
    qini_rows: list[dict[str, object]] = []
    decile_frames: list[pd.DataFrame] = []
    panel_curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for pair_name, treated_arm, pair_role in PAIRS:
        tr_pair = pair_frame(train_df, treated_arm=treated_arm, control_arm="No E-Mail")
        va_pair = pair_frame(valid_df, treated_arm=treated_arm, control_arm="No E-Mail")

        y_va = va_pair["visit"].to_numpy(dtype=np.int8)
        t_va = va_pair["treatment"].to_numpy(dtype=np.int8)
        X_va = make_X(va_pair)

        rand_va = random_scores(len(va_pair), seed=SEED)
        rand_ci = bootstrap_qini_ci(y_va, t_va, rand_va, n_boot=N_BOOT, seed=SEED)
        qini_rows.append(
            {
                "pair": pair_name,
                "pair_role": pair_role,
                "model": "random",
                "qini": rand_ci["qini"],
                "ci_low": rand_ci["ci_low"],
                "ci_high": rand_ci["ci_high"],
                "best_iteration": pd.NA,
            }
        )

        resp_model, _, _ = fit_pair_response_model(tr_pair, va_pair, outcome="visit", seed=SEED)
        resp_va = resp_model.predict_proba(X_va)[:, 1]
        resp_ci = bootstrap_qini_ci(y_va, t_va, resp_va, n_boot=N_BOOT, seed=SEED)
        qini_rows.append(
            {
                "pair": pair_name,
                "pair_role": pair_role,
                "model": "response",
                "qini": resp_ci["qini"],
                "ci_low": resp_ci["ci_low"],
                "ci_high": resp_ci["ci_high"],
                "best_iteration": int(resp_model.best_iteration_),
            }
        )

        dec_df = uplift_by_decile(y_va, t_va, resp_va, n_bins=10)
        dec_df.insert(0, "model", "response")
        dec_df.insert(0, "pair_role", pair_role)
        dec_df.insert(0, "pair", pair_name)
        decile_frames.append(dec_df)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Function stable_cumsum is deprecated.*",
                category=FutureWarning,
            )
            px, pq = perfect_qini_curve(y_va, t_va, negative_effect=True)
        panel_curves[pair_name] = {
            "response": qini_curve(y_va, t_va, resp_va),
            "random": qini_curve(y_va, t_va, rand_va),
            "perfect": (np.asarray(px, dtype=np.int64), np.asarray(pq, dtype=float)),
        }

    qini_df = pd.DataFrame(qini_rows)
    deciles_df = pd.concat(decile_frames, ignore_index=True)
    return qini_df, deciles_df, panel_curves


def _save_valid_baselines_plot(
    qini_df: pd.DataFrame,
    panel_curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    output_path: Path,
) -> None:
    """Plot 2-panel Qini curves (Primary Womens vs Exploratory Mens) on valid split."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=False)

    for ax, (pair_name, _, pair_role) in zip(axes, PAIRS):
        curves = panel_curves[pair_name]
        sub_q = qini_df.loc[qini_df["pair"] == pair_name].set_index("model")

        rx, rq = curves["response"]
        rndx, rndq = curves["random"]
        px, pq = curves["perfect"]

        resp_q = float(sub_q.loc["response", "qini"])
        rand_q = float(sub_q.loc["random", "qini"])

        ax.plot(px, pq, color="#2ca02c", linestyle=":", linewidth=1.8, label="Perfect (oracle)")
        ax.plot(
            rx,
            rq,
            color="#1f77b4",
            linestyle="-",
            linewidth=2.1,
            label=f"Response model (Qini = {resp_q:.3f})",
        )
        ax.plot(
            rndx,
            rndq,
            color="#7f7f7f",
            linestyle="-",
            linewidth=1.4,
            alpha=0.85,
            label=f"Random score (Qini = {rand_q:.3f})",
        )
        ax.plot(
            [0, int(px[-1])],
            [0.0, float(pq[-1])],
            color="#222222",
            linestyle="--",
            linewidth=1.2,
            label="Random diagonal",
        )

        role_tag = "Primary" if pair_role == "primary" else "Exploratory (D-007)"
        ax.set_title(f"{pair_name}\n[{role_tag}]", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Customers Targeted (k, Valid Split)", fontsize=9.5)
        ax.set_ylabel("Incremental Visits Q(k)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", frameon=True, fontsize=8.3)

    fig.suptitle(
        "Hillstrom Valid-Split Baselines: Response Model vs Random vs Oracle Qini",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    """Execute semi-synthetic validation and Hillstrom valid-set baseline evaluations."""
    train_df = load_split_frame("train")
    valid_df = load_split_frame("valid")

    semisynth_df, semisynth_curves = _run_semisynthetic(train_df)
    valid_qini_df, valid_deciles_df, panel_curves = _run_valid_baselines(train_df, valid_df)

    tables_dir = REPORTS / "tables"
    figures_dir = REPORTS / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    semisynth_csv = tables_dir / "semisynth_qini.csv"
    valid_qini_csv = tables_dir / "qini_baselines_valid.csv"
    valid_deciles_csv = tables_dir / "uplift_decile_valid.csv"
    semisynth_png = figures_dir / "qini_semisynth.png"
    valid_png = figures_dir / "qini_baselines_valid.png"

    semisynth_df.to_csv(semisynth_csv, index=False)
    valid_qini_df.to_csv(valid_qini_csv, index=False)
    valid_deciles_df.to_csv(valid_deciles_csv, index=False)
    _save_semisynth_plot(semisynth_df, semisynth_curves, semisynth_png)
    _save_valid_baselines_plot(valid_qini_df, panel_curves, valid_png)

    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 140)

    print("=== Semi-Synthetic Qini Verification (Train Features, B=1000, seed=42) ===")
    print(semisynth_df.to_string(index=False))
    print("\n=== Hillstrom Valid Baselines (B=1000, seed=42) ===")
    print(valid_qini_df.to_string(index=False))
    print("\n=== Response Model Uplift by Decile (Valid Split) ===")
    print(valid_deciles_df.to_string(index=False))
    print(f"\nSaved: {semisynth_csv}")
    print(f"Saved: {valid_qini_csv}")
    print(f"Saved: {valid_deciles_csv}")
    print(f"Saved: {semisynth_png}")
    print(f"Saved: {valid_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
