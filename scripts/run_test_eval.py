"""One-time test set evaluation: Qini, paired diffs, and top-k IPW policy values."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import time
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uplift_ab.ab import diff_mean_welch_bootstrap, diff_prop_ci
from uplift_ab.baselines import random_scores
from uplift_ab.config import REPORTS, SEED
from uplift_ab.features import make_X
from uplift_ab.learners import (
    FittedLearner,
    fit_response_cv,
    fit_s_learner,
    fit_x_learner,
)
from uplift_ab.metrics import (
    bootstrap_qini_ci,
    paired_bootstrap_qini_diff,
    qini_coefficient,
    qini_curve,
    uplift_by_decile,
)
from uplift_ab.policy import (
    K_GRID,
    bootstrap_policy_ci,
    check_test_lock,
    random_policy_value,
    record_test_opened,
    top_k_policy,
)
from uplift_ab.split import SPLIT_CSV, load_split_frame, pair_frame

N_BOOT: int = 1000
VALID_TOL: float = 1e-6

PAIRS: tuple[tuple[str, str, str, str, Callable[..., FittedLearner]], ...] = (
    ("Womens E-Mail vs No E-Mail", "Womens E-Mail", "primary", "x_learner", fit_x_learner),
    ("Mens E-Mail vs No E-Mail", "Mens E-Mail", "exploratory", "s_learner", fit_s_learner),
)

EXPECTED_VALID_QINI: dict[tuple[str, str], float] = {
    ("Womens E-Mail vs No E-Mail", "x_learner"): 0.07156074637103405,
    ("Womens E-Mail vs No E-Mail", "response_cv"): 0.0543388603167852,
    ("Mens E-Mail vs No E-Mail", "s_learner"): 0.026949369892289025,
    ("Mens E-Mail vs No E-Mail", "response_cv"): 0.04188364252942669,
}


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluate_topk_for_pair(
    pair_df: pd.DataFrame,
    uplift_scores: np.ndarray,
    resp_scores: np.ndarray,
    pair_name: str,
    pair_role: str,
    uplift_model_name: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate top-k IPW values, capture ratios, ATE reference, and paired diffs."""
    y_visit = pair_df["visit"].to_numpy(dtype=np.int8)
    y_spend = pair_df["spend"].to_numpy(dtype=float)
    treatment = pair_df["treatment"].to_numpy(dtype=np.int8)
    n = len(pair_df)

    pis: dict[str, np.ndarray] = {}
    pairs: list[tuple[str, str]] = []
    for k in K_GRID:
        tag = f"{int(round(k * 100)):03d}"
        u_key = f"uplift|{tag}"
        r_key = f"response|{tag}"
        rnd_key = f"random|{tag}"
        pis[u_key] = top_k_policy(uplift_scores, k)
        pis[r_key] = top_k_policy(resp_scores, k)
        pis[rnd_key] = np.full(n, k, dtype=float)
        pairs.append((u_key, r_key))
        pairs.append((u_key, rnd_key))

    ci_df = bootstrap_policy_ci(
        y_visit=y_visit,
        y_spend=y_spend,
        treatment=treatment,
        pis=pis,
        pairs=pairs,
        n_boot=n_boot,
        seed=seed,
    )

    lookup = {
        (str(row["name"]), str(row["metric"])): row
        for _, row in ci_df.iterrows()
    }

    value_all = {
        metric: float(lookup[("uplift|100", metric)]["estimate"])
        for metric in ("visit", "spend")
    }

    topk_rows: list[dict[str, object]] = []
    strategy_models = (
        ("uplift", uplift_model_name),
        ("response", "response_cv"),
        ("random", "random_expected"),
    )

    for k in K_GRID:
        tag = f"{int(round(k * 100)):03d}"
        for strategy, model_label in strategy_models:
            key = f"{strategy}|{tag}"
            for metric in ("visit", "spend"):
                row = lookup[(key, metric)]
                est = float(row["estimate"])
                if strategy == "random":
                    expected_rnd = random_policy_value(value_all[metric], k)
                    if not np.isclose(est, expected_rnd, rtol=1e-9, atol=1e-12):
                        raise AssertionError(
                            f"Random policy mismatch for {pair_name} k={k} {metric}: "
                            f"{est} vs {expected_rnd}"
                        )
                cap = (est / value_all[metric]) if value_all[metric] != 0.0 else float("nan")
                topk_rows.append(
                    {
                        "pair": pair_name,
                        "pair_role": pair_role,
                        "strategy": strategy,
                        "model": model_label,
                        "k": float(k),
                        "metric": metric,
                        "estimate": est,
                        "ci_low": float(row["ci_low"]),
                        "ci_high": float(row["ci_high"]),
                        "capture": float(cap),
                    }
                )

    # Reference ATE rows on the same split for direct comparison with k = 1.00
    t_mask = treatment == 1
    c_mask = ~t_mask
    ate_visit = diff_prop_ci(
        x_t=int(np.sum(y_visit[t_mask])),
        n_t=int(np.sum(t_mask)),
        x_c=int(np.sum(y_visit[c_mask])),
        n_c=int(np.sum(c_mask)),
    )
    ate_spend = diff_mean_welch_bootstrap(
        y_t=y_spend[t_mask],
        y_c=y_spend[c_mask],
        n_boot=n_boot,
        seed=seed,
    )
    for metric, res in (("visit", ate_visit), ("spend", ate_spend)):
        topk_rows.append(
            {
                "pair": pair_name,
                "pair_role": pair_role,
                "strategy": "ate",
                "model": "observed_ate",
                "k": 1.00,
                "metric": metric,
                "estimate": float(res["diff"]),
                "ci_low": float(res["ci_low"]),
                "ci_high": float(res["ci_high"]),
                "capture": 1.0,
            }
        )

    diff_rows: list[dict[str, object]] = []
    for k in K_GRID:
        tag = f"{int(round(k * 100)):03d}"
        for versus_key, versus_label in (("response", "response_cv"), ("random", "random_expected")):
            pair_key = f"uplift|{tag} - {versus_key}|{tag}"
            for metric in ("visit", "spend"):
                row = lookup[(pair_key, metric)]
                diff_rows.append(
                    {
                        "pair": pair_name,
                        "pair_role": pair_role,
                        "uplift_model": uplift_model_name,
                        "versus": versus_label,
                        "k": float(k),
                        "metric": metric,
                        "diff": float(row["estimate"]),
                        "ci_low": float(row["ci_low"]),
                        "ci_high": float(row["ci_high"]),
                    }
                )

    return pd.DataFrame(topk_rows), pd.DataFrame(diff_rows)


def _save_qini_test_plot(
    qini_df: pd.DataFrame,
    panel_curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    output_path: Path,
) -> None:
    """Plot 2-panel test Qini curves for uplift, response_cv, and random."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=False)

    styles = {
        "uplift": ("#d62728", "-", 2.2),
        "response": ("#1f77b4", "-.", 1.9),
        "random": ("#7f7f7f", "-", 1.3),
    }

    for ax, (pair_name, _, pair_role, uplift_name, _) in zip(axes, PAIRS):
        curves = panel_curves[pair_name]
        sub = qini_df.loc[qini_df["pair"] == pair_name].set_index("role")

        n_end = 0
        q_end = 0.0
        for role_key in ("uplift", "response", "random"):
            x_pts, q_pts = curves[role_key]
            color, ls, lw = styles[role_key]
            q_val = float(sub.loc[role_key, "qini"])
            label_name = (
                f"Uplift ({uplift_name})"
                if role_key == "uplift"
                else ("Response (CV)" if role_key == "response" else "Random score")
            )
            ax.plot(
                x_pts,
                q_pts,
                color=color,
                linestyle=ls,
                linewidth=lw,
                label=f"{label_name} (Qini = {q_val:.4f})",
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
        ax.set_xlabel("Customers Targeted (k, Test Split)", fontsize=9.5)
        ax.set_ylabel("Incremental Visits Q(k)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", frameon=True, fontsize=8.3)

    fig.suptitle(
        "Hillstrom Test Split (One-Time Evaluation): Uplift vs Response (CV) and Random",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_topk_test_plot(
    topk_test_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot incremental visit and spend vs top-k% with 95% CI bands on Primary pair (Test)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    primary_df = topk_test_df.loc[topk_test_df["pair_role"] == "primary"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), sharex=True)
    metric_meta = (
        ("visit", "Incremental Visits per Customer (IPW)", "Visit Gain vs Budget k%"),
        ("spend", "Incremental Spend per Customer (USD, IPW)", "Spend Gain vs Budget k%"),
    )
    strategy_styles = (
        ("uplift", "Uplift (X-learner)", "#d62728", "o", "-", 2.2),
        ("response", "Response (CV)", "#1f77b4", "s", "-.", 1.9),
        ("random", "Random (expected)", "#555555", "^", "--", 1.6),
    )

    k_pcts = [0.0] + [100.0 * k for k in K_GRID]

    for ax, (metric, ylabel, subtitle) in zip(axes, metric_meta):
        sub_m = primary_df.loc[primary_df["metric"] == metric]
        send_all_val = float(
            sub_m.loc[(sub_m["strategy"] == "uplift") & (np.isclose(sub_m["k"], 1.0)), "estimate"].iloc[0]
        )

        for strat, label, color, marker, ls, lw in strategy_styles:
            s_df = sub_m.loc[sub_m["strategy"] == strat].sort_values("k")
            est = np.concatenate([[0.0], s_df["estimate"].to_numpy(dtype=float)])
            lo = np.concatenate([[0.0], s_df["ci_low"].to_numpy(dtype=float)])
            hi = np.concatenate([[0.0], s_df["ci_high"].to_numpy(dtype=float)])

            ax.plot(
                k_pcts,
                est,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=5.5,
                label=label,
            )
            ax.fill_between(k_pcts, lo, hi, color=color, alpha=0.14)

        ax.axhline(
            send_all_val,
            color="#2ca02c",
            linestyle=":",
            linewidth=1.4,
            label=f"Send all (k=100%): {send_all_val:.4f}",
        )
        ax.axhline(0.0, color="#999999", linestyle="-", linewidth=0.8)
        ax.set_title(subtitle, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Customers Targeted k (%)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(k_pcts)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", frameon=True, fontsize=8.3)

    fig.suptitle(
        "Primary Pair (Womens E-Mail vs No E-Mail, Test): Top-k IPW Gains with 95% Bootstrap CI",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Execute one-time test evaluation in the mandatory locked order."""
    parser = argparse.ArgumentParser(description="One-time test set evaluation (T-007).")
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Allow running even if TEST_OPENED.txt already exists (technical rerun only).",
    )
    args = parser.parse_args(argv)

    tables_dir = REPORTS / "tables"
    figures_dir = REPORTS / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    lock_path = tables_dir / "TEST_OPENED.txt"
    protocol_csv = tables_dir / "test_protocol.csv"

    # Step 1: Anti-rerun lock check BEFORE doing anything else
    check_test_lock(lock_path, rerun=args.rerun)

    # Step 2: Fit models on train (exact T-006 configuration, seed=42) and verify valid Qini
    train_df = load_split_frame("train")
    valid_df = load_split_frame("valid")

    fitted_pairs: dict[str, dict[str, object]] = {}
    valid_check_rows: list[dict[str, object]] = []
    topk_valid_frames: list[pd.DataFrame] = []

    for pair_name, treated_arm, pair_role, uplift_name, uplift_fn in PAIRS:
        tr_pair = pair_frame(train_df, treated_arm=treated_arm, control_arm="No E-Mail")
        va_pair = pair_frame(valid_df, treated_arm=treated_arm, control_arm="No E-Mail")

        uplift_learner = uplift_fn(tr_pair, outcome="visit", seed=SEED)
        resp_learner = fit_response_cv(tr_pair, outcome="visit", seed=SEED)

        X_va = make_X(va_pair)
        y_va_visit = va_pair["visit"].to_numpy(dtype=np.int8)
        t_va = va_pair["treatment"].to_numpy(dtype=np.int8)

        va_uplift_scores = uplift_learner.predict_tau(X_va)
        va_resp_scores = resp_learner.predict_tau(X_va)

        q_uplift = qini_coefficient(y_va_visit, t_va, va_uplift_scores)
        q_resp = qini_coefficient(y_va_visit, t_va, va_resp_scores)

        exp_uplift = EXPECTED_VALID_QINI[(pair_name, uplift_name)]
        exp_resp = EXPECTED_VALID_QINI[(pair_name, "response_cv")]

        valid_check_rows.extend(
            [
                {
                    "pair": pair_name,
                    "pair_role": pair_role,
                    "model": uplift_name,
                    "valid_qini_refit": q_uplift,
                    "expected_t006": exp_uplift,
                    "abs_diff": abs(q_uplift - exp_uplift),
                },
                {
                    "pair": pair_name,
                    "pair_role": pair_role,
                    "model": "response_cv",
                    "valid_qini_refit": q_resp,
                    "expected_t006": exp_resp,
                    "abs_diff": abs(q_resp - exp_resp),
                },
            ]
        )

        if abs(q_uplift - exp_uplift) > VALID_TOL or abs(q_resp - exp_resp) > VALID_TOL:
            raise RuntimeError(
                f"Valid Qini mismatch vs T-006 for {pair_name}: "
                f"got ({q_uplift:.6f}, {q_resp:.6f}), expected ({exp_uplift:.6f}, {exp_resp:.6f}). "
                "Stopping BEFORE opening test set."
            )

        # Step 3: Compute valid top-k table for reference (no selection)
        topk_va, _ = _evaluate_topk_for_pair(
            pair_df=va_pair,
            uplift_scores=va_uplift_scores,
            resp_scores=va_resp_scores,
            pair_name=pair_name,
            pair_role=pair_role,
            uplift_model_name=uplift_name,
            n_boot=N_BOOT,
            seed=SEED,
        )
        topk_valid_frames.append(topk_va)

        fitted_pairs[pair_name] = {
            "treated_arm": treated_arm,
            "pair_role": pair_role,
            "uplift_name": uplift_name,
            "uplift_learner": uplift_learner,
            "resp_learner": resp_learner,
        }

    valid_check_df = pd.DataFrame(valid_check_rows)
    topk_valid_df = pd.concat(topk_valid_frames, ignore_index=True)

    topk_valid_csv = tables_dir / "topk_valid.csv"
    topk_valid_df.to_csv(topk_valid_csv, index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print("=== Valid Qini Verification Against T-006 (Before Opening Test) ===")
    print(valid_check_df.to_string(index=False))

    # Step 4: Write and flush test_protocol.csv BEFORE opening test
    split_sha = _sha256_file(SPLIT_CSV)
    protocol_rows = [
        {
            "pair": pair_name,
            "pair_role": pair_role,
            "uplift_model": uplift_name,
            "baseline_model": "response_cv",
            "k_grid": str(list(K_GRID)),
            "n_boot": N_BOOT,
            "seed": SEED,
            "split_sha256": split_sha,
        }
        for pair_name, _, pair_role, uplift_name, _ in PAIRS
    ]
    protocol_df = pd.DataFrame(protocol_rows)
    with protocol_csv.open("w", encoding="utf-8", newline="") as fh:
        protocol_df.to_csv(fh, index=False)
        fh.flush()
        os.fsync(fh.fileno())

    # Guarantee protocol mtime strictly precedes TEST_OPENED.txt timestamp (1s granularity)
    time.sleep(1.1)

    # Step 5: Open test set ONCE and record timestamp
    opened_line = record_test_opened(lock_path, note="rerun" if args.rerun else "initial")
    test_df = load_split_frame("test", allow_test=True)
    print(f"\n=== Test Set Opened ({opened_line}) | n_test_all={len(test_df)} ===")

    qini_test_rows: list[dict[str, object]] = []
    qini_diff_rows: list[dict[str, object]] = []
    topk_test_frames: list[pd.DataFrame] = []
    topk_diff_frames: list[pd.DataFrame] = []
    decile_test_frames: list[pd.DataFrame] = []
    panel_curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for pair_name, treated_arm, pair_role, uplift_name, _ in PAIRS:
        pair_meta = fitted_pairs[pair_name]
        uplift_learner = pair_meta["uplift_learner"]
        resp_learner = pair_meta["resp_learner"]

        te_pair = pair_frame(test_df, treated_arm=treated_arm, control_arm="No E-Mail")
        X_te = make_X(te_pair)
        y_te_visit = te_pair["visit"].to_numpy(dtype=np.int8)
        t_te = te_pair["treatment"].to_numpy(dtype=np.int8)

        scores = {
            "uplift": (uplift_name, uplift_learner.predict_tau(X_te)),  # type: ignore[attr-defined]
            "response": ("response_cv", resp_learner.predict_tau(X_te)),  # type: ignore[attr-defined]
            "random": ("random", random_scores(len(te_pair), seed=SEED)),
        }

        panel_curves[pair_name] = {}
        for role_key, (model_label, sc) in scores.items():
            ci = bootstrap_qini_ci(y_te_visit, t_te, sc, n_boot=N_BOOT, seed=SEED)
            qini_test_rows.append(
                {
                    "pair": pair_name,
                    "pair_role": pair_role,
                    "role": role_key,
                    "model": model_label,
                    "qini": ci["qini"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "n_boot": ci["n_boot"],
                    "seed": ci["seed"],
                }
            )
            panel_curves[pair_name][role_key] = qini_curve(y_te_visit, t_te, sc)

        for versus_key, (versus_label, vs_scores) in (
            ("response", scores["response"]),
            ("random", scores["random"]),
        ):
            d_res = paired_bootstrap_qini_diff(
                y_te_visit,
                t_te,
                scores["uplift"][1],
                vs_scores,
                n_boot=N_BOOT,
                seed=SEED,
            )
            qini_diff_rows.append(
                {
                    "pair": pair_name,
                    "pair_role": pair_role,
                    "uplift_model": uplift_name,
                    "versus": versus_label,
                    "diff": d_res["diff"],
                    "ci_low": d_res["ci_low"],
                    "ci_high": d_res["ci_high"],
                    "n_boot": d_res["n_boot"],
                    "seed": d_res["seed"],
                }
            )

        topk_te, topk_diff_te = _evaluate_topk_for_pair(
            pair_df=te_pair,
            uplift_scores=scores["uplift"][1],
            resp_scores=scores["response"][1],
            pair_name=pair_name,
            pair_role=pair_role,
            uplift_model_name=uplift_name,
            n_boot=N_BOOT,
            seed=SEED,
        )
        topk_test_frames.append(topk_te)
        topk_diff_frames.append(topk_diff_te)

        for role_key in ("uplift", "response"):
            model_label, sc = scores[role_key]
            dec_df = uplift_by_decile(y_te_visit, t_te, sc, n_bins=10)
            dec_df.insert(0, "model", model_label)
            dec_df.insert(0, "role", role_key)
            dec_df.insert(0, "pair_role", pair_role)
            dec_df.insert(0, "pair", pair_name)
            decile_test_frames.append(dec_df)

    qini_test_df = pd.DataFrame(qini_test_rows)
    qini_diff_df = pd.DataFrame(qini_diff_rows)
    topk_test_df = pd.concat(topk_test_frames, ignore_index=True)
    topk_diff_df = pd.concat(topk_diff_frames, ignore_index=True)
    decile_test_df = pd.concat(decile_test_frames, ignore_index=True)

    qini_test_csv = tables_dir / "qini_test.csv"
    qini_diff_csv = tables_dir / "qini_diff_test.csv"
    topk_test_csv = tables_dir / "topk_test.csv"
    topk_diff_csv = tables_dir / "topk_diff_test.csv"
    decile_test_csv = tables_dir / "uplift_decile_test.csv"

    qini_test_df.to_csv(qini_test_csv, index=False)
    qini_diff_df.to_csv(qini_diff_csv, index=False)
    topk_test_df.to_csv(topk_test_csv, index=False)
    topk_diff_df.to_csv(topk_diff_csv, index=False)
    decile_test_df.to_csv(decile_test_csv, index=False)

    qini_png = figures_dir / "qini_test.png"
    topk_png = figures_dir / "topk_test.png"
    _save_qini_test_plot(qini_test_df, panel_curves, qini_png)
    _save_topk_test_plot(topk_test_df, topk_png)

    print("\n=== Test Qini (visit, B=1000, seed=42) ===")
    print(qini_test_df.to_string(index=False))
    print("\n=== Paired Bootstrap Qini Differences on Test (B=1000, seed=42) ===")
    print(qini_diff_df.to_string(index=False))
    print("\n=== Top-k IPW Gains on Test (Primary Pair) ===")
    print(topk_test_df.loc[topk_test_df["pair_role"] == "primary"].to_string(index=False))
    print("\n=== Top-k IPW Gains on Test (Exploratory Pair, D-007) ===")
    print(topk_test_df.loc[topk_test_df["pair_role"] == "exploratory"].to_string(index=False))
    print("\n=== Paired Top-k Differences on Test (Primary Pair) ===")
    print(topk_diff_df.loc[topk_diff_df["pair_role"] == "primary"].to_string(index=False))

    print(f"\nSaved: {protocol_csv}")
    print(f"Saved: {lock_path}")
    print(f"Saved: {topk_valid_csv}")
    print(f"Saved: {qini_test_csv}")
    print(f"Saved: {qini_diff_csv}")
    print(f"Saved: {topk_test_csv}")
    print(f"Saved: {topk_diff_csv}")
    print(f"Saved: {decile_test_csv}")
    print(f"Saved: {qini_png}")
    print(f"Saved: {topk_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
