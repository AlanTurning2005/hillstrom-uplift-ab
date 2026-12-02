"""Run sequential peeking A/A simulations, Pocock calibration, and plot diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from uplift_ab.config import REPORTS, SEED
from uplift_ab.data import load_hillstrom
from uplift_ab.peeking import (
    Z,
    calibrate_pocock_constant,
    simulate_peeking,
    simulate_z_paths,
)

K_GRID: tuple[int, ...] = (1, 2, 5, 10, 20)
N_SIMS: int = 10_000
POCOCK_K: int = 10
POCOCK_REF_K10: float = 2.555
PATHS_SAMPLE_N: int = 30
PATHS_K: int = 20


def _save_fpr_plot(
    fpr_df: pd.DataFrame,
    pocock_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot FPR vs number of looks K with 95% MC error bars and Pocock K=10 verification."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.4))

    ks = fpr_df["k_looks"].to_numpy(dtype=float)
    fprs = fpr_df["fpr"].to_numpy(dtype=float)
    yerr_low = fprs - fpr_df["ci_low"].to_numpy(dtype=float)
    yerr_high = fpr_df["ci_high"].to_numpy(dtype=float) - fprs

    ax.axhline(0.05, color="#444444", linestyle="--", linewidth=1.2, label="Nominal alpha = 0.05", zorder=1)
    ax.errorbar(
        ks,
        fprs,
        yerr=[yerr_low, yerr_high],
        fmt="o-",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=1.8,
        capsize=4,
        markersize=6.5,
        linewidth=2.0,
        label=f"Unadjusted peeking (|z| > {Z:.2f}, seed={SEED})",
        zorder=3,
    )

    label_offsets = {
        1: (0.0, -0.017, "center"),
        2: (0.45, -0.014, "left"),
        5: (-0.25, 0.013, "right"),
        10: (-0.35, 0.013, "right"),
        20: (-0.35, 0.013, "right"),
    }
    for _, row in fpr_df.iterrows():
        k_val = int(row["k_looks"])
        fpr_val = float(row["fpr"])
        dx, dy, ha = label_offsets.get(k_val, (0.0, 0.012, "center"))
        ax.text(
            k_val + dx,
            fpr_val + dy,
            f"{fpr_val:.4f}",
            fontsize=8.8,
            color="#124e78",
            ha=ha,
        )

    p_row = pocock_df.iloc[0]
    p_k = float(p_row["k_looks"])
    p_fpr = float(p_row["verify_fpr"])
    p_c = float(p_row["c"])
    p_err = [[p_fpr - float(p_row["verify_ci_low"])], [float(p_row["verify_ci_high"]) - p_fpr]]
    ax.errorbar(
        [p_k],
        [p_fpr],
        yerr=p_err,
        fmt="D",
        color="#2ca02c",
        ecolor="#2ca02c",
        elinewidth=2.0,
        capsize=5,
        markersize=8,
        label=f"Pocock K={int(p_k)} (|z| > {p_c:.3f}, verify seed={int(p_row['verify_seed'])})",
        zorder=4,
    )
    ax.annotate(
        f"Pocock: {p_fpr:.4f} (c = {p_c:.3f})",
        xy=(p_k, p_fpr),
        xytext=(p_k + 1.4, p_fpr + 0.022),
        fontsize=8.8,
        fontweight="bold",
        color="#1e701e",
        arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.1},
        zorder=5,
    )

    ax.set_xticks(list(K_GRID))
    ax.set_xlim(0.2, 21.5)
    ax.set_ylim(0.0, max(0.285, float(fpr_df["ci_high"].max()) * 1.15))
    ax.set_xlabel("Number of Sequential Looks (K)", fontsize=10)
    ax.set_ylabel("False Positive Rate (FPR, with 95% MC CI)", fontsize=10)
    ax.set_title(
        "Sequential Peeking Inflates FPR vs Pocock Constant Correction (A/A, R = 10,000)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.legend(loc="upper left", frameon=True, fontsize=8.8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_paths_plot(
    p: float,
    n_per_arm: int,
    c_pocock: float,
    output_path: Path,
) -> dict[str, int]:
    """Plot 30 simulated z-paths (K=20, seed=42), highlighting reverted false stops."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    paths = simulate_z_paths(
        p=p,
        n_per_arm=n_per_arm,
        k_looks=PATHS_K,
        n_sims=PATHS_SAMPLE_N,
        seed=SEED,
    )
    looks = np.arange(1, PATHS_K + 1)

    crossed_196 = np.any(np.abs(paths) > Z, axis=1)
    ended_inside = np.abs(paths[:, -1]) <= Z
    reverted_mask = crossed_196 & ended_inside
    persisted_mask = crossed_196 & (~ended_inside)
    clean_mask = ~crossed_196

    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    ax.axhline(0.0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.6, zorder=1)
    ax.axhline(Z, color="#d62728", linestyle="--", linewidth=1.3, label=f"±{Z:.2f} (nominal α = 0.05)", zorder=2)
    ax.axhline(-Z, color="#d62728", linestyle="--", linewidth=1.3, zorder=2)
    ax.axhline(
        c_pocock,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.3,
        label=f"±{c_pocock:.3f} (Pocock K={POCOCK_K})",
        zorder=2,
    )
    ax.axhline(-c_pocock, color="#2ca02c", linestyle="-.", linewidth=1.3, zorder=2)

    for idx in np.flatnonzero(clean_mask):
        lbl = f"Stayed within ±1.96 (n={int(clean_mask.sum())})" if idx == np.flatnonzero(clean_mask)[0] else None
        ax.plot(looks, paths[idx], color="#9aa0a6", linewidth=0.95, alpha=0.55, zorder=2, label=lbl)

    for idx in np.flatnonzero(persisted_mask):
        lbl = f"Crossed ±1.96 & ended outside (n={int(persisted_mask.sum())})" if idx == np.flatnonzero(persisted_mask)[0] else None
        ax.plot(looks, paths[idx], color="#1f77b4", linewidth=1.5, alpha=0.85, zorder=3, label=lbl)

    reverted_indices = np.flatnonzero(reverted_mask)
    for pos, idx in enumerate(reverted_indices):
        lbl = f"Crossed ±1.96 & ended inside ('dừng oan', n={int(reverted_mask.sum())})" if pos == 0 else None
        ax.plot(looks, paths[idx], color="#d62728", linewidth=2.2, alpha=0.95, zorder=4, label=lbl)
        first_cross = int(np.argmax(np.abs(paths[idx]) > Z))
        ax.scatter(
            [looks[first_cross]],
            [paths[idx, first_cross]],
            color="#d62728",
            marker="X",
            s=48,
            zorder=5,
        )
        ax.scatter(
            [looks[-1]],
            [paths[idx, -1]],
            color="#d62728",
            facecolor="white",
            edgecolor="#d62728",
            linewidth=1.5,
            s=40,
            zorder=5,
        )

    y_bound = max(3.1, float(np.max(np.abs(paths))) * 1.12, c_pocock * 1.15)
    ax.set_xticks(looks)
    ax.set_xlim(1, PATHS_K)
    ax.set_ylim(-y_bound, y_bound)
    ax.set_xlabel("Look Index (k of 20)", fontsize=10)
    ax.set_ylabel("Cumulative Unpooled z-Statistic", fontsize=10)
    ax.set_title(
        f"30 Simulated A/A Z-Trajectories (K = {PATHS_K} Looks, seed = {SEED}): Early False Stops Revert",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.45, zorder=0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        frameon=True,
        fontsize=8.5,
        ncol=2,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_paths": PATHS_SAMPLE_N,
        "n_crossed": int(crossed_196.sum()),
        "n_reverted": int(reverted_mask.sum()),
        "n_persisted": int(persisted_mask.sum()),
    }


def main() -> int:
    """Execute peeking A/A simulations, calibrate Pocock threshold, save tables and figures."""
    raw_df = load_hillstrom()
    no_email_visit = raw_df.loc[raw_df["segment"] == "No E-Mail", "visit"]
    n_per_arm = int(no_email_visit.size)
    p_visit = float(no_email_visit.mean())

    fpr_rows: list[dict[str, float | int]] = []
    for k_looks in K_GRID:
        res = simulate_peeking(
            p=p_visit,
            n_per_arm=n_per_arm,
            k_looks=k_looks,
            n_sims=N_SIMS,
            seed=SEED,
            z_crit=Z,
        )
        fpr_rows.append(
            {
                "k_looks": res["k_looks"],
                "n_per_arm": n_per_arm,
                "p": p_visit,
                "n_sims": res["n_sims"],
                "seed": res["seed"],
                "z_crit": res["z_crit"],
                "fpr": res["fpr"],
                "mc_se": res["mc_se"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
            }
        )
    fpr_df = pd.DataFrame(fpr_rows)

    c_pocock = calibrate_pocock_constant(
        p=p_visit,
        n_per_arm=n_per_arm,
        k_looks=POCOCK_K,
        n_sims=N_SIMS,
        seed=SEED,
        alpha=0.05,
    )
    nominal_p = float(2.0 * (1.0 - norm.cdf(c_pocock)))
    verify_seed = SEED + 1
    verify_res = simulate_peeking(
        p=p_visit,
        n_per_arm=n_per_arm,
        k_looks=POCOCK_K,
        n_sims=N_SIMS,
        seed=verify_seed,
        z_crit=c_pocock,
    )
    pocock_df = pd.DataFrame(
        [
            {
                "k_looks": POCOCK_K,
                "calib_seed": SEED,
                "c": c_pocock,
                "nominal_p": nominal_p,
                "pocock_ref": POCOCK_REF_K10,
                "verify_seed": verify_seed,
                "verify_fpr": verify_res["fpr"],
                "verify_ci_low": verify_res["ci_low"],
                "verify_ci_high": verify_res["ci_high"],
                "verify_mc_se": verify_res["mc_se"],
                "n_sims": N_SIMS,
                "n_per_arm": n_per_arm,
                "p": p_visit,
            }
        ]
    )

    tables_dir = REPORTS / "tables"
    figures_dir = REPORTS / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fpr_csv = tables_dir / "peeking_fpr.csv"
    pocock_csv = tables_dir / "pocock_calibration.csv"
    fpr_png = figures_dir / "peeking_fpr.png"
    paths_png = figures_dir / "peeking_paths.png"

    fpr_df.to_csv(fpr_csv, index=False)
    pocock_df.to_csv(pocock_csv, index=False)
    _save_fpr_plot(fpr_df=fpr_df, pocock_df=pocock_df, output_path=fpr_png)
    path_stats = _save_paths_plot(
        p=p_visit,
        n_per_arm=n_per_arm,
        c_pocock=c_pocock,
        output_path=paths_png,
    )

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)

    print("=== Hillstrom Baseline (No E-Mail Arm) ===")
    print(f"n_per_arm = {n_per_arm}, p_visit = {p_visit:.6f}")
    print("\n=== Unadjusted Peeking FPR (alpha_nominal = 0.05, seed = 42) ===")
    print(fpr_df.to_string(index=False))
    print("\n=== Pocock Calibration (K = 10, calib_seed = 42, verify_seed = 43) ===")
    print(pocock_df.to_string(index=False))
    print(
        f"\nPaths summary (n={path_stats['n_paths']}, K={PATHS_K}, seed={SEED}): "
        f"crossed_196={path_stats['n_crossed']}, "
        f"reverted_inside={path_stats['n_reverted']}, "
        f"ended_outside={path_stats['n_persisted']}"
    )
    print(f"\nSaved: {fpr_csv}")
    print(f"Saved: {pocock_csv}")
    print(f"Saved: {fpr_png}")
    print(f"Saved: {paths_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
