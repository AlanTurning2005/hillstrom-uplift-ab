"""Run experiment validity checks (SRM and baseline covariate balance) via DuckDB."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from uplift_ab.config import REPORTS
from uplift_ab.db import connect, run_sql_file
from uplift_ab.validity import SRMResult, balance_table, srm_test

COMPARISONS: tuple[tuple[str, str], ...] = (
    ("Womens E-Mail", "No E-Mail"),
    ("Mens E-Mail", "No E-Mail"),
)


def _save_srm_table(
    arm_counts: pd.DataFrame,
    srm_result: SRMResult,
    ratios: dict[str, float],
    output_path: Path,
) -> None:
    """Write SRM arm counts and test statistics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for _, row in arm_counts.iterrows():
        arm = str(row["segment"])
        rows.append(
            {
                "segment": arm,
                "observed": srm_result.observed[arm],
                "expected": srm_result.expected[arm],
                "observed_share": float(row["share"]),
                "expected_ratio": ratios[arm],
                "chi2": srm_result.chi2,
                "df": srm_result.df,
                "p_value": srm_result.p_value,
                "alpha": srm_result.alpha,
                "alarm": srm_result.alarm,
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False)


def _save_love_plot(balance_df: pd.DataFrame, output_path: Path) -> None:
    """Plot covariate SMD Love plot for both comparisons with +/-0.1 thresholds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    covariates = list(dict.fromkeys(balance_df["covariate"].tolist()))
    y_positions = list(range(len(covariates)))
    y_map = {cov: idx for idx, cov in enumerate(covariates)}

    fig, ax = plt.subplots(figsize=(9, 7))
    styles = [
        ("Womens E-Mail vs No E-Mail", "#1f77b4", "o", -0.10),
        ("Mens E-Mail vs No E-Mail", "#d62728", "s", 0.10),
    ]

    for comp_label, color, marker, offset in styles:
        sub = balance_df[balance_df["comparison"] == comp_label]
        ys = [y_map[cov] + offset for cov in sub["covariate"]]
        ax.scatter(
            sub["smd"],
            ys,
            label=comp_label,
            color=color,
            marker=marker,
            s=42,
            alpha=0.9,
            zorder=3,
        )

    ax.axvline(0.0, color="#555555", linestyle="-", linewidth=0.9, zorder=1)
    ax.axvline(-0.1, color="#b22222", linestyle="--", linewidth=1.1, label="|SMD| = 0.1", zorder=2)
    ax.axvline(0.1, color="#b22222", linestyle="--", linewidth=1.1, zorder=2)

    max_abs = max(0.12, float(balance_df["smd"].abs().max()) * 1.15)
    ax.set_xlim(-max_abs, max_abs)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([cov.replace("$", r"\$") for cov in covariates], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Mean Difference (SMD)")
    ax.set_title("Baseline Covariate Balance (Love Plot)")
    ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
    ax.grid(axis="y", linestyle=":", alpha=0.3, zorder=0)
    ax.legend(loc="best", frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> int:
    """Execute SQL validity queries, compute SRM and SMD tables, and save outputs."""
    tables_dir = REPORTS / "tables"
    figures_dir = REPORTS / "figures"
    srm_csv = tables_dir / "srm.csv"
    smd_csv = tables_dir / "balance_smd.csv"
    love_plot_png = figures_dir / "balance_love_plot.png"

    con = connect()
    try:
        arm_counts_df = run_sql_file(con, "01_arm_counts.sql")
        summary_df = run_sql_file(con, "02_covariate_summary_by_arm.sql")
    finally:
        con.close()

    counts = {str(row["segment"]): int(row["n"]) for _, row in arm_counts_df.iterrows()}
    ratios = {arm: 1.0 / len(counts) for arm in counts}
    srm_result = srm_test(counts=counts, ratios=ratios)
    _save_srm_table(arm_counts_df, srm_result, ratios, srm_csv)

    balance_frames = [
        balance_table(summary_df, treated=treated, control=control, n=counts)
        for treated, control in COMPARISONS
    ]
    balance_df = pd.concat(balance_frames, ignore_index=True)
    smd_csv.parent.mkdir(parents=True, exist_ok=True)
    balance_df.to_csv(smd_csv, index=False)
    _save_love_plot(balance_df, love_plot_png)

    flagged_df = balance_df[balance_df["abs_smd_ge_0_1"]]
    print("=== SRM Check ===")
    print(f"Observed: {srm_result.observed}")
    print(f"Expected: { {k: round(v, 2) for k, v in srm_result.expected.items()} }")
    print(
        f"chi2={srm_result.chi2:.6f}, df={srm_result.df}, "
        f"p_value={srm_result.p_value:.6f}, alpha={srm_result.alpha}, alarm={srm_result.alarm}"
    )
    print("=== Covariate Balance (SMD) ===")
    print(f"Total comparisons x covariates: {len(balance_df)}")
    print(f"Covariates with |SMD| >= 0.1: {len(flagged_df)}")
    print(f"Max |SMD|: {balance_df['smd'].abs().max():.6f}")
    print(f"Saved: {srm_csv}")
    print(f"Saved: {smd_csv}")
    print(f"Saved: {love_plot_png}")

    if srm_result.alarm:
        print(
            "SRM BÁO ĐỘNG: Sample Ratio Mismatch detected (p < alpha). "
            "Halt outcome analysis and record in DECISIONS.md."
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
