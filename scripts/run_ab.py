"""Run A/B testing analysis (C1, C2, descriptive, MDE, Holm/BH, Lin adjustment) and save outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from uplift_ab.ab import (
    adjust_pvalues,
    diff_mean_welch_bootstrap,
    diff_prop_ci,
    lin_adjusted_effect,
    mde_two_sample,
    n_per_arm_for_effect,
    rel_lift_ci,
)
from uplift_ab.config import REPORTS, SEED
from uplift_ab.data import load_hillstrom
from uplift_ab.db import connect, run_sql_file

CONTROL_ARM = "No E-Mail"
COMPARISONS: tuple[tuple[str, str], ...] = (
    ("Womens E-Mail", CONTROL_ARM),
    ("Mens E-Mail", CONTROL_ARM),
)
LIN_COVARIATES: list[str] = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "zip_code",
    "channel",
]
CONVERSION_TARGET_DELTA: float = 0.001


def _build_effects_table(
    arm_df: pd.DataFrame,
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute primary, secondary, and descriptive A/B effect estimates with Holm/BH adjustment."""
    by_arm = arm_df.set_index("segment")
    rows: list[dict[str, object]] = []

    for treated, control in COMPARISONS:
        n_t = int(by_arm.loc[treated, "n"])
        n_c = int(by_arm.loc[control, "n"])
        comp_label = f"{treated} vs {control}"

        for outcome, count_col, family in (
            ("visit", "visits", "primary"),
            ("conversion", "conversions", "secondary"),
        ):
            x_t = int(by_arm.loc[treated, count_col])
            x_c = int(by_arm.loc[control, count_col])
            diff_res = diff_prop_ci(x_t=x_t, n_t=n_t, x_c=x_c, n_c=n_c)
            lift_res = rel_lift_ci(x_t=x_t, n_t=n_t, x_c=x_c, n_c=n_c)
            rows.append(
                {
                    "comparison": comp_label,
                    "outcome": outcome,
                    "family": family,
                    "n_t": n_t,
                    "n_c": n_c,
                    "mean_t": diff_res["p_t"],
                    "mean_c": diff_res["p_c"],
                    "diff": diff_res["diff"],
                    "ci_low": diff_res["ci_low"],
                    "ci_high": diff_res["ci_high"],
                    "p_raw": diff_res["p_value"],
                    "p_adj": None,
                    "adj_method": "holm" if family == "primary" else "fdr_bh",
                    "lift": lift_res["lift"],
                    "lift_ci_low": lift_res["ci_low"],
                    "lift_ci_high": lift_res["ci_high"],
                }
            )

        y_t = raw_df.loc[raw_df["segment"] == treated, "spend"].to_numpy()
        y_c = raw_df.loc[raw_df["segment"] == control, "spend"].to_numpy()
        spend_res = diff_mean_welch_bootstrap(y_t=y_t, y_c=y_c, n_boot=2000, seed=SEED)
        rows.append(
            {
                "comparison": comp_label,
                "outcome": "spend",
                "family": "secondary",
                "n_t": n_t,
                "n_c": n_c,
                "mean_t": spend_res["mean_t"],
                "mean_c": spend_res["mean_c"],
                "diff": spend_res["diff"],
                "ci_low": spend_res["ci_low"],
                "ci_high": spend_res["ci_high"],
                "p_raw": spend_res["p_value"],
                "p_adj": None,
                "adj_method": "fdr_bh",
                "lift": None,
                "lift_ci_low": None,
                "lift_ci_high": None,
            }
        )

    # Descriptive comparison: Womens E-Mail vs Mens E-Mail for visit (diff and CI only, no p_adj)
    w_arm, m_arm = "Womens E-Mail", "Mens E-Mail"
    desc_res = diff_prop_ci(
        x_t=int(by_arm.loc[w_arm, "visits"]),
        n_t=int(by_arm.loc[w_arm, "n"]),
        x_c=int(by_arm.loc[m_arm, "visits"]),
        n_c=int(by_arm.loc[m_arm, "n"]),
    )
    rows.append(
        {
            "comparison": f"{w_arm} vs {m_arm}",
            "outcome": "visit",
            "family": "descriptive",
            "n_t": int(by_arm.loc[w_arm, "n"]),
            "n_c": int(by_arm.loc[m_arm, "n"]),
            "mean_t": desc_res["p_t"],
            "mean_c": desc_res["p_c"],
            "diff": desc_res["diff"],
            "ci_low": desc_res["ci_low"],
            "ci_high": desc_res["ci_high"],
            "p_raw": None,
            "p_adj": None,
            "adj_method": None,
            "lift": None,
            "lift_ci_low": None,
            "lift_ci_high": None,
        }
    )

    effects_df = pd.DataFrame(rows)

    primary_mask = effects_df["family"] == "primary"
    effects_df.loc[primary_mask, "p_adj"] = adjust_pvalues(
        effects_df.loc[primary_mask, "p_raw"].astype(float).tolist(),
        method="holm",
    )

    secondary_mask = effects_df["family"] == "secondary"
    effects_df.loc[secondary_mask, "p_adj"] = adjust_pvalues(
        effects_df.loc[secondary_mask, "p_raw"].astype(float).tolist(),
        method="fdr_bh",
    )

    ordered_cols = [
        "comparison",
        "outcome",
        "family",
        "n_t",
        "n_c",
        "mean_t",
        "mean_c",
        "diff",
        "ci_low",
        "ci_high",
        "p_raw",
        "p_adj",
        "adj_method",
        "lift",
        "lift_ci_low",
        "lift_ci_high",
    ]
    return effects_df[ordered_cols]


def _build_mde_table(arm_df: pd.DataFrame) -> pd.DataFrame:
    """Compute MDE for C1 actual sample sizes and required sample size for 0.1 pp conversion."""
    by_arm = arm_df.set_index("segment")
    n_t = int(by_arm.loc["Womens E-Mail", "n"])
    n_c = int(by_arm.loc[CONTROL_ARM, "n"])

    p_visit_c = float(by_arm.loc[CONTROL_ARM, "visits"]) / n_c
    p_conv_c = float(by_arm.loc[CONTROL_ARM, "conversions"]) / n_c
    spend_mean_c = float(by_arm.loc[CONTROL_ARM, "spend_mean"])
    spend_var_c = float(by_arm.loc[CONTROL_ARM, "spend_var_samp"])

    specs = [
        ("visit", p_visit_c, p_visit_c * (1.0 - p_visit_c)),
        ("conversion", p_conv_c, p_conv_c * (1.0 - p_conv_c)),
        ("spend", spend_mean_c, spend_var_c),
    ]

    rows: list[dict[str, object]] = []
    for outcome, mean_c, var_c in specs:
        mde_abs = mde_two_sample(var=var_c, n_t=n_t, n_c=n_c, alpha=0.05, power=0.8)
        rows.append(
            {
                "row_type": "mde_c1",
                "outcome": outcome,
                "n_t": n_t,
                "n_c": n_c,
                "alpha": 0.05,
                "power": 0.8,
                "mean_control": mean_c,
                "var_control": var_c,
                "mde_abs": mde_abs,
                "mde_rel": mde_abs / mean_c,
                "target_delta": None,
                "required_n_per_arm": None,
            }
        )

    var_conv_c = p_conv_c * (1.0 - p_conv_c)
    req_n = n_per_arm_for_effect(
        var=var_conv_c,
        delta=CONVERSION_TARGET_DELTA,
        alpha=0.05,
        power=0.8,
    )
    rows.append(
        {
            "row_type": "required_n_per_arm",
            "outcome": "conversion",
            "n_t": None,
            "n_c": None,
            "alpha": 0.05,
            "power": 0.8,
            "mean_control": p_conv_c,
            "var_control": var_conv_c,
            "mde_abs": None,
            "mde_rel": None,
            "target_delta": CONVERSION_TARGET_DELTA,
            "required_n_per_arm": req_n,
        }
    )
    return pd.DataFrame(rows)


def _build_adjusted_visit_table(
    arm_df: pd.DataFrame,
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare unadjusted diff-in-proportions vs Lin-adjusted HC2 OLS on visit."""
    by_arm = arm_df.set_index("segment")
    rows: list[dict[str, object]] = []

    for treated, control in COMPARISONS:
        x_t = int(by_arm.loc[treated, "visits"])
        n_t = int(by_arm.loc[treated, "n"])
        x_c = int(by_arm.loc[control, "visits"])
        n_c = int(by_arm.loc[control, "n"])
        unadj = diff_prop_ci(x_t=x_t, n_t=n_t, x_c=x_c, n_c=n_c)

        pair_df = raw_df[raw_df["segment"].isin([treated, control])].copy()
        pair_df["treat"] = (pair_df["segment"] == treated).astype("int8")
        adj = lin_adjusted_effect(
            pair_df,
            outcome="visit",
            treat_col="treat",
            covariates=LIN_COVARIATES,
        )

        rows.append(
            {
                "comparison": f"{treated} vs {control}",
                "outcome": "visit",
                "n": int(adj["n"]),
                "diff_unadj": unadj["diff"],
                "se_unadj": unadj["se"],
                "ci_low_unadj": unadj["ci_low"],
                "ci_high_unadj": unadj["ci_high"],
                "p_value_unadj": unadj["p_value"],
                "tau_adj": adj["tau"],
                "se_adj": adj["se"],
                "ci_low_adj": adj["ci_low"],
                "ci_high_adj": adj["ci_high"],
                "p_value_adj": adj["p_value"],
                "se_ratio": float(adj["se"]) / float(unadj["se"]),
            }
        )
    return pd.DataFrame(rows)


def _save_forest_plot(effects_df: pd.DataFrame, output_path: Path) -> None:
    """Create a 3-panel forest plot (one panel per outcome) with 95% CIs and zero line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel_specs = [
        ("visit", "Visit Rate Difference (proportion)", "#1f77b4", "{:.4f}"),
        ("conversion", "Conversion Rate Difference (proportion)", "#2ca02c", "{:.4f}"),
        ("spend", "Spend Difference (USD, bootstrap 95% CI)", "#d62728", "{:.3f}"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.8), gridspec_kw={"height_ratios": [1.3, 1.0, 1.0]})

    for ax, (outcome, xlabel, color, fmt) in zip(axes, panel_specs):
        sub = effects_df[effects_df["outcome"] == outcome].reset_index(drop=True)
        ys = list(range(len(sub)))

        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
        for idx, row in sub.iterrows():
            diff = float(row["diff"])
            ci_low = float(row["ci_low"])
            ci_high = float(row["ci_high"])
            row_color = "#7f7f7f" if row["family"] == "descriptive" else color
            ax.errorbar(
                x=diff,
                y=idx,
                xerr=[[diff - ci_low], [ci_high - diff]],
                fmt="o",
                color=row_color,
                ecolor=row_color,
                elinewidth=2.0,
                capsize=4,
                markersize=6,
                zorder=3,
            )

        labels = [
            f"{row['comparison']} ({row['family']})" for _, row in sub.iterrows()
        ]
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_ylim(len(sub) - 0.4, -0.6)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(f"Outcome: {outcome}", loc="left", fontsize=10, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)

        x_min = min(0.0, float(sub["ci_low"].min()))
        x_max = max(0.0, float(sub["ci_high"].max()))
        span = max(x_max - x_min, 1e-6)
        ax.set_xlim(x_min - 0.12 * span, x_max + 0.38 * span)

        for idx, row in sub.iterrows():
            text = (
                f"{fmt.format(float(row['diff']))} "
                f"[{fmt.format(float(row['ci_low']))}, {fmt.format(float(row['ci_high']))}]"
            )
            ax.text(
                float(row["ci_high"]) + 0.03 * span,
                idx,
                text,
                va="center",
                ha="left",
                fontsize=8.5,
                color="#222222",
            )

    fig.suptitle("Hillstrom A/B Treatment Effects (95% CI)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> int:
    """Execute A/B analysis pipeline, save tables/figure, and print summary."""
    tables_dir = REPORTS / "tables"
    figures_dir = REPORTS / "figures"
    effects_csv = tables_dir / "ab_effects.csv"
    mde_csv = tables_dir / "mde.csv"
    adj_csv = tables_dir / "ab_adjusted_visit.csv"
    forest_png = figures_dir / "ab_effects_forest.png"

    con = connect()
    try:
        arm_df = run_sql_file(con, "03_outcome_by_arm.sql")
    finally:
        con.close()

    raw_df = load_hillstrom()

    effects_df = _build_effects_table(arm_df=arm_df, raw_df=raw_df)
    mde_df = _build_mde_table(arm_df=arm_df)
    adj_df = _build_adjusted_visit_table(arm_df=arm_df, raw_df=raw_df)

    tables_dir.mkdir(parents=True, exist_ok=True)
    effects_df.to_csv(effects_csv, index=False)
    mde_df.to_csv(mde_csv, index=False)
    adj_df.to_csv(adj_csv, index=False)
    _save_forest_plot(effects_df=effects_df, output_path=forest_png)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)

    print("=== Outcome Summary by Arm (SQL 03) ===")
    print(arm_df.to_string(index=False))
    print("\n=== A/B Effects (Primary: Holm, Secondary: BH) ===")
    print(effects_df.to_string(index=False))
    print("\n=== Minimum Detectable Effect (MDE) & Sample Size ===")
    print(mde_df.to_string(index=False))
    print("\n=== Lin Covariate Adjustment (visit) ===")
    print(adj_df.to_string(index=False))
    print(f"\nSaved: {effects_csv}")
    print(f"Saved: {mde_csv}")
    print(f"Saved: {adj_csv}")
    print(f"Saved: {forest_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
