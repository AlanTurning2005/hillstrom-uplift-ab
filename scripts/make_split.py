"""Generate and persist the fixed 60/20/20 stratified train/valid/test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from uplift_ab.config import REPORTS, SEED
from uplift_ab.data import ARMS, file_sha256, load_hillstrom
from uplift_ab.split import SPLIT_CSV, SPLITS, make_split


def build_split_summary(raw_df: pd.DataFrame, split_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize customer counts per split x segment and visit rates for train/valid only.

    Test-set outcomes are intentionally never accessed or computed prior to T-007.
    """
    merged = split_df.copy()
    non_test_mask = merged["split"] != "test"
    merged.loc[non_test_mask, "visit"] = raw_df.loc[
        merged.loc[non_test_mask, "row_id"].to_numpy(), "visit"
    ].to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    for split_name in SPLITS:
        split_sub = merged.loc[merged["split"] == split_name]
        n_split = len(split_sub)
        for arm in ARMS:
            arm_sub = split_sub.loc[split_sub["segment"] == arm]
            n_cust = len(arm_sub)
            share = n_cust / n_split if n_split > 0 else float("nan")
            visit_rate = float("nan") if split_name == "test" else float(arm_sub["visit"].mean())
            rows.append(
                {
                    "split": split_name,
                    "segment": arm,
                    "n_customers": n_cust,
                    "share_within_split": share,
                    "visit_rate": visit_rate,
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Create fixed stratified split for Hillstrom.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite data/processed/split.csv if it already exists.",
    )
    return parser.parse_args()


def main() -> int:
    """Create or load split.csv, write split_summary.csv, and print counts + SHA-256."""
    args = parse_args()
    raw_df = load_hillstrom()

    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if SPLIT_CSV.exists() and not args.force:
        split_df = pd.read_csv(SPLIT_CSV)
        status_msg = f"Existing split preserved (pass --force to overwrite): {SPLIT_CSV}"
    else:
        split_df = make_split(raw_df, seed=SEED, sizes=(0.6, 0.2, 0.2))
        split_df.to_csv(SPLIT_CSV, index=False)
        status_msg = f"Created split file: {SPLIT_CSV}"

    sha256_hex = file_sha256(SPLIT_CSV)
    summary_df = build_split_summary(raw_df, split_df)

    summary_csv: Path = REPORTS / "tables" / "split_summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_csv, index=False)

    split_totals = (
        summary_df.groupby("split", sort=False)["n_customers"]
        .sum()
        .reindex(SPLITS)
        .reset_index()
    )

    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 120)

    print(status_msg)
    print(f"SHA-256 ({SPLIT_CSV.name}): {sha256_hex}")
    print("\n=== Split Totals ===")
    print(split_totals.to_string(index=False))
    print("\n=== Split x Segment Summary (visit_rate masked on test) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved: {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
