"""Tests for DuckDB SQL loading and covariate/arm summary queries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from uplift_ab.config import HILLSTROM_CSV, REPO_ROOT
from uplift_ab.data import load_hillstrom
from uplift_ab.db import connect, run_sql_file


def test_run_sql_file_missing_raises(tmp_path: Path) -> None:
    """Verify run_sql_file raises FileNotFoundError when SQL file does not exist."""
    dummy_csv = tmp_path / "dummy.csv"
    pd.DataFrame({"segment": ["No E-Mail"], "history": [10.0]}).to_csv(dummy_csv, index=False)
    con = connect(dummy_csv)
    try:
        with pytest.raises(FileNotFoundError, match="SQL file not found"):
            run_sql_file(con, "99_does_not_exist.sql")
    finally:
        con.close()


def test_sql_files_do_not_reference_outcomes() -> None:
    """Verify pre-T-003 SQL files (00_, 01_, 02_) do not mention visit, conversion, or spend."""
    pre_outcome_prefixes = ("00_", "01_", "02_")
    sql_files = sorted(
        f for f in (REPO_ROOT / "sql").glob("*.sql") if f.name.startswith(pre_outcome_prefixes)
    )
    assert len(sql_files) == 3, "Expected the three pre-outcome SQL files (00_, 01_, 02_) in sql/"
    forbidden = ("visit", "conversion", "spend")
    for sql_file in sql_files:
        text = sql_file.read_text(encoding="utf-8").lower()
        for word in forbidden:
            assert word not in text, f"Forbidden outcome token '{word}' found in {sql_file.name}"


def test_db_arm_counts_and_covariate_summary_match_pandas() -> None:
    """Verify 01_arm_counts.sql and 02_covariate_summary_by_arm.sql match pandas on Hillstrom."""
    if not HILLSTROM_CSV.exists():
        pytest.skip(f"Hillstrom CSV not found at {HILLSTROM_CSV}; run download_data.py first.")

    df = load_hillstrom(HILLSTROM_CSV)
    con = connect(HILLSTROM_CSV)
    try:
        arm_counts = run_sql_file(con, "01_arm_counts.sql")
        summary = run_sql_file(con, "02_covariate_summary_by_arm.sql")
    finally:
        con.close()

    assert int(arm_counts["n"].sum()) == 64000
    pd_counts = df["segment"].value_counts()
    for _, row in arm_counts.iterrows():
        seg = row["segment"]
        assert int(row["n"]) == int(pd_counts[seg])
        assert float(row["share"]) == pytest.approx(float(pd_counts[seg]) / 64000.0, abs=1e-9)

    pd_grouped = df.groupby("segment", observed=True)
    pd_history_mean = pd_grouped["history"].mean()
    pd_history_var = pd_grouped["history"].var(ddof=1)
    pd_recency_mean = pd_grouped["recency"].mean()
    pd_recency_var = pd_grouped["recency"].var(ddof=1)

    for _, row in summary.iterrows():
        seg = row["segment"]
        assert float(row["history_mean"]) == pytest.approx(float(pd_history_mean[seg]), abs=1e-9)
        assert float(row["history_var_samp"]) == pytest.approx(float(pd_history_var[seg]), abs=1e-9)
        assert float(row["recency_mean"]) == pytest.approx(float(pd_recency_mean[seg]), abs=1e-9)
        assert float(row["recency_var_samp"]) == pytest.approx(float(pd_recency_var[seg]), abs=1e-9)
