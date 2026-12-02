"""DuckDB connection and SQL-file execution helpers."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import duckdb
import pandas as pd

from uplift_ab.config import HILLSTROM_CSV, REPO_ROOT

SQL_DIR: Path = REPO_ROOT / "sql"


def _format_sql_literal(value: Any) -> str:
    """Format a Python scalar or Path as a safe SQL literal for non-preparable DDL."""
    if isinstance(value, Path):
        escaped = str(value).replace("'", "''")
        return f"'{escaped}'"
    if isinstance(value, str):
        escaped = value.replace("'", "''")
        return f"'{escaped}'"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    raise TypeError(f"Unsupported SQL parameter type for literal binding: {type(value).__name__}")


def _substitute_params(sql_text: str, params: dict[str, Any]) -> str:
    """Replace ``$name`` DuckDB placeholders with SQL literals when DDL cannot be prepared."""
    rendered = sql_text
    for key, val in params.items():
        pattern = re.compile(rf"\${re.escape(key)}(?![A-Za-z0-9_])")
        literal = _format_sql_literal(val)
        rendered = pattern.sub(lambda _match, lit=literal: lit, rendered)
    return rendered


def run_sql_file(
    con: duckdb.DuckDBPyConnection,
    name: str,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read ``sql/<name>``, execute it on ``con`` with optional parameters, and return a DataFrame.

    Args:
        con: Active DuckDB connection.
        name: Filename inside ``sql/`` (e.g. ``"01_arm_counts.sql"``).
        params: Optional mapping of ``$name`` parameter values.

    Returns:
        Query result as a pandas DataFrame.

    Raises:
        FileNotFoundError: If ``sql/<name>`` does not exist.
    """
    sql_path = SQL_DIR / name
    if not sql_path.is_file():
        raise FileNotFoundError(f"SQL file not found: {sql_path}")

    sql_text = sql_path.read_text(encoding="utf-8")
    if params is None:
        return con.execute(sql_text).df()

    try:
        return con.execute(sql_text, params).df()
    except duckdb.BinderException as exc:
        # DuckDB cannot prepare DDL statements such as CREATE VIEW with $params.
        if "can't be prepared" not in str(exc):
            raise
        rendered_sql = _substitute_params(sql_text, params)
        return con.execute(rendered_sql).df()


def connect(csv_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection and create the ``hillstrom`` view.

    Args:
        csv_path: Optional path to the Hillstrom CSV file. Defaults to ``HILLSTROM_CSV``.

    Returns:
        In-memory DuckDB connection with view ``hillstrom`` registered.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
    """
    target_path = HILLSTROM_CSV if csv_path is None else Path(csv_path)
    if not target_path.exists():
        raise FileNotFoundError(f"Hillstrom CSV not found at: {target_path}")

    con = duckdb.connect(database=":memory:")
    try:
        run_sql_file(con, "00_create_view.sql", {"csv_path": str(target_path)})
    except Exception:
        con.close()
        raise
    return con
