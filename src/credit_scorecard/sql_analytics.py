"""DuckDB SQL analytics runner for credit risk portfolio profiling."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


def parse_named_sql_queries(sql_path: str | Path) -> dict[str, str]:
    """Parse `-- name: <query_name>` blocks from a SQL file."""
    text = Path(sql_path).read_text(encoding="utf-8")
    queries: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("-- name:"):
            if current_name and buffer:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = stripped.split(":", 1)[1].strip()
            buffer = []
        elif current_name is not None:
            buffer.append(line)

    if current_name and buffer:
        queries[current_name] = "\n".join(buffer).strip()

    return queries


def run_credit_risk_sql_suite(
    X: pd.DataFrame,
    y: pd.Series,
    sql_path: str | Path = "sql/credit_risk_analytics.sql",
) -> dict[str, pd.DataFrame]:
    """Execute all named credit risk SQL queries in DuckDB against the in-memory dataset."""
    df = X.copy()
    df["target_default"] = y.astype(int).values
    queries = parse_named_sql_queries(sql_path)

    con = duckdb.connect(database=":memory:")
    try:
        con.register("heloc_credit", df)
        results = {name: con.execute(query).fetchdf() for name, query in queries.items()}
    finally:
        con.close()

    return results
