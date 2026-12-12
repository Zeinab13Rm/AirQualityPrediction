"""
Checks how well the air quality readings join to country_features.

Reads the distinct country codes from the clean countries table and reports
which have no match in country_features, and which match but are missing
one or more indicators. Results are written to dq_log in the project database.

Usage (from the repository root):
    python src/06_check_country_join.py
"""

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"

FEATURE_COLUMNS = [
    "urban_pop_pct",
    "gdp_per_capita_usd",
    "energy_use_kgoe_per_capita",
    "vehicles_per_1000",
]


def log_pipeline_run(conn, script_name, row_count, message):
    conn.execute(
        """
        INSERT INTO pipeline_log
            (script_name, ran_at, row_count, message)
        VALUES (?, datetime('now'), ?, ?)
        """,
        (script_name, row_count, message),
    )


def main():
    parser = argparse.ArgumentParser(description="Check how air quality country codes match the country indicators.")
    parser.add_argument("--database", "--db", dest="database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--air-db", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--air-table", default="countries")
    args = parser.parse_args()
    database = args.database.resolve()
    air_db = args.air_db.resolve()
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for path in (database, air_db):
        if not path.exists():
            raise FileNotFoundError(f"Database not found: {path}")

    with sqlite3.connect(air_db) as air:
        air.execute("PRAGMA foreign_keys = ON")
        codes = pd.read_sql(
            f"SELECT DISTINCT country_code FROM {args.air_table} "
            "WHERE country_code IS NOT NULL AND country_code != ''",
            air,
        )["country_code"]

    conn = sqlite3.connect(database)
    conn.execute("PRAGMA foreign_keys = ON")
    features = pd.read_sql(
        f"SELECT iso2, name, {', '.join(FEATURE_COLUMNS)} FROM country_features", conn
    )
    merged = pd.DataFrame({"iso2": codes}).merge(features, on="iso2", how="left")

    unmatched = merged[merged["name"].isna()]
    matched = merged[merged["name"].notna()]
    incomplete = matched[matched[FEATURE_COLUMNS].isna().any(axis=1)]

    print(f"Air quality country codes: {len(codes)}")
    print(f"Matched to country_features: {len(matched)}")
    print(f"Matched with all indicators: {len(matched) - len(incomplete)}")
    print(f"No match: {len(unmatched)} -> {', '.join(sorted(unmatched['iso2']))}")
    print("\nMissing values among matched countries:")
    print(matched[FEATURE_COLUMNS].isna().sum().to_string())

    rows = [
        ("air_codes_without_country_match", len(unmatched),
         "no country features: " + ", ".join(sorted(unmatched["iso2"]))),
        ("air_codes_with_missing_indicators", len(incomplete), "left null"),
    ]
    conn.executemany(
        "INSERT INTO dq_log (run_at, dataset, check_name, n_affected, action) "
        "VALUES (?, 'country_join', ?, ?, ?)",
        [(run_at, name, n, action) for name, n, action in rows],
    )
    log_pipeline_run(
        conn, "06_check_country_join.py", len(codes),
        f"{len(matched)} of {len(codes)} country codes matched; {len(matched) - len(incomplete)} with all indicators",
    )
    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
