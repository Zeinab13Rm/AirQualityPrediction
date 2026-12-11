"""
Checks how well the air quality readings join to country_features.

Reads the distinct country codes from the air quality database and reports
which have no match in country_features, and which match but are missing
one or more indicators. Results are written to dq_log in the project database.

Usage (from the repository root):
    python src/processing/check_country_join.py
"""

import argparse
import sqlite3
from datetime import datetime, timezone

import pandas as pd

FEATURE_COLUMNS = [
    "urban_pop_pct",
    "gdp_per_capita_usd",
    "energy_use_kgoe_per_capita",
    "vehicles_per_1000",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", "--database", dest="db", default="data/air_quality.db")
    ap.add_argument("--air-db", default="data/air_quality.db")
    ap.add_argument("--air-table", default="raw_readings")
    args = ap.parse_args()
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with sqlite3.connect(args.air_db) as air:
        codes = pd.read_sql(
            f"SELECT DISTINCT country_code FROM {args.air_table} "
            "WHERE country_code IS NOT NULL AND country_code != ''",
            air,
        )["country_code"]

    conn = sqlite3.connect(args.db)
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
    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
