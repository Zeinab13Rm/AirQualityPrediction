"""
Builds one row per country from the raw indicator tables.

For each indicator it takes the most recent non-null value at or before
--target-year and keeps the year it came from, so staleness stays visible.
Vehicles per 1,000 people is derived from WHO registered vehicles divided by
World Bank population for the same year.

Every check is written to dq_log so the cleaning steps can be reproduced
and reported.

Usage (from the repository root, after the acquisition step):
    python src/05_build_country_features.py --target-year 2025
"""

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"

# World Bank indicator code -> column name in country_features
WB_INDICATORS = {
    "SP.URB.TOTL.IN.ZS": "urban_pop_pct",
    "NY.GDP.PCAP.CD": "gdp_per_capita_usd",
    "EG.USE.PCAP.KG.OE": "energy_use_kgoe_per_capita",
    "SP.POP.TOTL": "population",
}

FEATURES_SCHEMA = """
CREATE TABLE IF NOT EXISTS dq_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at      TEXT NOT NULL,
    dataset     TEXT NOT NULL,
    check_name  TEXT NOT NULL,
    n_affected  INTEGER NOT NULL,
    action      TEXT NOT NULL
);
"""

VALID_RANGES = {
    "urban_pop_pct": (0, 100),
    "gdp_per_capita_usd": (0, None),
    "energy_use_kgoe_per_capita": (0, None),
    "population": (1, None),
}

MAX_AGE_YEARS = 10


def log_check(conn, run_at, check_name, n_affected, action):
    conn.execute(
        "INSERT INTO dq_log (run_at, dataset, check_name, n_affected, action) "
        "VALUES (?, 'country_features', ?, ?, ?)",
        (run_at, check_name, int(n_affected), action),
    )
    print(f"  {check_name}: {n_affected} -> {action}")


def log_pipeline_run(conn, script_name, row_count, message):
    conn.execute(
        """
        INSERT INTO pipeline_log
            (script_name, ran_at, row_count, message)
        VALUES (?, datetime('now'), ?, ?)
        """,
        (script_name, row_count, message),
    )


def latest_at_or_before(df, value_col, target_year):
    df = df[(df["year"] <= target_year) & df[value_col].notna()]
    idx = df.groupby("iso3")["year"].idxmax()
    return df.loc[idx, ["iso3", value_col, "year"]].set_index("iso3")


def main():
    parser = argparse.ArgumentParser(description="Build one row of country indicators per country.")
    parser.add_argument("--database", "--db", dest="database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--target-year", type=int, default=2025)
    args = parser.parse_args()
    database = args.database.resolve()
    ty = args.target_year
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if not database.exists():
        raise FileNotFoundError(f"Database not found: {database}")

    conn = sqlite3.connect(database)
    conn.executescript(FEATURES_SCHEMA)

    countries = pd.read_sql("SELECT * FROM wb_country", conn)
    values = pd.read_sql("SELECT iso3, indicator_id, year, value FROM wb_indicator_value", conn)
    vehicles = pd.read_sql("SELECT iso3, year, registered_vehicles FROM who_vehicles", conn)

    print(f"Building country features for target year {ty}")

    # Regional and income-group aggregates share the indicator endpoint with real countries.
    aggregates = set(countries.loc[countries["is_aggregate"] == 1, "iso3"])
    n_agg_rows = values["iso3"].isin(aggregates).sum()
    values = values[~values["iso3"].isin(aggregates)]
    log_check(conn, run_at, "aggregate_rows_removed", n_agg_rows,
              "dropped region and income-group rows")

    real = countries[countries["is_aggregate"] == 0].set_index("iso3")
    features = real[["iso2", "name", "region", "income_level"]].copy()

    for indicator_id, col in WB_INDICATORS.items():
        sub = values[values["indicator_id"] == indicator_id].rename(columns={"value": col})

        lo, hi = VALID_RANGES[col]
        bad = sub[col].notna() & ((sub[col] < lo) | ((hi is not None) & (sub[col] > hi)))
        log_check(conn, run_at, f"{col}_out_of_range", bad.sum(), "set to null")
        sub.loc[bad, col] = None

        latest = latest_at_or_before(sub, col, ty).rename(columns={"year": f"{col}_year"})
        features = features.join(latest)

        stale = (ty - features[f"{col}_year"] > MAX_AGE_YEARS).sum()
        log_check(conn, run_at, f"{col}_older_than_{MAX_AGE_YEARS}y", stale,
                  "set to null")
        features.loc[ty - features[f"{col}_year"] > MAX_AGE_YEARS, [col, f"{col}_year"]] = None

        missing = features[col].isna().sum()
        log_check(conn, run_at, f"{col}_missing", missing, "left null, no imputation at this stage")

    # Vehicles per 1,000: divide by population in the same year as the vehicle count.
    pop = values[values["indicator_id"] == "SP.POP.TOTL"][["iso3", "year", "value"]]
    pop = pop.rename(columns={"value": "pop_same_year"})
    veh = latest_at_or_before(vehicles, "registered_vehicles", ty).reset_index()
    veh = veh.merge(pop, on=["iso3", "year"], how="left")

    no_pop = veh["pop_same_year"].isna().sum()
    log_check(conn, run_at, "vehicles_without_matching_population", no_pop,
              "vehicles_per_1000 left null")

    veh["vehicles_per_1000"] = veh["registered_vehicles"] / veh["pop_same_year"] * 1000
    implausible = veh["vehicles_per_1000"] > 1500
    log_check(conn, run_at, "vehicles_per_1000_above_1500", implausible.sum(), "set to null")
    veh.loc[implausible, "vehicles_per_1000"] = None

    stale = ty - veh["year"] > MAX_AGE_YEARS
    log_check(conn, run_at, f"vehicles_per_1000_older_than_{MAX_AGE_YEARS}y", stale.sum(),
              "set to null")
    veh.loc[stale, "vehicles_per_1000"] = None
    veh.loc[veh["vehicles_per_1000"].isna(), "year"] = None

    veh = veh.set_index("iso3")[["vehicles_per_1000", "year"]].rename(
        columns={"year": "vehicles_per_1000_year"})
    features = features.join(veh)
    log_check(conn, run_at, "vehicles_per_1000_missing",
              features["vehicles_per_1000"].isna().sum(), "left null")

    features["target_year"] = ty
    features["built_at"] = run_at
    features.reset_index().to_sql("country_features", conn, if_exists="replace", index=False)

    complete = features[list(WB_INDICATORS.values()) + ["vehicles_per_1000"]].notna().all(axis=1)
    log_pipeline_run(
        conn, "05_build_country_features.py", len(features),
        f"Built country features for target year {ty}; {complete.sum()} with all indicators",
    )
    conn.commit()
    print(f"\ncountry_features: {len(features)} countries, {complete.sum()} with all indicators")
    conn.close()


if __name__ == "__main__":
    main()
