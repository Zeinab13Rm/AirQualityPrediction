"""
Cleans raw_readings into the normalised tables: countries, locations,
sources and readings.

Each cleaning step prints the problem it looked for, how many rows it
affected and what was done. The same lines are written to pipeline_log, so
the printout is the cleaning log for the report. raw_readings is never changed.

Usage (from the repository root, after 01_load_raw.py):
    python src/02_clean_to_tables.py
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from pipeline_utils import hours_to_next_reading, is_valid_gap, log_pipeline_run, parse_utc, to_utc_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"
SCRIPT = "02_clean_to_tables.py"

# Continent is empty for these countries because the GeoNames code "NA"
# (North America) was read as missing when the dataset was built.
# All 29 are in North/Central America or the Caribbean.
NORTH_AMERICA_CODES = {
    "AG", "AW", "BB", "BS", "BZ", "CA", "CR", "CU", "CW", "DM", "DO", "GP",
    "GT", "HN", "HT", "JM", "KY", "LC", "MQ", "MX", "NI", "PA", "PR", "SV",
    "TC", "TT", "US", "VC", "VI",
}

# Cities with fewer valid next-day pairs than this are dropped. The six
# cities below the cut-off have 1 to 18 pairs; the next lowest has 43.
MIN_PAIRS_PER_CITY = 30

# Values outside these ranges are physically impossible and are set to NULL.
VALID_RANGES = {
    "humidity": (0, 100),
    "clouds_all": (0, 100),
    "visibility": (0, None),
    "wind_speed": (0, None),
    "wind_gust": (0, None),
    "rain_1h": (0, None),
    "rain_3h": (0, None),
    "snow_1h": (0, None),
    "pm2_5": (0, None),
    "pm10": (0, None),
    "co": (0, None),
    "no": (0, None),
    "no2": (0, None),
    "o3": (0, None),
    "so2": (0, None),
    "nh3": (0, None),
}

READING_COLUMNS = [
    "geonameid", "collection_time_utc", "weather_time_utc", "air_time_utc",
    "sunset_utc", "sunrise_utc", "weather_id", "weather_main", "temp",
    "feels_like", "temp_min", "temp_max", "pressure", "sea_level", "grnd_level",
    "humidity", "visibility", "clouds_all", "wind_speed", "wind_deg",
    "wind_gust", "rain_1h", "rain_3h", "snow_1h", "aqi", "pm2_5", "pm10",
    "co", "no", "no2", "o3", "so2", "nh3",
]

KAGGLE_SOURCE = {
    "source_id": "openweather_kaggle",
    "dataset": "Global Weather & Air Pollution Dataset "
               "(openweather_weather_airpollution_top3cities_per_country.csv)",
    "provider": "Kaggle; data from OpenWeather Current Weather and Air Pollution APIs and GeoNames",
    "url": "https://www.kaggle.com/datasets/xjoannax88/global-weather-and-air-pollution-dataset",
    "licence": "Attribution 4.0 International (CC BY 4.0)",     
    "retrieved_at": "2026-12-06",  # dataset generated_at in data/raw/README.md
    "collection_period": "2026-04-24 to 2026-12-06",
    "notes": "One instantaneous snapshot per city per day. AQI is OpenWeather's 1-5 index, not an official daily AQI.",
}


class CleaningLog:
    """Prints each cleaning step and keeps it for pipeline_log."""

    def __init__(self):
        self.steps = []

    def step(self, name, n_affected, action, rows_left):
        line = f"{name}: {n_affected:,} affected -> {action} ({rows_left:,} rows left)"
        print(f"  {line}")
        self.steps.append((rows_left, line))


def drop_missing_timestamps(df, log):
    missing = df["air_time"].isna()
    df = df[~missing]
    log.step("rows without air_time_utc", missing.sum(), "dropped", len(df))
    return df


def drop_duplicate_readings(df, log):
    dupes = df.duplicated(subset=["geonameid", "air_time"])
    df = df[~dupes]
    log.step("duplicate (city, air_time_utc)", dupes.sum(), "dropped", len(df))

    day = df["air_time"].dt.date
    same_day = pd.DataFrame({"geonameid": df["geonameid"], "day": day}).duplicated()
    log.step("more than one reading per city per UTC day", same_day.sum(), "checked only", len(df))
    return df


def fill_continent(df, log):
    missing = df["continent"].isna()
    countries = set(df.loc[missing, "country_code"])
    unexpected = countries - NORTH_AMERICA_CODES
    if unexpected:
        raise ValueError(f"Continent missing for unexpected countries: {sorted(unexpected)}")
    df.loc[missing, "continent"] = "NA"
    log.step(f"continent missing ({len(countries)} countries)", missing.sum(), "filled with 'NA' (North America)", len(df))
    return df


def unify_city_names(df, log):
    # Some geonameids appear with two spellings (e.g. Geneva/Geneve).
    # Keep the spelling used most often for that city.
    counts = df.groupby(["geonameid", "city_name_ascii"]).size().rename("n").reset_index()
    counts = counts.sort_values(["geonameid", "n"], ascending=[True, False])
    best = counts.drop_duplicates("geonameid").set_index("geonameid")["city_name_ascii"]

    n_names = counts.groupby("geonameid").size()
    for geonameid in n_names[n_names > 1].index:
        others = counts.loc[counts["geonameid"] == geonameid, "city_name_ascii"].tolist()
        print(f"    {geonameid}: {others} -> {best[geonameid]}")

    renamed = df["city_name_ascii"] != df["geonameid"].map(best)
    df["city_name_ascii"] = df["geonameid"].map(best)
    log.step(f"cities with two spellings ({(n_names > 1).sum()} geonameids)", renamed.sum(), "renamed to most frequent spelling", len(df))
    return df


def drop_low_coverage_cities(df, log):
    df = df.sort_values(["geonameid", "air_time"])
    valid_pair = is_valid_gap(hours_to_next_reading(df))
    pairs = valid_pair.groupby(df["geonameid"]).sum()
    low = pairs[pairs < MIN_PAIRS_PER_CITY]

    names = df.drop_duplicates("geonameid").set_index("geonameid")["city_name_ascii"]
    for geonameid, n in low.items():
        print(f"    {names[geonameid]} ({geonameid}): {n} valid pairs")

    drop = df["geonameid"].isin(low.index)
    df = df[~drop]
    log.step(f"cities with fewer than {MIN_PAIRS_PER_CITY} valid next-day pairs ({len(low)} cities)", drop.sum(), "dropped", len(df))
    return df


def null_out_of_range(df, log):
    total_bad = 0
    for col, (lo, hi) in VALID_RANGES.items():
        bad = df[col].notna() & ((df[col] < lo) | ((hi is not None) & (df[col] > hi)))
        df.loc[bad, col] = None
        total_bad += bad.sum()
        if bad.any():
            log.step(f"{col} out of range", bad.sum(), "set to NULL", len(df))
    log.step(f"range checks on {len(VALID_RANGES)} columns (total out of range)", total_bad, "set to NULL", len(df))

    bad_aqi = ~df["aqi"].between(1, 5)
    df = df[~bad_aqi]
    log.step("aqi outside 1-5", bad_aqi.sum(), "dropped", len(df))
    return df


def report_checks_only(df, log):
    for col in ("wind_gust", "visibility"):
        log.step(f"{col} missing", df[col].isna().sum(), "kept as NULL (imputed in modelling, from training data only)", len(df))

    gap_minutes = (df["air_time"] - parse_utc(df["weather_time_utc"])).abs().dt.total_seconds() / 60
    log.step("weather and air timestamps more than 15 minutes apart", (gap_minutes > 15).sum(), "checked only", len(df))


def latest_row_per(df, key):
    # Population and coordinates are sometimes updated by GeoNames during the
    # collection period; keep the most recent values.
    return df.sort_values("air_time").drop_duplicates(key, keep="last")


def main():
    parser = argparse.ArgumentParser(description="Clean raw readings into normalized tables.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    args = parser.parse_args()
    database = args.database.resolve()

    if not database.exists():
        raise FileNotFoundError(f"Database not found: {database}")

    with sqlite3.connect(database) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        df = pd.read_sql("SELECT * FROM raw_readings", conn)
        if df.empty:
            raise ValueError("raw_readings is empty")

        print(f"Cleaning {len(df):,} raw rows")
        log = CleaningLog()

        df["air_time"] = parse_utc(df["air_time_utc"])
        df = drop_missing_timestamps(df, log)
        df = drop_duplicate_readings(df, log)
        df = fill_continent(df, log)
        df = unify_city_names(df, log)
        df = drop_low_coverage_cities(df, log)
        df = null_out_of_range(df, log)
        report_checks_only(df, log)

        countries = latest_row_per(df, "country_code")[
            ["country_code", "country_name", "country_capital", "country_population", "continent"]
        ]
        locations = latest_row_per(df, "geonameid")[
            ["geonameid", "country_code", "city_name_ascii", "city_population",
             "population_rank_in_country", "geo_lat", "geo_lon", "city_dem",
             "city_timezone_geonames"]
        ].rename(columns={"geo_lat": "geo_latitude", "geo_lon": "geo_longitude"})

        df["air_time_utc"] = to_utc_text(df["air_time"])
        readings = df.sort_values(["geonameid", "air_time"])[READING_COLUMNS].copy()
        readings.insert(0, "ReadingID", range(1, len(readings) + 1))

        with conn:
            conn.execute("DELETE FROM model_features")
            conn.execute("DELETE FROM readings")
            conn.execute("DELETE FROM locations")
            conn.execute("DELETE FROM countries")
            conn.execute("DELETE FROM sources WHERE source_id = ?", (KAGGLE_SOURCE["source_id"],))
            countries.to_sql("countries", conn, if_exists="append", index=False)
            locations.to_sql("locations", conn, if_exists="append", index=False)
            readings.to_sql("readings", conn, if_exists="append", index=False)
            pd.DataFrame([KAGGLE_SOURCE]).to_sql("sources", conn, if_exists="append", index=False)

            problems = conn.execute("PRAGMA foreign_key_check").fetchall()
            if problems:
                raise ValueError(f"Foreign key problems: {problems[:5]}")

            for rows_left, line in log.steps:
                log_pipeline_run(conn, SCRIPT, rows_left, line)
            log_pipeline_run(
                conn, SCRIPT, len(readings),
                f"done: countries={len(countries)}, locations={len(locations)}, readings={len(readings)}",
            )

    print(
        f"\nClean tables: {len(readings):,} readings, {len(locations):,} locations, "
        f"{len(countries):,} countries"
    )


if __name__ == "__main__":
    main()
