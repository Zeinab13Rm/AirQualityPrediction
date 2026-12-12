"""
Builds the next-day modelling table (model_features) from the clean readings.

For each city the readings are sorted by time. A row is kept only when the
same city's next reading comes 20 to 28 hours later; the AQI of that next
reading is the label (label_aqi_next). All features come from today's
reading or earlier ones, so nothing from tomorrow leaks into them.

Lag features (yesterday and the day before) are NULL when the earlier gap is
outside 20 to 28 hours, so a lag never jumps over a missing day.

Usage (from the repository root, after 02_clean_to_tables.py):
    python src/03_build_features.py
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from pipeline_utils import hours_to_next_reading, is_valid_gap, log_pipeline_run, parse_utc, to_utc_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"
SCRIPT = "03_build_features.py"

TODAY_COLUMNS = [
    "aqi", "pm2_5", "pm10", "co", "no", "no2", "o3", "so2", "nh3",
    "temp", "feels_like", "humidity", "pressure", "wind_speed", "wind_deg",
    "wind_gust", "clouds_all", "visibility", "rain_1h", "snow_1h",
]

# Author-derived columns that contain the label or are computed from it.
# They must never appear as features.
FORBIDDEN_COLUMNS = {
    "aqi_label", "pm25_category", "target_aqi_class", "target_pm25",
    "target_pm10", "wind_pm25_interaction",
}


def local_hour(df):
    """Hour of day in each city's own timezone."""
    hours = pd.Series(index=df.index, dtype="Int64")
    for tz, group in df.groupby("city_timezone_geonames"):
        hours[group.index] = group["air_time"].dt.tz_convert(tz).dt.hour
    return hours


def main():
    parser = argparse.ArgumentParser(description="Build the next-day feature and label table.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    args = parser.parse_args()
    database = args.database.resolve()

    if not database.exists():
        raise FileNotFoundError(f"Database not found: {database}")

    with sqlite3.connect(database) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        df = pd.read_sql(
            """
            SELECT r.ReadingID, r.geonameid, r.air_time_utc, l.country_code,
                   l.city_timezone_geonames, """ + ", ".join(f'r."{c}"' for c in TODAY_COLUMNS) + """
            FROM readings r
            JOIN locations l ON l.geonameid = r.geonameid
            """,
            conn,
        )
        print(f"Building features from {len(df):,} clean readings")

        df["air_time"] = parse_utc(df["air_time_utc"])
        df = df.sort_values(["geonameid", "air_time"]).reset_index(drop=True)
        by_city = df.groupby("geonameid")

        # Label: the next reading of the same city, if it is 20 to 28 hours later.
        df["gap_hours"] = hours_to_next_reading(df)
        df["label_aqi_next"] = by_city["aqi"].shift(-1)
        df["label_time_utc"] = to_utc_text(by_city["air_time"].shift(-1))

        # Lags: gap_hours of the previous row is the gap from yesterday to today.
        gap_from_prev = by_city["gap_hours"].shift(1)
        gap_prev_to_prev2 = by_city["gap_hours"].shift(2)
        lag1_ok = is_valid_gap(gap_from_prev)
        lag2_ok = lag1_ok & is_valid_gap(gap_prev_to_prev2)

        df["aqi_lag1"] = by_city["aqi"].shift(1).where(lag1_ok)
        df["pm2_5_lag1"] = by_city["pm2_5"].shift(1).where(lag1_ok)
        df["pm10_lag1"] = by_city["pm10"].shift(1).where(lag1_ok)
        df["aqi_lag2"] = by_city["aqi"].shift(2).where(lag2_ok)
        df["pm2_5_lag2"] = by_city["pm2_5"].shift(2).where(lag2_ok)

        # Calendar features from today's timestamp only.
        df["hour_utc"] = df["air_time"].dt.hour
        df["local_hour"] = local_hour(df)
        df["day_of_week"] = df["air_time"].dt.dayofweek
        df["month"] = df["air_time"].dt.month

        n_all = len(df)
        no_next = df["label_aqi_next"].isna()
        bad_gap = ~no_next & ~is_valid_gap(df["gap_hours"])
        df = df[~no_next & ~bad_gap].copy()
        df["label_aqi_next"] = df["label_aqi_next"].astype(int)

        print(f"  last reading of a city (no next reading): {no_next.sum():,} dropped")
        print(f"  next reading not 20-28 hours later: {bad_gap.sum():,} dropped")
        print(f"  lag1 missing (gap before today outside 20-28 h): {df['aqi_lag1'].isna().sum():,} left NULL")
        print(f"  lag2 missing: {df['aqi_lag2'].isna().sum():,} left NULL")

        columns = (
            ["ReadingID", "geonameid", "country_code", "air_time_utc", "label_time_utc", "gap_hours"]
            + TODAY_COLUMNS
            + ["aqi_lag1", "pm2_5_lag1", "pm10_lag1", "aqi_lag2", "pm2_5_lag2",
               "hour_utc", "local_hour", "day_of_week", "month", "label_aqi_next"]
        )
        features = df[columns]

        leaked = FORBIDDEN_COLUMNS & set(features.columns)
        if leaked:
            raise ValueError(f"Forbidden columns in model_features: {sorted(leaked)}")

        with conn:
            conn.execute("DELETE FROM model_features")
            features.to_sql("model_features", conn, if_exists="append", index=False)
            log_pipeline_run(
                conn, SCRIPT, len(features),
                f"next-day pairs from {n_all} readings; dropped {no_next.sum()} without a next reading "
                f"and {bad_gap.sum()} with a gap outside 20-28 h",
            )

    print(f"\nBuilt {len(features):,} next-day pairs")
    print("Label distribution (next-day AQI):")
    print(features["label_aqi_next"].value_counts(normalize=True).sort_index().round(3).to_string())


if __name__ == "__main__":
    main()
