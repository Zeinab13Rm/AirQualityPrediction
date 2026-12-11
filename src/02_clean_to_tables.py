import argparse
import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"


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

        countries = (
            df[["country_code", "country_name", "country_capital", "country_population", "continent"]]
            .drop_duplicates(subset=["country_code"])
        )

        locations = (
            df[
                [
                    "geonameid",
                    "country_code",
                    "city_name_ascii",
                    "city_population",
                    "population_rank_in_country",
                    "geo_lat",
                    "geo_lon",
                    "city_dem",
                    "city_timezone_geonames",
                ]
            ]
            .drop_duplicates(subset=["geonameid"])
            .rename(columns={"geo_lat": "geo_latitude", "geo_lon": "geo_longitude"})
        )

        sources = (
            df[
                ["source_weather", "source_air", "source_city_selection"]
            ]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        sources.insert(0, "uniqueID", ["source_" + str(i + 1) for i in range(len(sources))])

        readings = df[
            [
                "geonameid",
                "collection_time_utc",
                "weather_time_utc",
                "air_time_utc",
                "sunset_utc",
                "sunrise_utc",
                "weather_id",
                "weather_main",
                "temp",
                "feels_like",
                "temp_min",
                "temp_max",
                "pressure",
                "sea_level",
                "grnd_level",
                "humidity",
                "visibility",
                "clouds_all",
                "wind_speed",
                "wind_deg",
                "wind_gust",
                "rain_1h",
                "rain_3h",
                "snow_1h",
                "aqi",
                "pm2_5",
                "pm10",
                "co",
                "no",
                "no2",
                "o3",
                "so2",
                "nh3",
            ]
        ].copy()
        readings.insert(0, "ReadingID", range(1, len(readings) + 1))

        with conn:
            conn.execute("DELETE FROM model_features")
            conn.execute("DELETE FROM readings")
            conn.execute("DELETE FROM locations")
            conn.execute("DELETE FROM countries")
            conn.execute("DELETE FROM sources")
            countries.to_sql("countries", conn, if_exists="append", index=False)
            locations.to_sql("locations", conn, if_exists="append", index=False)
            sources.to_sql("sources", conn, if_exists="append", index=False)
            readings.to_sql("readings", conn, if_exists="append", index=False)
            conn.execute("PRAGMA foreign_key_check")

            conn.execute(
                """
                INSERT INTO pipeline_log
                    (script_name, ran_at, row_count, message)
                VALUES ('02_clean_to_tables.py', datetime('now'), ?, ?)
                """,
                (len(readings), f"countries={len(countries)}, locations={len(locations)}, sources={len(sources)}"),
            )

    print(
        f"Cleaned {len(readings):,} readings, {len(locations):,} locations, "
        f"{len(countries):,} countries, and {len(sources):,} sources"
    )


if __name__ == "__main__":
    main()
