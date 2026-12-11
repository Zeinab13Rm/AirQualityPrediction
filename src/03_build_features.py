import argparse
import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"


def main():
    parser = argparse.ArgumentParser(description="Build model feature rows from clean readings.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    args = parser.parse_args()
    database = args.database.resolve()

    if not database.exists():
        raise FileNotFoundError(f"Database not found: {database}")

    columns = [
        "temp", "feels_like", "humidity", "pressure", "wind_speed", "clouds_all",
        "visibility", "rain_1h", "snow_1h", "pm2_5", "pm10", "co", "no",
        "no2", "o3", "so2", "nh3",
    ]
    target_columns = ["target_aqi_class", "target_pm25", "target_pm10"]

    with sqlite3.connect(database) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        available = {
            row[1] for row in conn.execute("PRAGMA table_info(raw_readings)")
        }
        selected_targets = [column for column in target_columns if column in available]

        # ReadingID is assigned in the same order as raw_readings and 02_clean_to_tables.py.
        raw_query = "SELECT geonameid, " + ", ".join(
            [column for column in columns + selected_targets if column in available]
        ) + " FROM raw_readings"
        raw = pd.read_sql(raw_query, conn)

        features = raw[[column for column in columns if column in raw.columns]].copy()
        features.insert(0, "geonameid", raw["geonameid"])
        features.insert(0, "ReadingID", range(1, len(raw) + 1))
        for column in selected_targets:
            features[column] = raw[column]

        with conn:
            conn.execute("DELETE FROM model_features")
            features.to_sql("model_features", conn, if_exists="append", index=False)
            conn.execute(
                """
                INSERT INTO pipeline_log
                    (script_name, ran_at, row_count, message)
                VALUES ('03_build_features.py', datetime('now'), ?, ?)
                """,
                (len(features), f"target columns={','.join(selected_targets)}"),
            )

    print(f"Built {len(features):,} model feature rows")


if __name__ == "__main__":
    main()
