import argparse
import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"
DEFAULT_CSV = PROJECT_ROOT / "data" / "raw" / "openweather_weather_airpollution_top3cities_per_country.csv"
SCHEMA_FILE = PROJECT_ROOT / "sql" / "schema.sql"


def main():
    parser = argparse.ArgumentParser(description="Rebuild the SQLite schema and load raw CSV data.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    database = args.database.resolve()
    csv_path = args.csv.resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {csv_path}")

    database.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])

    with sqlite3.connect(database) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA_FILE.read_text(encoding="utf-8"))
        df.to_sql("raw_readings", conn, if_exists="replace", index=False, chunksize=10000)
        conn.execute(
            """
            INSERT INTO pipeline_log
                (script_name, ran_at, row_count, message)
            VALUES ('01_load_raw.py', datetime('now'), ?, ?)
            """,
            (len(df), "Loaded raw CSV without transformations"),
        )

    print(f"Loaded {len(df):,} raw rows into {database}")


if __name__ == "__main__":
    main()
