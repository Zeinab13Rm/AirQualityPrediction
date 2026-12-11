import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"


def remove_database(database):
    database = database.resolve()
    for path in (database, Path(str(database) + "-journal"), Path(str(database) + "-shm"), Path(str(database) + "-wal")):
        if path.exists():
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description="Rebuild the complete local database pipeline.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "openweather_weather_airpollution_top3cities_per_country.csv",
    )
    args = parser.parse_args()

    remove_database(args.database)
    scripts = (
        ("01_load_raw.py", ("--database", str(args.database.resolve()), "--csv", str(args.csv.resolve()))),
        ("02_clean_to_tables.py", ("--database", str(args.database.resolve()))),
        ("03_build_features.py", ("--database", str(args.database.resolve()))),
        ("acquisition/acquire_country_indicators.py", ("--database", str(args.database.resolve()))),
        ("processing/build_country_features.py", ("--database", str(args.database.resolve()))),
        (
            "processing/check_country_join.py",
            ("--database", str(args.database.resolve()), "--air-db", str(args.database.resolve())),
        ),
    )

    for script, arguments in scripts:
        print(f"\nRunning {script}")
        subprocess.run(
            [sys.executable, str(SRC_DIR / script), *arguments],
            cwd=PROJECT_ROOT,
            check=True,
        )

    print(f"\nPipeline complete: {args.database.resolve()}")


if __name__ == "__main__":
    main()
