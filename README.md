# Air Quality Prediction

This project explores weather and air-pollution measurements for the three largest cities in each country. The dataset includes measurements such as AQI, PM2.5, and PM10.

## Project files

- `data/raw/`: source dataset in CSV and Parquet formats, with dataset details in `README.md`
- `sql/schema.sql`: SQL schema for clean, feature, and pipeline-log tables
- `src/01_load_raw.py`: rebuilds the schema and loads the CSV into `raw_readings`
- `src/02_clean_to_tables.py`: creates normalized country, location, source, and reading tables
- `src/03_build_features.py`: builds the model feature and label table
- `src/run_all.py`: rebuilds `data/air_quality.db` by running all pipeline stages in order
- `src/load_raw.py`: compatibility entry point for the raw-loading stage
- `main.py`: examines timestamp gaps between consecutive UTC days for weather and air-quality readings

## Getting started

Requires Python 3 and the `pandas`, `numpy`, and `matplotlib` packages. From the project root, install them with:

```bash
python -m pip install pandas numpy matplotlib
```

The source CSV is stored in `data/raw/` and is required to rebuild the database. Keep it in place so `python src/run_all.py` can find the default input path.

Rebuild the complete database from scripts with:

```bash
python src/run_all.py
```

The database is a generated build output and can always be recreated by running the command above. Individual stages can be rerun safely:

```bash
python src/01_load_raw.py
python src/02_clean_to_tables.py
python src/03_build_features.py
```

Generate a comprehensive raw-data audit with:

```bash
python src/data_analysis.py
```

To mirror the terminal output to an additional text file:

```bash
python src/data_analysis.py 2>&1 | tee reports/data_audit_console.txt
```

The audit writes `reports/data_audit_report.txt` plus supporting CSV summaries for missing values, numeric ranges, daily coverage, city coverage, low-coverage cities, and timestamp-gap anomalies. Use `--database` or `--output-dir` to override the default paths.

## Data sources

OpenWeather current weather and air-pollution APIs, and GeoNames city and country data. See [`data/raw/README.md`](data/raw/README.md) for collection details.
