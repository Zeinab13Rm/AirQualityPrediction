# Air Quality Prediction

This project explores weather and air-pollution measurements for the three largest cities in each country. The dataset includes measurements such as AQI, PM2.5, and PM10.

## Project files

- `data/raw/`: source dataset in CSV and Parquet formats, with dataset details in `README.md`
- `sql/schema.sql`: SQL schema file
- `src/load_raw.py`: loads the CSV into a local SQLite database at `data/air_quality.db`
- `main.py`: examines timestamp gaps between consecutive UTC days for weather and air-quality readings

## Getting started

Requires Python 3 and the `pandas`, `numpy`, and `matplotlib` packages. From the project root, install them with:

```bash
python -m pip install pandas numpy matplotlib
```

Load the CSV into the local database with:

```bash
python src/load_raw.py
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
