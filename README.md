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
- `src/acquisition/acquire_country_indicators.py`: pulls country indicators from the World Bank and WHO APIs into the database
- `src/processing/build_country_features.py`: builds one row of country indicators per country
- `src/processing/check_country_join.py`: checks how well the air quality country codes match the country indicators
- `docs/country_indicators.md`: sources, data quality checks and join results for the country indicators

## Getting started

Requires Python 3 and the `pandas`, `numpy`, `matplotlib`, and `requests` packages. From the project root, install them with:

```bash
python -m pip install -r requirements.txt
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

## Country indicators

Country-level context for each reading: urban population share, GDP per capita, energy use per capita and vehicles per 1,000 people. The tables are written to `data/air_quality.db`, and `python src/run_all.py` runs these steps after the air quality stages. The acquisition step calls the World Bank and WHO APIs, so it needs an internet connection. To rerun them on their own, from the project root:

```bash
python src/acquisition/acquire_country_indicators.py
python src/processing/build_country_features.py
python src/processing/check_country_join.py
```

See [`docs/country_indicators.md`](docs/country_indicators.md) for details.

## Data sources

OpenWeather current weather and air-pollution APIs, and GeoNames city and country data. See [`data/raw/README.md`](data/raw/README.md) for collection details.

World Bank World Development Indicators API and WHO Global Health Observatory API for the country indicators.
