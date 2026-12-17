# Air Quality Prediction

This project explores weather and air-pollution measurements for the three largest cities in each country. The dataset includes measurements such as AQI, PM2.5, and PM10.

## Project files

- `data/raw/`: source dataset in CSV and Parquet formats, with dataset details in `README.md`
- `sql/`: SQL schema scripts for the main database and country-indicator tables
- `sql/schema.sql`: base schema for clean, feature, and pipeline-log tables
- `sql/country_indicators_schema.sql`: schema for World Bank and WHO acquisition tables
- `sql/country_features_schema.sql`: schema for country-feature data-quality logs
- `src/01_load_raw.py`: rebuilds the schema and loads the CSV into `raw_readings`
- `src/02_clean_to_tables.py`: cleans `raw_readings` into the country, location, source and reading tables, printing a count at every step (the cleaning log, also stored in `pipeline_log`)
- `src/03_build_features.py`: builds `model_features`, one row per next-day pair (label `label_aqi_next` = AQI of the same city's next reading 20 to 28 hours later), with today's values, lag features and calendar features
- `src/pipeline_utils.py`: helpers shared by the steps (the 20 to 28 hour gap rule, timestamp parsing, logging)
- `src/04_acquire_country_indicators.py`: pulls country indicators from the World Bank and WHO APIs into the database
- `src/05_build_country_features.py`: builds one row of country indicators per country
- `src/06_check_country_join.py`: checks how well the air quality country codes match the country indicators
- `src/07_train_models.py`: trains and evaluates the next-day models
- `src/08_tune_hyperparameters.py`: searches model settings on training and validation data; run before `07_train_models.py`
- `src/09_feature_experiments.py`: tries longer history and other new inputs on validation data only
- `src/10_random_forest.py`: checks the random forest on its own (with and without the country inputs, feature importance, interval against persistence), using the splits and tuned settings of `07_train_models.py`
- `src/11_keras_network.py`: small Keras neural network on the same rounds and inputs as `07_train_models.py`, compared with persistence
- `src/12_GPU_with_CUDA_supportability_check.py`: Check for available system GPU to be used by TensorFlow for Keras neural network training
- `src/run_all.py`: rebuilds `data/air_quality.db` by running all pipeline stages in order
- `src/load_raw.py`: compatibility entry point for the raw-loading stage
- `main.py`: examines timestamp gaps between consecutive UTC days for weather and air-quality readings
- `docs/country_indicators.md`: sources, data quality checks and join results for the country indicators

## Getting started

Requires Python 3 and the packages in `requirements.txt`. From the project root, install them with:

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

Rerunning step 02 empties `model_features`, so run step 03 after it.

## Cleaning summary

`02_clean_to_tables.py` applies the fixes found in the audit (`reports/data_audit_report.txt`):

| Problem | Rows affected | Action |
|---|---|---|
| No `air_time_utc` timestamp | 583 | Dropped |
| Duplicate (city, timestamp) or two readings on one UTC day | 0 | Checked |
| Continent empty for 29 North/Central American and Caribbean countries ("NA" read as missing) | 16,634 | Filled with "NA" |
| Same `geonameid` with two spellings (5 cities, e.g. Geneva/Geneve) | 165 | Most frequent spelling kept |
| Cities with fewer than 30 valid next-day pairs (6 cities) | 86 | Dropped |
| Values outside physical ranges (negative pollutants, humidity outside 0 to 100, AQI outside 1 to 5) | 0 | Checked |
| `wind_gust` / `visibility` missing | 44,539 / 141 | Kept as NULL; imputed in modelling from the training split only |

Result: 131,744 readings for 592 cities in 209 countries. `03_build_features.py` then keeps 129,865 next-day pairs. It drops each city's last reading (592) and readings whose next reading is not 20 to 28 hours later (1,287, around 26 Apr, 11 to 12 Aug and 28 Nov).

The author-derived columns `target_aqi_class`, `target_pm25` and `target_pm10` hold **today's** values, not tomorrow's, and are never used. Persistence ("tomorrow's AQI equals today's") is right for 73.3% of the pairs, which is the baseline to beat.

Generate a comprehensive raw-data audit with:

```bash
python src/data_analysis.py
```

To mirror the terminal output to an additional text file:

```bash
python src/data_analysis.py 2>&1 | tee reports/data_audit_console.txt
```

The audit writes `reports/data_audit_report.txt` plus supporting CSV summaries for missing values, numeric ranges, daily coverage, city coverage, low-coverage cities, and timestamp-gap anomalies. Use `--database` or `--output-dir` to override the default paths.

## Modelling

```bash
python -m venv venv && source venv/bin/activate
python -m pip install -r requirements.txt
python src/run_all.py
python src/08_tune_hyperparameters.py
python src/07_train_models.py
python src/10_random_forest.py   # optional
python src/11_keras_network.py   # optional
```

None of these scripts is part of `run_all.py`. The settings search takes about half an hour, the training script several minutes. Scripts 10 and 11 import `07_train_models.py` and read the output of `08_tune_hyperparameters.py` (10 only), so run those first.

- **Split:** countries are dealt into 5 groups within continents (seed 42). In each of 5 rounds one group is the test set (from 1 November), the next is the validation set (September and October) and the other three are the training set (before 1 September). Test predictions of the 5 rounds are pooled before scoring.
- **Models:** random forest, SVM (fitted on at most 15,000 rows), KNN and a small neural network, compared with majority-class and persistence baselines.
- **Preprocessing:** median imputation (with a "was missing" flag, except for `wind_gust`), log transform of pollutants, scaling and clipping to +/-10, all fitted on the fitting rows only. The database keeps the NULLs.
- **Selection:** `08_tune_hyperparameters.py` searches settings on training and validation data only. In each round, settings, model and input set are chosen on that round's validation macro-F1.
- **Measures:** macro-F1 (main), accuracy, within-one-category accuracy, mean error per class in categories, and quadratic weighted kappa, because the categories are ordered.
- **Outputs:** `reports/model_results/` (pooled results, per round, settings used, per class, per continent, confusion matrix, country groups, intervals against persistence).
- **Extra experiment:** `09_feature_experiments.py` tries longer history and other new inputs on validation data only.
- **Random forest check:** `10_random_forest.py` writes `reports/random_forest/` (scores with and without the country inputs, 95% intervals against persistence and for the effect of the country inputs, feature importance).
- **Keras network:** `11_keras_network.py` writes `reports/keras_network/` (per round and pooled against persistence). It uses all 33 inputs, chooses plain or class-weighted training and the number of epochs on validation, and needs TensorFlow (in `requirements.txt`).

## Country indicators

Country-level context for each reading: urban population share, GDP per capita, energy use per capita and vehicles per 1,000 people. The tables are written to `data/air_quality.db`, and `python src/run_all.py` runs these steps after the air quality stages. The acquisition step calls the World Bank and WHO APIs, so it needs an internet connection. To rerun them on their own, from the project root:

```bash
python src/04_acquire_country_indicators.py
python src/05_build_country_features.py
python src/06_check_country_join.py
```

See [`docs/country_indicators.md`](docs/country_indicators.md) for details.

## Data sources

OpenWeather current weather and air-pollution APIs, and GeoNames city and country data. See [`data/raw/README.md`](data/raw/README.md) for collection details.

World Bank World Development Indicators API and WHO Global Health Observatory API for the country indicators.
