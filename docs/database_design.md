# Database design

SQLite file `data/air_quality.db`, rebuilt from scripts (`python src/run_all.py`) and never edited by hand.
Schema files: `sql/schema.sql`, `sql/country_indicators_schema.sql`, `sql/country_features_schema.sql`.
Diagram: `docs/database_erd.png` (vector: `docs/database_erd.svg`; redraw with `python docs/make_erd.py`).
`PRAGMA foreign_keys = ON` is set on every connection, and `PRAGMA foreign_key_check` reports no violations.

![ERD](database_erd.png)

## Constraints per table

| Table | Primary key | Foreign keys | NOT NULL, UNIQUE, CHECK | Indexes |
|---|---|---|---|---|
| countries | country_code | none (parent) | NOT NULL: country_name, continent | primary key only |
| locations | geonameid | country_code → countries(country_code) | NOT NULL: country_code, city_name_ascii, city_timezone_geonames | idx_locations_country_code |
| readings | ReadingID | geonameid → locations(geonameid) | NOT NULL: geonameid, air_time_utc, aqi. UNIQUE (geonameid, air_time_utc). CHECK: aqi 1–5; humidity, clouds_all 0–100; visibility, wind_speed, wind_gust, rain_1h, rain_3h, snow_1h and the eight pollutants ≥ 0 | idx_readings_location_time |
| model_features | ReadingID | ReadingID → readings (one-to-one); geonameid → locations | NOT NULL: geonameid, country_code, air_time_utc, label_time_utc, gap_hours, aqi, label_aqi_next. CHECK: label_aqi_next 1–5 | idx_model_features_country |
| sources | source_id | none | NOT NULL: dataset | primary key only |
| pipeline_log | log_id | none | NOT NULL: script_name, ran_at | primary key only |
| raw_readings | none | none | none (the 88 CSV columns, loaded unchanged) | none |
| ingestion_log | id | none | NOT NULL: source, endpoint, fetched_at | primary key only |
| raw_api_response | id | ingestion_id → ingestion_log(id) | NOT NULL: ingestion_id, source, dataset, page, payload | primary key only |
| wb_country | iso3 | none | NOT NULL: name, is_aggregate | primary key only |
| wb_indicator_value | (iso3, indicator_id, year) | ingestion_id → ingestion_log(id) | NOT NULL: iso3, indicator_id, year, ingestion_id | idx_wbv_indicator_year |
| who_vehicles | (iso3, year) | ingestion_id → ingestion_log(id) | NOT NULL: iso3, year, ingestion_id | primary key only |
| country_features | iso3 | none | NOT NULL: name, target_year, built_at. CHECK: urban_pop_pct 0–100; gdp_per_capita_usd, energy_use_kgoe_per_capita, vehicles_per_1000 ≥ 0; population ≥ 1 | idx_country_features_iso2 |
| dq_log | id | none | NOT NULL: run_at, dataset, check_name, n_affected, action | primary key only |

## Relationships that are logical joins only (no FOREIGN KEY in the SQL)

- `country_features.iso2` = `countries.country_code` (200 of the 209 air quality countries match; nine territories have no World Bank row).
- `model_features.country_code` is a copy of `locations.country_code`, kept for the country split.
- `wb_indicator_value.iso3` and `who_vehicles.iso3` refer to `wb_country.iso3`.
- `country_features` is built from `wb_country`, `wb_indicator_value` and `who_vehicles` by `05_build_country_features.py`.
- `readings` is produced from `raw_readings` by `02_clean_to_tables.py`.

## Design choices

- Cities are keyed on the GeoNames id, not the name: five cities appear under two spellings.
- Timestamps are stored as UTC ISO text; local hour is computed in Python from the city's time zone.
- Raw data stays in `raw_readings`; cleaning writes to separate tables, with every step logged in `pipeline_log`.
- Missing `wind_gust` and `visibility` stay NULL in the database and are filled in modelling from training rows only.
- Every API response is stored with a hash and fetch time before parsing (`ingestion_log`, `raw_api_response`).
