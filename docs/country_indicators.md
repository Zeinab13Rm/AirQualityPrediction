# Country indicators

Country-level context for the air quality data: urbanisation, wealth, energy use and vehicle ownership.

## Sources

| Field | Source | Indicator | Licence |
|---|---|---|---|
| Urban population (% of total) | World Bank WDI API | `SP.URB.TOTL.IN.ZS` | CC BY 4.0 |
| GDP per capita (current US$) | World Bank WDI API | `NY.GDP.PCAP.CD` | CC BY 4.0 |
| Energy use (kg oil equivalent per capita) | World Bank WDI API (IEA data) | `EG.USE.PCAP.KG.OE` | CC BY 4.0 |
| Population | World Bank WDI API | `SP.POP.TOTL` | CC BY 4.0 |
| Registered vehicles | WHO Global Health Observatory API | `RS_194` | WHO terms of use |

The World Bank's "Motor vehicles per 1,000 people" series (`IS.VEH.NVEH.P3`) is an archived Africa Development Indicators table that ends in 2010. Vehicles per 1,000 people is therefore derived as WHO registered vehicles divided by World Bank population for the same year, times 1,000. Most WHO counts are from 2015 to 2017. With a 2025 target year, the 10-year rule removes the counts for 10 countries whose latest figure is from before 2015; this is recorded in `dq_log`.

The air quality readings run from April to early December 2026. Annual figures for 2026 are only published after the year ends, so the target year is 2025, the latest complete year before the readings. Urban population and GDP per capita are available for 2025; energy use falls back to 2024.

## Run

From the repository root:

```bash
python src/04_acquire_country_indicators.py --start 2010 --end 2025
python src/05_build_country_features.py --target-year 2025
python src/06_check_country_join.py
```

All three write to the same database file as the air quality pipeline, `data/air_quality.db`, and run at the end of `python src/run_all.py`. Because `run_all.py` deletes and rebuilds the database, the country tables are recreated on every full rebuild. The three scripts expect the database to exist already, so steps 01 to 03 must have run first; otherwise they stop with a "Database not found" error. Each script also adds one row to the `pipeline_log` table.

The acquisition step stores every raw API response in `raw_api_response` and records each request in `ingestion_log` (endpoint, time, record count, SHA-256 hash) before anything is parsed. Running the acquisition step again on its own adds a new set of rows to these two tables, so they keep a record of every fetch; the parsed tables are replaced, not duplicated.

The build step writes one row per country to `country_features`. For each indicator it takes the latest value at or before the target year and keeps that year in a `<field>_year` column. Every check is recorded in `dq_log`.

## Data quality checks

| Check | Action |
|---|---|
| Regional and income-group aggregates (e.g. "Euro area") | Removed |
| Values outside a valid range (urban share outside 0 to 100, negative GDP or energy) | Set to null |
| Latest value more than 10 years older than the target year | Set to null |
| Vehicle count with no population figure for the same year | Left null |
| More than 1,500 vehicles per 1,000 people (San Marino, very small population) | Set to null |
| Missing values | Left null, no imputation at this stage |

With `--target-year 2025` this gives 217 countries, 126 of them with all indicators present.

## Join to the air quality data

`06_check_country_join.py` matches the `country_code` values (ISO2, from GeoNames) in the clean `countries` table against `country_features.iso2` and logs the result to `dq_log`.

| Result | Countries |
|---|---|
| Country codes in the air quality data | 209 |
| Matched | 200 |
| Matched with all four indicators | 125 |
| No match | 9 |

The 9 unmatched codes are territories the World Bank does not report separately: Western Sahara (EH), French Guiana (GF), Guadeloupe (GP), Martinique (MQ), Réunion (RE), Mayotte (YT), Guernsey (GG), Jersey (JE) and Taiwan (TW). Among matched countries, energy use is missing for 52 and vehicles per 1,000 for 53; GDP per capita for 3.

Namibia does not appear in the air quality data. Its ISO2 code is "NA", which pandas reads as missing by default, so it may have been lost when the dataset was built.

## Tables

- `wb_country`: ISO3 (primary key), ISO2, name, region, income level, capital coordinates, aggregate flag
- `wb_indicator_value`: ISO3, indicator, year, value (long format)
- `who_vehicles`: ISO3, year, registered vehicles
- `country_features`: one row per country, joins on `iso2` or `iso3`; defined in `sql/country_features_schema.sql`
- `ingestion_log`, `raw_api_response`, `dq_log`: provenance and data quality records
- `sources`: one provenance row per dataset (URL, licence, retrieval date)
