import argparse
import sqlite3
from pathlib import Path

import pandas as pd


POLLUTANTS = ["pm2_5", "pm10", "co", "no", "no2", "o3", "so2", "nh3"]
MEASUREMENTS = [
    "temp",
    "feels_like",
    "humidity",
    "pressure",
    "wind_speed",
    "clouds_all",
    "visibility",
    "rain_1h",
    "snow_1h",
    "aqi",
] + POLLUTANTS


def count_outside(series, lower=None, upper=None):
    values = series.dropna()
    outside = pd.Series(False, index=values.index)
    if lower is not None:
        outside |= values < lower
    if upper is not None:
        outside |= values > upper
    return int(outside.sum())


def format_table(table):
    if table is None or table.empty:
        return "  None"
    return table.to_string()


def main():
    parser = argparse.ArgumentParser(
        description="Audit the raw_readings table and produce a detailed report."
    )
    parser.add_argument(
        "--database",
        default="data/air_quality.db",
        help="SQLite database containing the raw_readings table.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory for the text report and supporting CSV exports.",
    )
    args = parser.parse_args()

    database = Path(args.database)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not database.exists():
        raise FileNotFoundError(f"Database not found: {database}")

    with sqlite3.connect(database) as conn:
        df = pd.read_sql("SELECT * FROM raw_readings", conn)

    if df.empty:
        raise ValueError("raw_readings is empty")

    source_columns = df.columns.copy()

    df["weather_time"] = pd.to_datetime(df["weather_time_utc"], utc=True, errors="coerce")
    df["air_time"] = pd.to_datetime(df["air_time_utc"], utc=True, errors="coerce")
    df["weather_date"] = df["weather_time"].dt.date
    df["air_date"] = df["air_time"].dt.date

    row_count, column_count = df.shape
    missing = df[source_columns].isna().sum()
    missing_summary = (
        missing[missing > 0]
        .rename("missing_count")
        .to_frame()
        .assign(missing_pct=lambda x: (x["missing_count"] / len(df) * 100).round(4))
        .sort_values(["missing_count", "missing_pct"], ascending=False)
    )

    duplicate_full = df[source_columns].duplicated().sum()
    duplicate_city_day = df.duplicated(subset=["geonameid", "air_date"]).sum()

    per_city = df.groupby("geonameid", dropna=False).size()
    city_identity = df.groupby("geonameid", dropna=False)[
        ["city_name", "country_code"]
    ].nunique(dropna=True)
    inconsistent_cities = city_identity[
        (city_identity["city_name"] > 1) | (city_identity["country_code"] > 1)
    ]
    low_coverage_cities = per_city[per_city < 100].sort_values()
    low_coverage_details = (
        df[df["geonameid"].isin(low_coverage_cities.index)]
        [["geonameid", "city_name", "country_code"]]
        .drop_duplicates()
        .sort_values(["geonameid", "country_code", "city_name"])
    )

    per_weather_day = df.groupby("weather_date", dropna=False).size()
    per_air_day = df.groupby("air_date", dropna=False).size()
    weather_missing_days = per_weather_day.loc[
        per_weather_day.index.isna()
    ].sum() if pd.isna(per_weather_day.index).any() else 0
    air_missing_rows = int(df["air_time"].isna().sum())

    valid_dates = df["air_time"].dropna()
    if valid_dates.empty:
        missing_calendar_days = []
    else:
        full_calendar = pd.date_range(
            valid_dates.min().normalize(), valid_dates.max().normalize(), freq="D"
        ).date
        observed_calendar = set(per_air_day.dropna().index)
        missing_calendar_days = sorted(set(full_calendar) - observed_calendar)

    within_gap_min = (df["air_time"] - df["weather_time"]).dt.total_seconds().abs() / 60
    within_gap_min = within_gap_min.dropna()
    within_gap_over_15 = int((within_gap_min > 15).sum())

    chronological = df.dropna(subset=["geonameid", "air_time"]).sort_values(
        ["geonameid", "air_time"]
    ).copy()
    chronological["gap_hours"] = (
        chronological.groupby("geonameid")["air_time"].diff().dt.total_seconds() / 3600
    )
    consecutive_gaps = chronological["gap_hours"].dropna()
    bad_consecutive = chronological[
        chronological["gap_hours"].notna()
        & ((chronological["gap_hours"] < 20) | (chronological["gap_hours"] > 28))
    ].copy()
    bad_gap_by_date = (
        bad_consecutive.groupby(bad_consecutive["air_time"].dt.date)
        .size()
        .rename("bad_gap_count")
        .sort_index()
    )

    existing_measurements = [c for c in MEASUREMENTS if c in df.columns]
    numeric_summary = df[existing_measurements].describe(percentiles=[0.25, 0.5, 0.75]).T
    numeric_summary = numeric_summary.rename(
        columns={"25%": "q1", "50%": "median", "75%": "q3"}
    )
    numeric_summary["missing"] = df[existing_measurements].isna().sum()
    numeric_summary["missing_pct"] = (
        numeric_summary["missing"] / len(df) * 100
    ).round(4)
    numeric_summary = numeric_summary[
        ["count", "missing", "missing_pct", "mean", "std", "min", "q1", "median", "q3", "max"]
    ]

    range_checks = {
        "humidity": count_outside(df["humidity"], 0, 100)
        if "humidity" in df else None,
        "aqi": int(
            (~df["aqi"].dropna().isin([1, 2, 3, 4, 5])).sum()
        ) if "aqi" in df else None,
        "latitude": count_outside(df["geo_lat"], -90, 90)
        if "geo_lat" in df else None,
        "longitude": count_outside(df["geo_lon"], -180, 180)
        if "geo_lon" in df else None,
    }
    negative_pollutants = {
        column: int((df[column] < 0).sum())
        for column in POLLUTANTS
        if column in df.columns
    }

    constant_columns = [
        column
        for column in source_columns
        if df[column].nunique(dropna=False) == 1
    ]

    continent_counts = df["continent"].value_counts(dropna=False)
    continent_missing_country = (
        df[df["continent"].isna()][["country_code", "country_name"]]
        .value_counts(dropna=False)
        .rename("row_count")
        .reset_index()
        .sort_values(["row_count", "country_code"], ascending=[False, True])
    )

    city_aliases = {}
    if "geonameid" in df.columns and "city_name" in df.columns:
        city_name_counts = df.groupby("geonameid")["city_name"].nunique(dropna=True)
        city_alias_ids = city_name_counts[city_name_counts > 1].index
        city_aliases = {
            "count": len(city_alias_ids),
            "details": (
                df[df["geonameid"].isin(city_alias_ids)]
                [["geonameid", "city_name"]]
                .drop_duplicates()
                .sort_values(["geonameid", "city_name"])
            ),
        }

    timestamp_less = df[df["air_time"].isna()]
    timestamp_less_weather = (
        timestamp_less["weather_time_unix"].describe(include="all").to_frame("weather_time_unix")
        if "weather_time_unix" in timestamp_less else None
    )

    daily_coverage = pd.DataFrame({
        "weather_rows": per_weather_day,
        "air_rows": per_air_day,
    }).sort_index()
    city_coverage = pd.DataFrame({
        "row_count": per_city,
        "distinct_city_names": city_identity["city_name"],
        "distinct_country_codes": city_identity["country_code"],
    }).sort_values(["row_count", "distinct_city_names"])

    missing_summary.to_csv(output_dir / "missing_summary.csv")
    numeric_summary.to_csv(output_dir / "numeric_summary.csv")
    daily_coverage.to_csv(output_dir / "daily_coverage.csv")
    city_coverage.to_csv(output_dir / "city_coverage.csv")
    low_coverage_details.to_csv(
        output_dir / "low_coverage_cities.csv", index=False
    )
    bad_consecutive[
        ["geonameid", "city_name", "country_code", "air_time", "gap_hours"]
    ].head(1000).to_csv(output_dir / "consecutive_gap_anomalies.csv", index=False)

    lines = []
    lines.extend([
        "=" * 78,
        "RAW DATA COMPREHENSIVE AUDIT REPORT",
        "=" * 78,
        f"Database: {database}",
        f"Source table: raw_readings",
        f"Rows: {len(df):,}",
        f"Source columns: {len(source_columns)}",
        "",
        "1. EXECUTIVE SUMMARY",
        "-" * 78,
        f"- Complete duplicate rows: {duplicate_full:,}",
        f"- Duplicate geonameid + air date keys: {duplicate_city_day:,}",
        f"- Distinct geonameid values: {df['geonameid'].nunique(dropna=True):,}",
        f"- Rows missing air timestamp: {air_missing_rows:,}",
        f"- Rows missing weather timestamp: {int(df['weather_time'].isna().sum()):,}",
        f"- Calendar dates missing within air-timestamp range: {len(missing_calendar_days):,}",
        f"- Consecutive in-city gaps outside 20-28 hours: {len(bad_consecutive):,}",
        f"- Weather/air timestamps more than 15 minutes apart: {within_gap_over_15:,}",
        f"- Cities with fewer than 100 rows: {len(low_coverage_cities):,}",
    ])

    lines.extend(["", "2. DATASET SHAPE AND SOURCE QUALITY", "-" * 78,
                  f"- Shape: {row_count:,} rows x {column_count:,} columns",
                  "- Constant source columns:", f"  {', '.join(constant_columns) if constant_columns else 'None'}"])

    lines.extend(["", "3. MISSING VALUES", "-" * 78,
                  format_table(missing_summary), "",
                  "- Continent value counts:",
                  format_table(continent_counts.to_frame("row_count")),
                  "- Countries/locations with missing continent:",
                  format_table(continent_missing_country.head(20))])

    lines.extend(["", "4. GEOGRAPHIC IDENTITY AND COVERAGE", "-" * 78,
                  f"- Distinct cities: {df['geonameid'].nunique(dropna=True):,}",
                  f"- Distinct country codes: {df['country_code'].nunique(dropna=True):,}",
                  f"- Distinct country names: {df['country_name'].nunique(dropna=True):,}",
                  "- Rows per geonameid summary:",
                  format_table(per_city.describe().to_frame("row_count").T),
                  f"- Inconsistent geonameid identities: {len(inconsistent_cities):,}",
                  format_table(inconsistent_cities),
                  f"- City alias geonameids: {city_aliases.get('count', 0):,}",
                  format_table(city_aliases.get("details")),
                  "- Low-coverage city details:",
                  format_table(low_coverage_details)])

    lines.extend(["", "5. DUPLICATION", "-" * 78,
                  f"- Fully identical source rows: {duplicate_full:,}",
                  f"- Duplicate geonameid + air date combinations: {duplicate_city_day:,}",
                  "- Duplicate city/date rows do not imply identical measurements; they indicate multiple readings on that date."])

    lines.extend(["", "6. TEMPORAL COVERAGE", "-" * 78,
                  f"- Rows missing air timestamp: {air_missing_rows:,}",
                  f"- Rows missing weather timestamp: {int(df['weather_time'].isna().sum()):,}",
                  "- First and last rows by air timestamp:",
                  f"  {valid_dates.min()} to {valid_dates.max()}" if not valid_dates.empty else "  None",
                  f"- Missing dates in the observed air-timestamp calendar: {missing_calendar_days}",
                  "- Most common daily air row counts:",
                  format_table(per_air_day.value_counts().sort_index().to_frame("number_of_dates").head(20)),
                  "- Days with unusual row counts (not equal to the mode):",
                  format_table(per_air_day[
                      per_air_day != per_air_day.mode().iloc[0]
                  ].to_frame("air_rows")) if not per_air_day.empty else "  None"])

    lines.extend(["", "7. TIMESTAMP CONSISTENCY", "-" * 78,
                  "- Weather vs air gap minutes:",
                  format_table(within_gap_min.describe().to_frame("minutes").T),
                  f"- Weather/air pairs more than 15 minutes apart: {within_gap_over_15:,}",
                  "- Consecutive per-city air gaps (hours):",
                  format_table(consecutive_gaps.describe().to_frame("hours").T),
                  "- 1st, 50th, and 99th percentiles:",
                  format_table(consecutive_gaps.quantile([0.01, 0.50, 0.99]).to_frame("hours")),
                  f"- Consecutive gaps outside 20-28 hours: {len(bad_consecutive):,}",
                  "- Bad-gap counts by date:",
                  format_table(bad_gap_by_date.to_frame())])

    lines.extend(["", "8. MEASUREMENTS AND PLAUSIBLE RANGES", "-" * 78,
                  format_table(numeric_summary),
                  "- Plausible-range failures:",
                  f"  humidity outside 0-100: {range_checks['humidity']:,}" if range_checks["humidity"] is not None else "  humidity outside 0-100: column not present",
                  f"  AQI outside 1-5: {range_checks['aqi']:,}" if range_checks["aqi"] is not None else "  AQI outside 1-5: column not present",
                  f"  latitude outside -90 to 90: {range_checks['latitude']:,}" if range_checks["latitude"] is not None else "  latitude outside -90 to 90: column not present",
                  f"  longitude outside -180 to 180: {range_checks['longitude']:,}" if range_checks["longitude"] is not None else "  longitude outside -180 to 180: column not present",
                  "- Negative pollutant values:",
                  format_table(pd.Series(negative_pollutants, name="negative_count").to_frame()) if negative_pollutants else "  None"])

    lines.extend(["", "9. CONSTANTS AND CATEGORICAL SETTINGS", "-" * 78,
                  f"- Constant columns: {', '.join(constant_columns) if constant_columns else 'None'}",
                  "- Weather units:",
                  format_table(df["units_weather"].value_counts(dropna=False).to_frame("row_count")) if "units_weather" in df else "  Column not present"])

    lines.extend(["", "10. TIMESTAMP-LESS AIR RECORDS", "-" * 78,
                  f"- Row count: {len(timestamp_less):,}",
                  format_table(timestamp_less_weather)])

    lines.extend(["", "11. EXPORTS", "-" * 78,
                  f"- Missing values: {output_dir / 'missing_summary.csv'}",
                  f"- Numeric summary: {output_dir / 'numeric_summary.csv'}",
                  f"- Daily coverage: {output_dir / 'daily_coverage.csv'}",
                  f"- City coverage: {output_dir / 'city_coverage.csv'}",
                  f"- Low-coverage cities: {output_dir / 'low_coverage_cities.csv'}",
                  f"- Consecutive-gap anomalies: {output_dir / 'consecutive_gap_anomalies.csv'}",
                  "", "=" * 78])

    report_path = output_dir / "data_audit_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    console_lines = [
        f"Audit complete: {len(df):,} rows, {len(source_columns):,} source columns",
        f"Text report: {report_path}",
        f"Supporting CSVs: {output_dir}",
    ]
    print("\n".join(console_lines))
    with report_path.open("a", encoding="utf-8") as report:
        report.write("\n" + "\n".join(console_lines) + "\n")


if __name__ == "__main__":
    main()
