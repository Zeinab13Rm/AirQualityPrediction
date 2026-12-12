"""Small helpers shared by the pipeline steps."""

import pandas as pd

# A next-day pair is only valid when the next reading of the same city comes
# 20 to 28 hours later (see reports/data_audit_report.txt).
MIN_GAP_HOURS = 20
MAX_GAP_HOURS = 28


def hours_to_next_reading(df, city_col="geonameid", time_col="air_time"):
    """Hours from each reading to the same city's next reading (NaN for the last one).

    df must already be sorted by city and time.
    """
    next_time = df.groupby(city_col)[time_col].shift(-1)
    return (next_time - df[time_col]).dt.total_seconds() / 3600


def is_valid_gap(hours):
    return hours.between(MIN_GAP_HOURS, MAX_GAP_HOURS)


def log_pipeline_run(conn, script_name, row_count, message):
    conn.execute(
        """
        INSERT INTO pipeline_log (script_name, ran_at, row_count, message)
        VALUES (?, datetime('now'), ?, ?)
        """,
        (script_name, row_count, message),
    )


def to_utc_text(series):
    """Format a UTC datetime column as ISO text, e.g. 2026-12-06T19:58:18Z."""
    return series.dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(series):
    return pd.to_datetime(series, utc=True, errors="coerce")
