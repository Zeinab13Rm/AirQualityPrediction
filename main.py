import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("./openweather_weather_airpollution_top3cities_per_country/openweather_weather_airpollution_top3cities_per_country.csv")

weather_timestamp = pd.to_numeric(df["weather_time_unix"], errors="coerce")
weather_day_utc = pd.to_datetime(weather_timestamp, unit="s", utc=True).dt.normalize()
first_two_days = (
    weather_day_utc.dropna().drop_duplicates().sort_values().head(2)
)

rows_before = len(df)
df = df.loc[~weather_day_utc.isin(first_two_days)].copy()

print(f"Rows in dataset before filtering: {rows_before:,}")
print(
    "Excluded first UTC day(s): "
    + ", ".join(day.strftime("%Y-%m-%d") for day in first_two_days)
)
print(f"Rows dropped: {rows_before - len(df):,}")
print(f"Rows remaining: {len(df):,}")


def format_elapsed(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes}m {seconds}s"


def report_consecutive_day_gaps(data, timestamp_column, label):
    location = data["geonameid"].astype("string")
    missing_location = location.isna() | location.eq("")
    location.loc[missing_location] = (
        data.loc[missing_location, "country_code"].astype("string").fillna("")
        + ":"
        + data.loc[missing_location, "city_name"].astype("string").fillna("")
    )

    observations = pd.DataFrame(
        {
            "timestamp": pd.to_numeric(data[timestamp_column], errors="coerce"),
            "location": location,
            "city": data["city_name"],
            "country": data["country_name"],
        },
        index=data.index,
    ).dropna(subset=["timestamp", "location"])
    observations["day"] = pd.to_datetime(
        observations["timestamp"], unit="s", utc=True
    ).dt.normalize()
    observations = observations.sort_values(["location", "timestamp"])

    by_location = observations.groupby("location", sort=False)
    observations["previous_timestamp"] = by_location["timestamp"].shift()
    observations["previous_day"] = by_location["day"].shift()
    observations["gap_seconds"] = (
        observations["timestamp"] - observations["previous_timestamp"]
    )
    consecutive_day = (
        observations["day"] - observations["previous_day"]
    ).eq(pd.Timedelta(days=1))
    gaps = observations.loc[consecutive_day]

    print(f"\n{label} timestamp gaps across consecutive UTC days:")
    if gaps.empty:
        print("  No consecutive-day readings for the same location.")
        return

    for name, row in (
        ("Minimum", gaps.loc[gaps["gap_seconds"].idxmin()]),
        ("Maximum", gaps.loc[gaps["gap_seconds"].idxmax()]),
    ):
        previous_day = row["previous_day"].strftime("%Y-%m-%d")
        current_day = row["day"].strftime("%Y-%m-%d")
        print(
            f"  {name}: {format_elapsed(row['gap_seconds'])} at "
            f"{row['city']}, {row['country']} "
            f"({previous_day} -> {current_day})"
        )
    print(f"  Consecutive-day pairs analyzed: {len(gaps):,}")


report_consecutive_day_gaps(df, "weather_time_unix", "Weather")
report_consecutive_day_gaps(df, "air_time_unix", "Air quality")
