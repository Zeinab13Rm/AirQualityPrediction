import sqlite3
import pandas as pd

conn = sqlite3.connect("data/air_quality.db")

# create tables from your schema file
conn.executescript(open("sql/schema.sql").read())

# load the raw CSV untouched into a raw table
df = pd.read_csv("data/raw/openweather_weather_airpollution_top3cities_per_country.csv",
                 keep_default_na=False, na_values=[""])
df.to_sql("raw_readings", conn, if_exists="replace", index=False, chunksize=10000)

conn.commit()
conn.close()