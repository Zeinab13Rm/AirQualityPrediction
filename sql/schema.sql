PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS model_features;
DROP TABLE IF EXISTS readings;
DROP TABLE IF EXISTS locations;
DROP TABLE IF EXISTS countries;
DROP TABLE IF EXISTS sources;
DROP TABLE IF EXISTS pipeline_log;
DROP TABLE IF EXISTS raw_readings;

-- One row per country (GeoNames ISO2 code). "NA" is North America for
-- continent and is a real value, not a missing one.
CREATE TABLE countries (
    country_code TEXT PRIMARY KEY,
    country_name TEXT NOT NULL,
    country_capital TEXT,
    country_population INTEGER,
    continent TEXT NOT NULL
);

-- One row per city, keyed on the GeoNames id (not on the city name).
CREATE TABLE locations (
    geonameid INTEGER PRIMARY KEY,
    country_code TEXT NOT NULL,
    city_name_ascii TEXT NOT NULL,
    city_population INTEGER,
    population_rank_in_country INTEGER,
    geo_latitude REAL,
    geo_longitude REAL,
    city_dem INTEGER,
    city_timezone_geonames TEXT NOT NULL,
    FOREIGN KEY (country_code)
        REFERENCES countries(country_code)
);

-- Provenance for every dataset in the database. Steps 02 and 04 each
-- write their own rows.
CREATE TABLE sources (
    source_id TEXT PRIMARY KEY,
    dataset TEXT NOT NULL,
    provider TEXT,
    url TEXT,
    licence TEXT,
    retrieved_at TEXT,
    collection_period TEXT,
    notes TEXT
);

-- One instantaneous snapshot per city per day. Timestamps are UTC ISO text.
CREATE TABLE readings (
    ReadingID INTEGER PRIMARY KEY,
    geonameid INTEGER NOT NULL,
    collection_time_utc TEXT,
    weather_time_utc TEXT,
    air_time_utc TEXT NOT NULL,
    sunset_utc TEXT,
    sunrise_utc TEXT,
    weather_id INTEGER,
    weather_main TEXT,
    temp REAL,
    feels_like REAL,
    temp_min REAL,
    temp_max REAL,
    pressure INTEGER,
    sea_level INTEGER,
    grnd_level INTEGER,
    humidity INTEGER CHECK (humidity BETWEEN 0 AND 100),
    visibility INTEGER CHECK (visibility >= 0),
    clouds_all INTEGER CHECK (clouds_all BETWEEN 0 AND 100),
    wind_speed REAL CHECK (wind_speed >= 0),
    wind_deg INTEGER,
    wind_gust REAL CHECK (wind_gust >= 0),
    rain_1h REAL CHECK (rain_1h >= 0),
    rain_3h REAL CHECK (rain_3h >= 0),
    snow_1h REAL CHECK (snow_1h >= 0),
    aqi INTEGER NOT NULL CHECK (aqi BETWEEN 1 AND 5),
    pm2_5 REAL CHECK (pm2_5 >= 0),
    pm10 REAL CHECK (pm10 >= 0),
    co REAL CHECK (co >= 0),
    "no" REAL CHECK ("no" >= 0),
    no2 REAL CHECK (no2 >= 0),
    o3 REAL CHECK (o3 >= 0),
    so2 REAL CHECK (so2 >= 0),
    nh3 REAL CHECK (nh3 >= 0),
    UNIQUE (geonameid, air_time_utc),
    FOREIGN KEY (geonameid)
        REFERENCES locations(geonameid)
);

-- One row per next-day pair: today's reading (ReadingID) and the label,
-- which is the AQI of the same city's next reading 20 to 28 hours later.
-- Every feature uses only today's reading or earlier ones.
CREATE TABLE model_features (
    ReadingID INTEGER PRIMARY KEY,
    geonameid INTEGER NOT NULL,
    country_code TEXT NOT NULL,
    air_time_utc TEXT NOT NULL,
    label_time_utc TEXT NOT NULL,
    gap_hours REAL NOT NULL,
    -- today's air quality
    aqi INTEGER NOT NULL,
    pm2_5 REAL,
    pm10 REAL,
    co REAL,
    "no" REAL,
    no2 REAL,
    o3 REAL,
    so2 REAL,
    nh3 REAL,
    -- today's weather (wind_gust and visibility can be NULL)
    temp REAL,
    feels_like REAL,
    humidity INTEGER,
    pressure INTEGER,
    wind_speed REAL,
    wind_deg INTEGER,
    wind_gust REAL,
    clouds_all INTEGER,
    visibility INTEGER,
    rain_1h REAL,
    snow_1h REAL,
    -- earlier readings (NULL when the earlier gap is outside 20 to 28 hours)
    aqi_lag1 INTEGER,
    pm2_5_lag1 REAL,
    pm10_lag1 REAL,
    aqi_lag2 INTEGER,
    pm2_5_lag2 REAL,
    -- calendar, from the UTC timestamp and the city's timezone
    hour_utc INTEGER,
    local_hour INTEGER,
    day_of_week INTEGER,
    month INTEGER,
    -- label
    label_aqi_next INTEGER NOT NULL CHECK (label_aqi_next BETWEEN 1 AND 5),
    FOREIGN KEY (ReadingID)
        REFERENCES readings(ReadingID),
    FOREIGN KEY (geonameid)
        REFERENCES locations(geonameid)
);

CREATE TABLE pipeline_log (
    log_id INTEGER PRIMARY KEY,
    script_name TEXT NOT NULL,
    ran_at TEXT NOT NULL,
    row_count INTEGER,
    message TEXT
);

CREATE INDEX idx_locations_country_code
    ON locations(country_code);

CREATE INDEX idx_readings_location_time
    ON readings(geonameid, air_time_utc);

CREATE INDEX idx_model_features_country
    ON model_features(country_code);
