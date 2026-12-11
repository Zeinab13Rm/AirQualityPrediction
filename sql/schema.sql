PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS readings;
DROP TABLE IF EXISTS locations;
DROP TABLE IF EXISTS countries;
DROP TABLE IF EXISTS sources;
DROP TABLE IF EXISTS model_features;
DROP TABLE IF EXISTS pipeline_log;
DROP TABLE IF EXISTS raw_readings;

CREATE TABLE countries (
    country_code TEXT PRIMARY KEY,
    country_name TEXT,
    country_capital TEXT,
    country_population INTEGER,
    continent TEXT
);

CREATE TABLE locations (
    geonameid INTEGER PRIMARY KEY,
    country_code TEXT NOT NULL,
    city_name_ascii TEXT,
    city_population INTEGER,
    population_rank_in_country INTEGER,
    geo_latitude REAL,
    geo_longitude REAL,
    city_dem INTEGER,
    city_timezone_geonames TEXT,
    FOREIGN KEY (country_code)
        REFERENCES countries(country_code)
);

CREATE TABLE sources (
    uniqueID TEXT PRIMARY KEY,
    source_weather TEXT,
    source_air TEXT,
    source_city_selection TEXT
);

CREATE TABLE readings (
    ReadingID INTEGER PRIMARY KEY,
    geonameid INTEGER NOT NULL,
    collection_time_utc TEXT,
    weather_time_utc TEXT,
    air_time_utc TEXT,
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
    visibility INTEGER,
    clouds_all INTEGER,
    wind_speed REAL,
    wind_deg INTEGER,
    wind_gust REAL,
    rain_1h REAL,
    rain_3h REAL,
    snow_1h REAL,
    aqi INTEGER CHECK (aqi BETWEEN 1 AND 5),
    pm2_5 REAL,
    pm10 REAL,
    co REAL,
    no REAL,
    no2 REAL,
    o3 REAL,
    so2 REAL,
    nh3 REAL,
    UNIQUE (geonameid, air_time_utc),
    FOREIGN KEY (geonameid)
        REFERENCES locations(geonameid)
);

CREATE TABLE model_features (
    ReadingID INTEGER PRIMARY KEY,
    geonameid INTEGER NOT NULL,
    temp REAL,
    feels_like REAL,
    humidity INTEGER,
    pressure INTEGER,
    wind_speed REAL,
    clouds_all INTEGER,
    visibility INTEGER,
    rain_1h REAL,
    snow_1h REAL,
    pm2_5 REAL,
    pm10 REAL,
    co REAL,
    no REAL,
    no2 REAL,
    o3 REAL,
    so2 REAL,
    nh3 REAL,
    target_aqi_class INTEGER,
    target_pm25 REAL,
    target_pm10 REAL,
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

CREATE INDEX idx_readings_location_id
    ON readings(geonameid);

CREATE INDEX idx_readings_collection_time
    ON readings(collection_time_utc);