CREATE TABLE IF NOT EXISTS ingestion_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source        TEXT NOT NULL,
    endpoint      TEXT NOT NULL,
    fetched_at    TEXT NOT NULL,
    http_status   INTEGER,
    n_records     INTEGER,
    sha256        TEXT,
    note          TEXT
);

CREATE TABLE IF NOT EXISTS raw_api_response (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ingestion_id  INTEGER NOT NULL REFERENCES ingestion_log(id),
    source        TEXT NOT NULL,
    dataset       TEXT NOT NULL,
    page          INTEGER NOT NULL,
    payload       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS wb_country (
    iso3          TEXT PRIMARY KEY,
    iso2          TEXT,
    name          TEXT NOT NULL,
    region        TEXT,
    income_level  TEXT,
    capital       TEXT,
    longitude     REAL,
    latitude      REAL,
    is_aggregate  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS wb_indicator_value (
    iso3          TEXT NOT NULL,
    indicator_id  TEXT NOT NULL,
    year          INTEGER NOT NULL,
    value         REAL,
    obs_status    TEXT,
    ingestion_id  INTEGER NOT NULL REFERENCES ingestion_log(id),
    PRIMARY KEY (iso3, indicator_id, year)
);

CREATE TABLE IF NOT EXISTS who_vehicles (
    iso3          TEXT NOT NULL,
    year          INTEGER NOT NULL,
    registered_vehicles REAL,
    ingestion_id  INTEGER NOT NULL REFERENCES ingestion_log(id),
    PRIMARY KEY (iso3, year)
);

CREATE INDEX IF NOT EXISTS idx_wbv_indicator_year
    ON wb_indicator_value (indicator_id, year);
