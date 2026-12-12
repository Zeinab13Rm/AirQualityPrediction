-- Data quality log: one row per check per run (kept across runs).
CREATE TABLE IF NOT EXISTS dq_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at      TEXT NOT NULL,
    dataset     TEXT NOT NULL,
    check_name  TEXT NOT NULL,
    n_affected  INTEGER NOT NULL,
    action      TEXT NOT NULL
);

-- One row per country. Each indicator is the latest value at or before
-- target_year; <field>_year records which year it came from.
-- Joins to the air quality data on iso2 = countries.country_code.
DROP TABLE IF EXISTS country_features;
CREATE TABLE country_features (
    iso3                             TEXT PRIMARY KEY,
    iso2                             TEXT,
    name                             TEXT NOT NULL,
    region                           TEXT,
    income_level                     TEXT,
    urban_pop_pct                    REAL CHECK (urban_pop_pct BETWEEN 0 AND 100),
    urban_pop_pct_year               INTEGER,
    gdp_per_capita_usd               REAL CHECK (gdp_per_capita_usd >= 0),
    gdp_per_capita_usd_year          INTEGER,
    energy_use_kgoe_per_capita       REAL CHECK (energy_use_kgoe_per_capita >= 0),
    energy_use_kgoe_per_capita_year  INTEGER,
    population                       REAL CHECK (population >= 1),
    population_year                  INTEGER,
    vehicles_per_1000                REAL CHECK (vehicles_per_1000 >= 0),
    vehicles_per_1000_year           INTEGER,
    target_year                      INTEGER NOT NULL,
    built_at                         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_country_features_iso2
    ON country_features (iso2);
