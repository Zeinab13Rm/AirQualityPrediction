"""
Country-level indicators for the air quality project.

Pulls World Bank WDI indicators and the WHO registered vehicles count,
stores the raw API responses in SQLite before any processing, then parses
them into long-format tables.

Usage (from the repository root):
    python src/04_acquire_country_indicators.py
    python src/04_acquire_country_indicators.py --start 2010 --end 2025
"""

import argparse
import hashlib
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"

WB_BASE = "https://api.worldbank.org/v2"
WHO_BASE = "https://ghoapi.azureedge.net/api"

WB_INDICATORS = {
    "SP.URB.TOTL.IN.ZS": "urban_pop_pct",
    "NY.GDP.PCAP.CD": "gdp_per_capita_usd",
    "EG.USE.PCAP.KG.OE": "energy_use_kgoe_per_capita",
    "SP.POP.TOTL": "population",
}

WHO_VEHICLES = "RS_194"  # Number of registered vehicles

SCHEMA = """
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
"""


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_json(url, params=None, retries=4):
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code == 200:
                return resp
            print(f"  HTTP {resp.status_code} for {resp.url}, retrying")
        except requests.RequestException as exc:
            print(f"  request failed ({exc}), retrying")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Giving up on {url}")


def log_ingestion(conn, source, endpoint, status, n_records, raw_bytes, note=None):
    cur = conn.execute(
        "INSERT INTO ingestion_log (source, endpoint, fetched_at, http_status, "
        "n_records, sha256, note) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (source, endpoint, now_utc(), status, n_records,
         hashlib.sha256(raw_bytes).hexdigest(), note),
    )
    return cur.lastrowid


def log_pipeline_run(conn, script_name, row_count, message):
    conn.execute(
        """
        INSERT INTO pipeline_log
            (script_name, ran_at, row_count, message)
        VALUES (?, datetime('now'), ?, ?)
        """,
        (script_name, row_count, message),
    )


def fetch_wb_pages(endpoint, params):
    """Yield (page_number, response) for every page of a World Bank query."""
    params = dict(params, format="json", per_page=1000, page=1)
    while True:
        resp = get_json(endpoint, params)
        meta, _ = resp.json()
        yield params["page"], resp
        if params["page"] >= int(meta["pages"]):
            break
        params["page"] += 1


def load_countries(conn):
    endpoint = f"{WB_BASE}/country"
    rows, raw_pages = [], []
    for page, resp in fetch_wb_pages(endpoint, {}):
        raw_pages.append((page, resp.text))
        rows.extend(resp.json()[1])

    raw_all = "".join(p for _, p in raw_pages).encode()
    ing_id = log_ingestion(conn, "world_bank", endpoint, 200, len(rows), raw_all)
    conn.executemany(
        "INSERT INTO raw_api_response (ingestion_id, source, dataset, page, payload) "
        "VALUES (?, 'world_bank', 'country', ?, ?)",
        [(ing_id, p, txt) for p, txt in raw_pages],
    )

    def to_float(x):
        return float(x) if x not in (None, "") else None

    conn.executemany(
        "INSERT OR REPLACE INTO wb_country VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                c["id"], c["iso2Code"], c["name"], c["region"]["value"],
                c["incomeLevel"]["value"], c["capitalCity"] or None,
                to_float(c["longitude"]), to_float(c["latitude"]),
                1 if c["region"]["id"] == "NA" else 0,
            )
            for c in rows
        ],
    )
    print(f"countries: {len(rows)} rows (ingestion {ing_id})")


def load_wb_indicator(conn, indicator_id, start, end):
    endpoint = f"{WB_BASE}/country/all/indicator/{indicator_id}"
    rows, raw_pages = [], []
    for page, resp in fetch_wb_pages(endpoint, {"date": f"{start}:{end}"}):
        raw_pages.append((page, resp.text))
        rows.extend(resp.json()[1] or [])

    raw_all = "".join(p for _, p in raw_pages).encode()
    ing_id = log_ingestion(conn, "world_bank", endpoint, 200, len(rows), raw_all,
                           note=f"date={start}:{end}")
    conn.executemany(
        "INSERT INTO raw_api_response (ingestion_id, source, dataset, page, payload) "
        "VALUES (?, 'world_bank', ?, ?, ?)",
        [(ing_id, indicator_id, p, txt) for p, txt in raw_pages],
    )

    parsed = [
        (r["countryiso3code"] or r["country"]["id"], indicator_id, int(r["date"]),
         r["value"], r["obs_status"] or None, ing_id)
        for r in rows
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO wb_indicator_value VALUES (?, ?, ?, ?, ?, ?)", parsed
    )
    non_null = sum(1 for p in parsed if p[3] is not None)
    print(f"{indicator_id}: {len(parsed)} rows, {non_null} with values (ingestion {ing_id})")


def load_who_vehicles(conn):
    endpoint = f"{WHO_BASE}/{WHO_VEHICLES}"
    resp = get_json(endpoint)
    records = resp.json()["value"]

    ing_id = log_ingestion(conn, "who_gho", endpoint, resp.status_code,
                           len(records), resp.content)
    conn.execute(
        "INSERT INTO raw_api_response (ingestion_id, source, dataset, page, payload) "
        "VALUES (?, 'who_gho', ?, 1, ?)",
        (ing_id, WHO_VEHICLES, resp.text),
    )

    parsed = [
        (r["SpatialDim"], int(r["TimeDim"]), r["NumericValue"], ing_id)
        for r in records
        if r["SpatialDimType"] == "COUNTRY"
    ]
    conn.executemany("INSERT OR REPLACE INTO who_vehicles VALUES (?, ?, ?, ?)", parsed)
    print(f"{WHO_VEHICLES}: {len(parsed)} country rows (ingestion {ing_id})")


def main():
    parser = argparse.ArgumentParser(description="Fetch World Bank and WHO country indicators into the database.")
    parser.add_argument("--database", "--db", dest="database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--start", type=int, default=2010)
    parser.add_argument("--end", type=int, default=2025)
    args = parser.parse_args()
    database = args.database.resolve()

    if not database.exists():
        raise FileNotFoundError(f"Database not found: {database}")

    conn = sqlite3.connect(database)
    conn.executescript(SCHEMA)
    with conn:
        load_countries(conn)
        for indicator_id in WB_INDICATORS:
            load_wb_indicator(conn, indicator_id, args.start, args.end)
        load_who_vehicles(conn)

        n_values = conn.execute("SELECT COUNT(*) FROM wb_indicator_value").fetchone()[0]
        n_vehicles = conn.execute("SELECT COUNT(*) FROM who_vehicles").fetchone()[0]
        log_pipeline_run(
            conn, "04_acquire_country_indicators.py", n_values + n_vehicles,
            f"Fetched World Bank indicators {args.start}-{args.end} and WHO vehicle counts",
        )
    conn.close()


if __name__ == "__main__":
    main()
