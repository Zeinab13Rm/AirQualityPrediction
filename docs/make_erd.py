"""
Draws the entity-relationship diagram of data/air_quality.db.

The tables, keys and constraints are taken from sql/schema.sql,
sql/country_indicators_schema.sql and sql/country_features_schema.sql. Column lists
of the wide tables are condensed; row counts are read from the database when it exists.

Usage (from the repository root):
    python docs/make_erd.py        # writes docs/database_erd.png and docs/database_erd.svg
"""

import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "air_quality.db"

COLORS = {"air": "#2F5D8A", "api": "#3C7A57", "log": "#6B6B6B", "raw": "#B5651D"}
BADGE = {"PK": "#B22222", "FK": "#1F6FB5", "UQ": "#7A3E9D", "NN": "#555555", "CK": "#B5651D", "IX": "#2E8B57", "": "#FFFFFF"}
LINE_H, HEAD_H, PAD = 2.75, 5.2, 1.3

fig, ax = plt.subplots(figsize=(24, 18.5))
ax.set_xlim(0, 242); ax.set_ylim(-12, 192); ax.axis("off")

counts = {}
if DB.exists():
    with sqlite3.connect(DB) as conn:
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
            counts[name] = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]


def table(name, x, top, w, group, lines, note=None):
    """Draw one table; return its box (x, top, w, bottom) for the connectors."""
    h = HEAD_H + LINE_H * len(lines) + PAD * 2
    bottom = top - h
    ax.add_patch(FancyBboxPatch((x, bottom), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=COLORS[group], lw=1.8, zorder=2))
    ax.add_patch(Rectangle((x, top - HEAD_H), w, HEAD_H, fc=COLORS[group], ec=COLORS[group], zorder=3))
    ax.text(x + 1.5, top - HEAD_H / 2, name, color="white", fontsize=11, fontweight="bold", va="center", zorder=4)
    if name in counts:
        ax.text(x + w - 1.2, top - HEAD_H / 2, f"{counts[name]:,} rows", color="white", fontsize=8,
                va="center", ha="right", zorder=4)
    y = top - HEAD_H - PAD - LINE_H / 2
    for badge, text in lines:
        for i, token in enumerate(badge.split("+") if badge else [""]):
            if token:
                ax.text(x + 1.2 + i * 3.6, y, token, color=BADGE[token], fontsize=7.5, fontweight="bold",
                        family="monospace", va="center", zorder=4)
        ax.text(x + 1.2 + 3.6 * max(1, len(badge.split("+"))) + 0.8, y, text, fontsize=8, family="monospace",
                va="center", zorder=4)
        y -= LINE_H
    if note:
        ax.text(x + 1.2, bottom - 1.6, note, fontsize=7.5, style="italic", color="#444444", va="top")
    return {"x": x, "top": top, "w": w, "bottom": bottom}


def edge(b, side, frac=0.5):
    if side == "L": return (b["x"], b["bottom"] + (b["top"] - b["bottom"]) * frac)
    if side == "R": return (b["x"] + b["w"], b["bottom"] + (b["top"] - b["bottom"]) * frac)
    if side == "T": return (b["x"] + b["w"] * frac, b["top"])
    return (b["x"] + b["w"] * frac, b["bottom"])


def link(p, q, near_p, near_q, label=None, solid=True, label_at=0.5, label_dy=1.6, color="#222222"):
    ax.annotate("", xy=q, xytext=p, zorder=1,
                arrowprops=dict(arrowstyle="-", lw=1.6 if solid else 1.4, ls="-" if solid else (0, (5, 3)),
                                color=color if solid else "#777777", shrinkA=0, shrinkB=0))
    for (px, py), text, other in ((p, near_p, q), (q, near_q, p)):
        dx = 1.0 if other[0] >= px else -3.2
        ax.text(px + dx, py + 0.9, text, fontsize=9, fontweight="bold", color="#111111", zorder=5)
    if label:
        mx, my = p[0] + (q[0] - p[0]) * label_at, p[1] + (q[1] - p[1]) * label_at
        ax.text(mx, my + label_dy, label, fontsize=7.8, ha="center", color="#222222" if solid else "#555555",
                bbox=dict(fc="white", ec="none", pad=1.2), zorder=5)


# ---- air quality tables (solid foreign keys) ------------------------------
countries = table("countries", 4, 182, 46, "air", [
    ("PK", "country_code TEXT"),
    ("NN", "country_name TEXT"),
    ("", "country_capital TEXT"),
    ("", "country_population INTEGER"),
    ("NN", "continent TEXT   ('NA' = N. America)"),
])
locations = table("locations", 66, 182, 52, "air", [
    ("PK", "geonameid INTEGER"),
    ("FK+NN", "country_code TEXT"),
    ("NN", "city_name_ascii TEXT"),
    ("NN", "city_timezone_geonames TEXT"),
    ("", "city_population, population_rank_in_country"),
    ("", "geo_latitude, geo_longitude, city_dem"),
    ("IX", "idx_locations_country_code"),
])
readings = table("readings", 134, 182, 64, "air", [
    ("PK", "ReadingID INTEGER"),
    ("FK+NN", "geonameid INTEGER"),
    ("NN", "air_time_utc TEXT  (UTC ISO text)"),
    ("NN+CK", "aqi INTEGER   1 to 5"),
    ("UQ", "UNIQUE (geonameid, air_time_utc)"),
    ("CK", "humidity, clouds_all   0 to 100"),
    ("CK", "visibility, wind_speed, wind_gust, rain_1h,"),
    ("", "   rain_3h, snow_1h   >= 0"),
    ("CK", "pm2_5, pm10, co, \"no\", no2, o3, so2, nh3  >= 0"),
    ("", "temp, feels_like, pressure, wind_deg, weather_*,"),
    ("", "   sunrise/sunset, collection/weather time ..."),
    ("IX", "idx_readings_location_time (geonameid, air_time_utc)"),
])
raw = table("raw_readings", 206, 182, 34, "raw", [
    ("", "88 columns exactly as"),
    ("", "in the Kaggle CSV"),
    ("", "geonameid, country_code,"),
    ("", "aqi, pm2_5, ... (all TEXT/"),
    ("", "REAL as loaded)"),
    ("", "No keys, no constraints."),
    ("", "Never edited by hand."),
], note="Cleaned into readings by\n02_clean_to_tables.py (dashed line).")
features = table("model_features", 134, 134, 64, "air", [
    ("PK+FK", "ReadingID INTEGER"),
    ("FK+NN", "geonameid INTEGER"),
    ("NN", "country_code TEXT  (copy of locations; no FK)"),
    ("NN", "air_time_utc, label_time_utc TEXT; gap_hours REAL"),
    ("NN", "aqi INTEGER  (today)"),
    ("", "pm2_5, pm10, co, \"no\", no2, o3, so2, nh3  (today)"),
    ("", "temp ... snow_1h  (11 weather columns, today)"),
    ("", "aqi_lag1, pm2_5_lag1, pm10_lag1, aqi_lag2,"),
    ("", "   pm2_5_lag2   (NULL if the gap is not 20-28 h)"),
    ("", "hour_utc, local_hour, day_of_week, month"),
    ("NN+CK", "label_aqi_next INTEGER   1 to 5   (the label)"),
    ("IX", "idx_model_features_country (country_code)"),
], note="label_time_utc and gap_hours describe tomorrow: never model inputs.")

# ---- provenance and logs ----------------------------------------------------
sources = table("sources", 4, 150, 42, "log", [
    ("PK", "source_id TEXT"),
    ("NN", "dataset TEXT"),
    ("", "provider, url, licence"),
    ("", "retrieved_at, collection_period"),
    ("", "notes"),
], note="Kaggle, World Bank, WHO.")
pipeline_log = table("pipeline_log", 4, 124, 42, "log", [
    ("PK", "log_id INTEGER"),
    ("NN", "script_name TEXT"),
    ("NN", "ran_at TEXT"),
    ("", "row_count INTEGER, message TEXT"),
], note="One row per cleaning step.")
dq_log = table("dq_log", 4, 100, 42, "log", [
    ("PK", "id INTEGER AUTOINCREMENT"),
    ("NN", "run_at, dataset, check_name TEXT"),
    ("NN", "n_affected INTEGER"),
    ("NN", "action TEXT"),
], note="Country-indicator checks.")

# ---- country indicators (API) -----------------------------------------------
country_features = table("country_features", 66, 150, 51, "api", [
    ("PK", "iso3 TEXT"),
    ("IX", "iso2 TEXT   (idx_country_features_iso2)"),
    ("NN", "name TEXT"),
    ("", "region, income_level"),
    ("CK", "urban_pop_pct   0 to 100"),
    ("CK", "gdp_per_capita_usd, energy_use_kgoe_..,"),
    ("", "   vehicles_per_1000   >= 0"),
    ("CK", "population   >= 1"),
    ("", "<each indicator>_year INTEGER"),
    ("NN", "target_year INTEGER, built_at TEXT"),
])
wb_country = table("wb_country", 4, 66, 46, "api", [
    ("PK", "iso3 TEXT"),
    ("", "iso2 TEXT"),
    ("NN", "name TEXT"),
    ("", "region, income_level, capital"),
    ("", "longitude, latitude"),
    ("NN", "is_aggregate INTEGER"),
])
wbv = table("wb_indicator_value", 62, 66, 56, "api", [
    ("PK", "iso3 TEXT   (composite key"),
    ("PK", "indicator_id TEXT   iso3 +"),
    ("PK", "year INTEGER   indicator + year)"),
    ("", "value REAL, obs_status TEXT"),
    ("FK+NN", "ingestion_id INTEGER"),
    ("IX", "idx_wbv_indicator_year (indicator_id, year)"),
])
who = table("who_vehicles", 62, 32, 56, "api", [
    ("PK", "iso3 TEXT   (composite key"),
    ("PK", "year INTEGER   iso3 + year)"),
    ("", "registered_vehicles REAL"),
    ("FK+NN", "ingestion_id INTEGER"),
])
ingestion = table("ingestion_log", 134, 66, 44, "api", [
    ("PK", "id INTEGER AUTOINCREMENT"),
    ("NN", "source, endpoint, fetched_at TEXT"),
    ("", "http_status, n_records INTEGER"),
    ("", "sha256 TEXT, note TEXT"),
])
raw_api = table("raw_api_response", 196, 66, 44, "api", [
    ("PK", "id INTEGER AUTOINCREMENT"),
    ("FK+NN", "ingestion_id INTEGER"),
    ("NN", "source, dataset TEXT"),
    ("NN", "page INTEGER"),
    ("NN", "payload TEXT   (raw JSON)"),
])

# ---- relationships ------------------------------------------------------------
y = lambda b, f: b["bottom"] + (b["top"] - b["bottom"]) * f
link((50, y(countries, .75)), (66, y(locations, .72)), "1", "N", "country_code", label_dy=1.8)
link((118, y(locations, .72)), (134, y(readings, .90)), "1", "N", "geonameid", label_dy=2.2)
link(edge(readings, "B", .5), edge(features, "T", .5), "1", "0..1", "ReadingID (PK = FK)", label_at=.5, label_dy=-0.6)
link((118, y(locations, .12)), (134, y(features, .84)), "1", "N", "geonameid", label_at=.72, label_dy=-3.6)
link(edge(ingestion, "L", .75), edge(wbv, "R", .75), "1", "N", "ingestion_id", label_dy=1.8)
link(edge(ingestion, "R", .75), edge(raw_api, "L", .75), "1", "N", "ingestion_id", label_dy=3.4)
link(edge(ingestion, "B", .3), (118, y(who, .55)), "1", "N", "ingestion_id", label_at=.62, label_dy=1.8)
# logical relationships (no FOREIGN KEY in the SQL)
link((50, y(countries, .20)), (66, y(country_features, .93)), "1", "0..1", None, solid=False)
ax.text(51, 144, "iso2 = country_code\n(join, no FK;\n200 of 209 match)", fontsize=7.6, color="#555555", va="top")
link(edge(wb_country, "R", .5), edge(wbv, "L", .5), "1", "N", "iso3", solid=False, label_dy=1.8)
link(edge(wb_country, "B", .7), edge(who, "L", .5), "1", "N", "iso3", solid=False, label_at=.45, label_dy=1.8)
link(edge(wb_country, "T", .8), edge(country_features, "B", .12), "", "", "built from (05_build_country_features.py)", solid=False, label_at=.5, label_dy=1.8)
link(edge(raw, "L", .55), edge(readings, "R", .55), "", "", None, solid=False)

# ---- title and legend -----------------------------------------------------------
ax.text(121, 190, "Database design: data/air_quality.db (SQLite, foreign_keys = ON)", fontsize=17, fontweight="bold",
        ha="center", color="#1F3A5F")
ax.text(121, 186.2, "Rebuilt from scripts: sql/schema.sql, sql/country_indicators_schema.sql, sql/country_features_schema.sql. "
        "Wide tables are condensed; row counts as of the last build.", fontsize=9, ha="center", color="#444444")
lx, ly = 186, 30
ax.add_patch(Rectangle((lx, ly - 41), 54, 48, fc="#F7F7F7", ec="#BBBBBB", lw=1, zorder=1))
ax.text(lx + 2, ly + 5, "Legend", fontsize=10, fontweight="bold")
yy = ly + 1
for tag, meaning in (("PK", "primary key"), ("FK", "foreign key (enforced)"), ("UQ", "unique constraint"),
                     ("NN", "NOT NULL"), ("CK", "CHECK constraint"), ("IX", "index")):
    ax.text(lx + 2, yy, tag, color=BADGE[tag], fontsize=8, fontweight="bold", family="monospace", va="center")
    ax.text(lx + 7, yy, meaning, fontsize=8.5, va="center")
    yy -= 3.2
ax.plot([lx + 2, lx + 10], [yy, yy], color="#222222", lw=1.6); ax.text(lx + 12, yy, "enforced relationship", fontsize=8.5, va="center"); yy -= 3.2
ax.plot([lx + 2, lx + 10], [yy, yy], color="#777777", lw=1.4, ls=(0, (5, 3))); ax.text(lx + 12, yy, "logical join, no FK in SQL", fontsize=8.5, va="center"); yy -= 3.2
ax.text(lx + 2, yy, "1, N, 0..1 = cardinality at that end", fontsize=8.5, va="center"); yy -= 3.4
for key, label in (("air", "air quality pipeline"), ("api", "country indicators (APIs)"), ("raw", "raw data"), ("log", "provenance and logs")):
    ax.add_patch(Rectangle((lx + 2, yy - 1), 4, 2, fc=COLORS[key], ec=COLORS[key])); ax.text(lx + 7.5, yy, label, fontsize=8.5, va="center"); yy -= 3.2

out = ROOT / "docs"
fig.savefig(out / "database_erd.png", dpi=110, bbox_inches="tight", facecolor="white")
fig.savefig(out / "database_erd.svg", bbox_inches="tight", facecolor="white")
print("Wrote", out / "database_erd.png", "and", out / "database_erd.svg")
