"""
SIDE EXPERIMENT (not part of run_all.py or the main results): UPPER BOUND ONLY.

Gives the random forest tomorrow's ACTUAL weather. This is leakage on purpose:
a real forecast could only use a weather FORECAST issued today, which this dataset
does not contain. The question is "if we knew tomorrow's weather exactly, would the
model beat persistence?". If not, weather at that one time of day is not the
missing piece. The result is never a forecasting result.

Added inputs: tomorrow's weather values (temp, humidity, wind, rain, ...) and the
change from today to tomorrow. Compared with the same model on today's inputs only
and with persistence. Settings come from 08_tune_hyperparameters.py. Validation
data only; the test rows are never read.

Usage (from the repository root, after 08_tune_hyperparameters.py):
    python src/side_experiments/oracle_weather.py
"""

import contextlib
import importlib.util
import io
import json
import sqlite3
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore")
SRC = Path(__file__).resolve().parent.parent
OUTPUT_DIR = SRC.parent / "reports" / "side_experiments"

RAW_WEATHER = ["temp", "feels_like", "humidity", "pressure", "wind_speed", "wind_gust", "wind_deg",
               "clouds_all", "visibility", "rain_1h", "snow_1h"]


def load_training_script():
    spec = importlib.util.spec_from_file_location("train_models", SRC / "07_train_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = load_training_script()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    search_file = m.OUTPUT_DIR / "tuning_search.csv"
    if not search_file.exists():
        raise FileNotFoundError(f"Run src/08_tune_hyperparameters.py first: {search_file}")
    search = pd.read_csv(search_file)
    m.OUTPUT_DIR = Path(tempfile.mkdtemp())  # keep the main results untouched
    data = m.load_data(m.DEFAULT_DATABASE)

    # Tomorrow's weather: the weather of the reading that supplies the usual label.
    with sqlite3.connect(m.DEFAULT_DATABASE) as conn:
        tomorrow = pd.read_sql(f"SELECT geonameid, air_time_utc, {', '.join(RAW_WEATHER)} FROM readings", conn)
    tomorrow["wind_deg_sin"] = np.sin(np.deg2rad(tomorrow["wind_deg"]))
    tomorrow["wind_deg_cos"] = np.cos(np.deg2rad(tomorrow["wind_deg"]))
    names = [c for c in RAW_WEATHER if c != "wind_deg"] + ["wind_deg_sin", "wind_deg_cos"]
    tomorrow = tomorrow[["geonameid", "air_time_utc"] + names].rename(
        columns={**{c: f"next_{c}" for c in names}, "air_time_utc": "label_time_utc"})
    data = data.merge(tomorrow, on=["geonameid", "label_time_utc"], how="left", validate="one_to_one")
    for c in names:
        data[f"{c}_to_tomorrow"] = data[f"next_{c}"] - data[c]
    m.NO_FLAG = m.NO_FLAG + ["next_wind_gust", "wind_gust_to_tomorrow"]  # same treatment as wind_gust

    base = m.FEATURE_SETS["3_plus_weather"]
    oracle = base + [f"next_{c}" for c in names] + [f"{c}_to_tomorrow" for c in names]
    group = m.assign_groups(data)
    parts = []
    for k in range(m.N_GROUPS):
        with contextlib.redirect_stdout(io.StringIO()):
            splits = m.make_splits(data, group, k)
        found = search[(search["round"] == k + 1) & (search["model"] == "random_forest")
                       & (search["features"] == "3_plus_weather")]
        settings = json.loads(found.loc[found["validation_macro_f1"].idxmax(), "settings"])
        train, validation = splits["train"], splits["validation"]
        part = validation[["country_code", "aqi", m.LABEL]].copy()
        part["round"] = k + 1
        part["persistence"] = part["aqi"]
        for name, features in (("today only", base), ("with tomorrow", oracle)):
            model = RandomForestClassifier(random_state=m.SEED, n_jobs=-1, **settings)
            part[name] = m.fit(model, features, train).predict(validation[features])
        parts.append(part)
        print(f"  round {k + 1}: {len(validation):,} validation rows", flush=True)
    p = pd.concat(parts, ignore_index=True)

    methods = ["persistence", "today only", "with tomorrow"]
    y, changed = p[m.LABEL].to_numpy(), (p[m.LABEL] != p["aqi"]).to_numpy()
    table = pd.DataFrame({name: {
        "macro_f1": m.macro_f1(y, p[name]),
        "exact": (p[name] == y).mean(),
        "quadratic_kappa": cohen_kappa_score(y, p[name], labels=m.CLASSES, weights="quadratic"),
        "exact_when_aqi_changes": (p[name].to_numpy()[changed] == y[changed]).mean(),
    } for name in methods})
    print(f"\n{len(p):,} validation rows (UPPER BOUND: uses tomorrow's actual weather)")
    print(table.round(4).to_string())
    table.round(5).to_csv(OUTPUT_DIR / "oracle_weather_validation.csv")

    by_round = pd.DataFrame({name: p.groupby("round").apply(lambda g: m.macro_f1(g[m.LABEL], g[name]))
                             for name in methods})
    print("\nmacro-F1 by round")
    print(by_round.round(4).to_string())
    by_round.round(5).to_csv(OUTPUT_DIR / "oracle_weather_by_round.csv")

    # 95% interval of (with tomorrow - other), resampling whole countries.
    rng = np.random.default_rng(m.SEED)
    by_country = list(p.groupby("country_code").indices.values())
    arrays = {name: p[name].to_numpy() for name in methods}
    differences = {"persistence": [], "today only": []}
    for _ in range(m.BOOTSTRAP_ROUNDS):
        idx = np.concatenate([by_country[j] for j in rng.integers(len(by_country), size=len(by_country))])
        best = m.macro_f1(y[idx], arrays["with tomorrow"][idx])
        for other in differences:
            differences[other].append(best - m.macro_f1(y[idx], arrays[other][idx]))
    rows = []
    for other, values in differences.items():
        low, high = np.percentile(values, [2.5, 97.5])
        print(f"macro-F1, with tomorrow minus {other}: 95% interval {low:.4f} to {high:.4f}")
        rows.append({"comparison": f"with tomorrow minus {other}", "ci_low": low, "ci_high": high})
    pd.DataFrame(rows).round(5).to_csv(OUTPUT_DIR / "oracle_weather_intervals.csv", index=False)
    print(f"Results written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
