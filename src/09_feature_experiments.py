"""
Tries new input features on the validation sets only. Test rows are never read.

All new features use today's reading or earlier ones:
    7-day history   AQI and particle lags, 3 and 7 day averages
    trend           change since yesterday
    closeness       where today's pollutants sit between the AQI categories
    season/place    hours of daylight today and latitude

Each model keeps the settings that 08_tune_hyperparameters.py found best for
the matching base input set in that round.

Usage (from the repository root, after 08_tune_hyperparameters.py):
    python src/09_feature_experiments.py
"""

import importlib.util
import json
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

SRC = Path(__file__).resolve().parent

# Upper limits (ug/m3) of categories 1 to 4 in OpenWeather's air pollution index.
THRESHOLDS = {
    "so2": [20, 80, 250, 350],
    "no2": [40, 70, 150, 200],
    "pm10": [20, 50, 100, 200],
    "pm2_5": [10, 25, 50, 75],
    "o3": [60, 100, 140, 180],
    "co": [4400, 9400, 12400, 15400],
}


def load_training_script():
    """07_train_models.py starts with a digit, so it cannot be imported by name."""
    spec = importlib.util.spec_from_file_location("train_models", SRC / "07_train_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def closeness(df):
    """Each pollutant on a continuous 1-5 scale, e.g. 2.9 is nearly category 3."""
    out = pd.DataFrame(index=df.index)
    for col, limits in THRESHOLDS.items():
        points = [0] + limits
        out[f"{col}_level"] = np.interp(df[col], points, [1, 2, 3, 4, 5])
    out["aqi_level"] = out.max(axis=1)
    return out


def new_features(database):
    """One row per reading with the new features (from that reading and earlier)."""
    with sqlite3.connect(database) as conn:
        r = pd.read_sql(
            """SELECT r.ReadingID, r.geonameid, r.air_time_utc, r.sunrise_utc, r.sunset_utc, r.aqi,
                      r.pm2_5, r.pm10, r.co, r.no2, r.o3, r.so2, r.temp, r.pressure, r.wind_speed,
                      l.geo_latitude AS latitude
               FROM readings r JOIN locations l USING (geonameid)""",
            conn,
        )
    time = pd.to_datetime(r["air_time_utc"], utc=True)
    r = r.assign(time=time).sort_values(["geonameid", "time"]).reset_index(drop=True)
    city = r.groupby("geonameid")
    gap = (r["time"] - city["time"].shift(1)).dt.total_seconds() / 3600
    day_ok = gap.between(20, 28)

    out = r[["ReadingID", "latitude"]].copy()

    # A lag is used only if every step back to it is one day (20 to 28 hours).
    unbroken = pd.Series(True, index=r.index)
    step_ok = day_ok
    for k in range(1, 8):
        unbroken = unbroken & step_ok
        for col in ("aqi", "pm2_5", "pm10"):
            out[f"{col}_back{k}"] = city[col].shift(k).where(unbroken)
        step_ok = day_ok.groupby(r["geonameid"]).shift(k, fill_value=False).astype(bool)

    # Averages over today and the days before (only the days available).
    for col in ("aqi", "pm2_5", "pm10"):
        for days in (3, 7):
            past = [r[col]] + [out[f"{col}_back{k}"] for k in range(1, days)]
            out[f"{col}_mean{days}"] = pd.concat(past, axis=1).mean(axis=1)

    for col in ("aqi", "pm2_5", "pm10", "temp", "pressure", "wind_speed"):
        out[f"{col}_change"] = (r[col] - city[col].shift(1)).where(day_ok)

    out = out.join(closeness(r))

    daylight = pd.to_datetime(r["sunset_utc"], utc=True) - pd.to_datetime(r["sunrise_utc"], utc=True)
    out["daylight_hours"] = daylight.dt.total_seconds() / 3600
    return out, (out["aqi_level"].pipe(np.floor).clip(1, 5), r)


def feature_sets(m):
    history7 = [f"aqi_back{k}" for k in range(3, 8)] + ["aqi_mean3", "aqi_mean7"]
    particles7 = [f"{c}_back{k}" for c in ("pm2_5", "pm10") for k in range(3, 8)]
    particles7 += [f"{c}_mean{d}" for c in ("pm2_5", "pm10") for d in (3, 7)]
    trend = [f"{c}_change" for c in ("aqi", "pm2_5", "pm10", "temp", "pressure", "wind_speed")]
    level = [f"{c}_level" for c in THRESHOLDS] + ["aqi_level"]
    place = ["daylight_hours", "latitude"]

    history = m.FEATURE_SETS["1_history"]
    weather = m.FEATURE_SETS["3_plus_weather"]
    # name: (features, base input set whose tuned settings are used)
    return {
        "history (2 days)": (history, "1_history"),
        "history (7 days)": (history + history7, "1_history"),
        "history + closeness": (history + level, "1_history"),
        "history + all new": (history + history7 + trend + level + place, "1_history"),
        "weather set": (weather, "3_plus_weather"),
        "weather set + 7 days": (weather + history7 + particles7, "3_plus_weather"),
        "weather set + trend": (weather + trend, "3_plus_weather"),
        "weather set + closeness": (weather + level, "3_plus_weather"),
        "weather set + season/place": (weather + place, "3_plus_weather"),
        "weather set + all new": (weather + history7 + particles7 + trend + level + place, "3_plus_weather"),
    }, particles7 + [f"{c}_level" for c in THRESHOLDS]


def score_one(round_number, name, set_name, model, features, log_columns, train, validation):
    warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
    m = load_training_script()
    m.POLLUTANTS = m.POLLUTANTS + log_columns  # skewed, so log-transformed too
    predicted = m.fit(clone(model), features, train).predict(validation[features])
    return {"round": round_number, "model": name, "features": set_name,
            "validation_macro_f1": m.macro_f1(validation[m.LABEL], predicted)}


def main():
    m = load_training_script()
    search = pd.read_csv(m.OUTPUT_DIR / "tuning_search.csv")

    extra, (rebuilt_aqi, readings) = new_features(m.DEFAULT_DATABASE)
    print(f"Thresholds reproduce today's aqi in {(rebuilt_aqi == readings['aqi']).mean():.2%} of readings")

    data = m.load_data(m.DEFAULT_DATABASE).merge(extra, on="ReadingID", how="left", validate="one_to_one")
    # The first two lags must agree with the ones stored in model_features.
    for k in (1, 2):
        assert data[f"aqi_back{k}"].fillna(0).eq(data[f"aqi_lag{k}"].fillna(0)).all()

    group = m.assign_groups(data)
    sets, log_columns = feature_sets(m)

    tasks = []
    for test_group in range(m.N_GROUPS):
        number = test_group + 1
        splits = m.make_splits(data, group, test_group)
        train, validation = splits["train"], splits["validation"]  # test is not used
        for name, candidates in m.CANDIDATES.items():
            for set_name, (features, base_set) in sets.items():
                rows = search[(search["round"] == number) & (search["model"] == name)
                              & (search["features"] == base_set)]
                settings = json.loads(rows.loc[rows["validation_macro_f1"].idxmax(), "settings"])
                if "hidden_layer_sizes" in settings:
                    settings["hidden_layer_sizes"] = tuple(settings["hidden_layer_sizes"])
                model = clone(candidates[0]).set_params(**settings)
                if name == "random_forest":
                    model.set_params(n_jobs=1)
                tasks.append((number, name, set_name, model, features, log_columns, train, validation))

    print(f"{len(tasks)} fits to run", flush=True)
    results = pd.DataFrame(Parallel(n_jobs=-2)(delayed(score_one)(*task) for task in tasks))
    results.round(5).to_csv(m.OUTPUT_DIR / "feature_experiments_by_round.csv", index=False)

    table = results.groupby(["features", "model"])["validation_macro_f1"].mean().unstack("model")
    table = table.loc[list(sets)]
    table.round(4).to_csv(m.OUTPUT_DIR / "feature_experiments_validation.csv")
    print("\nMean validation macro-F1 over the 5 rounds")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
