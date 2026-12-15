"""
SIDE EXPERIMENT (not part of run_all.py or the main results): forecast a
continuous pollution level instead of the five categories. Validation data only.

Every reading gets a level from 1.0 to 5.0 computed from its pollutants with
OpenWeather's published thresholds (so 2.9 means "nearly category 3"; see
THRESHOLDS in 09_feature_experiments.py, which reproduce the dataset's aqi in
99.98% of readings). A random forest regressor predicts tomorrow's level from
today's inputs and is compared with persistence ("tomorrow's level = today's
level") and the training mean. Predictions are turned back into categories to
compare with the usual macro-F1.

The model is not tuned, so this is a first look only. The test rows are never read.

Usage (from the repository root):
    python src/side_experiments/level_evaluation.py
"""

import contextlib
import importlib.util
import io
import sqlite3
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore")
SRC = Path(__file__).resolve().parent.parent
OUTPUT_DIR = SRC.parent / "reports" / "side_experiments"


def load_script(name, file):
    """Scripts starting with a digit cannot be imported by name."""
    spec = importlib.util.spec_from_file_location(name, SRC / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = load_script("train_models", "07_train_models.py")
f = load_script("feature_experiments", "09_feature_experiments.py")


def category(level):
    return np.clip(np.floor(level), 1, 5).astype(int)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    m.OUTPUT_DIR = Path(tempfile.mkdtemp())  # keep the main results untouched
    data = m.load_data(m.DEFAULT_DATABASE)

    # Continuous level (1.0 to 5.0) of every reading, from its pollutants.
    with sqlite3.connect(m.DEFAULT_DATABASE) as conn:
        r = pd.read_sql("SELECT ReadingID, geonameid, air_time_utc, aqi, so2, no2, pm10, pm2_5, o3, co "
                        "FROM readings", conn)
    levels = f.closeness(r)
    r = pd.concat([r[["ReadingID", "geonameid", "air_time_utc"]], levels], axis=1)
    data = data.merge(r.drop(columns=["geonameid", "air_time_utc"]), on="ReadingID", validate="one_to_one")

    # Target: the level of the reading that supplies the usual label.
    target = r[["geonameid", "air_time_utc", "aqi_level"]].rename(
        columns={"air_time_utc": "label_time_utc", "aqi_level": "next_level"})
    data = data.merge(target, on=["geonameid", "label_time_utc"], how="left", validate="one_to_one")
    assert data["next_level"].notna().all()

    features = m.FEATURE_SETS["3_plus_weather"] + list(levels.columns)
    group = m.assign_groups(data)
    parts = []
    for k in range(m.N_GROUPS):
        with contextlib.redirect_stdout(io.StringIO()):
            splits = m.make_splits(data, group, k)
        train, validation = splits["train"], splits["validation"]
        model = RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.3,
                                      random_state=m.SEED, n_jobs=-1)
        pipe = m.build_pipeline(model, features).fit(train[features], train["next_level"])
        part = validation[["country_code", "aqi", "aqi_level", "next_level", m.LABEL]].copy()
        part["training mean"] = train["next_level"].mean()
        part["persistence"] = part["aqi_level"]
        part["random_forest"] = pipe.predict(validation[features])
        parts.append(part)
        print(f"  round {k + 1}: {len(validation):,} validation rows", flush=True)
    p = pd.concat(parts, ignore_index=True)

    print(f"\n{len(p):,} validation rows")
    print(f"level -> category matches the dataset label in {(category(p['next_level']) == p[m.LABEL]).mean():.2%} of rows")
    table = {}
    for name in ["training mean", "persistence", "random_forest"]:
        error = p[name] - p["next_level"]
        cat = category(p[name])
        table[name] = {
            "mae_level": error.abs().mean(),
            "rmse_level": np.sqrt((error ** 2).mean()),
            "r2_level": 1 - (error ** 2).mean() / p["next_level"].var(ddof=0),
            "macro_f1_category": m.macro_f1(p[m.LABEL], cat),
            "exact_category": (cat == p[m.LABEL]).mean(),
            "kappa_category": cohen_kappa_score(p[m.LABEL], cat, labels=m.CLASSES, weights="quadratic"),
        }
    table = pd.DataFrame(table)
    print(table.round(4).to_string())
    table.round(5).to_csv(OUTPUT_DIR / "level_validation.csv")

    # 95% interval of the mean-absolute-error difference, resampling whole countries.
    rng = np.random.default_rng(m.SEED)
    by_country = list(p.groupby("country_code").indices.values())
    truth = p["next_level"].to_numpy()
    forest, persistence = p["random_forest"].to_numpy(), p["persistence"].to_numpy()
    differences = []
    for _ in range(m.BOOTSTRAP_ROUNDS):
        idx = np.concatenate([by_country[j] for j in rng.integers(len(by_country), size=len(by_country))])
        differences.append(np.abs(forest[idx] - truth[idx]).mean() - np.abs(persistence[idx] - truth[idx]).mean())
    low, high = np.percentile(differences, [2.5, 97.5])
    print(f"\nMAE, random_forest minus persistence, 95% interval: {low:.4f} to {high:.4f}")
    pd.DataFrame([{"measure": "mae_level", "ci_low": low, "ci_high": high}]).round(5).to_csv(
        OUTPUT_DIR / "level_validation_mae_interval.csv", index=False)
    print(f"Results written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
