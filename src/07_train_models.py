"""
Trains and evaluates the next-day AQI models.

Split (by country AND by time, never random rows): countries are divided into
5 groups, and there are 5 rounds. In each round
    test        : one group,           1 November onwards
    validation  : the next group,      September and October
    train       : the other 3 groups,  readings and labels before 1 September
    final_fit   : all 4 non-test groups, labels before 1 November

Settings (searched by 08_tune_hyperparameters.py), model and input set are
chosen on that round's validation data only.
The test predictions of the 5 rounds are pooled and scored once, so every
country is tested by a model that never saw it.

Missing values are filled with the median of the fitting rows, inside a
scikit-learn Pipeline, together with the scaling.

Usage (from the repository root):
    python src/run_all.py
    python src/08_tune_hyperparameters.py   # about half an hour
    python src/07_train_models.py
"""

import argparse
import json
import sqlite3
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, cohen_kappa_score, f1_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# NumPy on macOS (Accelerate) raises false "... encountered in matmul" warnings,
# even for ordinary random numbers. Inputs and model weights were checked finite.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"
SEARCH_FILE = PROJECT_ROOT / "reports" / "model_results" / "tuning_search.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "model_results"

SEED = 42
VALIDATION_START = "2026-09-01"
TEST_START = "2026-11-01"
N_GROUPS = 5  # country groups; each is the test group once
SVM_MAX_ROWS = 15000  # SVM training time grows roughly with rows squared
LABEL = "label_aqi_next"
SCALED_LIMIT = 10  # scaled values are clipped to +/- this many standard deviations
BOOTSTRAP_ROUNDS = 1000
CLASSES = [1, 2, 3, 4, 5]

# Inputs are listed by name, so identifiers, label_time_utc and gap_hours
# (which describe tomorrow's reading) can never slip in.
HISTORY = ["aqi", "aqi_lag1", "aqi_lag2"]
# Heavily skewed, so these are log-transformed before scaling.
POLLUTANTS = ["pm2_5", "pm10", "co", "no", "no2", "o3", "so2", "nh3",
              "pm2_5_lag1", "pm10_lag1", "pm2_5_lag2"]
WEATHER = ["temp", "feels_like", "humidity", "pressure", "wind_speed", "wind_gust",
           "wind_deg_sin", "wind_deg_cos", "clouds_all", "visibility",
           "rain_1h", "snow_1h", "hour_utc", "local_hour", "day_of_week"]
# month is left out: the test months never appear in training.
COUNTRY = ["urban_pop_pct", "gdp_per_capita_usd", "energy_use_kgoe_per_capita",
           "vehicles_per_1000"]

FEATURE_SETS = {
    "1_history": HISTORY,
    "2_plus_pollutants": HISTORY + POLLUTANTS,
    "3_plus_weather": HISTORY + POLLUTANTS + WEATHER,
    "4_plus_country": HISTORY + POLLUTANTS + WEATHER + COUNTRY,
}
# Comparison for wind_gust (about a third missing). Scored on validation only,
# and never picked as the final method.
NO_GUST = "3_weather_without_gust"
NO_GUST_FEATURES = [c for c in FEATURE_SETS["3_plus_weather"] if c != "wind_gust"]
# No "was missing" flag: wind_gust is missing far more in some months than in
# others, so the flag would partly tell the model the time of year.
NO_FLAG = ["wind_gust"]

# A few settings per model; the best on the validation set is kept.
CANDIDATES = {
    "random_forest": [
        RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf,
                               class_weight=weight, random_state=SEED, n_jobs=-1)
        for leaf in (5, 20) for weight in (None, "balanced")
    ],
    "svm": [SVC(C=c, class_weight=weight) for c in (1, 10) for weight in (None, "balanced")],
    "knn": [KNeighborsClassifier(n_neighbors=k, n_jobs=-1) for k in (15, 35, 75)],
    "ann": [
        MLPClassifier(hidden_layer_sizes=layers, alpha=1e-3, batch_size=256,
                      early_stopping=True, max_iter=200, random_state=SEED)
        for layers in ((32,), (64, 32))
    ],
}


def load_data(database):
    with sqlite3.connect(database) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        data = pd.read_sql(
            """
            SELECT m.*, k.continent, c.urban_pop_pct, c.gdp_per_capita_usd,
                   c.energy_use_kgoe_per_capita, c.vehicles_per_1000
            FROM model_features m
            JOIN countries k ON k.country_code = m.country_code
            LEFT JOIN country_features c ON c.iso2 = m.country_code
            ORDER BY m.ReadingID
            """,
            conn,
        )
    # Wind direction is an angle: 359 and 1 degrees are neighbours.
    radians = np.deg2rad(data["wind_deg"])
    data["wind_deg_sin"] = np.sin(radians)
    data["wind_deg_cos"] = np.cos(radians)
    return data


def assign_groups(data):
    """Deal the countries into N_GROUPS groups, continent by continent."""
    rng = np.random.default_rng(SEED)
    countries = data[["country_code", "continent"]].drop_duplicates().sort_values("country_code")
    order = []
    for _, group in countries.groupby("continent"):
        order.extend(rng.permutation(group["country_code"].to_numpy()))
    groups = {code: i % N_GROUPS for i, code in enumerate(order)}

    table = countries.assign(group=countries["country_code"].map(groups) + 1)
    table.sort_values(["group", "country_code"]).to_csv(OUTPUT_DIR / "country_split.csv", index=False)
    return data["country_code"].map(groups)


def make_splits(data, group, test_group):
    """The four row sets of one round."""
    validation_group = (test_group + 1) % N_GROUPS
    day = data["air_time_utc"].str[:10]
    label_day = data["label_time_utc"].str[:10]
    fitting = ~group.isin([test_group, validation_group])

    # label_day is used so that no label from a later period enters fitting.
    splits = {
        "train": data[fitting & (label_day < VALIDATION_START)],
        "validation": data[(group == validation_group) & (day >= VALIDATION_START)
                           & (label_day < TEST_START)],
        "final_fit": data[(group != test_group) & (label_day < TEST_START)],
        "test": data[(group == test_group) & (day >= TEST_START)],
    }

    assert not set(splits["train"]["country_code"]) & set(splits["validation"]["country_code"])
    assert not set(splits["final_fit"]["country_code"]) & set(splits["test"]["country_code"])
    assert splits["final_fit"]["label_time_utc"].max() < splits["test"]["air_time_utc"].min()
    for name, part in splits.items():
        print(f"  {name}: {len(part):,} rows, {part['country_code'].nunique()} countries, "
              f"{part['air_time_utc'].min()[:10]} to {part['air_time_utc'].max()[:10]}")
    return splits


def build_pipeline(model, features):
    """Fill missing values with the median, scale, then the model."""
    skewed = [c for c in features if c in POLLUTANTS]
    no_flag = [c for c in features if c in NO_FLAG]
    other = [c for c in features if c not in POLLUTANTS + NO_FLAG]

    # add_indicator=True also adds a "was missing" column for gappy inputs.
    steps = [("other", SimpleImputer(strategy="median", add_indicator=True), other)]
    if no_flag:
        steps.append(("no_flag", SimpleImputer(strategy="median"), no_flag))
    if skewed:
        log_then_impute = Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ])
        steps.append(("skewed", log_then_impute, skewed))

    return Pipeline([
        ("prepare", ColumnTransformer(steps)),
        ("scale", StandardScaler()),
        # Columns that are almost always 0 (e.g. snow_1h) give huge scaled values
        # for the rare non-zero readings; clip them so they cannot dominate.
        ("clip", FunctionTransformer(np.clip, kw_args={"a_min": -SCALED_LIMIT, "a_max": SCALED_LIMIT})),
        ("model", model),
    ])


def fit(model, features, rows):
    if isinstance(model, SVC) and len(rows) > SVM_MAX_ROWS:
        rows = rows.sample(SVM_MAX_ROWS, random_state=SEED)
    return build_pipeline(model, features).fit(rows[features], rows[LABEL])


def macro_f1(truth, predicted):
    return f1_score(truth, predicted, labels=CLASSES, average="macro", zero_division=0)


def scores(rows):
    """rows has the columns predicted, aqi (today) and the label.

    The AQI categories are ordered, so besides macro-F1 there are measures that
    treat a miss by one category as better than a miss by several.
    """
    truth, predicted = rows[LABEL].to_numpy(), rows["predicted"].to_numpy()
    error = np.abs(truth - predicted)
    changed = truth != rows["aqi"].to_numpy()  # days where persistence is wrong
    return {
        "macro_f1": macro_f1(truth, predicted),
        "accuracy": accuracy_score(truth, predicted),
        "within_one": (error <= 1).mean(),
        # mean error in categories, every true class counting the same (lower is better)
        "macro_mae": np.mean([error[truth == c].mean() for c in CLASSES if (truth == c).any()]),
        "quadratic_kappa": cohen_kappa_score(truth, predicted, labels=CLASSES, weights="quadratic"),
        "accuracy_when_aqi_changes": accuracy_score(truth[changed], predicted[changed]),
    }


def tuned_models(search, round_number):
    """{(model, input set): model with the best settings on this round's validation data}"""
    models = {}
    rows = search[search["round"] == round_number]
    for (name, set_name), group in rows.groupby(["model", "features"]):
        settings = json.loads(group.loc[group["validation_macro_f1"].idxmax(), "settings"])
        if "hidden_layer_sizes" in settings:
            settings["hidden_layer_sizes"] = tuple(settings["hidden_layer_sizes"])
        models[(name, set_name)] = clone(CANDIDATES[name][0]).set_params(**settings)
    return models


def prediction_table(part, split_name, model_name, set_name, predicted):
    table = part[["ReadingID", "country_code", "continent", "aqi", LABEL]].copy()
    table["split"], table["model"], table["features"] = split_name, model_name, set_name
    table["predicted"] = predicted
    return table


def run_round(splits, models):
    """Run the baselines and every model on every input set."""
    validation, test = splits["validation"], splits["test"]
    tables = []

    for split_name, fit_name, part in (("validation", "train", validation), ("test", "final_fit", test)):
        fit_rows = splits[fit_name]
        majority = DummyClassifier(strategy="most_frequent").fit(fit_rows[HISTORY], fit_rows[LABEL])
        tables.append(prediction_table(part, split_name, "majority", "baseline", majority.predict(part[HISTORY])))
        tables.append(prediction_table(part, split_name, "persistence", "baseline", part["aqi"].to_numpy()))

    validation_scores = {}
    for name in CANDIDATES:
        for set_name, features in FEATURE_SETS.items():
            model = models[(name, set_name)]
            predicted = fit(model, features, splits["train"]).predict(validation[features])
            validation_scores[(name, set_name)] = macro_f1(validation[LABEL], predicted)
            tables.append(prediction_table(validation, "validation", name, set_name, predicted))
            predicted = fit(model, features, splits["final_fit"]).predict(test[features])
            tables.append(prediction_table(test, "test", name, set_name, predicted))
        model = models[(name, "3_plus_weather")]
        predicted = fit(model, NO_GUST_FEATURES, splits["train"]).predict(validation[NO_GUST_FEATURES])
        tables.append(prediction_table(validation, "validation", name, NO_GUST, predicted))
        print(f"  ran {name}", flush=True)

    predictions = pd.concat(tables, ignore_index=True)

    # The method chosen in this round, using this round's validation data only.
    chosen = max(validation_scores, key=validation_scores.get)
    selected = predictions[(predictions["model"] == chosen[0]) & (predictions["features"] == chosen[1])]
    selected = selected.assign(model="selected", features="chosen_each_round")
    print(f"  chosen on validation: {chosen[0]} with {chosen[1]}")
    return pd.concat([predictions, selected], ignore_index=True), chosen


def results_table(predictions):
    """One row per model and input set, on the predictions of all rounds together."""
    rows = []
    for (model, features), group in predictions.groupby(["model", "features"], sort=False):
        row = {"model": model, "features": features}
        for split, part in group.groupby("split"):
            row.update({f"{split}_{k}": v for k, v in scores(part).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def difference_from_persistence(rows):
    """95% intervals for (method score - persistence score).

    Whole countries are resampled, because rows from one country are not independent.
    """
    rng = np.random.default_rng(SEED)
    rows = rows.reset_index(drop=True)
    persistence = rows.assign(predicted=rows["aqi"])
    rows_by_country = list(rows.groupby("country_code").indices.values())
    differences = []
    for _ in range(BOOTSTRAP_ROUNDS):
        picked = rng.integers(len(rows_by_country), size=len(rows_by_country))
        idx = np.concatenate([rows_by_country[i] for i in picked])
        model, base = scores(rows.iloc[idx]), scores(persistence.iloc[idx])
        differences.append({key: model[key] - base[key] for key in model})

    actual, base = scores(rows), scores(persistence)
    interval = pd.DataFrame(differences).quantile([0.025, 0.975])
    return pd.DataFrame([{"measure": key, "method": actual[key], "persistence": base[key],
                          "difference": actual[key] - base[key],
                          "ci_low": interval.loc[0.025, key], "ci_high": interval.loc[0.975, key]}
                         for key in actual if key != "accuracy_when_aqi_changes"])


def error_analysis(test):
    """Interval, per-class, per-round, per-continent and confusion matrix for the chosen method."""
    comparison = difference_from_persistence(test)
    print("\nChosen method against persistence on the test set (95% interval of the difference)")
    print(comparison.round(4).to_string(index=False))
    comparison.round(5).to_csv(OUTPUT_DIR / "best_vs_persistence.csv", index=False)

    per_class = []
    for name, column in (("persistence", "aqi"), ("selected", "predicted")):
        report = classification_report(test[LABEL], test[column], labels=CLASSES, output_dict=True, zero_division=0)
        for c in CLASSES:
            per_class.append({"model": name, "aqi_class": c, **report[str(c)]})
    pd.DataFrame(per_class).to_csv(OUTPUT_DIR / "per_class_test.csv", index=False)

    by_continent = [
        {"continent": continent, "rows": len(part),
         "model_accuracy": (part["predicted"] == part[LABEL]).mean(),
         "persistence_accuracy": (part["aqi"] == part[LABEL]).mean()}
        for continent, part in test.groupby("continent")
    ]
    pd.DataFrame(by_continent).to_csv(OUTPUT_DIR / "by_continent_test.csv", index=False)

    ConfusionMatrixDisplay.from_predictions(test[LABEL], test["predicted"], labels=CLASSES,
                                            normalize="true", values_format=".2f", cmap="Blues")
    plt.title("Method chosen on validation, test predictions of all rounds")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_test.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the next-day AQI models.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    args = parser.parse_args()
    if not args.database.exists():
        raise FileNotFoundError(f"Database not found: {args.database}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not SEARCH_FILE.exists():
        raise FileNotFoundError(f"Run src/08_tune_hyperparameters.py first: {SEARCH_FILE}")
    search = pd.read_csv(SEARCH_FILE)
    data = load_data(args.database)
    group = assign_groups(data)

    predictions, tuning, by_round = [], [], []
    for test_group in range(N_GROUPS):
        number = test_group + 1
        print(f"\nRound {number} of {N_GROUPS}: test group {number}", flush=True)
        splits = make_splits(data, group, test_group)
        models = tuned_models(search, number)
        round_predictions, chosen = run_round(splits, models)
        predictions.append(round_predictions)
        for (name, set_name), model in models.items():
            params = {k: v for k, v in model.get_params().items() if k in
                      ("n_estimators", "min_samples_leaf", "max_features", "max_depth", "class_weight", "C",
                       "gamma", "n_neighbors", "weights", "p", "hidden_layer_sizes", "alpha", "learning_rate_init")}
            tuning.append({"round": number, "model": name, "features": set_name, "settings": str(params)})

        test = round_predictions[(round_predictions["split"] == "test")]
        by_round.append({
            "round": number, "chosen_model": chosen[0], "chosen_features": chosen[1], "test_rows": len(splits["test"]),
            "model_macro_f1": scores(test[test["model"] == "selected"])["macro_f1"],
            "persistence_macro_f1": scores(test[test["model"] == "persistence"])["macro_f1"],
        })

    predictions = pd.concat(predictions, ignore_index=True)
    results = results_table(predictions)
    results.round(4).to_csv(OUTPUT_DIR / "results.csv", index=False)
    pd.DataFrame(tuning).to_csv(OUTPUT_DIR / "tuning_validation.csv", index=False)
    pd.DataFrame(by_round).round(4).to_csv(OUTPUT_DIR / "by_round.csv", index=False)

    error_analysis(predictions[(predictions["model"] == "selected") & (predictions["split"] == "test")])

    print("\n" + pd.DataFrame(by_round).round(3).to_string(index=False))
    print("\n" + results.round(3).to_string(index=False))
    print(f"\nResults written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
