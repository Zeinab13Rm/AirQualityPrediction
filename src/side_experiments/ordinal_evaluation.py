"""
SIDE EXPERIMENT (not part of run_all.py or the main results): order-aware scoring
of the next-day AQI forecasts, on validation data only.

The AQI categories are ordered: predicting 3 when the answer is 2 is a smaller
mistake than predicting 5 when the answer is 1. Macro-F1 treats both the same,
so this script scores one model next to the two baselines with measures that
give credit for being close:

    within_one        share of forecasts at most one category away
    off_by_2_or_more  share of forecasts two or more categories away
    macro_mae         mean error in categories, every true class counting the same
    quadratic_kappa   weighted agreement; a miss costs more the further off it is

Model: random forest with the weather input set and, in each round, the settings
that 08_tune_hyperparameters.py found best on that round's validation data.
Baselines: majority class of the training rows, and persistence.
The test rows are never read. Whole countries are resampled for the 95% intervals,
because rows from one country are not independent.

This changes only how predictions are SCORED. The model still treats the five
categories as unrelated during training.

Usage (from the repository root, after 08_tune_hyperparameters.py):
    python src/side_experiments/ordinal_evaluation.py
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

SRC = Path(__file__).resolve().parent.parent  # src/, where 07_train_models.py is
OUTPUT_DIR = SRC.parent / "reports" / "side_experiments"
INPUT_SET = "3_plus_weather"


def load_training_script():
    """07_train_models.py starts with a digit, so it cannot be imported by name."""
    spec = importlib.util.spec_from_file_location("train_models", SRC / "07_train_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = load_training_script()


def measures(rows):
    """The order-aware measures of 07's scores(), plus the share two or more categories away."""
    result = m.scores(rows)
    error = np.abs(rows[m.LABEL].to_numpy() - rows["predicted"].to_numpy())
    result["off_by_2_or_more"] = (error >= 2).mean()
    return result


def validation_predictions(data, group, search):
    """Predictions of the three methods on every round's validation rows."""
    features = m.FEATURE_SETS[INPUT_SET]
    parts = []
    for test_group in range(m.N_GROUPS):
        number = test_group + 1
        with contextlib.redirect_stdout(io.StringIO()):  # skip the split printout
            splits = m.make_splits(data, group, test_group)
        train, validation = splits["train"], splits["validation"]

        found = search[(search["round"] == number) & (search["model"] == "random_forest")
                       & (search["features"] == INPUT_SET)]
        settings = json.loads(found.loc[found["validation_macro_f1"].idxmax(), "settings"])
        model = RandomForestClassifier(random_state=m.SEED, n_jobs=-1, **settings)

        part = validation[["country_code", "aqi", m.LABEL]].copy()
        part["round"] = number
        part["random_forest"] = m.fit(model, features, train).predict(validation[features])
        part["persistence"] = part["aqi"]
        part["majority"] = train[m.LABEL].mode()[0]
        parts.append(part)
        print(f"  round {number}: {len(validation):,} validation rows", flush=True)
    return pd.concat(parts, ignore_index=True)


def main():
    search_file = m.OUTPUT_DIR / "tuning_search.csv"
    if not search_file.exists():
        raise FileNotFoundError(f"Run src/08_tune_hyperparameters.py first: {search_file}")
    search = pd.read_csv(search_file)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = m.load_data(m.DEFAULT_DATABASE)
    group = m.assign_groups(data)

    print("Fitting random forest per round (validation only)")
    predictions = validation_predictions(data, group, search)
    print(f"\n{len(predictions):,} validation rows, all rounds together")

    methods = ["majority", "persistence", "random_forest"]
    table = pd.DataFrame({
        name: measures(predictions.assign(predicted=predictions[name]))
        for name in methods
    })
    print("\nScores on the pooled validation predictions")
    print(table.round(4).to_string())
    table.round(5).to_csv(OUTPUT_DIR / "ordinal_validation.csv")

    # Random forest minus persistence, resampling whole countries.
    forest = predictions.assign(predicted=predictions["random_forest"])
    comparison = m.difference_from_persistence(forest)
    print("\nRandom forest minus persistence (95% interval)")
    print(comparison.round(4).to_string(index=False))
    comparison.round(5).to_csv(OUTPUT_DIR / "ordinal_validation_vs_persistence.csv", index=False)
    print(f"\nResults written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
