"""
Random forest check: do the country indicators help, and does the forest
really beat persistence?

In 07_train_models.py the random forest with every input (4_plus_country)
had the best test macro-F1 of any model, slightly above persistence, but the
method chosen on validation data in each round was sometimes the SVM. This
script looks at the random forest on its own, with the same rounds, splits,
tuned settings and scores as 07, so the numbers can be compared directly:

    with_country     : 4_plus_country (weather, pollutants, history, country)
    without_country  : 3_plus_weather (the same without the four country indicators)

For each it reports the pooled test scores, a 95% interval for the difference
from persistence (whole countries resampled, as in 07), and a 95% interval for
the difference that the country indicators make. It also saves which inputs
the forests relied on most.

Usage (from the repository root, after run_all.py and 08_tune_hyperparameters.py):
    python src/10_random_forest.py
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
training = importlib.import_module("07_train_models")

OUTPUT_DIR = training.PROJECT_ROOT / "reports" / "random_forest"
INPUT_SETS = {
    "with_country": "4_plus_country",
    "without_country": "3_plus_weather",
}


def run_rounds(data, group, search):
    """Fit each forest on final_fit and predict the test rows, round by round."""
    predictions, importances = [], []
    for test_group in range(training.N_GROUPS):
        number = test_group + 1
        print(f"\nRound {number} of {training.N_GROUPS}", flush=True)
        splits = training.make_splits(data, group, test_group)
        models = training.tuned_models(search, number)
        test = splits["test"]

        table = test[["ReadingID", "country_code", "continent", "aqi", training.LABEL]].copy()
        table["round"] = number
        for name, set_name in INPUT_SETS.items():
            features = training.FEATURE_SETS[set_name]
            pipeline = training.fit(models[("random_forest", set_name)], features, splits["final_fit"])
            table[name] = pipeline.predict(test[features])

            if name == "with_country":
                names = pipeline.named_steps["prepare"].get_feature_names_out()
                forest = pipeline.named_steps["model"]
                importances.append(pd.Series(forest.feature_importances_, index=names, name=number))
            print(f"  {name}: macro-F1 {training.macro_f1(table[training.LABEL], table[name]):.4f}", flush=True)
        predictions.append(table)

    return pd.concat(predictions, ignore_index=True), pd.concat(importances, axis=1)


def country_difference(rows):
    """95% interval for (with_country - without_country) macro-F1, countries resampled."""
    rng = np.random.default_rng(training.SEED)
    truth = rows[training.LABEL].to_numpy()
    with_c, without_c = rows["with_country"].to_numpy(), rows["without_country"].to_numpy()
    by_country = list(rows.groupby("country_code").indices.values())

    differences = []
    for _ in range(training.BOOTSTRAP_ROUNDS):
        picked = rng.integers(len(by_country), size=len(by_country))
        idx = np.concatenate([by_country[i] for i in picked])
        differences.append(training.macro_f1(truth[idx], with_c[idx]) - training.macro_f1(truth[idx], without_c[idx]))

    actual = training.macro_f1(truth, with_c) - training.macro_f1(truth, without_c)
    low, high = np.quantile(differences, [0.025, 0.975])
    return pd.DataFrame([{"measure": "macro_f1", "difference": actual, "ci_low": low, "ci_high": high}])


def main():
    parser = argparse.ArgumentParser(description="Random forest with and without the country indicators.")
    parser.add_argument("--database", type=Path, default=training.DEFAULT_DATABASE)
    args = parser.parse_args()
    if not args.database.exists():
        raise FileNotFoundError(f"Database not found: {args.database}")
    if not training.SEARCH_FILE.exists():
        raise FileNotFoundError(f"Run src/08_tune_hyperparameters.py first: {training.SEARCH_FILE}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    search = pd.read_csv(training.SEARCH_FILE)
    data = training.load_data(args.database)
    group = training.assign_groups(data)
    predictions, importances = run_rounds(data, group, search)

    summary = []
    for name in INPUT_SETS:
        rows = predictions.assign(predicted=predictions[name])
        comparison = training.difference_from_persistence(rows).assign(input_set=name)
        summary.append(comparison)
        print(f"\n{name} against persistence (95% interval of the difference)")
        print(comparison.drop(columns="input_set").round(4).to_string(index=False))
    pd.concat(summary).round(5).to_csv(OUTPUT_DIR / "vs_persistence.csv", index=False)

    effect = country_difference(predictions)
    print("\nEffect of the country indicators (with minus without, 95% interval)")
    print(effect.round(4).to_string(index=False))
    effect.round(5).to_csv(OUTPUT_DIR / "country_indicator_effect.csv", index=False)

    ranked = importances.mean(axis=1).sort_values(ascending=False).rename("mean_importance")
    ranked.round(5).to_csv(OUTPUT_DIR / "feature_importance.csv")
    print("\nInputs the forest relied on most (mean over the 5 rounds)")
    print(ranked.head(15).round(4).to_string())

    print(f"\nResults written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
