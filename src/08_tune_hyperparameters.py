"""
Searches for better model settings, using training and validation data only.

For every round, model and input set it tries the settings used so far plus a
random sample from a wider grid, and saves each validation score. The test
rows are never read, so the test set stays an honest final check.

Usage (from the repository root, after run_all.py):
    python src/08_tune_hyperparameters.py
"""

import importlib.util
import json
import warnings
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, ParameterSampler

SRC = Path(__file__).resolve().parent
N_RANDOM = 12  # random settings per model, on top of the ones used so far


def load_training_script():
    """07_train_models.py starts with a digit, so it cannot be imported by name."""
    spec = importlib.util.spec_from_file_location("train_models", SRC / "07_train_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = load_training_script()

# Wider ranges than the hand-picked CANDIDATES in 07_train_models.py.
SEARCH_SPACE = {
    "random_forest": {
        "n_estimators": [300],
        "min_samples_leaf": [2, 5, 10, 20, 50],
        "max_features": ["sqrt", 0.3, 0.6],
        "max_depth": [None, 12, 20],
        "class_weight": [None, "balanced", "balanced_subsample"],
    },
    "svm": {
        "C": [0.1, 0.3, 1, 3, 10, 30],
        "gamma": ["scale", 0.003, 0.01, 0.03, 0.1],
        "class_weight": [None, "balanced"],
    },
    "knn": {
        "n_neighbors": [5, 15, 25, 35, 55, 75, 121, 201],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "ann": {
        "hidden_layer_sizes": [(16,), (32,), (64,), (128,), (64, 32), (128, 64)],
        "alpha": [1e-4, 1e-3, 1e-2, 1e-1],
        "learning_rate_init": [3e-4, 1e-3, 3e-3],
    },
}
SETTING_NAMES = {name: sorted(space) for name, space in SEARCH_SPACE.items()}


def as_text(model, name):
    params = model.get_params()
    return json.dumps({k: params[k] for k in SETTING_NAMES[name]})


def configurations():
    """{model name: [(model, 'current' or 'random'), ...]}"""
    result = {}
    for name, candidates in m.CANDIDATES.items():
        base = candidates[0]
        configs = [(clone(c), "current") for c in candidates]
        if name == "random_forest":
            configs = [(c.set_params(n_jobs=1), kind) for c, kind in configs]
        seen = {as_text(c, name) for c, _ in configs}
        size = min(N_RANDOM, len(ParameterGrid(SEARCH_SPACE[name])))
        for params in ParameterSampler(SEARCH_SPACE[name], size, random_state=m.SEED):
            model = clone(base).set_params(**params)
            if name == "random_forest":
                model.set_params(n_jobs=1)
            if as_text(model, name) not in seen:
                configs.append((model, "random"))
        result[name] = configs
    return result


def score_one(round_number, name, set_name, model, kind, train, validation):
    warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
    features = m.FEATURE_SETS[set_name]
    predicted = m.fit(clone(model), features, train).predict(validation[features])
    return {"round": round_number, "model": name, "features": set_name, "kind": kind,
            "settings": as_text(model, name),
            "validation_macro_f1": m.macro_f1(validation[m.LABEL], predicted)}


def main():
    m.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = m.load_data(m.DEFAULT_DATABASE)
    group = m.assign_groups(data)

    tasks = []
    for test_group in range(m.N_GROUPS):
        splits = m.make_splits(data, group, test_group)
        train, validation = splits["train"], splits["validation"]  # test is not used
        for name, configs in configurations().items():
            for set_name in m.FEATURE_SETS:
                for model, kind in configs:
                    tasks.append((test_group + 1, name, set_name, model, kind, train, validation))

    print(f"{len(tasks)} fits to run", flush=True)
    rows = Parallel(n_jobs=-2, verbose=5)(delayed(score_one)(*task) for task in tasks)
    search = pd.DataFrame(rows)
    search.round(5).to_csv(m.OUTPUT_DIR / "tuning_search.csv", index=False)

    # Compare, per round: old way (settings picked on all inputs) and new way
    # (best settings for each input set).
    keys = ["round", "model"]
    current = search[search["kind"] == "current"]
    on_all = current[current["features"] == "4_plus_country"]
    old_choice = on_all.loc[on_all.groupby(keys)["validation_macro_f1"].idxmax(), keys + ["settings"]]
    old = current.merge(old_choice, on=keys + ["settings"])
    old = old.groupby(["model", "features"])["validation_macro_f1"].mean()
    new = search.groupby(keys + ["features"])["validation_macro_f1"].max()
    new = new.groupby(["model", "features"]).mean()

    table = pd.DataFrame({"before": old, "after": new, "gain": new - old})
    table.round(4).to_csv(m.OUTPUT_DIR / "tuning_gain_validation.csv")
    print("\nMean validation macro-F1 over the 5 rounds")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
