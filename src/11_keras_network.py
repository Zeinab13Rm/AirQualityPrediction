"""
Neural network in Keras for the next-day AQI class.

A small dense network, built the same way as the Keras lab (Sequential model,
Dense layers with ReLU, softmax output for the 5 AQI classes, Adam), trained on
the same rounds, splits and inputs as 07_train_models.py so its scores can be
compared directly with the other models and with persistence.

Each round:
    1. Missing values are filled and inputs scaled with the preparation steps
       from 07 (fitted on the fitting rows only).
    2. Two versions are trained on train and checked on validation: plain, and
       with class weights so the rare Poor and Very Poor days count more.
       Training stops when the validation loss stops improving.
    3. The version with the better validation macro-F1 is retrained on
       final_fit for the same number of epochs and predicts the test rows.

The test predictions of the 5 rounds are pooled and compared with persistence,
with a 95% interval from resampling whole countries, as in 07.

Usage (from the repository root, after run_all.py):
    python src/11_keras_network.py
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow start-up messages

import numpy as np
import pandas as pd
from keras import Input, Sequential, callbacks, utils
from keras.layers import Dense, Dropout
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
training = importlib.import_module("07_train_models")

OUTPUT_DIR = training.PROJECT_ROOT / "reports" / "keras_network"
FEATURES = training.FEATURE_SETS["4_plus_country"]
MAX_EPOCHS = 40
BATCH_SIZE = 256
PATIENCE = 3


def preparation(rows):
    """The fill, log, scale and clip steps of 07's pipeline, fitted on rows."""
    steps = training.build_pipeline(None, FEATURES).steps[:-1]
    return Pipeline(steps).fit(rows[FEATURES])


def build_network(n_inputs):
    model = Sequential([
        Input(shape=(n_inputs,)),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(len(training.CLASSES), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def class_weights(labels):
    """Weight each class by how rare it is (the same rule as class_weight='balanced')."""
    counts = np.bincount(labels, minlength=len(training.CLASSES))
    return {c: len(labels) / (len(counts) * n) for c, n in enumerate(counts) if n}


def predict(model, x):
    """AQI class (1 to 5) with the highest predicted probability."""
    return np.asarray(model(x, training=False)).argmax(axis=1) + 1


def run_round(splits):
    """Choose the version and epochs on validation, then refit on final_fit and predict test."""
    train, validation = splits["train"], splits["validation"]
    prepare = preparation(train)
    x_train, x_val = prepare.transform(train[FEATURES]), prepare.transform(validation[FEATURES])
    y_train, y_val = train[training.LABEL].to_numpy() - 1, validation[training.LABEL].to_numpy() - 1

    options = {}
    for name, weights in (("plain", None), ("class_weights", class_weights(y_train))):
        utils.set_random_seed(training.SEED)
        model = build_network(x_train.shape[1])
        stop = callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
        history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=MAX_EPOCHS,
                            batch_size=BATCH_SIZE, class_weight=weights, callbacks=[stop], verbose=0)
        epochs = int(np.argmin(history.history["val_loss"])) + 1
        score = training.macro_f1(validation[training.LABEL], predict(model, x_val))
        options[name] = {"weights": weights, "epochs": epochs, "validation_macro_f1": score}
        print(f"  {name}: {epochs} epochs, validation macro-F1 {score:.4f}", flush=True)

    chosen = max(options, key=lambda k: options[k]["validation_macro_f1"])
    final_fit, test = splits["final_fit"], splits["test"]
    prepare = preparation(final_fit)
    x_fit = prepare.transform(final_fit[FEATURES])
    y_fit = final_fit[training.LABEL].to_numpy() - 1
    weights = class_weights(y_fit) if chosen == "class_weights" else None

    utils.set_random_seed(training.SEED)
    model = build_network(x_fit.shape[1])
    model.fit(x_fit, y_fit, epochs=options[chosen]["epochs"], batch_size=BATCH_SIZE,
              class_weight=weights, verbose=0)
    predicted = predict(model, prepare.transform(test[FEATURES]))
    return predicted, chosen, options


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a Keras network for next-day AQI.")
    parser.add_argument("--database", type=Path, default=training.DEFAULT_DATABASE)
    args = parser.parse_args()
    if not args.database.exists():
        raise FileNotFoundError(f"Database not found: {args.database}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = training.load_data(args.database)
    group = training.assign_groups(data)

    tables, by_round = [], []
    for test_group in range(training.N_GROUPS):
        number = test_group + 1
        print(f"\nRound {number} of {training.N_GROUPS}", flush=True)
        splits = training.make_splits(data, group, test_group)
        predicted, chosen, options = run_round(splits)

        test = splits["test"]
        table = test[["ReadingID", "country_code", "continent", "aqi", training.LABEL]].copy()
        table["predicted"] = predicted
        tables.append(table)

        model_f1 = training.macro_f1(test[training.LABEL], predicted)
        persistence_f1 = training.macro_f1(test[training.LABEL], test["aqi"])
        by_round.append({"round": number, "chosen": chosen, "epochs": options[chosen]["epochs"],
                         "validation_macro_f1": options[chosen]["validation_macro_f1"],
                         "test_macro_f1": model_f1, "persistence_test_macro_f1": persistence_f1})
        print(f"  chosen: {chosen}, test macro-F1 {model_f1:.4f} (persistence {persistence_f1:.4f})", flush=True)

    by_round = pd.DataFrame(by_round)
    by_round.round(4).to_csv(OUTPUT_DIR / "by_round.csv", index=False)

    predictions = pd.concat(tables, ignore_index=True)
    comparison = training.difference_from_persistence(predictions)
    comparison.round(5).to_csv(OUTPUT_DIR / "vs_persistence.csv", index=False)

    print("\n" + by_round.round(3).to_string(index=False))
    print("\nKeras network against persistence on the test set (95% interval of the difference)")
    print(comparison.round(4).to_string(index=False))
    print(f"\nResults written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
