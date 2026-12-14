"""
Shared evaluation for the next-day AQI models.

Every model is scored the same way so the results can be compared in one
table. Call evaluate_classifier() with the true and predicted AQI classes on
the test set. It prints the scores, saves a confusion matrix plot to
reports/, and adds a row to the model_results table in the database.

    from evaluation import evaluate_classifier, persistence_baseline

    evaluate_classifier(y_test, persistence_baseline(X_test), "Baseline: tomorrow = today")
    evaluate_classifier(y_test, tree.predict(X_test), "Decision tree")

To compare everything run so far:
    python src/evaluation.py
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "air_quality.db"
REPORTS_DIR = PROJECT_ROOT / "reports"

AQI_CLASSES = [1, 2, 3, 4, 5]
AQI_NAMES = ["Good", "Fair", "Moderate", "Poor", "Very Poor"]

RESULTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_results (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at          TEXT NOT NULL,
    model_name      TEXT NOT NULL,
    split_name      TEXT NOT NULL,
    n_rows          INTEGER NOT NULL,
    accuracy        REAL NOT NULL,
    macro_f1        REAL NOT NULL,
    weighted_f1     REAL NOT NULL,
    per_class_json  TEXT NOT NULL,
    confusion_json  TEXT NOT NULL,
    notes           TEXT
);
"""


def persistence_baseline(features, today_column="aqi"):
    """Predict that tomorrow's AQI class is the same as today's."""
    return features[today_column].astype(int)


def evaluate_classifier(y_true, y_pred, model_name, split_name="test", notes="",
                        database=DEFAULT_DATABASE, save_plot=True):
    """Score one model's predictions, save its confusion matrix and log the result."""
    y_true = pd.Series(y_true).astype(int).to_numpy()
    y_pred = pd.Series(y_pred).astype(int).to_numpy()

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=AQI_CLASSES, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=AQI_CLASSES, average="weighted", zero_division=0)
    report = classification_report(
        y_true, y_pred, labels=AQI_CLASSES, target_names=AQI_NAMES,
        output_dict=True, zero_division=0,
    )
    per_class = {name: {k: round(report[name][k], 4) for k in ("precision", "recall", "f1-score", "support")}
                 for name in AQI_NAMES}
    matrix = confusion_matrix(y_true, y_pred, labels=AQI_CLASSES)

    print(f"\n{model_name} ({split_name}, {len(y_true):,} rows)")
    print(f"  accuracy {accuracy:.3f} | macro F1 {macro_f1:.3f} | weighted F1 {weighted_f1:.3f}")
    print(classification_report(y_true, y_pred, labels=AQI_CLASSES, target_names=AQI_NAMES, zero_division=0))

    if save_plot:
        REPORTS_DIR.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(matrix, display_labels=AQI_NAMES).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{model_name} ({split_name})")
        ax.set_xlabel("Predicted AQI class")
        ax.set_ylabel("Actual AQI class")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout()
        slug = "_".join("".join(c if c.isalnum() else " " for c in model_name.lower()).split())
        fig.savefig(REPORTS_DIR / f"confusion_{slug}_{split_name}.png", dpi=150)
        plt.close(fig)

    with sqlite3.connect(database) as conn:
        conn.executescript(RESULTS_SCHEMA)
        conn.execute(
            "INSERT INTO model_results (run_at, model_name, split_name, n_rows, accuracy, macro_f1, "
            "weighted_f1, per_class_json, confusion_json, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), model_name, split_name,
             len(y_true), accuracy, macro_f1, weighted_f1, json.dumps(per_class),
             json.dumps(matrix.tolist()), notes),
        )

    return {"accuracy": accuracy, "macro_f1": macro_f1, "weighted_f1": weighted_f1,
            "per_class": per_class, "confusion_matrix": matrix}


def compare_results(database=DEFAULT_DATABASE):
    """Latest result for each model and split, best macro F1 first."""
    with sqlite3.connect(database) as conn:
        conn.executescript(RESULTS_SCHEMA)
        return pd.read_sql(
            """
            SELECT model_name, split_name, n_rows, ROUND(accuracy, 3) AS accuracy,
                   ROUND(macro_f1, 3) AS macro_f1, ROUND(weighted_f1, 3) AS weighted_f1, run_at, notes
            FROM model_results
            WHERE id IN (SELECT MAX(id) FROM model_results GROUP BY model_name, split_name)
            ORDER BY split_name, macro_f1 DESC
            """,
            conn,
        )


if __name__ == "__main__":
    print(compare_results().to_string(index=False))
