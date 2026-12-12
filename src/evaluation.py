"""
Shared evaluation for the next-day AQI models.

Every model is scored the same way so the results can be compared. Call
evaluate_classifier() with the true and predicted AQI classes on the test
set. It prints the scores and saves a confusion matrix plot to reports/.

    from evaluation import evaluate_classifier, persistence_baseline

    evaluate_classifier(y_test, persistence_baseline(X_test), "Baseline: tomorrow = today")
    evaluate_classifier(y_test, tree.predict(X_test), "Decision tree")
"""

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
REPORTS_DIR = PROJECT_ROOT / "reports"

AQI_CLASSES = [1, 2, 3, 4, 5]
AQI_NAMES = ["Good", "Fair", "Moderate", "Poor", "Very Poor"]


def persistence_baseline(features, today_column="aqi"):
    """Predict that tomorrow's AQI class is the same as today's."""
    return features[today_column].astype(int)


def evaluate_classifier(y_true, y_pred, model_name, split_name="test", save_plot=True):
    """Score one model's predictions and save its confusion matrix."""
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

    return {"accuracy": accuracy, "macro_f1": macro_f1, "weighted_f1": weighted_f1,
            "per_class": per_class, "confusion_matrix": matrix}
