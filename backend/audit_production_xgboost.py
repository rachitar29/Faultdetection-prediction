from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
)


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "ml_data" / "raw" / "ai4i2020.csv"
MODEL_DIR = BASE_DIR / "ml_artifacts" / "model_registry" / "xgboost"

MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

TARGET = "Machine failure"


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_failures": int(predictions.sum()),
        "actual_failures": int(np.sum(y_true == 1)),
        "actual_non_failures": int(np.sum(y_true == 0)),
    }


def print_metrics(title, metrics):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:28s}: {value:.6f}")
        else:
            print(f"{key:28s}: {value}")


def main():
    print("\nPRODUCTION XGBOOST EVALUATION")
    print("=" * 72)

    for path in [DATA_PATH, MODEL_PATH, METADATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    df = pd.read_csv(DATA_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    model = joblib.load(MODEL_PATH)

    feature_names = metadata.get("feature_names")
    threshold = metadata.get("threshold")

    if not feature_names:
        raise ValueError("No feature_names found in model metadata.")

    if threshold is None:
        raise ValueError("No registered threshold found.")

    threshold = float(threshold)

    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError(f"Invalid production threshold: {threshold}")

    if TARGET not in df.columns:
        raise ValueError(f"Target column missing: {TARGET}")

    missing = [
        feature for feature in feature_names
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(f"Required model features missing: {missing}")

    y = df[TARGET].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError("Expected binary target classes 0 and 1.")

    X = df.drop(columns=[TARGET])

    # Reproduce the project's exact 60/20/20 split.
    stratify_first = y if y.value_counts().min() >= 3 else None

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify_first
    )

    validation_fraction = 0.20 / (1 - 0.20)

    stratify_second = (
        y_train_val
        if y_train_val.value_counts().min() >= 2
        else None
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_fraction,
        random_state=42,
        stratify=stratify_second
    )

    # Use raw features. The registered Pipeline performs preprocessing.
    X_test = X_test[feature_names].copy()

    probabilities_all = model.predict_proba(X_test)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Production model does not contain class 1.")

    positive_index = classes.index(1)
    probabilities = probabilities_all[:, positive_index]

    if not np.isfinite(probabilities).all():
        raise ValueError("Model generated non-finite probabilities.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Model generated invalid probabilities.")

    y_true = y_test.to_numpy()

    production_metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold
    )

    default_metrics = calculate_metrics(
        y_true,
        probabilities,
        0.5
    )

    print(f"\nDataset rows              : {len(df)}")
    print(f"Training rows             : {len(X_train)}")
    print(f"Validation rows           : {len(X_val)}")
    print(f"Test rows                 : {len(X_test)}")
    print(f"Model                     : {metadata.get('model_name')}")
    print(f"Registered threshold      : {threshold:.12f}")
    print(f"Model classes             : {classes}")
    print(f"Features                  : {feature_names}")

    print_metrics(
        "PRODUCTION THRESHOLD - TEST METRICS",
        production_metrics
    )

    print_metrics(
        "DEFAULT THRESHOLD 0.5 - TEST METRICS",
        default_metrics
    )

    print("\n" + "=" * 72)
    print("REGISTERED METRICS VS REPRODUCED TEST METRICS")
    print("=" * 72)

    registered_metrics = metadata.get("metrics", {})

    for name in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "pr_auc"
    ]:
        registered_value = registered_metrics.get(name)

        reproduced_name = (
            "f1" if name == "f1_score" else name
        )

        reproduced_value = production_metrics.get(
            reproduced_name
        )

        if registered_value is not None:
            print(
                f"{name:18s} "
                f"registered={float(registered_value):.6f} "
                f"reproduced={float(reproduced_value):.6f}"
            )

    print("\nEvaluation completed.")
    print("No model training, retraining, or artifact modification performed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nAUDIT FAILED: {type(exc).__name__}: {exc}")
        sys.exit(1)
