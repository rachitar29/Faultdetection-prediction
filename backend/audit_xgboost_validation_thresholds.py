from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from app.ml.data.data_loader import load_dataset
from app.ml.data.preprocessing import prepare_data
from app.ml.data.validation import validate_dataset


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "ml_data" / "raw" / "ai4i2020.csv"

MODEL_PATH = (
    BASE_DIR
    / "ml_artifacts"
    / "model_registry"
    / "xgboost"
    / "model.joblib"
)

METADATA_PATH = (
    BASE_DIR
    / "ml_artifacts"
    / "model_registry"
    / "xgboost"
    / "metadata.json"
)

REPORT_DIR = BASE_DIR / "ml_artifacts" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUTPUT = REPORT_DIR / "xgboost_validation_threshold_sensitivity.csv"
JSON_OUTPUT = REPORT_DIR / "xgboost_validation_threshold_sensitivity.json"


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "f2_score": float(
            fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0,
            )
        ),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "total": int(len(y_true)),
    }


def main():
    print("=" * 75)
    print("FROZEN XGBOOST VALIDATION THRESHOLD SENSITIVITY AUDIT")
    print("=" * 75)

    for path in [
        DATASET_PATH,
        MODEL_PATH,
        METADATA_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    dataset_hash = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    print("\nDATASET")
    print("-" * 60)
    print(f"Path: {DATASET_PATH}")
    print(f"SHA256: {dataset_hash}")

    df = load_dataset(str(DATASET_PATH))
    validate_dataset(df)

    # Reconstruct the original 80/20 training/test split.
    X_train, X_test, y_train, y_test, _ = prepare_data(df)

    # Reconstruct the original 75/25 fit/validation split
    # within the original 80% training partition.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train,
    )

    print("\nRECONSTRUCTED VALIDATION PARTITION")
    print("-" * 60)
    print(f"Original training rows: {len(X_train)}")
    print(f"Fit rows: {len(X_fit)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Validation normal: {(y_val == 0).sum()}")
    print(f"Validation failures: {(y_val == 1).sum()}")

    # Load the frozen production model. Do not fit or retrain it.
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    production_threshold = float(metadata["threshold"])

    # Predict only on validation records.
    probabilities = model.predict_proba(X_val)[:, 1]

    y_true = np.asarray(y_val).astype(int)

    if not np.isfinite(probabilities).all():
        raise ValueError("Model produced non-finite probabilities.")

    if len(np.unique(y_true)) != 2:
        raise ValueError("Validation data must contain both target classes.")

    # Evaluate a fixed threshold grid plus the existing threshold.
    thresholds = list(np.arange(0.10, 0.951, 0.05))
    thresholds.extend([0.5, production_threshold])

    thresholds = sorted(set(round(float(t), 10) for t in thresholds))

    results = []

    for threshold in thresholds:
        results.append(
            calculate_metrics(
                y_true,
                probabilities,
                threshold,
            )
        )

    results_df = pd.DataFrame(results)

    # Add ranking columns for analysis.
    results_df["f2_rank"] = (
        results_df["f2_score"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    results_df["recall_rank"] = (
        results_df["recall"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    results_df["precision_rank"] = (
        results_df["precision"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    results_df.to_csv(CSV_OUTPUT, index=False)

    # Identify the best threshold among the tested candidates.
    best_f2_row = results_df.loc[
        results_df["f2_score"].idxmax()
    ]

    best_recall_row = results_df.loc[
        results_df["recall"].idxmax()
    ]

    current_row = results_df.loc[
        np.isclose(
            results_df["threshold"],
            production_threshold,
        )
    ].iloc[0]

    validation_roc_auc = float(
        roc_auc_score(y_true, probabilities)
    )

    validation_pr_auc = float(
        average_precision_score(y_true, probabilities)
    )

    report = {
        "audit": "Frozen XGBoost validation threshold sensitivity",
        "dataset": str(DATASET_PATH),
        "dataset_sha256": dataset_hash,
        "validation_rows": int(len(X_val)),
        "validation_failures": int((y_true == 1).sum()),
        "validation_normal": int((y_true == 0).sum()),
        "validation_roc_auc": validation_roc_auc,
        "validation_pr_auc": validation_pr_auc,
        "production_threshold": production_threshold,
        "production_threshold_validation_metrics": (
            current_row.to_dict()
        ),
        "best_tested_f2_threshold": best_f2_row.to_dict(),
        "best_tested_recall_threshold": best_recall_row.to_dict(),
        "threshold_candidates": results,
        "model_was_retrained": False,
        "production_artifacts_modified": False,
        "test_labels_used_for_threshold_selection": False,
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=float)

    print("\nVALIDATION PROBABILITY PERFORMANCE")
    print("-" * 60)
    print(f"ROC-AUC: {validation_roc_auc:.6f}")
    print(f"PR-AUC:  {validation_pr_auc:.6f}")

    print("\nTHRESHOLD COMPARISON")
    print("-" * 100)

    display_columns = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "f2_score",
        "specificity",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nCURRENT PRODUCTION THRESHOLD")
    print("-" * 60)
    print(f"Threshold: {production_threshold:.10f}")
    print(f"Precision: {current_row['precision']:.6f}")
    print(f"Recall: {current_row['recall']:.6f}")
    print(f"F1: {current_row['f1_score']:.6f}")
    print(f"F2: {current_row['f2_score']:.6f}")
    print(f"False positives: {int(current_row['false_positives'])}")
    print(f"False negatives: {int(current_row['false_negatives'])}")

    print("\nBEST TESTED F2 THRESHOLD")
    print("-" * 60)
    print(f"Threshold: {best_f2_row['threshold']:.6f}")
    print(f"Precision: {best_f2_row['precision']:.6f}")
    print(f"Recall: {best_f2_row['recall']:.6f}")
    print(f"F1: {best_f2_row['f1_score']:.6f}")
    print(f"F2: {best_f2_row['f2_score']:.6f}")
    print(f"False negatives: {int(best_f2_row['false_negatives'])}")

    print("\nBEST TESTED RECALL THRESHOLD")
    print("-" * 60)
    print(f"Threshold: {best_recall_row['threshold']:.6f}")
    print(f"Precision: {best_recall_row['precision']:.6f}")
    print(f"Recall: {best_recall_row['recall']:.6f}")
    print(f"F2: {best_recall_row['f2_score']:.6f}")
    print(f"False negatives: {int(best_recall_row['false_negatives'])}")

    print("\nAUDIT COMPLETED")
    print("-" * 60)
    print(f"CSV report: {CSV_OUTPUT}")
    print(f"JSON report: {JSON_OUTPUT}")
    print("No model was fitted or retrained.")
    print("No production model artifact was modified.")
    print("The test set was not used for threshold selection.")


if __name__ == "__main__":
    main()
