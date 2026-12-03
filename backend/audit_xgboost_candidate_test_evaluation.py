from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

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
    BASE_DIR / "ml_artifacts" / "model_registry"
    / "xgboost" / "model.joblib"
)

METADATA_PATH = (
    BASE_DIR / "ml_artifacts" / "model_registry"
    / "xgboost" / "metadata.json"
)

REPORT_DIR = BASE_DIR / "ml_artifacts" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUTPUT = REPORT_DIR / "xgboost_candidate_test_evaluation.csv"
JSON_OUTPUT = REPORT_DIR / "xgboost_candidate_test_evaluation.json"

# Fixed before test evaluation.
CANDIDATE_THRESHOLD = 0.40

THRESHOLDS = [
    0.50,
    CANDIDATE_THRESHOLD,
]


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
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "total": int(len(y_true)),
    }


def main():
    print("=" * 75)
    print("FROZEN XGBOOST CANDIDATE TEST EVALUATION")
    print("=" * 75)

    for path in [DATASET_PATH, MODEL_PATH, METADATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    dataset_hash = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    df = load_dataset(str(DATASET_PATH))
    validate_dataset(df)

    # Reconstruct original 80/20 split.
    X_train, X_test, y_train, y_test, _ = prepare_data(df)

    # Reconstruct validation split for audit traceability.
    from sklearn.model_selection import train_test_split

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train,
    )

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    production_threshold = float(metadata["threshold"])

    # Evaluate the frozen model on the original test partition.
    probabilities = model.predict_proba(X_test)[:, 1]

    y_true = np.asarray(y_test).astype(int)

    if not np.isfinite(probabilities).all():
        raise ValueError("Model generated invalid probabilities.")

    thresholds = sorted(
        set(THRESHOLDS + [production_threshold])
    )

    results = [
        calculate_metrics(y_true, probabilities, threshold)
        for threshold in thresholds
    ]

    results_df = pd.DataFrame(results)
    results_df.to_csv(CSV_OUTPUT, index=False)

    report = {
        "audit": "Frozen XGBoost candidate test evaluation",
        "dataset_sha256": dataset_hash,
        "test_rows": int(len(X_test)),
        "test_normal": int((y_true == 0).sum()),
        "test_failures": int((y_true == 1).sum()),
        "validation_rows": int(len(X_val)),
        "candidate_threshold": CANDIDATE_THRESHOLD,
        "production_threshold": production_threshold,
        "test_roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "test_pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "results": results,
        "candidate_selected_using_validation_only": True,
        "test_used_to_select_threshold": False,
        "model_retrained": False,
        "production_artifacts_modified": False,
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nTEST PARTITION")
    print("-" * 60)
    print(f"Test records: {len(X_test)}")
    print(f"Normal records: {(y_true == 0).sum()}")
    print(f"Failure records: {(y_true == 1).sum()}")

    print("\nTEST PROBABILITY PERFORMANCE")
    print("-" * 60)
    print(f"ROC-AUC: {report['test_roc_auc']:.6f}")
    print(f"PR-AUC: {report['test_pr_auc']:.6f}")

    print("\nTEST THRESHOLD COMPARISON")
    print("-" * 100)

    columns = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "f2_score",
        "specificity",
        "true_positives",
        "false_negatives",
        "false_positives",
        "true_negatives",
    ]

    print(
        results_df[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nREPORTS")
    print("-" * 60)
    print(f"CSV: {CSV_OUTPUT}")
    print(f"JSON: {JSON_OUTPUT}")

    print("\nNo model was fitted or retrained.")
    print("No production artifact was modified.")
    print("The candidate threshold was fixed before test evaluation.")


if __name__ == "__main__":
    main()
