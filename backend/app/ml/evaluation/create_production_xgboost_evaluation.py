
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parents[3]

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

REPORT_DIR = BASE_DIR / "ml_artifacts" / "evaluations"

EXPECTED_DATASET_HASH = (
    "DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E"
)

EXPECTED_MODEL_HASH = (
    "678254133ECD02E12B31F686E73DE9749B35C07907A3E14D0D5518B13E69D4A9"
)

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type",
]

TARGET = "Machine failure"

TEST_SIZE = 0.20
RANDOM_STATE = 42


# ==========================================================
# HASH UTILITIES
# ==========================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest().upper()


def sha256_row_indices(indices):
    payload = json.dumps(
        [int(index) for index in indices],
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest().upper()


# ==========================================================
# MAIN EVALUATION
# ==========================================================

def main():

    print("\n" + "=" * 70)
    print("PRODUCTION XGBOOST EVALUATION REPORT")
    print("=" * 70)

    # ------------------------------------------------------
    # 1. Verify files
    # ------------------------------------------------------

    for path in [
        DATASET_PATH,
        MODEL_PATH,
        METADATA_PATH,
    ]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    dataset_hash = sha256_file(DATASET_PATH)
    model_hash = sha256_file(MODEL_PATH)

    if dataset_hash != EXPECTED_DATASET_HASH:
        raise RuntimeError(
            "Dataset hash mismatch. Evaluation stopped."
        )

    if model_hash != EXPECTED_MODEL_HASH:
        raise RuntimeError(
            "Production model hash mismatch. Evaluation stopped."
        )

    print("\nFile integrity verified.")

    # ------------------------------------------------------
    # 2. Load metadata and model
    # ------------------------------------------------------

    with METADATA_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    if metadata.get("model_name") != "XGBoost":
        raise ValueError("Unexpected production model.")

    if metadata.get("feature_names") != FEATURES:
        raise ValueError("Feature schema mismatch.")

    threshold = float(metadata["threshold"])

    if not 0 < threshold < 1:
        raise ValueError("Invalid production threshold.")

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Production model does not support predict_proba."
        )

    # ------------------------------------------------------
    # 3. Load dataset
    # ------------------------------------------------------

    df = pd.read_csv(DATASET_PATH)

    if len(df) != 10000:
        raise ValueError(
            f"Expected 10000 rows, found {len(df)}."
        )

    missing = [
        column
        for column in FEATURES + [TARGET]
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Target must contain binary labels 0 and 1."
        )

    # ------------------------------------------------------
    # 4. Reconstruct original split
    # ------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_indices = X_train.index.tolist()
    test_indices = X_test.index.tolist()

    print("\nDataset split reconstructed.")
    print("Training rows:", len(X_train))
    print("Test rows:", len(X_test))

    # ------------------------------------------------------
    # 5. Predict with unchanged production model
    # ------------------------------------------------------

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Positive class 1 not found: {classes}"
        )

    positive_index = classes.index(1)

    probabilities = model.predict_proba(
        X_test
    )[:, positive_index]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid prediction probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Predicted probabilities outside [0, 1]."
        )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # ------------------------------------------------------
    # 6. Calculate confusion matrix and metrics
    # ------------------------------------------------------

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp else 0.0
    )

    fpr = (
        fp / (fp + tn)
        if fp + tn else 0.0
    )

    fnr = (
        fn / (fn + tp)
        if fn + tp else 0.0
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    # ------------------------------------------------------
    # 7. Verify against production metadata
    # ------------------------------------------------------

    stored_metrics = metadata.get("metrics", {})

    calculated_metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }

    metadata_comparison = {}

    for metric_name, calculated_value in (
        calculated_metrics.items()
    ):
        stored_value = stored_metrics.get(metric_name)

        if stored_value is None:
            metadata_comparison[metric_name] = {
                "stored": None,
                "calculated": calculated_value,
                "match": False,
            }
            continue

        matches = np.isclose(
            float(stored_value),
            float(calculated_value),
            rtol=0,
            atol=1e-12,
        )

        metadata_comparison[metric_name] = {
            "stored": float(stored_value),
            "calculated": float(calculated_value),
            "match": bool(matches),
        }

    # ------------------------------------------------------
    # 8. Verify files have not changed during evaluation
    # ------------------------------------------------------

    if sha256_file(DATASET_PATH) != dataset_hash:
        raise RuntimeError(
            "Dataset changed during evaluation."
        )

    if sha256_file(MODEL_PATH) != model_hash:
        raise RuntimeError(
            "Production model changed during evaluation."
        )

    # ------------------------------------------------------
    # 9. Construct report
    # ------------------------------------------------------

    generated_at = datetime.now(
        timezone.utc
    )

    timestamp = generated_at.strftime(
        "%Y%m%dT%H%M%SZ"
    )

    report = {
        "report_type": (
            "Production XGBoost Independent "
            "Holdout Evaluation"
        ),

        "report_version": "1.0",

        "report_run_id": timestamp,

        "generated_at_utc": (
            generated_at.isoformat()
        ),

        "model": {
            "model_name": metadata["model_name"],
            "model_type": metadata.get("model_type"),
            "artifact_path": str(MODEL_PATH),
            "artifact_sha256": model_hash,
            "threshold": threshold,
            "threshold_source": (
                "Existing production metadata"
            ),
            "created_at_utc": metadata.get(
                "created_at_utc"
            ),
            "feature_names": FEATURES,
            "best_parameters": metadata.get(
                "best_parameters", {}
            ),
        },

        "dataset": {
            "name": DATASET_PATH.name,
            "sha256": dataset_hash,
            "total_rows": int(len(df)),
            "target_column": TARGET,
            "features": FEATURES,
            "target_distribution": {
                str(int(key)): int(value)
                for key, value in (
                    y.value_counts().sort_index().items()
                )
            },
        },

        "evaluation_protocol": {
            "evaluation_type": (
                "Reconstructed stratified holdout "
                "evaluation using the existing model"
            ),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "training_partition_rows": int(
                len(X_train)
            ),
            "test_partition_rows": int(
                len(X_test)
            ),
            "training_indices_sha256": (
                sha256_row_indices(train_indices)
            ),
            "test_indices_sha256": (
                sha256_row_indices(test_indices)
            ),
            "model_refitted_during_evaluation": False,
            "threshold_optimized_during_evaluation": False,
            "historical_split_independently_authenticated": False,
        },

        "test_distribution": {
            "normal": int((y_test == 0).sum()),
            "failure": int((y_test == 1).sum()),
        },

        "confusion_matrix": {
            "labels": ["Normal", "Failure"],
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },

        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "specificity": float(specificity),
            "false_positive_rate": float(fpr),
            "false_negative_rate": float(fnr),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
        },

        "metadata_metric_comparison": {
            "all_metrics_match": all(
                item["match"]
                for item in metadata_comparison.values()
            ),
            "details": metadata_comparison,
        },

        "software_versions": {
            "python_compatible_sklearn": (
                sklearn.__version__
            ),
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },

        "integrity_checks": {
            "dataset_hash_verified": True,
            "model_hash_verified": True,
            "dataset_unchanged_after_evaluation": True,
            "model_unchanged_after_evaluation": True,
        },

        "limitations": [
            (
                "The historical training split is not "
                "independently authenticated because the "
                "original artifact does not contain training "
                "indices or split provenance."
            ),
            (
                "This report reconstructs the split using "
                "the current verified dataset, row order and "
                "the source-code split configuration."
            ),
            (
                "The evaluation does not retrain the model "
                "or optimize its production threshold."
            ),
        ],
    }

    # ------------------------------------------------------
    # 10. Save new report without modifying model artifacts
    # ------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / (
        f"production_xgboost_ai4i_{timestamp}.json"
    )

    temporary_path = report_path.with_suffix(
        ".tmp"
    )

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(report_path)

    # ------------------------------------------------------
    # 11. Read back and verify saved report
    # ------------------------------------------------------

    with report_path.open(
        "r", encoding="utf-8"
    ) as file:
        saved_report = json.load(file)

    if (
        saved_report["model"]["artifact_sha256"]
        != model_hash
    ):
        raise RuntimeError(
            "Saved report model hash verification failed."
        )

    if (
        saved_report["dataset"]["sha256"]
        != dataset_hash
    ):
        raise RuntimeError(
            "Saved report dataset hash verification failed."
        )

    print("\n" + "=" * 70)
    print("EVALUATION REPORT SAVED SUCCESSFULLY")
    print("=" * 70)

    print("Report:", report_path)
    print("Threshold:", threshold)

    print("\nCONFUSION MATRIX")
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("\nMETRICS")

    for name, value in calculated_metrics.items():
        print(f"{name}: {value:.6f}")

    print(
        "\nAll production metadata metrics match:",
        report["metadata_metric_comparison"][
            "all_metrics_match"
        ],
    )

    print("\nReport read-back verification: PASSED")
    print("Production model modified: NO")
    print("Dataset modified: NO")

    print("\nCOMPLETED.")


if __name__ == "__main__":
    main()
