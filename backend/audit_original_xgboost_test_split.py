from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from app.ml.data.data_loader import load_dataset
from app.ml.data.preprocessing import prepare_data
from app.ml.data.validation import validate_dataset
from app.ml.evaluation.metrics import calculate_binary_metrics


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "ml_data" / "raw" / "ai4i2020.csv"

ORIGINAL_ARTIFACT = (
    BASE_DIR / "ml_artifacts" / "tuned_models"
    / "xgboost_tuned.joblib"
)

PRODUCTION_MODEL = (
    BASE_DIR / "ml_artifacts" / "model_registry"
    / "xgboost" / "model.joblib"
)

PRODUCTION_METADATA = (
    BASE_DIR / "ml_artifacts" / "model_registry"
    / "xgboost" / "metadata.json"
)

COMPARISON_CSV = (
    BASE_DIR / "ml_artifacts" / "hyperparameter_tuning"
    / "tuned_model_comparison.csv"
)

REPORT_DIR = BASE_DIR / "ml_artifacts" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# VALIDATE FILES
# ============================================================

for path in [
    DATASET_PATH,
    ORIGINAL_ARTIFACT,
    PRODUCTION_MODEL,
    PRODUCTION_METADATA,
    COMPARISON_CSV,
]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


print("\n" + "=" * 75)
print("FROZEN XGBOOST ORIGINAL TEST-SPLIT REPRODUCTION")
print("=" * 75)


# ============================================================
# DATASET FINGERPRINT
# ============================================================

dataset_hash = hashlib.sha256(
    DATASET_PATH.read_bytes()
).hexdigest()

print("\nDATASET")
print("-" * 60)
print("Path:", DATASET_PATH)
print("SHA256:", dataset_hash)


# ============================================================
# RECREATE ORIGINAL DATA SPLIT
# ============================================================

df = load_dataset(DATASET_PATH)

validate_dataset(df)

(
    X_train,
    X_test,
    y_train,
    y_test,
    unused_preprocessor
) = prepare_data(df)

print("\nRECONSTRUCTED SPLIT")
print("-" * 60)
print("Total rows:", len(df))
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Training failures:", int((y_train == 1).sum()))
print("Test failures:", int((y_test == 1).sum()))
print("Test normal:", int((y_test == 0).sum()))


# ============================================================
# LOAD ORIGINAL AND PRODUCTION MODELS
# ============================================================

original_artifact = joblib.load(ORIGINAL_ARTIFACT)
original_model = original_artifact["model"]

production_model = joblib.load(PRODUCTION_MODEL)

with open(PRODUCTION_METADATA, "r", encoding="utf-8") as file:
    metadata = json.load(file)

threshold = float(original_artifact["threshold"])
production_threshold = float(metadata["threshold"])

print("\nMODEL INFORMATION")
print("-" * 60)
print("Original model:", type(original_model))
print("Production model:", type(production_model))
print("Original threshold:", threshold)
print("Production threshold:", production_threshold)

if not np.isclose(threshold, production_threshold):
    raise AssertionError("Original and production thresholds differ.")


# ============================================================
# PREDICT WITHOUT FITTING OR RETRAINING
# ============================================================

original_probabilities = original_model.predict_proba(X_test)[:, 1]

production_probabilities = production_model.predict_proba(X_test)[:, 1]

if not np.isfinite(original_probabilities).all():
    raise ValueError("Original model produced invalid probabilities.")

if not np.isfinite(production_probabilities).all():
    raise ValueError("Production model produced invalid probabilities.")


# ============================================================
# VERIFY MODEL PREDICTION EQUIVALENCE
# ============================================================

probabilities_match = np.allclose(
    original_probabilities,
    production_probabilities,
    rtol=1e-7,
    atol=1e-9
)

max_probability_difference = float(
    np.max(
        np.abs(
            original_probabilities - production_probabilities
        )
    )
)

print("\nPRODUCTION MODEL EQUIVALENCE")
print("-" * 60)
print("Probabilities match:", probabilities_match)
print("Maximum probability difference:", max_probability_difference)

if not probabilities_match:
    print(
        "WARNING: Original and registered models produce "
        "different probabilities."
    )


# ============================================================
# CALCULATE TEST METRICS
# ============================================================

results = {}

for name, selected_threshold in [
    ("Default", 0.5),
    ("Optimized", threshold),
]:

    metrics = calculate_binary_metrics(
        y_true=y_test,
        scores=original_probabilities,
        threshold=selected_threshold,
        positive_label=1,
        beta=2.0
    )

    results[name] = metrics

    print("\n" + "=" * 65)
    print("ORIGINAL TEST RESULTS -", name.upper())
    print("=" * 65)

    print("Threshold:", metrics["threshold"])
    print("Accuracy:", round(metrics["accuracy"], 6))
    print("Precision:", round(metrics["precision"], 6))
    print("Recall:", round(metrics["recall"], 6))
    print("F1:", round(metrics["f1"], 6))
    print("F2:", round(metrics["f_beta"], 6))
    print("Specificity:", round(metrics["specificity"], 6))
    print("ROC-AUC:", round(metrics["roc_auc"], 6))
    print("PR-AUC:", round(metrics["average_precision"], 6))

    print("\nCONFUSION MATRIX COUNTS")
    print("True negatives:", metrics["true_negatives"])
    print("False positives:", metrics["false_positives"])
    print("False negatives:", metrics["false_negatives"])
    print("True positives:", metrics["true_positives"])


# ============================================================
# COMPARE WITH SAVED ORIGINAL TEST METRICS
# ============================================================

comparison = pd.read_csv(COMPARISON_CSV)

saved = comparison[
    (comparison["model_name"] == "XGBoost")
    & (comparison["threshold_type"] == "Optimized")
]

if len(saved) != 1:
    raise ValueError(
        f"Expected exactly one optimized XGBoost record, found {len(saved)}"
    )

saved = saved.iloc[0]
reproduced = results["Optimized"]

metric_pairs = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1_score": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

print("\n" + "=" * 75)
print("SAVED METRICS VS RECONSTRUCTED TEST METRICS")
print("=" * 75)

metric_comparison = {}
all_metrics_match = True

for saved_name, reproduced_name in metric_pairs.items():

    saved_value = float(saved[saved_name])
    reproduced_value = float(reproduced[reproduced_name])

    difference = abs(saved_value - reproduced_value)

    matches = np.isclose(
        saved_value,
        reproduced_value,
        atol=0.00001,
        rtol=0
    )

    metric_comparison[saved_name] = {
        "saved": saved_value,
        "reproduced": reproduced_value,
        "absolute_difference": float(difference),
        "matches": bool(matches),
    }

    all_metrics_match = all_metrics_match and matches

    print(
        f"{saved_name:12s} | "
        f"Saved: {saved_value:.8f} | "
        f"Reproduced: {reproduced_value:.8f} | "
        f"Match: {matches}"
    )


# ============================================================
# SAVE PREDICTION-LEVEL AUDIT
# ============================================================

predictions = (
    original_probabilities >= threshold
).astype(int)

prediction_df = pd.DataFrame({
    "original_dataset_index": X_test.index,
    "actual_failure": np.asarray(y_test),
    "predicted_failure": predictions,
    "failure_probability": original_probabilities,
    "decision_threshold": threshold,
})

prediction_df["prediction_result"] = np.select(
    [
        (prediction_df["actual_failure"] == 1)
        & (prediction_df["predicted_failure"] == 1),

        (prediction_df["actual_failure"] == 0)
        & (prediction_df["predicted_failure"] == 0),

        (prediction_df["actual_failure"] == 0)
        & (prediction_df["predicted_failure"] == 1),

        (prediction_df["actual_failure"] == 1)
        & (prediction_df["predicted_failure"] == 0),
    ],
    [
        "True Positive",
        "True Negative",
        "False Positive",
        "False Negative",
    ],
    default="Unknown"
)

prediction_path = (
    REPORT_DIR / "xgboost_original_test_predictions.csv"
)

prediction_df.to_csv(prediction_path, index=False)


# ============================================================
# SAVE AUDIT REPORT
# ============================================================

report = {
    "audit": "Original XGBoost test split reproduction",
    "dataset_path": str(DATASET_PATH),
    "dataset_sha256": dataset_hash,
    "dataset_rows": int(len(df)),
    "training_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "random_state": 42,
    "threshold": threshold,
    "production_threshold": production_threshold,
    "original_and_production_probabilities_match": bool(
        probabilities_match
    ),
    "maximum_probability_difference": max_probability_difference,
    "saved_vs_reproduced_metrics_match": bool(all_metrics_match),
    "metric_comparison": metric_comparison,
    "default_metrics": results["Default"],
    "optimized_metrics": results["Optimized"],
    "prediction_file": str(prediction_path),
}

report_path = REPORT_DIR / "xgboost_original_test_split_reproduction.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\n" + "=" * 75)
print("AUDIT COMPLETED")
print("=" * 75)

print("Saved metrics reproduced:", all_metrics_match)
print("Original and production predictions match:", probabilities_match)
print("Prediction CSV:", prediction_path)
print("JSON report:", report_path)

if all_metrics_match and probabilities_match:
    print("\nSUCCESS: Original test metrics and production predictions reproduced.")
else:
    print("\nREVIEW REQUIRED: One or more comparisons did not match.")

print("\nNo model was fitted, retrained, or overwritten.")
