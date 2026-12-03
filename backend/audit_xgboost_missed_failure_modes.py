from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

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

CSV_OUTPUT = REPORT_DIR / "xgboost_test_error_analysis.csv"
JSON_OUTPUT = REPORT_DIR / "xgboost_missed_failure_modes.json"

CANDIDATE_THRESHOLD = 0.40

FAILURE_MODES = [
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def get_failure_modes(row):
    modes = []

    for column in FAILURE_MODES:
        if column in row.index and int(row[column]) == 1:
            modes.append(column)

    return modes


def analyze_threshold(data, threshold):
    predictions = (
        data["failure_probability"] >= threshold
    ).astype(int)

    actual = data["actual_failure"].astype(int)

    false_negative_mask = (
        (actual == 1) & (predictions == 0)
    )

    false_positive_mask = (
        (actual == 0) & (predictions == 1)
    )

    true_positive_mask = (
        (actual == 1) & (predictions == 1)
    )

    false_negatives = data.loc[false_negative_mask]
    false_positives = data.loc[false_positive_mask]
    true_positives = data.loc[true_positive_mask]

    mode_summary = {}

    for mode in FAILURE_MODES:
        if mode not in data.columns:
            continue

        total_mode_failures = int(
            ((actual == 1) & (data[mode] == 1)).sum()
        )

        missed_mode_failures = int(
            (
                (actual == 1)
                & (predictions == 0)
                & (data[mode] == 1)
            ).sum()
        )

        detected_mode_failures = int(
            (
                (actual == 1)
                & (predictions == 1)
                & (data[mode] == 1)
            ).sum()
        )

        mode_summary[mode] = {
            "actual_test_failures_with_mode": total_mode_failures,
            "detected_failures_with_mode": detected_mode_failures,
            "missed_failures_with_mode": missed_mode_failures,
            "mode_miss_rate": (
                missed_mode_failures / total_mode_failures
                if total_mode_failures else None
            ),
        }

    no_mode_flag_missed = int(
        (
            false_negative_mask
            & (data[FAILURE_MODES].sum(axis=1) == 0)
        ).sum()
    )

    return {
        "threshold": float(threshold),
        "true_positives": int(true_positive_mask.sum()),
        "false_negatives": int(false_negative_mask.sum()),
        "false_positives": int(false_positive_mask.sum()),
        "true_negatives": int(
            ((actual == 0) & (predictions == 0)).sum()
        ),
        "missed_failure_modes": mode_summary,
        "missed_failures_without_subtype_flag": no_mode_flag_missed,
        "missed_failure_udis": (
            false_negatives["UDI"].astype(int).tolist()
        ),
        "false_alarm_udis": (
            false_positives["UDI"].astype(int).tolist()
        ),
    }


def main():
    print("=" * 75)
    print("FROZEN XGBOOST MISSED FAILURE MODE AUDIT")
    print("=" * 75)

    for path in [DATASET_PATH, MODEL_PATH, METADATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    dataset_hash = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    df = load_dataset(str(DATASET_PATH))
    validate_dataset(df)

    # Reconstruct the original test split.
    X_train, X_test, y_train, y_test, _ = prepare_data(df)

    # Load frozen production model.
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    production_threshold = float(metadata["threshold"])

    # Predict without fitting or retraining.
    probabilities = model.predict_proba(X_test)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite model probabilities detected.")

    # Recover original dataset rows corresponding to test indices.
    test_rows = df.loc[X_test.index].copy()

    diagnostic = pd.DataFrame(index=X_test.index)

    diagnostic["UDI"] = test_rows["UDI"].values
    diagnostic["Product ID"] = test_rows["Product ID"].values
    diagnostic["actual_failure"] = (
        np.asarray(y_test).astype(int)
    )
    diagnostic["failure_probability"] = probabilities

    for column in FAILURE_MODES:
        diagnostic[column] = (
            test_rows[column].astype(int).values
        )

    diagnostic["candidate_prediction"] = (
        probabilities >= CANDIDATE_THRESHOLD
    ).astype(int)

    diagnostic["production_prediction"] = (
        probabilities >= production_threshold
    ).astype(int)

    diagnostic["candidate_result"] = np.select(
        [
            (
                (diagnostic["actual_failure"] == 1)
                & (diagnostic["candidate_prediction"] == 1)
            ),
            (
                (diagnostic["actual_failure"] == 1)
                & (diagnostic["candidate_prediction"] == 0)
            ),
            (
                (diagnostic["actual_failure"] == 0)
                & (diagnostic["candidate_prediction"] == 1)
            ),
        ],
        [
            "TRUE_POSITIVE",
            "FALSE_NEGATIVE",
            "FALSE_POSITIVE",
        ],
        default="TRUE_NEGATIVE",
    )

    diagnostic["production_result"] = np.select(
        [
            (
                (diagnostic["actual_failure"] == 1)
                & (diagnostic["production_prediction"] == 1)
            ),
            (
                (diagnostic["actual_failure"] == 1)
                & (diagnostic["production_prediction"] == 0)
            ),
            (
                (diagnostic["actual_failure"] == 0)
                & (diagnostic["production_prediction"] == 1)
            ),
        ],
        [
            "TRUE_POSITIVE",
            "FALSE_NEGATIVE",
            "FALSE_POSITIVE",
        ],
        default="TRUE_NEGATIVE",
    )

    diagnostic["actual_failure_modes"] = diagnostic.apply(
        lambda row: ",".join(get_failure_modes(row)),
        axis=1,
    )

    diagnostic.to_csv(CSV_OUTPUT, index=False)

    candidate_report = analyze_threshold(
        diagnostic,
        CANDIDATE_THRESHOLD,
    )

    production_report = analyze_threshold(
        diagnostic,
        production_threshold,
    )

    report = {
        "audit": "Frozen XGBoost test failure-mode diagnostic",
        "dataset_sha256": dataset_hash,
        "test_rows": int(len(diagnostic)),
        "actual_test_failures": int(
            diagnostic["actual_failure"].sum()
        ),
        "candidate_threshold": candidate_report,
        "production_threshold": production_report,
        "failure_mode_columns_used_for_diagnostics_only": FAILURE_MODES,
        "failure_mode_columns_used_as_model_inputs": False,
        "model_retrained": False,
        "production_artifacts_modified": False,
        "threshold_selected_using_test_data": False,
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nTEST SET")
    print("-" * 60)
    print(f"Test rows: {len(diagnostic)}")
    print(
        f"Actual failures: "
        f"{int(diagnostic['actual_failure'].sum())}"
    )

    for name, result in [
        ("CANDIDATE THRESHOLD", candidate_report),
        ("CURRENT PRODUCTION THRESHOLD", production_report),
    ]:
        print(f"\n{name}: {result['threshold']:.6f}")
        print("-" * 60)
        print(f"True positives: {result['true_positives']}")
        print(f"False negatives: {result['false_negatives']}")
        print(f"False positives: {result['false_positives']}")
        print(f"True negatives: {result['true_negatives']}")

        print("\nFAILURE MODE BREAKDOWN")

        for mode, values in result["missed_failure_modes"].items():
            print(
                f"{mode}: "
                f"total={values['actual_test_failures_with_mode']}, "
                f"detected={values['detected_failures_with_mode']}, "
                f"missed={values['missed_failures_with_mode']}"
            )

        print(
            "Missed failures without subtype flag: "
            f"{result['missed_failures_without_subtype_flag']}"
        )

        print(
            "Missed failure UDIs: "
            f"{result['missed_failure_udis']}"
        )

    print("\nREPORTS")
    print("-" * 60)
    print(f"CSV: {CSV_OUTPUT}")
    print(f"JSON: {JSON_OUTPUT}")

    print("\nNo model was fitted or retrained.")
    print("No production artifact was modified.")
    print("Failure-mode columns were used only for diagnosis.")


if __name__ == "__main__":
    main()
