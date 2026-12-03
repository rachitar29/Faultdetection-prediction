
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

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

CSV_OUTPUT = REPORT_DIR / "xgboost_validation_twf_cases.csv"
JSON_OUTPUT = REPORT_DIR / "xgboost_validation_twf_diagnostic.json"

CANDIDATE_THRESHOLD = 0.40

FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

SENSOR_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Type is included for diagnostic reporting only.
# It remains one of the model's existing input features.
DIAGNOSTIC_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
] + SENSOR_FEATURES + FAILURE_MODES


def summarize_mode(data, mode, threshold):
    actual_failure = data["actual_failure"] == 1
    mode_present = data[mode] == 1

    relevant = data.loc[actual_failure & mode_present]

    detected = relevant[
        relevant["failure_probability"] >= threshold
    ]

    missed = relevant[
        relevant["failure_probability"] < threshold
    ]

    total = len(relevant)

    return {
        "total_actual_failures": int(total),
        "detected": int(len(detected)),
        "missed": int(len(missed)),
        "recall": (
            float(len(detected) / total)
            if total
            else None
        ),
    }


def sensor_summary(data):
    result = {}

    groups = {
        "TWF_failures": data[
            (data["actual_failure"] == 1)
            & (data["TWF"] == 1)
        ],
        "other_failure_modes": data[
            (data["actual_failure"] == 1)
            & (data["TWF"] == 0)
        ],
        "TWF_missed_at_candidate": data[
            (data["actual_failure"] == 1)
            & (data["TWF"] == 1)
            & (
                data["failure_probability"]
                < CANDIDATE_THRESHOLD
            )
        ],
        "TWF_detected_at_candidate": data[
            (data["actual_failure"] == 1)
            & (data["TWF"] == 1)
            & (
                data["failure_probability"]
                >= CANDIDATE_THRESHOLD
            )
        ],
    }

    for group_name, group in groups.items():
        result[group_name] = {
            "sample_count": int(len(group)),
            "features": {},
        }

        for feature in SENSOR_FEATURES:
            values = pd.to_numeric(
                group[feature],
                errors="coerce",
            ).dropna()

            if len(values) == 0:
                result[group_name]["features"][feature] = None
                continue

            result[group_name]["features"][feature] = {
                "mean": float(values.mean()),
                "median": float(values.median()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
            }

    return result


def main():
    print("=" * 75)
    print("FROZEN XGBOOST VALIDATION TWF DIAGNOSTIC")
    print("=" * 75)

    for path in [DATASET_PATH, MODEL_PATH, METADATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    dataset_hash = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    df = load_dataset(str(DATASET_PATH))
    validate_dataset(df)

    missing_columns = [
        column
        for column in DIAGNOSTIC_COLUMNS + ["Machine failure"]
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing diagnostic columns: {missing_columns}"
        )

    # Reconstruct original 80/20 split.
    X_train, X_test, y_train, y_test, _ = prepare_data(df)

    # Reconstruct original 60/20/20 fit/validation/test split.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train,
    )

    if not X_val.index.equals(y_val.index):
        raise ValueError(
            "Validation feature and target indices do not match."
        )

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    production_threshold = float(metadata["threshold"])

    if not 0 <= production_threshold <= 1:
        raise ValueError(
            f"Invalid production threshold: {production_threshold}"
        )

    # Predict validation records only. No fitting.
    probabilities = model.predict_proba(X_val)[:, 1]

    if len(probabilities) != len(X_val):
        raise ValueError(
            "Prediction count does not match validation row count."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite prediction probabilities."
        )

    # Recover diagnostic labels and sensor values using validation indices.
    validation_rows = df.loc[X_val.index].copy()

    diagnostic = validation_rows[DIAGNOSTIC_COLUMNS].copy()

    diagnostic["actual_failure"] = (
        np.asarray(y_val).astype(int)
    )

    diagnostic["failure_probability"] = probabilities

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

    mode_results = {}

    for mode in FAILURE_MODES:
        mode_results[mode] = {
            "candidate_threshold": summarize_mode(
                diagnostic,
                mode,
                CANDIDATE_THRESHOLD,
            ),
            "production_threshold": summarize_mode(
                diagnostic,
                mode,
                production_threshold,
            ),
        }

    twf_cases = diagnostic[
        (diagnostic["actual_failure"] == 1)
        & (diagnostic["TWF"] == 1)
    ].copy()

    twf_cases = twf_cases.sort_values(
        "failure_probability",
        ascending=True,
    )

    # Save only TWF validation cases in the focused CSV report.
    twf_cases.to_csv(CSV_OUTPUT, index=False)

    report = {
        "audit": "Frozen XGBoost validation TWF diagnostic",
        "dataset_sha256": dataset_hash,
        "validation_rows": int(len(diagnostic)),
        "validation_failures": int(
            diagnostic["actual_failure"].sum()
        ),
        "candidate_threshold": CANDIDATE_THRESHOLD,
        "production_threshold": production_threshold,
        "failure_mode_results": mode_results,
        "sensor_comparison": sensor_summary(diagnostic),
        "twf_validation_udis": (
            twf_cases["UDI"].astype(int).tolist()
        ),
        "twf_validation_probabilities": (
            twf_cases["failure_probability"].astype(float).tolist()
        ),
        "failure_mode_columns_used_as_model_inputs": False,
        "test_partition_used": False,
        "model_retrained": False,
        "production_artifacts_modified": False,
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nVALIDATION PARTITION")
    print("-" * 60)
    print(f"Validation rows: {len(diagnostic)}")
    print(
        f"Validation failures: "
        f"{int(diagnostic['actual_failure'].sum())}"
    )

    print("\nFAILURE MODE COMPARISON")
    print("-" * 75)

    for mode, values in mode_results.items():
        candidate = values["candidate_threshold"]
        production = values["production_threshold"]

        print(
            f"{mode}: "
            f"total={candidate['total_actual_failures']}, "
            f"candidate detected={candidate['detected']}, "
            f"candidate missed={candidate['missed']}, "
            f"production detected={production['detected']}, "
            f"production missed={production['missed']}"
        )

    print("\nTWF VALIDATION CASES")
    print("-" * 75)

    if len(twf_cases):
        print(
            twf_cases[
                [
                    "UDI",
                    "failure_probability",
                    "Tool wear [min]",
                    "Torque [Nm]",
                    "Rotational speed [rpm]",
                    "Type",
                    "candidate_result",
                    "production_result",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )
    else:
        print("No TWF cases found in validation failures.")

    print("\nSENSOR SUMMARY")
    print("-" * 75)

    for group_name, group_data in report["sensor_comparison"].items():
        print(
            f"\n{group_name} "
            f"(n={group_data['sample_count']})"
        )

        for feature, stats in group_data["features"].items():
            if stats is None:
                print(f"  {feature}: no data")
            else:
                print(
                    f"  {feature}: "
                    f"median={stats['median']:.3f}, "
                    f"mean={stats['mean']:.3f}"
                )

    print("\nREPORTS")
    print("-" * 60)
    print(f"CSV: {CSV_OUTPUT}")
    print(f"JSON: {JSON_OUTPUT}")

    print("\nNo model was fitted or retrained.")
    print("No production artifact was modified.")
    print("Only validation records were analyzed.")
    print("Failure-mode columns were not used as model inputs.")


if __name__ == "__main__":
    main()
