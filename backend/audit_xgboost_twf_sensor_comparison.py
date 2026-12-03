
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

CSV_OUTPUT = (
    REPORT_DIR / "xgboost_twf_sensor_comparison_validation.csv"
)

JSON_OUTPUT = (
    REPORT_DIR / "xgboost_twf_sensor_comparison_validation.json"
)

CANDIDATE_THRESHOLD = 0.40

WEAR_MIN = 200
WEAR_MAX = 240

SENSOR_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

REQUIRED_COLUMNS = [
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    "Type",
] + SENSOR_FEATURES


def numeric_summary(series):
    values = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if values.empty:
        return None

    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "q25": float(values.quantile(0.25)),
        "q75": float(values.quantile(0.75)),
    }


def summarize_group(data, name, production_threshold):
    result = {
        "group": name,
        "sample_count": int(len(data)),
    }

    if data.empty:
        result.update({
            "mean_failure_probability": None,
            "median_failure_probability": None,
            "candidate_positive_count": 0,
            "candidate_positive_rate": None,
            "production_positive_count": 0,
            "production_positive_rate": None,
            "sensor_features": {},
        })
        return result

    probabilities = data["failure_probability"]

    result.update({
        "mean_failure_probability": float(probabilities.mean()),
        "median_failure_probability": float(probabilities.median()),
        "minimum_failure_probability": float(probabilities.min()),
        "maximum_failure_probability": float(probabilities.max()),
        "candidate_positive_count": int(
            data["candidate_prediction"].sum()
        ),
        "candidate_positive_rate": float(
            data["candidate_prediction"].mean()
        ),
        "production_positive_count": int(
            data["production_prediction"].sum()
        ),
        "production_positive_rate": float(
            data["production_prediction"].mean()
        ),
        "sensor_features": {},
    })

    for feature in SENSOR_FEATURES:
        result["sensor_features"][feature] = numeric_summary(
            data[feature]
        )

    return result


def build_group_comparison(data, production_threshold):
    groups = {
        "TWF_failures": data[
            (data["actual_failure"] == 1)
            & (data["TWF"] == 1)
        ],
        "normal_machines": data[
            data["actual_failure"] == 0
        ],
        "other_failure_types": data[
            (data["actual_failure"] == 1)
            & (data["TWF"] == 0)
        ],
    }

    return {
        name: summarize_group(
            group,
            name,
            production_threshold,
        )
        for name, group in groups.items()
    }


def build_machine_type_comparison(data, production_threshold):
    result = {}

    for machine_type in sorted(data["Type"].dropna().unique()):
        type_data = data[data["Type"] == machine_type]

        result[str(machine_type)] = {
            "total_rows": int(len(type_data)),
            "groups": build_group_comparison(
                type_data,
                production_threshold,
            ),
        }

    return result


def main():
    print("=" * 75)
    print("FROZEN XGBOOST TWF SENSOR COMPARISON")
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
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    # Reconstruct the original 80/20 train/test split.
    X_train, X_test, y_train, y_test, _ = prepare_data(df)

    # Reconstruct the original 60/20/20 fit/validation/test split.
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

    # Prediction only. No model fitting or retraining.
    probabilities = model.predict_proba(X_val)[:, 1]

    if len(probabilities) != len(X_val):
        raise ValueError(
            "Prediction count does not match validation row count."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite prediction probabilities detected."
        )

    validation_rows = df.loc[X_val.index].copy()

    diagnostic = validation_rows[
        REQUIRED_COLUMNS
    ].copy()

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

    # Check consistency between target and failure-mode labels.
    inconsistent = diagnostic[
        (diagnostic["TWF"] == 1)
        & (diagnostic["actual_failure"] != 1)
    ]

    if not inconsistent.empty:
        raise ValueError(
            "Found TWF labels without Machine failure=1. "
            f"UDI values: {inconsistent['UDI'].tolist()}"
        )

    # Restrict the comparison to the specified wear range.
    wear_range = diagnostic[
        diagnostic["Tool wear [min]"].between(
            WEAR_MIN,
            WEAR_MAX,
            inclusive="both",
        )
    ].copy()

    wear_range["comparison_group"] = np.select(
        [
            (
                (wear_range["actual_failure"] == 1)
                & (wear_range["TWF"] == 1)
            ),
            (wear_range["actual_failure"] == 0),
        ],
        [
            "TWF_FAILURE",
            "NORMAL_MACHINE",
        ],
        default="OTHER_FAILURE",
    )

    wear_range = wear_range.sort_values(
        ["comparison_group", "failure_probability"],
        ascending=[True, True],
    )

    if wear_range.empty:
        raise ValueError(
            f"No validation rows found with tool wear "
            f"between {WEAR_MIN} and {WEAR_MAX}."
        )

    # Overall validation TWF counts, including cases outside the band.
    all_twf = diagnostic[
        (diagnostic["actual_failure"] == 1)
        & (diagnostic["TWF"] == 1)
    ]

    twf_in_range = wear_range[
        wear_range["comparison_group"] == "TWF_FAILURE"
    ]

    twf_outside_range = all_twf[
        ~all_twf.index.isin(twf_in_range.index)
    ]

    comparison = build_group_comparison(
        wear_range,
        production_threshold,
    )

    machine_type_comparison = build_machine_type_comparison(
        wear_range,
        production_threshold,
    )

    # Save all validation records in the selected tool-wear range.
    wear_range.to_csv(CSV_OUTPUT, index=False)

    report = {
        "audit": "Frozen XGBoost TWF sensor comparison",
        "dataset_sha256": dataset_hash,
        "partition": "Reconstructed validation partition only",
        "validation_rows": int(len(diagnostic)),
        "validation_failures": int(
            diagnostic["actual_failure"].sum()
        ),
        "tool_wear_range": {
            "minimum_inclusive": WEAR_MIN,
            "maximum_inclusive": WEAR_MAX,
            "rows_in_range": int(len(wear_range)),
        },
        "thresholds": {
            "candidate": CANDIDATE_THRESHOLD,
            "production": production_threshold,
        },
        "twf_validation_counts": {
            "total_twf_failures": int(len(all_twf)),
            "twf_failures_in_range": int(len(twf_in_range)),
            "twf_failures_outside_range": int(
                len(twf_outside_range)
            ),
        },
        "overall_group_comparison": comparison,
        "machine_type_comparison": machine_type_comparison,
        "interpretation_notes": [
            "This is a descriptive validation-only comparison.",
            "Sensor summaries do not establish causation.",
            "The model predicts overall machine failure, not TWF specifically.",
            "Failure-mode labels are used only for diagnostic grouping.",
            "Failure-mode labels are not model inputs.",
            "The candidate threshold is not being retuned.",
            "The test partition is not used.",
        ],
        "failure_mode_columns_used_as_model_inputs": False,
        "test_partition_used": False,
        "model_retrained": False,
        "production_artifacts_modified": False,
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nVALIDATION SUMMARY")
    print("-" * 65)
    print(f"Validation rows: {len(diagnostic)}")
    print(
        f"Validation failures: "
        f"{int(diagnostic['actual_failure'].sum())}"
    )
    print(f"Rows with tool wear {WEAR_MIN}-{WEAR_MAX}: {len(wear_range)}")

    print("\nTWF RANGE CHECK")
    print("-" * 65)
    print(f"Total validation TWF failures: {len(all_twf)}")
    print(f"TWF failures inside range: {len(twf_in_range)}")
    print(f"TWF failures outside range: {len(twf_outside_range)}")

    print("\nSENSOR AND PROBABILITY COMPARISON")
    print("-" * 75)

    for group_name, values in comparison.items():
        print(f"\n{group_name}")
        print(f"  Samples: {values['sample_count']}")

        if values["sample_count"] == 0:
            print("  No records in this group.")
            continue

        print(
            "  Failure probability: "
            f"median={values['median_failure_probability']:.4f}, "
            f"mean={values['mean_failure_probability']:.4f}"
        )

        print(
            "  Candidate threshold: "
            f"{values['candidate_positive_count']} positive "
            f"({values['candidate_positive_rate']:.1%})"
        )

        print(
            "  Production threshold: "
            f"{values['production_positive_count']} positive "
            f"({values['production_positive_rate']:.1%})"
        )

        for feature, stats in values["sensor_features"].items():
            if stats is None:
                print(f"  {feature}: no data")
            else:
                print(
                    f"  {feature}: "
                    f"median={stats['median']:.2f}, "
                    f"mean={stats['mean']:.2f}, "
                    f"range={stats['minimum']:.2f}-"
                    f"{stats['maximum']:.2f}"
                )

    print("\nMACHINE TYPE COMPARISON")
    print("-" * 75)

    for machine_type, type_data in machine_type_comparison.items():
        print(
            f"\nMachine Type {machine_type}: "
            f"{type_data['total_rows']} rows"
        )

        for group_name, group_data in type_data["groups"].items():
            print(
                f"  {group_name}: "
                f"n={group_data['sample_count']}, "
                f"median probability="
                f"{group_data['median_failure_probability']}"
            )

    print("\nREPORTS")
    print("-" * 65)
    print(f"CSV: {CSV_OUTPUT}")
    print(f"JSON: {JSON_OUTPUT}")

    print("\nNo model was fitted or retrained.")
    print("No production artifact was modified.")
    print("Only validation records were analyzed.")
    print("Failure-mode labels were used only for diagnostic grouping.")
    print("The test partition was not used.")


if __name__ == "__main__":
    main()
