
from pathlib import Path
import hashlib
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from app.ml.data.data_loader import load_dataset
from app.ml.data.preprocessing import prepare_data
from app.ml.data.validation import validate_dataset


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "ml_data" / "raw" / "ai4i2020.csv"

REPORT_DIR = BASE_DIR / "ml_artifacts" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

JSON_OUTPUT = (
    REPORT_DIR / "xgboost_failure_mode_training_support.json"
)

CSV_OUTPUT = (
    REPORT_DIR / "xgboost_failure_mode_sensor_comparison.csv"
)

FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

MACHINE_TYPES = ["L", "M", "H"]

SENSOR_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

WEAR_BINS = [0, 100, 150, 200, 240, 301]

WEAR_LABELS = [
    "0-100",
    "101-150",
    "151-200",
    "201-240",
    "241-300",
]


def validate_required_columns(df):
    required = (
        ["Machine failure", "Type"]
        + FAILURE_MODES
        + SENSOR_FEATURES
    )

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df[FAILURE_MODES + ["Machine failure"]].isna().any().any():
        raise ValueError("Missing values found in target columns.")

    for column in FAILURE_MODES + ["Machine failure"]:
        if not set(df[column].unique()).issubset({0, 1}):
            raise ValueError(
                f"{column} contains values other than 0 and 1."
            )

    # Do not assume that every failure-mode flag must imply
    # Machine failure = 1. Record these relationships instead.
    return {
        mode: {
            "mode_positive_rows": int(
                (df[mode] == 1).sum()
            ),
            "mode_positive_with_machine_failure_1": int(
                (
                    (df[mode] == 1)
                    & (df["Machine failure"] == 1)
                ).sum()
            ),
            "mode_positive_with_machine_failure_0": int(
                (
                    (df[mode] == 1)
                    & (df["Machine failure"] == 0)
                ).sum()
            ),
        }
        for mode in FAILURE_MODES
    }


def describe_sensor_group(data, partition, mode, group_name):
    result = {
        "partition": partition,
        "failure_mode": mode,
        "group": group_name,
        "rows": int(len(data)),
    }

    for feature in SENSOR_FEATURES:
        values = pd.to_numeric(
            data[feature],
            errors="coerce",
        ).dropna()

        result[f"{feature}_mean"] = (
            float(values.mean()) if len(values) else None
        )

        result[f"{feature}_median"] = (
            float(values.median()) if len(values) else None
        )

        result[f"{feature}_std"] = (
            float(values.std()) if len(values) > 1 else None
        )

    return result


def summarize_failure_mode(data, partition_name, mode):
    positive = data[data[mode] == 1]
    negative = data[data[mode] == 0]

    other_modes = [
        other for other in FAILURE_MODES
        if other != mode
    ]

    positive_with_other_modes = positive[
        positive[other_modes].sum(axis=1) > 0
    ]

    positive_only = positive[
        positive[other_modes].sum(axis=1) == 0
    ]

    positive_machine_failure = positive[
        positive["Machine failure"] == 1
    ]

    positive_machine_normal = positive[
        positive["Machine failure"] == 0
    ]

    type_distribution = {}

    for machine_type in MACHINE_TYPES:
        subset = positive[
            positive["Type"] == machine_type
        ]

        type_distribution[machine_type] = {
            "count": int(len(subset)),
            "percentage_of_mode_cases": (
                float(len(subset) / len(positive) * 100)
                if len(positive) else None
            ),
            "mean_tool_wear": (
                float(subset["Tool wear [min]"].mean())
                if len(subset) else None
            ),
            "mean_torque": (
                float(subset["Torque [Nm]"].mean())
                if len(subset) else None
            ),
        }

    overlap_counts = {}

    for other in other_modes:
        overlap_counts[other] = int(
            (
                (data[mode] == 1)
                & (data[other] == 1)
            ).sum()
        )

    wear_categories = pd.cut(
        data["Tool wear [min]"],
        bins=WEAR_BINS,
        labels=WEAR_LABELS,
        include_lowest=True,
    )

    wear_distribution = {}

    for label in WEAR_LABELS:
        subset = data[wear_categories == label]

        wear_distribution[label] = {
            "total_rows": int(len(subset)),
            "mode_cases": int(subset[mode].sum()),
            "normal_rows": int(
                (subset["Machine failure"] == 0).sum()
            ),
            "other_failure_rows": int(
                (
                    (subset["Machine failure"] == 1)
                    & (subset[mode] == 0)
                ).sum()
            ),
        }

    return {
        "partition": partition_name,
        "failure_mode": mode,
        "total_rows": int(len(data)),
        "positive_examples": int(len(positive)),
        "negative_examples": int(len(negative)),
        "positive_percentage": (
            float(len(positive) / len(data) * 100)
            if len(data) else None
        ),
        "positive_with_machine_failure_1": int(
            len(positive_machine_failure)
        ),
        "positive_with_machine_failure_0": int(
            len(positive_machine_normal)
        ),
        "positive_only_cases": int(len(positive_only)),
        "positive_with_other_modes": int(
            len(positive_with_other_modes)
        ),
        "overlap_with_other_modes": overlap_counts,
        "by_machine_type": type_distribution,
        "tool_wear_distribution": wear_distribution,
    }


def summarize_partition(data, partition_name):
    mode_summaries = {}

    for mode in FAILURE_MODES:
        mode_summaries[mode] = summarize_failure_mode(
            data,
            partition_name,
            mode,
        )

    return {
        "partition": partition_name,
        "total_rows": int(len(data)),
        "normal_rows": int(
            (data["Machine failure"] == 0).sum()
        ),
        "machine_failure_rows": int(
            (data["Machine failure"] == 1).sum()
        ),
        "failure_mode_summaries": mode_summaries,
    }


def build_sensor_comparison(data, partition_name):
    rows = []

    normal = data[data["Machine failure"] == 0]

    for mode in FAILURE_MODES:
        mode_positive = data[data[mode] == 1]

        other_failure = data[
            (data["Machine failure"] == 1)
            & (data[mode] == 0)
        ]

        groups = [
            ("MODE_POSITIVE", mode_positive),
            ("NORMAL_MACHINES", normal),
            ("OTHER_FAILURES", other_failure),
        ]

        for group_name, group_data in groups:
            rows.append(
                describe_sensor_group(
                    group_data,
                    partition_name,
                    mode,
                    group_name,
                )
            )

    return rows


def main():
    print("=" * 75)
    print("XGBOOST ALL FAILURE-MODE TRAINING SUPPORT AUDIT")
    print("=" * 75)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    dataset_hash = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    df = load_dataset(str(DATASET_PATH))
    validate_dataset(df)

    label_relationships = validate_required_columns(df)

    print("\nDataset validation passed.")
    print(f"Dataset rows: {len(df)}")
    print(f"Dataset SHA256: {dataset_hash}")

    print("\nFAILURE-MODE / MACHINE FAILURE LABEL RELATIONSHIPS")

    for mode, values in label_relationships.items():
        print(
            f"{mode}: "
            f"mode positives={values['mode_positive_rows']}, "
            f"Machine failure=1: "
            f"{values['mode_positive_with_machine_failure_1']}, "
            f"Machine failure=0: "
            f"{values['mode_positive_with_machine_failure_0']}"
        )

    # Reconstruct the original 80/20 split.
    X_train, X_test, y_train, y_test, _ = prepare_data(df)

    # Reconstruct the original 60/20/20 split.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train,
    )

    if len(set(X_fit.index) & set(X_val.index)) != 0:
        raise ValueError("Fit and validation indices overlap.")

    if len(set(X_fit.index) & set(X_test.index)) != 0:
        raise ValueError("Fit and test indices overlap.")

    if len(set(X_val.index) & set(X_test.index)) != 0:
        raise ValueError("Validation and test indices overlap.")

    fit_data = df.loc[X_fit.index].copy()
    validation_data = df.loc[X_val.index].copy()

    if not (
        fit_data["Machine failure"].to_numpy()
        == y_fit.to_numpy()
    ).all():
        raise ValueError("Fit target alignment check failed.")

    if not (
        validation_data["Machine failure"].to_numpy()
        == y_val.to_numpy()
    ).all():
        raise ValueError("Validation target alignment check failed.")

    fit_report = summarize_partition(
        fit_data,
        "FIT_TRAINING_PARTITION",
    )

    validation_report = summarize_partition(
        validation_data,
        "VALIDATION_PARTITION",
    )

    sensor_rows = []

    sensor_rows.extend(
        build_sensor_comparison(
            fit_data,
            "FIT_TRAINING_PARTITION",
        )
    )

    sensor_rows.extend(
        build_sensor_comparison(
            validation_data,
            "VALIDATION_PARTITION",
        )
    )

    sensor_df = pd.DataFrame(sensor_rows)

    sensor_df.to_csv(
        CSV_OUTPUT,
        index=False,
    )

    report = {
        "audit": "XGBoost all failure-mode training support audit",
        "dataset": DATASET_PATH.name,
        "dataset_sha256": dataset_hash,
        "full_dataset_label_relationships": label_relationships,
        "split": {
            "fit_rows": int(len(X_fit)),
            "validation_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "fit_validation_test_indices_disjoint": True,
            "original_split_reconstructed": True,
        },
        "fit_partition": fit_report,
        "validation_partition": validation_report,
        "test_partition_used": False,
        "model_loaded": False,
        "model_retrained": False,
        "production_artifacts_modified": False,
        "sensor_comparison_csv": str(CSV_OUTPUT),
        "purpose": (
            "Compare failure-mode training support, label relationships, "
            "overlap, machine type distribution, tool wear distribution, "
            "and sensor statistics across fit and validation data."
        ),
        "limitations": [
            "This is a descriptive dataset audit, not a model evaluation.",
            "Sensor distribution differences do not establish causation.",
            "Failure-mode labels may overlap.",
            "Machine failure and individual mode labels are reported separately.",
            "Small positive counts limit conclusions.",
            "The test partition is intentionally excluded.",
            "No feature importance or predictive performance is measured.",
        ],
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    for partition in [fit_report, validation_report]:
        print("\n" + "=" * 75)
        print(partition["partition"])
        print("=" * 75)

        print(f"Total rows: {partition['total_rows']}")
        print(f"Normal rows: {partition['normal_rows']}")
        print(
            f"Machine failures: "
            f"{partition['machine_failure_rows']}"
        )

        for mode in FAILURE_MODES:
            summary = partition[
                "failure_mode_summaries"
            ][mode]

            print("\n" + "-" * 60)
            print(f"FAILURE MODE: {mode}")
            print("-" * 60)

            print(
                f"Positive examples: "
                f"{summary['positive_examples']}"
            )

            print(
                f"Negative examples: "
                f"{summary['negative_examples']}"
            )

            print(
                f"Positive percentage: "
                f"{summary['positive_percentage']:.3f}%"
            )

            print(
                f"Positive with Machine failure=1: "
                f"{summary['positive_with_machine_failure_1']}"
            )

            print(
                f"Positive with Machine failure=0: "
                f"{summary['positive_with_machine_failure_0']}"
            )

            print(
                f"Mode-only cases: "
                f"{summary['positive_only_cases']}"
            )

            print(
                f"Cases overlapping other modes: "
                f"{summary['positive_with_other_modes']}"
            )

            print("\nMachine type distribution:")

            for machine_type, values in summary[
                "by_machine_type"
            ].items():
                print(
                    f"{machine_type}: "
                    f"{values['count']} cases"
                )

            print("\nOverlaps:")

            for other_mode, count in summary[
                "overlap_with_other_modes"
            ].items():
                print(f"{mode} + {other_mode}: {count}")

            print("\nTool wear distribution:")

            for band, values in summary[
                "tool_wear_distribution"
            ].items():
                print(
                    f"{band}: "
                    f"rows={values['total_rows']}, "
                    f"mode={values['mode_cases']}, "
                    f"normal={values['normal_rows']}, "
                    f"other failures={values['other_failure_rows']}"
                )

    print("\n" + "=" * 75)
    print("SENSOR COMPARISON REPORT")
    print(CSV_OUTPUT)

    print("\nJSON REPORT")
    print(JSON_OUTPUT)

    print("\nNo model was loaded or retrained.")
    print("No production artifact was modified.")
    print("Test partition was not used.")


if __name__ == "__main__":
    main()
