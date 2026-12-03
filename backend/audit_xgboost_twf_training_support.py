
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
    REPORT_DIR / "xgboost_twf_training_support_audit.json"
)

FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

WEAR_BINS = [0, 100, 150, 200, 240, 301]
WEAR_LABELS = [
    "0-100",
    "101-150",
    "151-200",
    "201-240",
    "241-300",
]


def summarize_partition(data, partition_name):
    total = len(data)
    failures = data[data["Machine failure"] == 1]
    normal = data[data["Machine failure"] == 0]

    mode_counts = {
        mode: int(data[mode].sum())
        for mode in FAILURE_MODES
    }

    twf_data = data[data["TWF"] == 1]

    twf_by_type = {}

    for machine_type in ["L", "M", "H"]:
        subset = twf_data[
            twf_data["Type"] == machine_type
        ]

        twf_by_type[machine_type] = {
            "count": int(len(subset)),
            "mean_tool_wear": (
                float(subset["Tool wear [min]"].mean())
                if len(subset) else None
            ),
            "mean_torque": (
                float(subset["Torque [Nm]"].mean())
                if len(subset) else None
            ),
        }

    wear_distribution = {}

    wear_categories = pd.cut(
        data["Tool wear [min]"],
        bins=WEAR_BINS,
        labels=WEAR_LABELS,
        include_lowest=True,
    )

    for label in WEAR_LABELS:
        subset = data[wear_categories == label]

        wear_distribution[label] = {
            "total_rows": int(len(subset)),
            "machine_failures": int(
                subset["Machine failure"].sum()
            ),
            "twf_cases": int(subset["TWF"].sum()),
            "normal_rows": int(
                (subset["Machine failure"] == 0).sum()
            ),
        }

    twf_overlap = {}

    for mode in FAILURE_MODES:
        if mode == "TWF":
            continue

        twf_overlap[mode] = int(
            (
                (data["TWF"] == 1)
                & (data[mode] == 1)
            ).sum()
        )

    twf_only = data[
        (data["TWF"] == 1)
        & (data[["HDF", "PWF", "OSF", "RNF"]].sum(axis=1) == 0)
    ]

    twf_with_other_modes = data[
        (data["TWF"] == 1)
        & (data[["HDF", "PWF", "OSF", "RNF"]].sum(axis=1) > 0)
    ]

    result = {
        "partition": partition_name,
        "total_rows": int(total),
        "normal_rows": int(len(normal)),
        "machine_failures": int(len(failures)),
        "failure_mode_counts": mode_counts,
        "twf_cases": int(len(twf_data)),
        "twf_percentage_of_partition": (
            float(len(twf_data) / total * 100)
            if total else None
        ),
        "twf_by_machine_type": twf_by_type,
        "twf_overlap_with_other_modes": twf_overlap,
        "twf_only_cases": int(len(twf_only)),
        "twf_with_other_failure_modes": int(
            len(twf_with_other_modes)
        ),
        "tool_wear_distribution": wear_distribution,
    }

    return result


def main():
    print("=" * 75)
    print("XGBOOST TWF TRAINING SUPPORT AUDIT")
    print("=" * 75)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    dataset_hash = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    df = load_dataset(str(DATASET_PATH))
    validate_dataset(df)

    required = [
        "Machine failure",
        "Type",
        "Tool wear [min]",
        "Torque [Nm]",
    ] + FAILURE_MODES

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Reconstruct original 80/20 split.
    X_train, X_test, y_train, y_test, _ = prepare_data(df)

    # Reconstruct original 60/20/20 split.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train,
    )

    fit_data = df.loc[X_fit.index].copy()
    validation_data = df.loc[X_val.index].copy()

    # Confirm labels are aligned with reconstructed partitions.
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

    report = {
        "audit": "XGBoost TWF training support audit",
        "dataset_sha256": dataset_hash,
        "fit_partition": fit_report,
        "validation_partition": validation_report,
        "test_partition_used": False,
        "model_loaded": False,
        "model_retrained": False,
        "production_artifacts_modified": False,
        "purpose": (
            "Assess the amount and distribution of TWF examples "
            "available for training and validation."
        ),
        "limitations": [
            "This is a descriptive dataset audit.",
            "No model performance is measured.",
            "Failure-mode labels may overlap.",
            "Small counts limit conclusions about machine types.",
            "The test partition is intentionally excluded.",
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
        print(f"Machine failures: {partition['machine_failures']}")
        print(f"TWF cases: {partition['twf_cases']}")

        print("\nFAILURE MODE COUNTS")

        for mode, count in partition["failure_mode_counts"].items():
            print(f"{mode}: {count}")

        print("\nTWF BY MACHINE TYPE")

        for machine_type, values in partition[
            "twf_by_machine_type"
        ].items():
            print(
                f"{machine_type}: "
                f"count={values['count']}, "
                f"mean tool wear={values['mean_tool_wear']}, "
                f"mean torque={values['mean_torque']}"
            )

        print("\nTWF OVERLAP WITH OTHER FAILURE MODES")

        for mode, count in partition[
            "twf_overlap_with_other_modes"
        ].items():
            print(f"TWF + {mode}: {count}")

        print(
            "\nTWF only: "
            f"{partition['twf_only_cases']}"
        )

        print(
            "TWF with other failure modes: "
            f"{partition['twf_with_other_failure_modes']}"
        )

        print("\nTOOL WEAR DISTRIBUTION")

        for band, values in partition[
            "tool_wear_distribution"
        ].items():
            print(
                f"{band}: "
                f"rows={values['total_rows']}, "
                f"failures={values['machine_failures']}, "
                f"TWF={values['twf_cases']}, "
                f"normal={values['normal_rows']}"
            )

    print("\nREPORT")
    print("-" * 65)
    print(JSON_OUTPUT)

    print("\nNo model was loaded or retrained.")
    print("No production artifact was modified.")
    print("Test partition was not used.")


if __name__ == "__main__":
    main()
