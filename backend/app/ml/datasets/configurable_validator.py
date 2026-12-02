
import json
import math
from pathlib import Path

import pandas as pd

from app.ml.datasets.dataset_validator import (
    load_dataset,
    validate_sensor_dataframe,
)


VALIDATION_MODES = {"training", "prediction"}
MISSING_POLICIES = {"reject", "warn", "allow"}


def load_validation_config(config_path):
    """Load and structurally validate a dataset JSON configuration."""

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Validation configuration not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    dataset_type = config.get("dataset_type")

    if not isinstance(dataset_type, str) or not dataset_type.strip():
        raise ValueError(
            "Configuration requires a non-empty dataset_type."
        )

    defaults = {
        "required_columns": [],
        "sensors": {},
        "categorical_rules": {},
        "missing_value_policy": {},
        "timestamp": {},
        "sensor_status": {},
        "target": {},
        "identifier_columns": [],
        "min_rows": 10,
    }

    for key, default in defaults.items():
        config.setdefault(key, default)

    for key in ("required_columns", "identifier_columns"):
        if not isinstance(config[key], list):
            raise ValueError(
                f"'{key}' must be a JSON array."
            )

    for key in (
        "sensors",
        "categorical_rules",
        "missing_value_policy",
        "timestamp",
        "sensor_status",
        "target",
    ):
        if not isinstance(config[key], dict):
            raise ValueError(
                f"'{key}' must be a JSON object."
            )

    if (
        not isinstance(config["min_rows"], int)
        or isinstance(config["min_rows"], bool)
        or config["min_rows"] < 1
    ):
        raise ValueError(
            "'min_rows' must be a positive integer."
        )

    for name, sensor in config["sensors"].items():

        if not isinstance(sensor, dict):
            raise ValueError(
                f"Sensor configuration for '{name}' must be an object."
            )

        if not sensor.get("enabled", True):
            continue

        if "min" not in sensor or "max" not in sensor:
            raise ValueError(
                f"Enabled sensor '{name}' requires min and max."
            )

        minimum = sensor["min"]
        maximum = sensor["max"]

        if (
            isinstance(minimum, bool)
            or isinstance(maximum, bool)
            or not isinstance(minimum, (int, float))
            or not isinstance(maximum, (int, float))
            or not math.isfinite(minimum)
            or not math.isfinite(maximum)
        ):
            raise ValueError(
                f"Sensor '{name}' limits must be finite numbers."
            )

        if minimum > maximum:
            raise ValueError(
                f"Sensor '{name}' has min greater than max."
            )

    for column, values in config["categorical_rules"].items():

        if not isinstance(values, list) or not values:
            raise ValueError(
                f"Categorical rules for '{column}' "
                "must be a non-empty list."
            )

    for column, policy in config["missing_value_policy"].items():

        normalized = str(policy).strip().lower()

        if normalized not in MISSING_POLICIES:
            raise ValueError(
                f"Invalid missing-value policy for "
                f"'{column}': {policy}"
            )

    target_column = config["target"].get("column")

    if target_column is not None and not isinstance(
        target_column, str
    ):
        raise ValueError(
            "Target column must be a string."
        )

    return config


def validate_configured_dataframe(
    dataframe,
    config,
    mode="training",
    file_name=None,
    config_name=None,
):
    """
    Validate an in-memory DataFrame using a dataset configuration.

    training:
        Requires the configured target when one is defined.
        Validates target labels and requires at least two classes.

    prediction:
        Does not require a target column or target labels.
        Target-specific missing-value policies are ignored.
    """

    if mode not in VALIDATION_MODES:
        raise ValueError(
            f"Unsupported validation mode '{mode}'. "
            f"Choose from {sorted(VALIDATION_MODES)}."
        )

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if not isinstance(config, dict):
        raise TypeError(
            "Configuration must be a dictionary."
        )

    errors = []
    warnings = []

    target_config = config.get("target", {})
    timestamp_config = config.get("timestamp", {})
    status_config = config.get("sensor_status", {})

    target_column = target_config.get("column")
    timestamp_column = timestamp_config.get("column")
    status_column = status_config.get("column")

    # --------------------------------------------------
    # 1. Required columns
    # --------------------------------------------------

    required_columns = list(
        config.get("required_columns", [])
    )

    # Prediction does not require the target column.
    if mode == "prediction" and target_column:
        required_columns = [
            column
            for column in required_columns
            if column != target_column
        ]

    missing_required = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_required:
        errors.append(
            f"Required columns missing: {missing_required}"
        )

    # --------------------------------------------------
    # 2. Enabled sensor configuration
    # --------------------------------------------------

    sensor_ranges = {}
    missing_sensors = []

    for name, sensor in config.get("sensors", {}).items():

        if not sensor.get("enabled", True):
            continue

        if name not in dataframe.columns:
            missing_sensors.append(name)
            continue

        sensor_ranges[name] = (
            sensor["min"],
            sensor["max"],
        )

    if missing_sensors:
        errors.append(
            f"Configured sensor columns missing: {missing_sensors}"
        )

    # --------------------------------------------------
    # 3. General and sensor validation
    # --------------------------------------------------

    base_result = validate_sensor_dataframe(
        df=dataframe,
        sensor_ranges=sensor_ranges,
        categorical_rules=config.get(
            "categorical_rules", {}
        ),
        timestamp_column=timestamp_column,
        status_column=status_column,
        target_column=None,
        min_rows=config.get("min_rows", 10),
    )

    errors.extend(
        base_result.get("errors", [])
    )

    warnings.extend(
        base_result.get("warnings", [])
    )

    # --------------------------------------------------
    # 4. Missing-value policies
    # --------------------------------------------------

    missing_report = {}

    for column, policy in config.get(
        "missing_value_policy", {}
    ).items():

        # Prediction does not require target labels.
        if mode == "prediction" and column == target_column:
            continue

        policy = str(policy).strip().lower()

        if column not in dataframe.columns:

            if policy == "reject":
                errors.append(
                    f"Missing-value policy requires "
                    f"absent column '{column}'."
                )

            continue

        missing_count = int(
            dataframe[column].isna().sum()
        )

        missing_report[column] = {
            "missing_count": missing_count,
            "policy": policy,
        }

        if missing_count == 0:
            continue

        message = (
            f"{column}: {missing_count} missing values "
            f"(policy: {policy})."
        )

        if policy == "reject":
            errors.append(message)

        elif policy == "warn":
            warnings.append(message)

    # --------------------------------------------------
    # 5. Timestamp validation
    # --------------------------------------------------

    if timestamp_column:

        if timestamp_column not in dataframe.columns:

            if timestamp_config.get("required", True):
                errors.append(
                    f"Required timestamp column "
                    f"'{timestamp_column}' is missing."
                )

        else:
            timestamps = pd.to_datetime(
                dataframe[timestamp_column],
                errors="coerce",
            )

            invalid_count = int(
                (
                    dataframe[timestamp_column].notna()
                    & timestamps.isna()
                ).sum()
            )

            missing_count = int(
                dataframe[timestamp_column].isna().sum()
            )

            if invalid_count:
                errors.append(
                    f"{timestamp_column}: "
                    f"{invalid_count} invalid timestamps."
                )

            if (
                missing_count
                and timestamp_config.get("required", True)
            ):
                errors.append(
                    f"{timestamp_column}: "
                    f"{missing_count} missing timestamps."
                )

    # --------------------------------------------------
    # 6. Sensor status validation
    # --------------------------------------------------

    if status_column:

        if status_column not in dataframe.columns:

            if status_config.get("required", False):
                errors.append(
                    f"Required sensor status column "
                    f"'{status_column}' is missing."
                )

        else:
            status_values = (
                dataframe[status_column]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.upper()
            )

            allowed_statuses = {
                str(value).strip().upper()
                for value in status_config.get(
                    "allowed_values",
                    ["OK", "WARNING", "ERROR"],
                )
            }

            nonempty = status_values != ""

            invalid_status = (
                nonempty
                & ~status_values.isin(allowed_statuses)
            )

            if invalid_status.any():
                errors.append(
                    f"{status_column}: unexpected status values "
                    f"{status_values[invalid_status].unique().tolist()}."
                )

            error_statuses = {
                str(value).strip().upper()
                for value in status_config.get(
                    "error_values",
                    ["ERROR"],
                )
            }

            error_count = int(
                status_values.isin(error_statuses).sum()
            )

            if error_count:
                warnings.append(
                    f"{status_column}: {error_count} readings "
                    "have an error status."
                )

            if status_config.get("required", False):

                empty_count = int(
                    (status_values == "").sum()
                )

                if empty_count:
                    errors.append(
                        f"{status_column}: {empty_count} "
                        "missing or empty statuses."
                    )

    # --------------------------------------------------
    # 7. Target validation
    # --------------------------------------------------

    if target_column and mode == "training":

        if target_column not in dataframe.columns:
            errors.append(
                f"Target column '{target_column}' "
                "is missing for training."
            )

        else:
            target_values = dataframe[target_column]

            allowed_labels = target_config.get(
                "allowed_values"
            )

            if target_values.isna().any():
                errors.append(
                    f"Target column '{target_column}' "
                    "contains missing labels."
                )

            if allowed_labels is not None:

                invalid_target = (
                    target_values.notna()
                    & ~target_values.isin(allowed_labels)
                )

                if invalid_target.any():
                    errors.append(
                        f"Target column '{target_column}': "
                        f"{int(invalid_target.sum())} invalid labels. "
                        f"Allowed values: {allowed_labels}."
                    )

            if target_values.nunique(dropna=True) < 2:
                errors.append(
                    f"Target column '{target_column}' must contain "
                    "at least two distinct labels for training."
                )

    # --------------------------------------------------
    # 8. Final validation report
    # --------------------------------------------------

    return {
        "valid": len(errors) == 0,
        "mode": mode,
        "dataset_type": config.get("dataset_type"),
        "file_name": file_name,
        "config_file": config_name,
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "errors": errors,
        "warnings": warnings,
        "missing_value_checks": missing_report,
        "sensor_checks": base_result.get(
            "sensor_checks", {}
        ),
        "statistics": base_result.get(
            "statistics", {}
        ),
    }


def validate_configured_dataset(
    file_path,
    config_path,
    mode="training",
):
    """Load and validate a dataset using an external JSON configuration."""

    try:
        if mode not in VALIDATION_MODES:
            raise ValueError(
                f"Unsupported validation mode: {mode}"
            )

        config = load_validation_config(config_path)
        dataframe = load_dataset(file_path)

        return validate_configured_dataframe(
            dataframe=dataframe,
            config=config,
            mode=mode,
            file_name=Path(file_path).name,
            config_name=Path(config_path).name,
        )

    except Exception as exc:
        return {
            "valid": False,
            "mode": mode,
            "errors": [str(exc)],
            "warnings": [],
            "missing_value_checks": {},
            "sensor_checks": {},
            "statistics": {},
        }


def save_validation_report(result, output_path):
    """Save a validation report as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            default=str,
        )

    return path
