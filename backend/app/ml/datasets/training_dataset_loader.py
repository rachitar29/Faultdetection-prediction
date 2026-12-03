
"""
Verified dataset loader for model training.

Supports:
- Registered datasets managed by DatasetManager.
- Direct dataset/configuration file paths.
- SHA-256 integrity checks for registered dataset and configuration files.
- Standard dataset validation.
- Configurable dataset validation in training mode.

This module does not train models or modify model artifacts.
"""

import hashlib
from pathlib import Path

from app.ml.datasets.dataset_manager import DatasetManager
from app.ml.datasets.dataset_validator import (
    load_dataset,
    validate_dataframe,
)
from app.ml.datasets.configurable_validator import (
    load_validation_config,
    validate_configured_dataframe,
)


class DatasetIntegrityError(ValueError):
    """Raised when a registered dataset or config fails integrity checks."""


class DatasetValidationError(ValueError):
    """Raised when a dataset fails one or more validation checks."""

    def __init__(self, message, reports=None):
        super().__init__(message)
        self.reports = reports or {}


def _sha256_file(file_path):
    """Calculate a file's SHA-256 hash without loading it into memory."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _resolve_registered_paths(dataset_id, artifact_root=None):
    """
    Resolve and verify dataset/config paths for a registered dataset.

    Registered datasets must contain recorded SHA-256 hashes. Missing
    hashes are treated as an integrity failure rather than silently
    accepting an unverifiable file.
    """

    manager = DatasetManager(artifact_root=artifact_root)

    record = manager.get_dataset(dataset_id)

    if not record:
        raise KeyError(
            f"Dataset ID '{dataset_id}' is not registered."
        )

    dataset_path_value = record.get("file_path")

    if not dataset_path_value:
        raise DatasetIntegrityError(
            f"Registered dataset '{dataset_id}' has no file_path."
        )

    dataset_path = Path(dataset_path_value)

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Registered dataset file does not exist: {dataset_path}"
        )

    metadata = record.get("metadata") or {}
    expected_dataset_hash = metadata.get("sha256")

    if not expected_dataset_hash:
        raise DatasetIntegrityError(
            f"Registered dataset '{dataset_id}' has no recorded "
            "dataset SHA-256 hash. Re-register it after reviewing "
            "its provenance."
        )

    actual_dataset_hash = _sha256_file(dataset_path)

    if actual_dataset_hash.lower() != str(
        expected_dataset_hash
    ).lower():
        raise DatasetIntegrityError(
            f"Dataset integrity check failed for '{dataset_id}'. "
            "The file hash does not match the registered hash."
        )

    config_metadata = manager.get_validation_configuration(
        dataset_id
    )

    if not config_metadata:
        raise DatasetIntegrityError(
            f"Registered dataset '{dataset_id}' has no stored "
            "validation configuration."
        )

    config_path_value = config_metadata.get("stored_path")
    expected_config_hash = config_metadata.get("sha256")

    if not config_path_value:
        raise DatasetIntegrityError(
            f"Registered dataset '{dataset_id}' has no stored "
            "configuration path."
        )

    if not expected_config_hash:
        raise DatasetIntegrityError(
            f"Registered dataset '{dataset_id}' has no recorded "
            "configuration SHA-256 hash."
        )

    config_path = Path(config_path_value)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Stored validation configuration does not exist: "
            f"{config_path}"
        )

    actual_config_hash = _sha256_file(config_path)

    if actual_config_hash.lower() != str(
        expected_config_hash
    ).lower():
        raise DatasetIntegrityError(
            f"Configuration integrity check failed for "
            f"'{dataset_id}'. The configuration hash does not "
            "match the registered hash."
        )

    return {
        "dataset_path": dataset_path,
        "config_path": config_path,
        "dataset_record": record,
        "dataset_sha256": actual_dataset_hash,
        "config_sha256": actual_config_hash,
        "dataset_id": dataset_id,
        "config_metadata": config_metadata,
    }


def _resolve_direct_paths(dataset_path, config_path):
    """Resolve direct dataset and configuration paths."""

    if dataset_path is None or config_path is None:
        raise ValueError(
            "Both dataset_path and config_path are required "
            "when dataset_id is not supplied."
        )

    dataset_path = Path(dataset_path)
    config_path = Path(config_path)

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}"
        )

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    return {
        "dataset_path": dataset_path,
        "config_path": config_path,
        "dataset_record": None,
        "dataset_sha256": _sha256_file(dataset_path),
        "config_sha256": _sha256_file(config_path),
        "dataset_id": None,
        "config_metadata": None,
    }


def _validate_training_dataframe(
    dataframe,
    config,
    dataset_path,
    config_path,
    dataset_record=None,
):
    """Run standard and configuration-driven training validation."""

    target_column = config.get("target", {}).get("column")

    if not target_column:
        raise DatasetValidationError(
            "Training configuration must define target.column."
        )

    if dataset_record is not None:
        registered_target = dataset_record.get("target_column")

        if (
            registered_target is not None
            and registered_target != target_column
        ):
            raise DatasetIntegrityError(
                "Registered target column does not match the stored "
                f"configuration. Registry: '{registered_target}', "
                f"configuration: '{target_column}'."
            )

    required_columns = config.get("required_columns", [])
    minimum_rows = config.get("min_rows", 10)

    standard_report = validate_dataframe(
        df=dataframe,
        target_column=target_column,
        required_columns=required_columns,
        min_rows=minimum_rows,
    )

    configured_report = validate_configured_dataframe(
        dataframe=dataframe,
        config=config,
        mode="training",
        file_name=dataset_path.name,
        config_name=config_path.name,
    )

    reports = {
        "standard": standard_report,
        "configured": configured_report,
    }

    errors = []

    if not standard_report.get("valid", False):
        errors.extend(
            f"Standard validation: {message}"
            for message in standard_report.get("errors", [])
        )

    if not configured_report.get("valid", False):
        errors.extend(
            f"Configured validation: {message}"
            for message in configured_report.get("errors", [])
        )

    if errors:
        raise DatasetValidationError(
            "Training dataset validation failed:\n- "
            + "\n- ".join(errors),
            reports=reports,
        )

    warnings = (
        standard_report.get("warnings", [])
        + configured_report.get("warnings", [])
    )

    return {
        "target_column": target_column,
        "reports": reports,
        "warnings": warnings,
    }


def load_training_dataset(
    dataset_path=None,
    config_path=None,
    dataset_id=None,
    artifact_root=None,
    expected_config_path=None,
):
    """
    Load and validate a dataset before model training.

    Choose exactly one input method:

    Registered:
        load_training_dataset(dataset_id="registered_dataset_id")

    Direct:
        load_training_dataset(
            dataset_path="path/to/data.csv",
            config_path="path/to/config.json",
        )

    Optional:
        artifact_root:
            Custom DatasetManager artifact root for registered datasets.

        expected_config_path:
            For registered datasets, optionally require the stored
            configuration to match a separately supplied config file.
            The supplied file is hash-compared; the stored config remains
            the configuration used for validation.

    Returns:
        A dictionary containing the DataFrame, target, loaded config,
        verified hashes, provenance, and validation reports.
    """

    if dataset_id is not None:
        if dataset_path is not None or config_path is not None:
            raise ValueError(
                "Use either dataset_id or direct dataset_path/config_path, "
                "not both."
            )

        resolved = _resolve_registered_paths(
            dataset_id=dataset_id,
            artifact_root=artifact_root,
        )

        if expected_config_path is not None:
            expected_path = Path(expected_config_path)

            if not expected_path.is_file():
                raise FileNotFoundError(
                    f"Expected configuration file not found: "
                    f"{expected_path}"
                )

            expected_hash = _sha256_file(expected_path)

            if expected_hash.lower() != resolved[
                "config_sha256"
            ].lower():
                raise DatasetIntegrityError(
                    "The supplied expected_config_path does not match "
                    "the registered configuration."
                )

    else:
        if expected_config_path is not None:
            raise ValueError(
                "expected_config_path is only supported with dataset_id."
            )

        resolved = _resolve_direct_paths(
            dataset_path=dataset_path,
            config_path=config_path,
        )

    dataset_file = resolved["dataset_path"]
    config_file = resolved["config_path"]

    config = load_validation_config(config_file)
    dataframe = load_dataset(dataset_file)

    validation = _validate_training_dataframe(
        dataframe=dataframe,
        config=config,
        dataset_path=dataset_file,
        config_path=config_file,
        dataset_record=resolved["dataset_record"],
    )

    return {
        "dataframe": dataframe,
        "target_column": validation["target_column"],
        "config": config,
        "dataset_path": str(dataset_file.resolve()),
        "config_path": str(config_file.resolve()),
        "dataset_id": resolved["dataset_id"],
        "dataset_sha256": resolved["dataset_sha256"],
        "config_sha256": resolved["config_sha256"],
        "dataset_type": config.get("dataset_type"),
        "validation_reports": validation["reports"],
        "warnings": validation["warnings"],
        "provenance": {
            "source": (
                "registered_dataset"
                if resolved["dataset_id"] is not None
                else "direct_file"
            ),
            "dataset_id": resolved["dataset_id"],
            "config_source": (
                "registered_configuration"
                if resolved["dataset_id"] is not None
                else "direct_file"
            ),
        },
    }
