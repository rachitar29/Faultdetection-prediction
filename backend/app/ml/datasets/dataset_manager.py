
import hashlib
import json
import re
import shutil

from datetime import datetime, timezone
from pathlib import Path

from app.ml.datasets.dataset_validator import (
    load_dataset,
    validate_dataframe
)

from app.ml.datasets.dataset_profiler import (
    profile_dataframe,
    save_profile
)

from app.ml.datasets.schema_detector import detect_schema

from app.ml.datasets.dataset_registry import DatasetRegistry

from app.ml.datasets.configurable_validator import (
    load_validation_config,
    validate_configured_dataframe
)


class DatasetManager:
    """
    Dynamic dataset management system.

    Supports:
    - CSV and Excel datasets
    - Standard and configurable validation
    - Training and prediction validation modes
    - Dynamic sensor detection
    - Dataset profiling
    - SHA-256 duplicate detection
    - Custom sensor parameters
    - Custom fault types
    - Dataset registration
    - Stored validation configurations
    - Dataset retrieval and deletion
    - Safer rollback during failed registration
    """

    SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
    VALIDATION_MODES = {"training", "prediction"}

    def __init__(self, artifact_root=None, registry=None):

        backend_directory = Path(__file__).resolve().parents[3]

        self.artifact_root = Path(
            artifact_root
            if artifact_root is not None
            else backend_directory / "ml_artifacts"
        )

        self.datasets_root = self.artifact_root / "datasets"
        self.reports_root = self.artifact_root / "reports"
        self.configurations_root = (
            self.datasets_root / "configurations"
        )

        self.datasets_root.mkdir(parents=True, exist_ok=True)
        self.reports_root.mkdir(parents=True, exist_ok=True)
        self.configurations_root.mkdir(parents=True, exist_ok=True)

        registry_path = (
            self.datasets_root / "dataset_registry.json"
        )

        self.registry = registry or DatasetRegistry(
            registry_path=registry_path
        )

    @staticmethod
    def calculate_file_hash(file_path):
        """Calculate SHA-256 hash of a file."""

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024), b""
            ):
                sha256.update(chunk)

        return sha256.hexdigest()

    @staticmethod
    def _safe_name(name):
        """Convert a name into a safe folder or filename component."""

        safe = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            str(name).strip().lower()
        ).strip("_")

        return safe or "dataset"

    def _get_dataset_directory(self, dataset_type):
        directory = (
            self.datasets_root / self._safe_name(dataset_type)
        )

        directory.mkdir(parents=True, exist_ok=True)

        return directory

    def _find_existing_hash(self, file_hash):
        """Find an already registered dataset with the same hash."""

        for record in self.registry.list_datasets():
            metadata = record.get("metadata", {})

            if metadata.get("sha256") == file_hash:
                return record

        return None

    @staticmethod
    def _get_configured_target(configuration):
        """Read the configured target column, if one exists."""

        target = configuration.get("target")

        if not isinstance(target, dict):
            return None

        return target.get("column")

    @staticmethod
    def _combine_validation_results(
        standard_validation,
        configured_validation=None
    ):
        """
        Combine standard and configured validation results.

        Without a configuration, the original standard validation
        result is returned unchanged.
        """

        if configured_validation is None:
            return standard_validation

        standard_errors = standard_validation.get("errors", [])
        configured_errors = configured_validation.get("errors", [])

        standard_warnings = standard_validation.get("warnings", [])
        configured_warnings = configured_validation.get("warnings", [])

        return {
            **standard_validation,
            "valid": (
                standard_validation.get("valid", False)
                and configured_validation.get("valid", False)
            ),
            "errors": standard_errors + configured_errors,
            "warnings": standard_warnings + configured_warnings,
            "standard_validation": standard_validation,
            "configured_validation": configured_validation
        }

    def _load_dataset_configuration(self, config_path):
        """Load and hash a validation configuration."""

        source_path = Path(config_path).expanduser().resolve()

        if not source_path.exists():
            raise FileNotFoundError(
                f"Validation configuration not found: {source_path}"
            )

        if not source_path.is_file():
            raise ValueError(
                "Validation configuration path must be a file."
            )

        if source_path.suffix.lower() != ".json":
            raise ValueError(
                "Validation configuration must be a JSON file."
            )

        configuration = load_validation_config(source_path)

        if not isinstance(configuration, dict):
            raise ValueError(
                "Loaded validation configuration must be a dictionary."
            )

        configuration_hash = self.calculate_file_hash(source_path)

        return {
            "source_path": source_path,
            "configuration": configuration,
            "sha256": configuration_hash
        }

    def _rollback_registration(
        self,
        dataset_id,
        destination_path,
        profile_path,
        configuration_path=None
    ):
        """
        Roll back a failed registration.

        Registry removal happens before deleting stored files.
        This prevents a remaining registry record from pointing
        to files that have already been deleted.
        """

        if dataset_id is not None:

            removed = self.registry.remove_dataset(dataset_id)

            if not removed:
                remaining_record = self.registry.get_dataset(
                    dataset_id
                )

                if remaining_record is not None:
                    raise RuntimeError(
                        "Registry rollback failed. "
                        f"Dataset record still exists: {dataset_id}"
                    )

        paths_to_remove = [
            profile_path,
            destination_path,
            configuration_path
        ]

        for path in paths_to_remove:

            if path is not None and path.exists():
                path.unlink()

        if configuration_path is not None:
            try:
                configuration_path.parent.rmdir()
            except OSError:
                pass

    def add_dataset(
        self,
        file_path,
        name=None,
        dataset_type="custom",
        task_type="classification",
        target_column=None,
        description="",
        source="local",
        exclude_columns=None,
        required_columns=None,
        min_rows=10,
        allow_duplicates=False,
        custom_parameters=None,
        metadata=None,
        config_path=None,
        validation_mode="training",
        **additional_parameters
    ):
        """
        Import, validate, profile and register a dataset.

        Optional configuration support:
            config_path="path/to/config.json"
            validation_mode="training" or "prediction"

        Without config_path, the original standard validation
        workflow is retained.

        Additional keyword arguments are stored as custom
        dataset parameters.
        """

        source_path = Path(file_path).expanduser().resolve()

        if not source_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {source_path}"
            )

        if not source_path.is_file():
            raise ValueError("Dataset path must be a file.")

        extension = source_path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {extension}"
            )

        if custom_parameters is not None:
            if not isinstance(custom_parameters, dict):
                raise TypeError(
                    "custom_parameters must be a dictionary."
                )

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary.")

        if not isinstance(allow_duplicates, bool):
            raise TypeError("allow_duplicates must be a boolean.")

        if not isinstance(min_rows, int) or isinstance(min_rows, bool):
            raise TypeError("min_rows must be an integer.")

        if min_rows < 0:
            raise ValueError("min_rows cannot be negative.")

        if validation_mode not in self.VALIDATION_MODES:
            raise ValueError(
                "validation_mode must be one of: "
                f"{sorted(self.VALIDATION_MODES)}"
            )

        # Merge dictionary-based and keyword-based parameters.
        # Explicit keyword arguments take precedence.
        combined_parameters = {
            **(custom_parameters or {}),
            **additional_parameters
        }

        dataset_name = name or source_path.stem

        # --------------------------------------------------
        # 1. Load dataset
        # --------------------------------------------------

        dataframe = load_dataset(source_path)

        # --------------------------------------------------
        # 2. Load optional validation configuration
        # --------------------------------------------------

        configuration_details = None
        configuration = None
        configured_target_column = None

        if config_path is not None:

            configuration_details = (
                self._load_dataset_configuration(config_path)
            )

            configuration = configuration_details["configuration"]

            configured_target_column = (
                self._get_configured_target(configuration)
            )

        # --------------------------------------------------
        # 3. Resolve target column
        # --------------------------------------------------

        effective_target_column = target_column

        if configuration is not None:

            if validation_mode == "training":

                if effective_target_column is None:
                    effective_target_column = (
                        configured_target_column
                    )

                elif (
                    configured_target_column is not None
                    and effective_target_column != configured_target_column
                ):
                    raise ValueError(
                        "The supplied target_column does not match "
                        "the target configured in the validation JSON. "
                        f"Supplied: {effective_target_column}; "
                        f"configured: {configured_target_column}"
                    )

        # --------------------------------------------------
        # 4. Standard validation
        # --------------------------------------------------

        standard_validation = validate_dataframe(
            dataframe,
            target_column=effective_target_column,
            required_columns=required_columns,
            min_rows=min_rows
        )

        # --------------------------------------------------
        # 5. Configurable validation
        # --------------------------------------------------

        configured_validation = None

        if configuration is not None:

            configured_validation = validate_configured_dataframe(
                dataframe,
                configuration,
                mode=validation_mode,
                file_name=source_path.name,
                config_name=configuration_details[
                    "source_path"
                ].name
            )

        validation = self._combine_validation_results(
            standard_validation,
            configured_validation
        )

        if not validation["valid"]:
            raise ValueError({
                "message": "Dataset validation failed.",
                "errors": validation["errors"],
                "standard_validation": standard_validation,
                "configured_validation": configured_validation
            })

        # --------------------------------------------------
        # 6. Calculate SHA-256
        # --------------------------------------------------

        file_hash = self.calculate_file_hash(source_path)

        # --------------------------------------------------
        # 7. Detect duplicates
        # --------------------------------------------------

        existing = self._find_existing_hash(file_hash)

        if existing and not allow_duplicates:
            return {
                "success": False,
                "duplicate": True,
                "message": "Dataset already registered.",
                "existing_dataset": existing
            }

        # --------------------------------------------------
        # 8. Detect features dynamically
        # --------------------------------------------------

        schema = detect_schema(
            dataframe,
            target_column=effective_target_column,
            exclude_columns=exclude_columns
        )

        # --------------------------------------------------
        # 9. Generate dataset profile
        # --------------------------------------------------

        profile = profile_dataframe(
            dataframe,
            target_column=effective_target_column
        )

        # --------------------------------------------------
        # 10. Prepare storage location
        # --------------------------------------------------

        dataset_directory = self._get_dataset_directory(
            dataset_type
        )

        safe_filename = self._safe_name(source_path.stem)

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        destination_path = (
            dataset_directory
            / f"{safe_filename}_{timestamp}{extension}"
        )

        profile_path = None
        configuration_destination = None
        registered_dataset_id = None

        # --------------------------------------------------
        # 11. Prepare validation configuration storage
        # --------------------------------------------------

        configuration_metadata = None

        if configuration_details is not None:

            configuration_directory = (
                self.configurations_root
                / f"{timestamp}_{safe_filename}"
            )

            configuration_destination = (
                configuration_directory / "config.json"
            )

            configuration_metadata = {
                "source_filename": (
                    configuration_details["source_path"].name
                ),
                "stored_path": str(configuration_destination),
                "sha256": configuration_details["sha256"],
                "dataset_type": configuration.get("dataset_type"),
                "validation_mode": validation_mode
            }

        # --------------------------------------------------
        # 12. Prepare metadata
        # --------------------------------------------------

        dataset_metadata = {
            **(metadata or {}),
            "sha256": file_hash,
            "original_filename": source_path.name,
            "file_format": extension,
            "file_size_bytes": source_path.stat().st_size,
            "row_count": int(len(dataframe)),
            "column_count": int(len(dataframe.columns)),
            "numeric_features": schema["numeric_features"],
            "categorical_features": schema["categorical_features"],
            "datetime_columns": schema["datetime_columns"],
            "possible_target_columns": schema[
                "possible_target_columns"
            ],
            "excluded_columns": schema["excluded_columns"],
            "validation": validation,
            "standard_validation": standard_validation,
            "configured_validation": configured_validation,
            "validation_configuration": configuration_metadata,
            "validation_mode": (
                validation_mode
                if configuration is not None
                else None
            ),
            "schema": schema,
            "imported_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        # --------------------------------------------------
        # 13. Copy, register and save profile
        # --------------------------------------------------

        try:

            # Copy source dataset.
            shutil.copy2(source_path, destination_path)

            # Copy and verify configuration if supplied.
            if configuration_details is not None:

                configuration_destination.parent.mkdir(
                    parents=True,
                    exist_ok=False
                )

                shutil.copy2(
                    configuration_details["source_path"],
                    configuration_destination
                )

                copied_configuration_hash = (
                    self.calculate_file_hash(
                        configuration_destination
                    )
                )

                if (
                    copied_configuration_hash
                    != configuration_details["sha256"]
                ):
                    raise RuntimeError(
                        "Stored validation configuration hash "
                        "does not match the source configuration."
                    )

            # Register dataset with custom parameters.
            record = self.registry.register_dataset(
                name=dataset_name,
                file_path=str(destination_path),
                dataset_type=dataset_type,
                task_type=task_type,
                target_column=effective_target_column,
                description=description,
                source=source,
                metadata=dataset_metadata,
                **combined_parameters
            )

            registered_dataset_id = record["dataset_id"]

            # Save profile using generated dataset ID.
            profile_path = (
                self.reports_root
                / f"{registered_dataset_id}_profile.json"
            )

            save_profile(profile, profile_path)

            # Update registry with profile location.
            updated_metadata = {
                **record["metadata"],
                "profile_report": str(profile_path)
            }

            record = self.registry.update_dataset(
                registered_dataset_id,
                {
                    "metadata": updated_metadata,
                    "status": "validated"
                }
            )

            if record is None:
                raise RuntimeError(
                    "Dataset was registered, but registry "
                    "metadata update returned no record."
                )

        except Exception as original_error:

            try:
                self._rollback_registration(
                    dataset_id=registered_dataset_id,
                    destination_path=destination_path,
                    profile_path=profile_path,
                    configuration_path=configuration_destination
                )

            except Exception as rollback_error:

                # Preserve stored files if rollback fails.
                # This is safer than leaving a registry entry
                # pointing to deleted files.
                message = (
                    "Dataset import failed and rollback also failed. "
                    "Stored files were preserved to protect registry "
                    "consistency. "
                    f"Original error: {original_error}. "
                    f"Rollback error: {rollback_error}."
                )

                if hasattr(original_error, "add_note"):
                    original_error.add_note(message)

            raise

        # --------------------------------------------------
        # 14. Return successful import result
        # --------------------------------------------------

        return {
            "success": True,
            "duplicate": False,
            "dataset": record,
            "validation": validation,
            "standard_validation": standard_validation,
            "configured_validation": configured_validation,
            "validation_configuration": configuration_metadata,
            "configuration_file": (
                str(configuration_destination)
                if configuration_destination is not None
                else None
            ),
            "schema": schema,
            "profile": profile,
            "stored_file": str(destination_path),
            "profile_report": str(profile_path)
        }

    def get_dataset(self, dataset_id):
        return self.registry.get_dataset(dataset_id)

    def list_datasets(
        self,
        dataset_type=None,
        task_type=None,
        status=None
    ):
        return self.registry.list_datasets(
            dataset_type=dataset_type,
            task_type=task_type,
            status=status
        )

    def get_dataset_dataframe(self, dataset_id):
        record = self.get_dataset(dataset_id)

        if record is None:
            raise ValueError(
                f"Unknown dataset ID: {dataset_id}"
            )

        file_path = Path(record["file_path"])

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset file missing: {file_path}"
            )

        return load_dataset(file_path)

    def get_dataset_schema(self, dataset_id):
        record = self.get_dataset(dataset_id)

        if record is None:
            raise ValueError(
                f"Unknown dataset ID: {dataset_id}"
            )

        return record.get("metadata", {}).get("schema", {})

    def get_custom_parameters(self, dataset_id):
        record = self.get_dataset(dataset_id)

        if record is None:
            raise ValueError(
                f"Unknown dataset ID: {dataset_id}"
            )

        return record.get("custom_parameters", {})

    def get_validation_configuration(self, dataset_id):
        """
        Return stored validation configuration metadata.

        Returns None when the dataset was imported without
        a validation configuration.
        """

        record = self.get_dataset(dataset_id)

        if record is None:
            raise ValueError(
                f"Unknown dataset ID: {dataset_id}"
            )

        return (
            record.get("metadata", {}).get(
                "validation_configuration"
            )
        )

    def remove_dataset(self, dataset_id, delete_file=False):
        """
        Remove a dataset registry record.

        Dataset, profile and stored configuration files are
        deleted only when delete_file=True.
        """

        record = self.get_dataset(dataset_id)

        if record is None:
            return False

        # Remove registry record first.
        removed = self.registry.remove_dataset(dataset_id)

        if removed and delete_file:

            file_path = Path(record["file_path"])

            if file_path.exists():
                file_path.unlink()

            metadata = record.get("metadata", {})

            profile_path = metadata.get("profile_report")

            if profile_path:
                profile_file = Path(profile_path)

                if profile_file.exists():
                    profile_file.unlink()

            configuration_metadata = metadata.get(
                "validation_configuration"
            )

            if isinstance(configuration_metadata, dict):

                stored_path = configuration_metadata.get(
                    "stored_path"
                )

                if stored_path:
                    configuration_file = Path(stored_path)

                    if configuration_file.exists():
                        configuration_file.unlink()

                    try:
                        configuration_file.parent.rmdir()
                    except OSError:
                        pass

        return removed

    def export_registry(self, output_path):
        records = self.registry.list_datasets()

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                records,
                file,
                indent=4,
                ensure_ascii=False
            )

        return str(path)
