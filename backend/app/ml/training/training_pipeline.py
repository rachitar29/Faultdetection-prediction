
from pathlib import Path
import re
import uuid

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve
)

from app.ml.datasets.training_dataset_loader import (
    load_training_dataset
)
from app.ml.data.dynamic_preprocessor import DynamicDatasetPreprocessor
from app.ml.training.model_selector import select_models
from app.ml.algorithms.anomaly_detection import get_anomaly_scores
from app.ml.algorithms.model_registry import (
    REGISTRY_DIR,
    save_model_bundle
)


# ==========================================
# MODEL BUNDLE
# ==========================================

class DatasetModelBundle:
    """Prediction wrapper accepting raw DataFrames."""

    def __init__(self, input_preprocessor, estimator):
        self.input_preprocessor = input_preprocessor
        self.estimator = estimator

    def _prepare(self, X):
        return self.input_preprocessor._prepare_input(X)

    def predict(self, X):
        return self.estimator.predict(self._prepare(X))

    def predict_proba(self, X):
        return self.estimator.predict_proba(self._prepare(X))

    def decision_function(self, X):
        return self.estimator.decision_function(self._prepare(X))


# ==========================================
# GENERAL HELPERS
# ==========================================

def _safe_name(value):
    name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        str(value).strip().lower()
    ).strip("_")

    if not name:
        raise ValueError("Name cannot be empty.")

    return name


def _get_target(config):
    target = config.get("target")

    if isinstance(target, dict):
        return target.get("column")

    if isinstance(target, str):
        return target

    return config.get("target_column")


def _create_run_identity(dataset_sha256, config_sha256):
    """
    Create a unique identity for this dataset/configuration run.

    Hash prefixes make the source identity visible in artifact names.
    The random suffix prevents collisions between separate runs using
    the same dataset and configuration.
    """

    if not dataset_sha256 or not config_sha256:
        raise ValueError(
            "Dataset and configuration SHA-256 hashes are required."
        )

    return (
        f"d{dataset_sha256[:12]}_"
        f"c{config_sha256[:12]}_"
        f"r{uuid.uuid4().hex[:10]}"
    )


# ==========================================
# DATA SPLITTING
# ==========================================

def _split_dataset(
    df,
    target_column,
    test_size=0.20,
    validation_size=0.20,
    random_state=42
):
    """Create stratified train/validation/test splits."""

    if not target_column or target_column not in df.columns:
        raise ValueError(
            f"Valid target column required: {target_column}"
        )

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError(
            "validation_size must be between 0 and 1."
        )

    if test_size + validation_size >= 1:
        raise ValueError(
            "Test and validation proportions must total less than 1."
        )

    y = df[target_column]

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    if y.nunique() < 2:
        raise ValueError("Target must contain at least two classes.")

    X = df.drop(columns=[target_column])

    stratify_first = (
        y if y.value_counts().min() >= 3 else None
    )

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_first
    )

    validation_fraction = validation_size / (1 - test_size)

    stratify_second = (
        y_train_val
        if y_train_val.value_counts().min() >= 2
        else None
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_fraction,
        random_state=random_state,
        stratify=stratify_second
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ==========================================
# CLASSIFICATION HELPERS
# ==========================================

def _get_positive_probability(model, X):
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Model does not contain positive class 1."
        )

    positive_index = classes.index(1)

    return probabilities[:, positive_index]


def _select_threshold(y_true, scores):
    """Select an F1-optimal threshold using validation data only."""

    y_array = np.asarray(y_true)

    if len(np.unique(y_array)) < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(
        y_array,
        scores,
        pos_label=1
    )

    if len(thresholds) == 0:
        return 0.5

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))

    return float(thresholds[best_index])


def _calculate_metrics(y_true, predictions, scores):
    """Calculate classification evaluation metrics."""

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        )
    }

    if len(np.unique(y_true)) == 2 and scores is not None:
        metrics["roc_auc"] = float(
            roc_auc_score(y_true, scores)
        )
    else:
        metrics["roc_auc"] = None

    return metrics


def _classification_metrics(model, X, y, threshold):
    probabilities = _get_positive_probability(model, X)
    predictions = (probabilities >= threshold).astype(int)

    return _calculate_metrics(
        y,
        predictions,
        probabilities
    )


def _anomaly_metrics(model, X, y, threshold):
    scores = get_anomaly_scores(model, X)
    predictions = (scores >= threshold).astype(int)

    return _calculate_metrics(
        y,
        predictions,
        scores
    )


# ==========================================
# TRAIN DATASET
# ==========================================

def train_dataset(
    dataset_path=None,
    config_path=None,
    dataset_name="dataset",
    test_size=0.20,
    random_state=42,
    tasks=("classification", "anomaly_detection"),
    save_models=True,
    validation_size=0.20,
    dataset_id=None,
    artifact_root=None
):
    """
    Train and evaluate models using verified dataset loading
    and train/validation/test separation.

    Dataset input:
        Either direct dataset_path + config_path, or a registered
        dataset_id. Do not mix the two input methods.

    Training data:
        Used for fitting preprocessing and models.

    Validation data:
        Used for threshold optimization.

    Testing data:
        Used only for final evaluation.

    Anomaly models do not use target labels during fitting.

    Every saved model receives a unique run-specific registry name.
    Model registration uses overwrite=False.
    """

    # --------------------------------------
    # Validate task selection
    # --------------------------------------

    if isinstance(tasks, str):
        raise TypeError(
            "tasks must be a tuple, list, or set of task names."
        )

    if not isinstance(tasks, (tuple, list, set)):
        raise TypeError(
            "tasks must be a tuple, list, or set."
        )

    tasks = tuple(tasks)

    supported_tasks = {
        "classification",
        "anomaly_detection"
    }

    unsupported_tasks = set(tasks) - supported_tasks

    if unsupported_tasks:
        raise ValueError(
            f"Unsupported tasks: {sorted(unsupported_tasks)}"
        )

    if not tasks:
        raise ValueError("At least one training task is required.")

    # --------------------------------------
    # Load and verify dataset
    # --------------------------------------

    if dataset_id is not None:

        if dataset_path is not None:
            raise ValueError(
                "Do not provide dataset_path with dataset_id."
            )

        loaded = load_training_dataset(
            dataset_id=dataset_id,
            artifact_root=artifact_root,
            expected_config_path=config_path
        )

    else:

        if dataset_path is None or config_path is None:
            raise ValueError(
                "Provide both dataset_path and config_path, "
                "or provide a registered dataset_id."
            )

        loaded = load_training_dataset(
            dataset_path=dataset_path,
            config_path=config_path
        )

    df = loaded["dataframe"]
    config = loaded["config"]
    target_column = loaded["target_column"]

    verified_dataset_path = Path(loaded["dataset_path"])
    verified_config_path = Path(loaded["config_path"])

    dataset_sha256 = loaded["dataset_sha256"]
    config_sha256 = loaded["config_sha256"]

    if df.empty:
        raise ValueError("Dataset is empty.")

    if not target_column:
        raise ValueError(
            "Verified dataset loader did not return a target column."
        )

    configured_target = _get_target(config)

    if configured_target != target_column:
        raise ValueError(
            "Loaded target column does not match the configuration."
        )

    # --------------------------------------
    # Create unique run identity
    # --------------------------------------

    dataset_slug = _safe_name(dataset_name)

    run_identity = _create_run_identity(
        dataset_sha256,
        config_sha256
    )

    # --------------------------------------
    # Initialize dynamic preprocessing
    # --------------------------------------

    processor = DynamicDatasetPreprocessor(
        verified_config_path
    )

    if processor.target_column != target_column:
        raise ValueError(
            "Preprocessor target column does not match "
            "the verified dataset target."
        )

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = _split_dataset(
        df,
        target_column,
        test_size=test_size,
        validation_size=validation_size,
        random_state=random_state
    )

    # Fit preprocessing only on training data.
    processor.fit(
        pd.concat([X_train, y_train], axis=1)
    )

    raw_X_train = processor._prepare_input(X_train)
    raw_X_val = processor._prepare_input(X_val)
    raw_X_test = processor._prepare_input(X_test)

    training_fraction = 1 - test_size - validation_size

    results = {
        "dataset_name": dataset_name,
        "dataset_id": loaded.get("dataset_id"),
        "dataset_type": loaded.get("dataset_type"),
        "dataset_path": str(verified_dataset_path),
        "config_path": str(verified_config_path),
        "target_column": target_column,
        "dataset_sha256": dataset_sha256,
        "config_sha256": config_sha256,
        "run_identity": run_identity,
        "rows": int(len(df)),
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "testing_rows": int(len(X_test)),
        "split": {
            "training": training_fraction,
            "validation": validation_size,
            "testing": test_size
        },
        "feature_columns": list(processor.feature_columns),
        "numeric_features": list(processor.numeric_columns),
        "categorical_features": list(processor.categorical_columns),
        "validation_reports": loaded.get("validation_reports"),
        "validation_warnings": loaded.get("warnings", []),
        "models": {},
        "errors": {},
        "saved_artifacts": []
    }

    # ======================================
    # CLASSIFICATION
    # ======================================

    if "classification" in tasks:

        if not set(y_train.unique()).issubset({0, 1}):
            results["errors"]["classification"] = (
                "Only binary labels 0 and 1 are supported."
            )

        elif y_train.nunique() < 2:
            results["errors"]["classification"] = (
                "Training split contains fewer than two classes."
            )

        else:
            try:
                classification_models = select_models(
                    task="classification",
                    preprocessor=processor.preprocessor,
                    y_train=y_train
                )

                for model_name, estimator in classification_models.items():

                    try:
                        print(
                            f"\nTraining {model_name} for {dataset_name}"
                        )

                        estimator.fit(raw_X_train, y_train)

                        # Threshold selection uses validation data only.
                        val_scores = _get_positive_probability(
                            estimator,
                            raw_X_val
                        )

                        threshold = _select_threshold(
                            y_val,
                            val_scores
                        )

                        # Final evaluation on untouched test data.
                        metrics = _classification_metrics(
                            estimator,
                            raw_X_test,
                            y_test,
                            threshold
                        )

                        default_metrics = _classification_metrics(
                            estimator,
                            raw_X_test,
                            y_test,
                            0.5
                        )

                        bundle = DatasetModelBundle(
                            processor,
                            estimator
                        )

                        registry_name = (
                            f"{dataset_slug}_"
                            f"{run_identity}_"
                            f"60_20_20_"
                            f"{_safe_name(model_name)}"
                        )

                        if save_models:
                            saved = save_model_bundle(
                                model_name=registry_name,
                                model=bundle,
                                threshold=threshold,
                                model_type="classification",
                                feature_names=processor.feature_columns,
                                metrics=metrics,
                                description=(
                                    f"{model_name} trained for "
                                    f"{dataset_name} using "
                                    f"60/20/20 split. "
                                    f"Dataset SHA-256: {dataset_sha256}. "
                                    f"Config SHA-256: {config_sha256}."
                                ),
                                overwrite=False
                            )

                            results["saved_artifacts"].append({
                                "type": "model",
                                "model_name": registry_name,
                                "model_path": str(saved["model_path"]),
                                "metadata_path": str(
                                    saved["metadata_path"]
                                )
                            })

                        results["models"][registry_name] = {
                            "algorithm": model_name,
                            "task": "classification",
                            "threshold": threshold,
                            "metrics": metrics,
                            "default_threshold_metrics": default_metrics,
                            "saved": save_models
                        }

                    except Exception as exc:
                        results["errors"][
                            f"classification_{model_name}"
                        ] = str(exc)

            except Exception as exc:
                results["errors"]["classification"] = str(exc)

    # ======================================
    # ANOMALY DETECTION
    # ======================================

    if "anomaly_detection" in tasks:

        try:
            anomaly_models = select_models(
                task="anomaly_detection",
                preprocessor=processor.preprocessor
            )

            for model_name, estimator in anomaly_models.items():

                try:
                    print(
                        f"\nTraining {model_name} for {dataset_name}"
                    )

                    # Labels are NOT used during model fitting.
                    estimator.fit(raw_X_train)

                    # Calibrate anomaly threshold using validation labels.
                    val_scores = get_anomaly_scores(
                        estimator,
                        raw_X_val
                    )

                    threshold = _select_threshold(
                        y_val,
                        val_scores
                    )

                    metrics = _anomaly_metrics(
                        estimator,
                        raw_X_test,
                        y_test,
                        threshold
                    )

                    bundle = DatasetModelBundle(
                        processor,
                        estimator
                    )

                    registry_name = (
                        f"{dataset_slug}_"
                        f"{run_identity}_"
                        f"60_20_20_"
                        f"{_safe_name(model_name)}"
                    )

                    if save_models:
                        saved = save_model_bundle(
                            model_name=registry_name,
                            model=bundle,
                            threshold=threshold,
                            model_type="anomaly_detection",
                            feature_names=processor.feature_columns,
                            metrics=metrics,
                            description=(
                                f"{model_name} trained for "
                                f"{dataset_name} using "
                                f"60/20/20 split. "
                                "Labels were not used during fitting. "
                                f"Dataset SHA-256: {dataset_sha256}. "
                                f"Config SHA-256: {config_sha256}."
                            ),
                            overwrite=False
                        )

                        results["saved_artifacts"].append({
                            "type": "model",
                            "model_name": registry_name,
                            "model_path": str(saved["model_path"]),
                            "metadata_path": str(
                                saved["metadata_path"]
                            )
                        })

                    results["models"][registry_name] = {
                        "algorithm": model_name,
                        "task": "anomaly_detection",
                        "threshold": threshold,
                        "metrics": metrics,
                        "saved": save_models
                    }

                except Exception as exc:
                    results["errors"][
                        f"anomaly_{model_name}"
                    ] = str(exc)

        except Exception as exc:
            results["errors"]["anomaly_detection"] = str(exc)

    # ======================================
    # SAVE SEPARATE PREPROCESSOR ARTIFACT
    # ======================================

    if save_models:

        REGISTRY_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        preprocessor_path = (
            REGISTRY_DIR
            / (
                f"{dataset_slug}_"
                f"{run_identity}_"
                "preprocessor_60_20_20.joblib"
            )
        )

        # Refuse to overwrite an existing preprocessor artifact.
        if preprocessor_path.exists():
            results["errors"]["preprocessor"] = (
                "Preprocessor artifact already exists. "
                f"Refusing to overwrite: {preprocessor_path}"
            )
        else:
            try:
                processor.save(preprocessor_path)

                if not preprocessor_path.exists():
                    raise FileNotFoundError(
                        "Preprocessor save completed without "
                        "creating the expected artifact."
                    )

                results["preprocessor_path"] = str(
                    preprocessor_path
                )

                results["saved_artifacts"].append({
                    "type": "preprocessor",
                    "path": str(preprocessor_path)
                })

            except Exception as exc:
                results["errors"]["preprocessor"] = str(exc)

    # ======================================
    # FINAL SUMMARY
    # ======================================

    results["successful_models"] = len(results["models"])
    results["failed_components"] = len(results["errors"])

    return results
