
"""
Generic External Multi-Dataset Verification and Evaluation.

Features:
- Inspects CSV, TXT, XLSX and XLS datasets.
- Checks AI4I and NASA C-MAPSS feature-name compatibility.
- Detects common labelled classification targets.
- Skips known synthetic/generated datasets by default.
- Excludes targets, synthetic columns, identifiers and failure-mode
  columns from model inputs.
- Independently evaluates Random Forest, Extra Trees and optional XGBoost.
- Reports TP, TN, FP, FN and binary classification metrics.
- Writes timestamped JSON and prediction CSV reports.
- Never loads, modifies, retrains or registers existing project models.

Important:
Evaluation measures agreement with supplied dataset labels.
It does not independently establish real-world ground truth.

RUL regression targets are identified but not evaluated by this
classification-only script.
"""

import hashlib
import json
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = BASE_DIR / "ml_data" / "external_datasets"
REPORT_DIR = BASE_DIR / "ml_artifacts" / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.25

# Synthetic/generated targets are not evaluated by default.
ALLOW_SYNTHETIC_LABEL_EVALUATION = False

# Known AI4I feature names.
AI4I_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type",
]

# Standard NASA C-MAPSS feature names.
NASA_FEATURES = (
    [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

NASA_COLUMNS = ["unit", "cycle"] + NASA_FEATURES

# Common classification targets.
KNOWN_CLASSIFICATION_TARGETS = {
    "machine failure",
    "machine_failure",
    "machinefailure",
    "failure",
    "machine_fault",
    "machine fault",
    "fault",
    "fault_detected",
    "fault detected",
    "failure_detected",
    "failure detected",
    "is_failure",
    "is_fault",
    "target",
    "label",
    "class",
    "status",
}

# Regression target names are identified but not classified as
# categorical classification targets.
KNOWN_REGRESSION_TARGETS = {
    "rul",
    "remaining useful life",
    "remaining_useful_life",
    "remainingusefullife",
}

# General identifier and metadata columns.
IDENTIFIER_TOKENS = {
    "id",
    "udi",
    "record_id",
    "row_id",
    "equipment_id",
    "machine_id",
    "engine_id",
    "unit_id",
    "product_id",
    "serial_number",
    "serial_no",
    "timestamp",
    "datetime",
    "date",
    "time",
}

# AI4I failure-mode columns and their common equivalents.
FAILURE_MODE_COLUMNS = {
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf",
    "tool_wear_failure",
    "heat_dissipation_failure",
    "power_failure",
    "overstrain_failure",
    "random_failure",
}

# Explicitly known generated dataset filename stems.
GENERATED_FILE_STEMS = {
    "bae_clean",
    "alternative_sensor_clean",
    "alternative_sensor_dirty",
    "sensor_validity_clean",
    "sensor_validity_test",
    "sensor_validity_issues",
}

# Names suggesting synthetic/generated data.
GENERATED_NAME_TOKENS = {
    "synthetic",
    "generated",
    "simulated",
    "artificial",
    "augmented",
    "injected",
    "fabricated",
}

# Positive-class labels used for failure/fault detection.
POSITIVE_LABELS = {
    "1",
    "true",
    "yes",
    "y",
    "failure",
    "failed",
    "fault",
    "faulty",
    "defect",
    "defective",
    "abnormal",
    "anomaly",
    "positive",
}

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalise_name(value):
    """Normalise names for reliable comparison."""
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def safe_filename(value):
    """Generate a filesystem-safe filename."""
    value = normalise_name(value)
    return value[:100] or "dataset"


def sha256_file(path):
    """Calculate the SHA-256 checksum of a dataset."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file_handle:
        for chunk in iter(
            lambda: file_handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset(path):
    """Load supported external dataset formats."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path)

    elif suffix == ".txt":
        try:
            df = pd.read_csv(
                path,
                sep=None,
                engine="python",
            )
        except Exception:
            df = pd.read_csv(
                path,
                sep=r"\s+",
                header=None,
                engine="python",
            )

    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)

    else:
        raise ValueError(
            f"Unsupported dataset format: {suffix}"
        )

    # Standard NASA C-MAPSS files have 26 whitespace-separated
    # columns and no header.
    if (
        len(df.columns) == 26
        and all(
            isinstance(column, (int, np.integer))
            for column in df.columns
        )
    ):
        df.columns = NASA_COLUMNS

    return df


# ============================================================
# DATA QUALITY
# ============================================================

def check_numeric_quality(df):
    """Count numeric columns and non-finite numeric values."""
    numeric_columns = df.select_dtypes(include="number")

    if numeric_columns.empty:
        return 0, 0

    values = numeric_columns.to_numpy(dtype=float)

    non_finite = int(
        (~np.isfinite(values)).sum()
    )

    return len(numeric_columns.columns), non_finite


# ============================================================
# SCHEMA COMPATIBILITY
# ============================================================

def inspect_schema(df):
    """
    Compare feature names only.

    A schema match does not establish that an existing model
    can safely make predictions on this dataset.
    """
    columns = {
        str(column).strip()
        for column in df.columns
    }

    ai4i_missing = [
        feature
        for feature in AI4I_FEATURES
        if feature not in columns
    ]

    nasa_missing = [
        feature
        for feature in NASA_FEATURES
        if feature not in columns
    ]

    compatible_models = []

    if not ai4i_missing:
        compatible_models.append(
            "AI4I feature schema"
        )

    if not nasa_missing:
        compatible_models.append(
            "NASA C-MAPSS feature schema"
        )

    return {
        "ai4i_missing_features": ai4i_missing,
        "nasa_missing_features": nasa_missing,
        "compatible_models": compatible_models,
    }


# ============================================================
# TARGET DISCOVERY
# ============================================================

def discover_target_columns(df):
    """Find recognised classification and regression targets."""
    classification_targets = []
    regression_targets = []

    for column in df.columns:
        original_name = str(column).strip().lower()
        name = normalise_name(column)

        if (
            original_name in KNOWN_CLASSIFICATION_TARGETS
            or name in {
                normalise_name(item)
                for item in KNOWN_CLASSIFICATION_TARGETS
            }
        ):
            classification_targets.append(column)

        elif (
            original_name in KNOWN_REGRESSION_TARGETS
            or name in {
                normalise_name(item)
                for item in KNOWN_REGRESSION_TARGETS
            }
        ):
            regression_targets.append(column)

        elif (
            name.endswith("_target")
            or name.endswith("_label")
            or name.startswith("target_")
            or name.startswith("label_")
        ):
            classification_targets.append(column)

    return {
        "classification": classification_targets,
        "regression": regression_targets,
    }


def is_target_column(column_name):
    """Identify target or label columns."""
    name = normalise_name(column_name)

    known_targets = {
        normalise_name(item)
        for item in (
            KNOWN_CLASSIFICATION_TARGETS
            | KNOWN_REGRESSION_TARGETS
        )
    }

    return (
        name in known_targets
        or name.endswith("_target")
        or name.endswith("_label")
        or name.startswith("target_")
        or name.startswith("label_")
    )


# ============================================================
# SYNTHETIC DATA DETECTION
# ============================================================

def is_synthetic_column(column_name):
    """Detect columns with generated/synthetic naming."""
    name = normalise_name(column_name)

    return any(
        token in name
        for token in GENERATED_NAME_TOKENS
    )


def classify_provenance(path, df):
    """
    Conservatively identify known generated datasets.

    Unknown provenance remains unverified. It is not described
    as real-world or independently verified ground truth.
    """
    stem = normalise_name(Path(path).stem)

    generated_stems = {
        normalise_name(item)
        for item in GENERATED_FILE_STEMS
    }

    generated_stem = any(
        stem == known
        or stem.startswith(known + "_")
        for known in generated_stems
    )

    generated_filename = any(
        token in stem
        for token in GENERATED_NAME_TOKENS
    )

    synthetic_columns = [
        str(column)
        for column in df.columns
        if is_synthetic_column(column)
    ]

    synthetic = bool(
        generated_stem
        or generated_filename
        or synthetic_columns
    )

    if synthetic:
        return {
            "classification": "synthetic_or_generated",
            "eligible_for_evaluation": (
                ALLOW_SYNTHETIC_LABEL_EVALUATION
            ),
            "synthetic_columns": synthetic_columns,
            "reason": (
                "Generated filename or synthetic column marker "
                "was detected."
            ),
        }

    return {
        "classification": "unknown_unverified",
        "eligible_for_evaluation": True,
        "synthetic_columns": [],
        "reason": (
            "No explicit synthetic marker was detected. "
            "The real-world validity of labels is unverified."
        ),
    }


# ============================================================
# FEATURE EXCLUSION
# ============================================================

def is_identifier_column(column_name):
    """Detect identifiers and metadata columns."""
    name = normalise_name(column_name)

    if name in IDENTIFIER_TOKENS:
        return True

    return any(
        name.endswith("_" + token)
        for token in IDENTIFIER_TOKENS
    )


def get_excluded_columns(df, selected_target):
    """Return excluded columns with explicit reasons."""
    excluded = {}

    for column in df.columns:
        name = normalise_name(column)

        if column == selected_target:
            excluded[column] = "selected_target"

        elif is_target_column(column):
            excluded[column] = "other_target_or_label"

        elif is_synthetic_column(column):
            excluded[column] = "synthetic_or_generated"

        elif is_identifier_column(column):
            excluded[column] = "identifier_or_metadata"

        elif name in FAILURE_MODE_COLUMNS:
            excluded[column] = "failure_mode_label"

    return excluded


def prepare_features(df, target_column):
    """Build model features without target leakage."""
    excluded = get_excluded_columns(
        df,
        target_column,
    )

    candidate_columns = [
        column
        for column in df.columns
        if column not in excluded
    ]

    X = df[candidate_columns].copy()

    # Replace infinite numeric values.
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns

    if len(numeric_columns):
        X[numeric_columns] = X[numeric_columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    # Remove columns that contain no usable values.
    X = X.dropna(
        axis=1,
        how="all",
    )

    return X, {
        str(column): reason
        for column, reason in excluded.items()
    }


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(X):
    """Build preprocessing independently for each model."""
    numeric_features = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_features = [
        column
        for column in X.columns
        if column not in numeric_features
    ]

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_features,
        ))

    if categorical_features:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_features,
        ))

    if not transformers:
        raise ValueError(
            "No usable input features remain."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def build_models(number_of_classes):
    """Create independent evaluation models."""
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier

        if number_of_classes == 2:
            models["XGBoost"] = XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            )
        else:
            models["XGBoost"] = XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob",
                num_class=number_of_classes,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            )

    except ImportError:
        print(
            "XGBoost is not installed. "
            "Continuing with Random Forest and Extra Trees."
        )

    except Exception as exc:
        print(
            f"XGBoost could not be initialised: {exc}"
        )

    return models


# ============================================================
# POSITIVE CLASS DETECTION
# ============================================================

def determine_positive_class(original_classes, class_counts):
    """
    Identify the positive/failure class from original labels.

    If labels do not clearly identify a positive class, use the
    minority class and explicitly report that this is a heuristic.
    """
    normalised_classes = {
        str(label): normalise_name(label)
        for label in original_classes
    }

    for original_label, normalised in normalised_classes.items():
        if normalised in POSITIVE_LABELS:
            return original_label, "label_semantics"

    # Numeric targets commonly use 0 = normal and 1 = failure.
    for original_label, normalised in normalised_classes.items():
        if normalised == "1":
            return original_label, "numeric_positive_label"

    # Fall back to the minority class. This is not guaranteed
    # to represent failure, so the report records the heuristic.
    minority_label = class_counts.idxmin()

    return str(minority_label), "minority_class_heuristic"


# ============================================================
# METRIC HELPERS
# ============================================================

def safe_metric(function, *args, **kwargs):
    """Calculate a metric without crashing the whole evaluation."""
    try:
        value = function(*args, **kwargs)

        if value is None or not np.isfinite(value):
            return None

        return float(value)

    except Exception:
        return None


def calculate_binary_metrics(
    y_true,
    y_pred,
    probabilities,
    positive_code,
    negative_code,
):
    """
    Calculate binary metrics using explicit class ordering.

    Matrix order:
        [[TN, FP],
         [FN, TP]]
    """
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[negative_code, positive_code],
    )

    tn, fp, fn, tp = matrix.ravel()

    precision = safe_metric(
        precision_score,
        y_true,
        y_pred,
        pos_label=positive_code,
        zero_division=0,
    )

    recall = safe_metric(
        recall_score,
        y_true,
        y_pred,
        pos_label=positive_code,
        zero_division=0,
    )

    f1 = safe_metric(
        f1_score,
        y_true,
        y_pred,
        pos_label=positive_code,
        zero_division=0,
    )

    f2 = safe_metric(
        fbeta_score,
        y_true,
        y_pred,
        beta=2,
        pos_label=positive_code,
        zero_division=0,
    )

    specificity = (
        float(tn / (tn + fp))
        if (tn + fp) > 0
        else None
    )

    false_positive_rate = (
        float(fp / (fp + tn))
        if (fp + tn) > 0
        else None
    )

    false_negative_rate = (
        float(fn / (fn + tp))
        if (fn + tp) > 0
        else None
    )

    y_binary = (
        np.asarray(y_true) == positive_code
    ).astype(int)

    positive_probability = None

    if probabilities is not None:
        positive_probability = probabilities

    roc_auc = None
    pr_auc = None

    if positive_probability is not None:
        roc_auc = safe_metric(
            roc_auc_score,
            y_binary,
            positive_probability,
        )

        pr_auc = safe_metric(
            average_precision_score,
            y_binary,
            positive_probability,
        )

    return {
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_layout": [
            ["TN", "FP"],
            ["FN", "TP"],
        ],
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": safe_metric(
            accuracy_score,
            y_true,
            y_pred,
        ),
        "balanced_accuracy": safe_metric(
            balanced_accuracy_score,
            y_true,
            y_pred,
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "specificity": specificity,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    model_name,
    estimator,
    X_train,
    X_test,
    y_train,
    y_test,
    label_encoder,
    test_indices,
    positive_code,
):
    """Fit and evaluate one independent classifier."""
    pipeline = Pipeline([
        (
            "preprocessor",
            build_preprocessor(X_train),
        ),
        (
            "classifier",
            estimator,
        ),
    ])

    pipeline.fit(
        X_train,
        y_train,
    )

    predictions = pipeline.predict(X_test)

    probabilities = None

    if hasattr(pipeline, "predict_proba"):
        try:
            probabilities = pipeline.predict_proba(X_test)
        except Exception:
            probabilities = None

    class_codes = np.arange(
        len(label_encoder.classes_)
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=class_codes,
    )

    metrics = {
        "model": model_name,
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "precision_weighted": float(
            precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": [
            str(label)
            for label in label_encoder.classes_
        ],
    }

    # Binary-specific metrics.
    if len(label_encoder.classes_) == 2:
        negative_code = (
            1 - positive_code
        )

        positive_probability = None

        if probabilities is not None:
            classifier_classes = (
                pipeline.named_steps["classifier"].classes_
            )

            matching_indices = np.where(
                classifier_classes == positive_code
            )[0]

            if len(matching_indices):
                positive_probability = probabilities[
                    :,
                    int(matching_indices[0]),
                ]

        binary_results = calculate_binary_metrics(
            y_true=y_test,
            y_pred=predictions,
            probabilities=positive_probability,
            positive_code=positive_code,
            negative_code=negative_code,
        )

        metrics["binary_metrics"] = binary_results

    actual_labels = label_encoder.inverse_transform(
        np.asarray(y_test, dtype=int)
    )

    predicted_labels = label_encoder.inverse_transform(
        np.asarray(predictions, dtype=int)
    )

    prediction_data = pd.DataFrame({
        "source_row_index": test_indices,
        "actual": actual_labels,
        "predicted": predicted_labels,
        "correct": (
            np.asarray(actual_labels)
            == np.asarray(predicted_labels)
        ),
    })

    if probabilities is not None:
        classifier_classes = (
            pipeline.named_steps["classifier"].classes_
        )

        for probability_index, class_code in enumerate(
            classifier_classes
        ):
            original_class = label_encoder.inverse_transform(
                np.asarray([int(class_code)])
            )[0]

            prediction_data[
                f"probability_{safe_filename(original_class)}"
            ] = probabilities[:, probability_index]

    return metrics, prediction_data


# ============================================================
# TARGET EVALUATION
# ============================================================

def evaluate_target(
    df,
    dataset_path,
    target_column,
    provenance,
):
    """Evaluate one recognised classification target."""
    print("\n" + "-" * 70)
    print(f"TARGET: {target_column}")
    print("-" * 70)

    result = {
        "target": str(target_column),
        "status": "ERROR",
        "provenance": provenance,
    }

    # Synthetic datasets are skipped unless explicitly allowed.
    if not provenance["eligible_for_evaluation"]:
        result.update({
            "status": "SKIPPED_SYNTHETIC",
            "reason": (
                "Synthetic/generated dataset detected. "
                "Evaluation is disabled by default."
            ),
        })

        print("SKIPPED: Synthetic/generated dataset.")
        return result

    if is_synthetic_column(target_column):
        result.update({
            "status": "SKIPPED_SYNTHETIC_TARGET",
            "reason": (
                "Selected target column has a synthetic/generated name."
            ),
        })

        print("SKIPPED: Synthetic/generated target.")
        return result

    y_original = df[target_column]

    valid_target = y_original.notna()

    X, excluded_columns = prepare_features(
        df,
        target_column,
    )

    X = X.loc[valid_target]
    y_original = y_original.loc[valid_target]

    # Remove invalid numeric feature values.
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns

    if len(numeric_columns):
        X[numeric_columns] = X[numeric_columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    if X.empty:
        result["error"] = "No usable feature rows."
        return result

    if X.shape[1] == 0:
        result["error"] = "No usable feature columns."
        return result

    # Remove missing target values and retain original labels.
    y_original = y_original.astype(str)

    valid_string_target = (
        y_original.notna()
        & y_original.str.strip().ne("")
    )

    X = X.loc[valid_string_target]
    y_original = y_original.loc[valid_string_target]

    if len(X) < 4:
        result["error"] = (
            "Insufficient labelled rows for independent evaluation."
        )
        return result

    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(y_original)

    class_counts = y_original.value_counts()

    result.update({
        "usable_rows": int(len(X)),
        "feature_count": int(X.shape[1]),
        "features_used": [
            str(column)
            for column in X.columns
        ],
        "excluded_columns": excluded_columns,
        "class_distribution": {
            str(label): int(count)
            for label, count in class_counts.items()
        },
        "classes": [
            str(label)
            for label in label_encoder.classes_
        ],
    })

    if len(label_encoder.classes_) != 2:
        result.update({
            "status": "SKIPPED_NON_BINARY",
            "reason": (
                "This evaluation script calculates failure-specific "
                "metrics for binary classification targets only."
            ),
        })

        print(
            "SKIPPED: Target is not binary. "
            f"Classes found: {len(label_encoder.classes_)}"
        )

        return result

    if class_counts.min() < 2:
        result["error"] = (
            "At least one class has fewer than two records."
        )
        return result

    positive_label, positive_reason = determine_positive_class(
        label_encoder.classes_,
        class_counts,
    )

    positive_code = int(
        label_encoder.transform([positive_label])[0]
    )

    result["positive_class"] = str(positive_label)
    result["positive_class_detection"] = positive_reason
    result["negative_class"] = str(
        label_encoder.classes_[1 - positive_code]
    )

    # Retain original row indices for prediction traceability.
    row_indices = X.index.to_numpy()

    try:
        (
            X_train,
            X_test,
            y_train,
            y_test,
            train_indices,
            test_indices,
        ) = train_test_split(
            X,
            y,
            row_indices,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )

    except ValueError as exc:
        result["error"] = str(exc)
        return result

    print(f"Usable rows       : {len(X)}")
    print(f"Features          : {X.shape[1]}")
    print(f"Positive class    : {positive_label}")
    print(f"Training rows     : {len(X_train)}")
    print(f"Testing rows      : {len(X_test)}")

    model_results = []
    prediction_files = []

    for model_name, estimator in build_models(2).items():
        print(f"\nEvaluating {model_name}...")

        try:
            metrics, prediction_data = evaluate_model(
                model_name=model_name,
                estimator=estimator,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                label_encoder=label_encoder,
                test_indices=test_indices,
                positive_code=positive_code,
            )

            model_results.append(metrics)

            safe_dataset = safe_filename(
                dataset_path.stem
            )

            safe_target = safe_filename(
                target_column
            )

            safe_model = safe_filename(
                model_name
            )

            prediction_file = (
                REPORT_DIR
                / (
                    f"{safe_dataset}_{safe_target}_"
                    f"{safe_model}_{RUN_ID}_predictions.csv"
                )
            )

            prediction_data.to_csv(
                prediction_file,
                index=False,
            )

            prediction_files.append(
                str(prediction_file)
            )

            binary = metrics["binary_metrics"]

            print(
                f"Accuracy          : "
                f"{binary['accuracy']:.4f}"
            )
            print(
                f"Precision         : "
                f"{binary['precision']:.4f}"
            )
            print(
                f"Recall            : "
                f"{binary['recall']:.4f}"
            )
            print(
                f"F1                : "
                f"{binary['f1']:.4f}"
            )
            print(
                f"F2                : "
                f"{binary['f2']:.4f}"
            )
            print(
                f"TP                : {binary['TP']}"
            )
            print(
                f"TN                : {binary['TN']}"
            )
            print(
                f"FP                : {binary['FP']}"
            )
            print(
                f"FN                : {binary['FN']}"
            )

            print("Confusion matrix:")
            print(
                np.asarray(
                    binary["confusion_matrix"]
                )
            )

            print(
                f"ROC-AUC           : {binary['roc_auc']}"
            )
            print(
                f"PR-AUC            : {binary['pr_auc']}"
            )

        except Exception as exc:
            print(
                f"MODEL ERROR: {model_name}: {exc}"
            )

    if not model_results:
        result["error"] = (
            "All model evaluations failed."
        )
        return result

    model_results.sort(
        key=lambda item: (
            item.get("binary_metrics", {}).get("f1")
            if item.get("binary_metrics", {}).get("f1") is not None
            else -1
        ),
        reverse=True,
    )

    best_model = model_results[0]

    result.update({
        "status": "EVALUATED",
        "split": {
            "method": "Stratified train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "training_rows": int(len(X_train)),
            "testing_rows": int(len(X_test)),
        },
        "models": model_results,
        "best_model_by_f1": best_model["model"],
        "prediction_files": prediction_files,
        "evaluation_warning": (
            "Metrics measure agreement with the supplied labels. "
            "Unknown provenance is not proof of real-world ground truth. "
            "Independent validation is required before production use."
        ),
    })

    print("\nBEST MODEL BY F1:")
    print(f"Model    : {best_model['model']}")
    print(
        f"Accuracy : "
        f"{best_model['binary_metrics']['accuracy']:.4f}"
    )
    print(
        f"F1       : "
        f"{best_model['binary_metrics']['f1']:.4f}"
    )

    return result


# ============================================================
# DATASET VERIFICATION
# ============================================================

def verify_dataset(path):
    """Inspect one external dataset and evaluate eligible targets."""
    print("\n" + "=" * 70)
    print(f"DATASET: {path.name}")
    print("=" * 70)

    result = {
        "file": path.name,
        "status": "ERROR",
    }

    try:
        df = load_dataset(path)

        if df.empty:
            raise ValueError(
                "Dataset is empty."
            )

        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        if df.columns.duplicated().any():
            raise ValueError(
                "Duplicate column names found."
            )

        missing_values = int(
            df.isna().sum().sum()
        )

        duplicate_rows = int(
            df.duplicated().sum()
        )

        numeric_count, non_finite = (
            check_numeric_quality(df)
        )

        schema = inspect_schema(df)
        targets = discover_target_columns(df)
        provenance = classify_provenance(path, df)

        result.update({
            "file": path.name,
            "path": str(path),
            "sha256": sha256_file(path),
            "rows": int(len(df)),
            "column_count": int(len(df.columns)),
            "columns": [
                str(column)
                for column in df.columns
            ],
            "missing_values": missing_values,
            "duplicate_rows": duplicate_rows,
            "numeric_columns": numeric_count,
            "non_finite_values": non_finite,
            "compatible_models": schema["compatible_models"],
            "ai4i_missing_features": (
                schema["ai4i_missing_features"]
            ),
            "nasa_missing_features": (
                schema["nasa_missing_features"]
            ),
            "schema_match": bool(
                schema["compatible_models"]
            ),
            "classification_targets": [
                str(target)
                for target in targets["classification"]
            ],
            "regression_targets_detected": [
                str(target)
                for target in targets["regression"]
            ],
            "provenance": provenance,
            "status": "INSPECTED",
        })

        print(f"Rows                 : {len(df)}")
        print(f"Columns              : {len(df.columns)}")
        print(f"Missing values       : {missing_values}")
        print(f"Duplicate rows       : {duplicate_rows}")
        print(f"Numeric columns      : {numeric_count}")
        print(f"Non-finite values    : {non_finite}")

        print("\nPROVENANCE:")
        print(
            f"  Classification: "
            f"{provenance['classification']}"
        )
        print(
            f"  Evaluation allowed: "
            f"{provenance['eligible_for_evaluation']}"
        )

        print("\nSCHEMA COMPATIBILITY:")

        if schema["compatible_models"]:
            for model in schema["compatible_models"]:
                print(f"  [MATCH] {model}")
        else:
            print(
                "  No recognised feature schema matched."
            )

        print("\nCLASSIFICATION TARGETS:")

        if targets["classification"]:
            for target in targets["classification"]:
                print(f"  [FOUND] {target}")
        else:
            print(
                "  No recognised classification target found."
            )

        if targets["regression"]:
            print("\nREGRESSION TARGETS DETECTED:")
            for target in targets["regression"]:
                print(
                    f"  [DETECTED, NOT EVALUATED] {target}"
                )

        target_results = []

        for target in targets["classification"]:
            target_results.append(
                evaluate_target(
                    df=df,
                    dataset_path=path,
                    target_column=target,
                    provenance=provenance,
                )
            )

        result["target_evaluations"] = target_results

        successful = [
            item
            for item in target_results
            if item["status"] == "EVALUATED"
        ]

        result["successful_target_evaluations"] = len(
            successful
        )

        print(
            f"\nCompleted evaluations: "
            f"{len(successful)}/{len(target_results)}"
        )

    except Exception as exc:
        result["error"] = str(exc)
        print(
            f"\nDATASET ERROR: {exc}"
        )

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    print("\nEXTERNAL MULTI-DATASET VERIFICATION")
    print("=" * 70)

    print(
        "Existing AI4I and NASA model artifacts will not be modified."
    )

    print(
        "External datasets will be evaluated independently."
    )

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    supported_extensions = {
        ".csv",
        ".txt",
        ".xlsx",
        ".xls",
    }

    files = sorted(
        path
        for path in DATASET_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported_extensions
    )

    if not files:
        print(
            f"\nNo datasets found in:\n{DATASET_DIR}"
        )
        return

    print(
        f"\nDatasets found: {len(files)}"
    )

    results = [
        verify_dataset(path)
        for path in files
    ]

    report = {
        "report_run_id": RUN_ID,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset_folder": str(DATASET_DIR),
        "total_datasets": len(results),
        "synthetic_evaluation_enabled": (
            ALLOW_SYNTHETIC_LABEL_EVALUATION
        ),
        "existing_models_modified": False,
        "existing_models_loaded": False,
        "existing_models_retrained": False,
        "existing_models_registered": False,
        "evaluation_warning": (
            "Evaluation measures agreement with supplied labels. "
            "It does not independently establish real-world ground truth."
        ),
        "results": results,
    }

    report_file = (
        REPORT_DIR
        / f"external_dataset_verification_{RUN_ID}.json"
    )

    with report_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            default=str,
        )

    print("\n" + "=" * 70)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 70)

    for dataset_result in results:
        print(
            f"\nDataset: {dataset_result['file']}"
        )

        print(
            f"Status: {dataset_result['status']}"
        )

        for evaluation in dataset_result.get(
            "target_evaluations",
            [],
        ):
            print(
                f"  Target: {evaluation['target']}"
            )

            print(
                f"  Status: {evaluation['status']}"
            )

            if evaluation.get("best_model_by_f1"):
                print(
                    "  Best model: "
                    f"{evaluation['best_model_by_f1']}"
                )

    print(
        f"\nDetailed report saved to:\n{report_file}"
    )

    print(
        "\nExisting AI4I/NASA model artifacts were not changed."
    )

    print(
        "\nEXTERNAL DATASET EVALUATION COMPLETED"
    )


if __name__ == "__main__":
    main()

