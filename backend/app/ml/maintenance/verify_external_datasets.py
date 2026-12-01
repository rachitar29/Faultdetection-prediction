
"""
Generic External Multi-Dataset Verification and Evaluation.

Features:
- Inspects CSV, TXT, XLSX and XLS datasets.
- Checks AI4I and NASA C-MAPSS feature-name compatibility.
- Discovers common classification and regression targets.
- Excludes all recognised target/label columns from model inputs.
- Skips explicitly synthetic or manually generated labels by default.
- Evaluates independent Random Forest, Extra Trees and XGBoost models.
- Uses group-aware or chronological splits when suitable columns exist.
- Reports classification confusion matrices and metrics.
- Reports regression MAE, RMSE and R2.
- Records dataset hashes, feature columns and split provenance.
- Writes timestamped reports and prediction files.
- Does not load, modify, retrain or register existing project models.

Important:
Evaluation measures agreement with supplied labels. It does not
independently establish real-world ground truth.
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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
)

warnings.filterwarnings("default")

BASE_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = BASE_DIR / "ml_data" / "external_datasets"
REPORT_DIR = BASE_DIR / "ml_artifacts" / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.25

# Synthetic datasets are never evaluated by default.
ALLOW_SYNTHETIC_LABEL_EVALUATION = False

AI4I_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type",
]

NASA_FEATURES = (
    [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

NASA_COLUMNS = ["unit", "cycle"] + NASA_FEATURES

CLASSIFICATION_TARGETS = {
    "machine failure",
    "machine_failure",
    "failure",
    "target",
    "label",
    "class",
    "fault",
    "fault category",
    "fault_category",
    "machine fault",
    "machine_fault",
}

REGRESSION_TARGETS = {
    "rul",
    "remaining useful life",
    "remaining_useful_life",
    "remainingusefullife",
}

TARGET_SUFFIXES = (
    "_target",
    "_label",
    "_synthetic",
)

TARGET_PREFIXES = (
    "target_",
    "label_",
)

IDENTIFIER_TOKENS = [
    "record_id",
    "equipment_id",
    "machine_id",
    "serial_number",
    "asset_id",
    "unit_id",
    "timestamp",
    "date_time",
    "datetime",
    "raw_payload",
    "payload_note",
    "source_endpoint",
    "destination_endpoint",
]

KNOWN_SYNTHETIC_FILE_TOKENS = [
    "bae_clean",
    "synthetic",
    "generated",
    "sample_test",
    "test_fixture",
]


def normalise_name(value):
    """Normalise a column or target name for matching."""

    name = str(value).strip().lower()
    name = re.sub(r"[\s\-]+", "_", name)
    name = re.sub(r"_+", "_", name)

    return name.strip("_")


def sha256_file(path):
    """Calculate a file SHA256 without changing the file."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_dataset(path):
    """Load a supported external dataset."""

    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path)

    elif suffix == ".txt":
        # First try automatic delimiter detection.
        try:
            df = pd.read_csv(
                path,
                sep=None,
                engine="python",
            )

            # A single column can indicate whitespace-separated
            # NASA data rather than a normal delimited file.
            if len(df.columns) == 1:
                raise ValueError(
                    "Single-column parse; trying whitespace format."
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
            f"Unsupported file type: {suffix}"
        )

    # Recognise headerless NASA C-MAPSS data.
    if (
        len(df.columns) == 26
        and all(
            isinstance(column, int)
            for column in df.columns
        )
    ):
        df.columns = NASA_COLUMNS

    return df


def inspect_schema(df):
    """Check feature-name compatibility only."""

    columns = [str(column) for column in df.columns]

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

    compatible = []

    if not ai4i_missing:
        compatible.append("AI4I feature-name schema")

    if not nasa_missing:
        compatible.append("NASA C-MAPSS feature-name schema")

    return {
        "ai4i_missing_features": ai4i_missing,
        "nasa_missing_features": nasa_missing,
        "compatible_models": compatible,
        "compatibility_limitation": (
            "Column-name compatibility only. Units, physical "
            "meaning, data provenance and model compatibility "
            "require separate verification."
        ),
    }


def discover_target_columns(df):
    """
    Discover common targets.

    Synthetic suffixes are removed for target-name matching,
    so names such as failure_within_7_days_synthetic are found.
    """

    targets = []

    for column in df.columns:
        name = normalise_name(column)

        base_name = name

        for suffix in TARGET_SUFFIXES:
            if base_name.endswith(suffix):
                base_name = base_name[:-len(suffix)]

        is_known = (
            name in CLASSIFICATION_TARGETS
            or name in REGRESSION_TARGETS
            or base_name in CLASSIFICATION_TARGETS
            or base_name in REGRESSION_TARGETS
        )

        is_pattern = (
            name.endswith("_target")
            or name.endswith("_label")
            or name.startswith("target_")
            or name.startswith("label_")
            or (
                "failure" in name
                and (
                    "synthetic" in name
                    or "within" in name
                )
            )
            or (
                "fault_category" in name
            )
        )

        if is_known or is_pattern:
            targets.append(column)

    return targets


def get_target_task(target_column):
    """Determine whether a target is classification or regression."""

    name = normalise_name(target_column)

    for suffix in TARGET_SUFFIXES:
        if name.endswith(suffix):
            name = name[:-len(suffix)]

    if name in REGRESSION_TARGETS:
        return "regression"

    return "classification"


def classify_label_provenance(path, target_columns):
    """
    Conservative provenance classification.

    This is a warning mechanism, not proof of authenticity.
    """

    reasons = []
    file_name = normalise_name(path.stem)

    if any(
        token in file_name
        for token in KNOWN_SYNTHETIC_FILE_TOKENS
    ):
        reasons.append(
            "Filename indicates synthetic/generated/test data."
        )

    for column in target_columns:
        name = normalise_name(column)

        if "synthetic" in name:
            reasons.append(
                f"Target '{column}' explicitly contains synthetic."
            )

    if "bae_clean" in file_name:
        reasons.append(
            "Known generated BAeHAL demonstration dataset."
        )

    if reasons:
        return {
            "classification": "SYNTHETIC_OR_GENERATED",
            "reasons": sorted(set(reasons)),
            "eligible_for_evaluation": (
                ALLOW_SYNTHETIC_LABEL_EVALUATION
            ),
        }

    return {
        "classification": "UNKNOWN_PROVENANCE",
        "reasons": [
            "No verified source or label-generation evidence "
            "was established by this script."
        ],
        "eligible_for_evaluation": True,
    }


def get_excluded_columns(df, selected_target):
    """
    Exclude every discovered target, identifier and metadata column.

    This prevents another label column from leaking into model inputs.
    """

    excluded = set(discover_target_columns(df))

    for column in df.columns:
        name = normalise_name(column)

        if any(
            token in name
            for token in IDENTIFIER_TOKENS
        ):
            excluded.add(column)

        if (
            name.endswith("_target")
            or name.endswith("_label")
            or name.startswith("target_")
            or name.startswith("label_")
        ):
            excluded.add(column)

    excluded.add(selected_target)

    return excluded


def prepare_features(df, target_column):
    """Prepare candidate model features without using target columns."""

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

    # Convert numeric infinities to missing values.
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

    # Remove constant columns.
    constant_columns = [
        column
        for column in X.columns
        if X[column].nunique(dropna=True) <= 1
    ]

    X = X.drop(
        columns=constant_columns,
    )

    return X, sorted(
        str(column)
        for column in excluded
    )


def build_preprocessor(X):
    """Build a preprocessing pipeline fitted only on training rows."""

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
        transformers.append((
            "numeric",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
            ]),
            numeric_features,
        ))

    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                    ),
                ),
            ]),
            categorical_features,
        ))

    if not transformers:
        raise ValueError(
            "No usable input features found."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_classification_models():
    """Build independent classification estimators."""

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

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    except ImportError:
        print(
            "XGBoost unavailable. "
            "Random Forest and Extra Trees will still be evaluated."
        )

    return models


def build_regression_models():
    """Build independent regression estimators."""

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=250,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    except ImportError:
        print(
            "XGBoost unavailable. "
            "Random Forest and Extra Trees will still be evaluated."
        )

    return models


def find_time_column(df):
    """Find a plausible timestamp column."""

    for column in df.columns:
        name = normalise_name(column)

        if name in {
            "timestamp",
            "datetime",
            "date_time",
            "event_time",
            "recorded_at",
        }:
            parsed = pd.to_datetime(
                df[column],
                errors="coerce",
                utc=True,
            )

            if parsed.notna().mean() >= 0.80:
                return column, parsed

    return None, None


def find_group_column(df):
    """Find a plausible machine/equipment grouping column."""

    for column in df.columns:
        name = normalise_name(column)

        if name in {
            "machine_id",
            "equipment_id",
            "asset_id",
            "unit_id",
        }:
            if df[column].nunique(dropna=True) >= 4:
                return column

    return None


def make_split(
    X,
    y,
    df,
    task,
    classification_labels=None,
):
    """
    Select a split strategy.

    Priority:
    1. Group split when multiple machine/equipment IDs exist.
    2. Chronological split when a usable timestamp exists.
    3. Stratified random split for classification.
    4. Random split for regression.

    Group/time splits are preferred to reduce record leakage.
    """

    group_column = find_group_column(df)

    if group_column is not None:
        groups = df.loc[X.index, group_column]

        splitter = GroupShuffleSplit(
            n_splits=20,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )

        for train_positions, test_positions in splitter.split(
            X,
            y,
            groups=groups,
        ):
            y_train = np.asarray(y)[train_positions]
            y_test = np.asarray(y)[test_positions]

            if task == "classification":
                if len(np.unique(y_train)) < 2:
                    continue

                if len(np.unique(y_test)) < 2:
                    continue

            return {
                "X_train": X.iloc[train_positions],
                "X_test": X.iloc[test_positions],
                "y_train": y_train,
                "y_test": y_test,
                "train_indices": X.index.to_numpy()[train_positions],
                "test_indices": X.index.to_numpy()[test_positions],
                "method": "GroupShuffleSplit",
                "group_column": str(group_column),
            }

        raise ValueError(
            "Could not create a group split containing "
            "sufficient target classes in both partitions."
        )

    time_column, parsed_time = find_time_column(df)

    if time_column is not None:
        ordering = parsed_time.loc[X.index].sort_values(
            kind="stable"
        ).index

        ordered_X = X.loc[ordering]
        ordered_y = pd.Series(
            np.asarray(y),
            index=X.index,
        ).loc[ordering].to_numpy()

        split_at = int(
            len(ordered_X) * (1 - TEST_SIZE)
        )

        if split_at <= 0 or split_at >= len(ordered_X):
            raise ValueError(
                "Insufficient rows for chronological split."
            )

        y_train = ordered_y[:split_at]
        y_test = ordered_y[split_at:]

        if task == "classification":
            if len(np.unique(y_train)) < 2:
                raise ValueError(
                    "Chronological training partition has "
                    "fewer than two classes."
                )

            if len(np.unique(y_test)) < 2:
                raise ValueError(
                    "Chronological test partition has "
                    "fewer than two classes."
                )

        return {
            "X_train": ordered_X.iloc[:split_at],
            "X_test": ordered_X.iloc[split_at:],
            "y_train": y_train,
            "y_test": y_test,
            "train_indices": ordered_X.index.to_numpy()[:split_at],
            "test_indices": ordered_X.index.to_numpy()[split_at:],
            "method": "Chronological holdout",
            "time_column": str(time_column),
        }

    indices = np.arange(len(X))

    stratify = (
        y
        if task == "classification"
        else None
    )

    X_train, X_test, y_train, y_test, train_idx, test_idx = (
        train_test_split(
            X,
            y,
            indices,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=stratify,
        )
    )

    if (
        task == "classification"
        and len(np.unique(y_train)) < 2
    ):
        raise ValueError(
            "Training partition contains fewer than two classes."
        )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_indices": X.index.to_numpy()[train_idx],
        "test_indices": X.index.to_numpy()[test_idx],
        "method": "Stratified random split",
    }


def evaluate_classification_model(
    model_name,
    estimator,
    split,
    label_encoder,
    positive_class_index,
):
    """Fit and evaluate one independent classifier."""

    pipeline = Pipeline([
        (
            "preprocessor",
            build_preprocessor(split["X_train"]),
        ),
        (
            "classifier",
            estimator,
        ),
    ])

    pipeline.fit(
        split["X_train"],
        split["y_train"],
    )

    predictions = pipeline.predict(
        split["X_test"],
    )

    class_indices = np.arange(
        len(label_encoder.classes_)
    )

    matrix = confusion_matrix(
        split["y_test"],
        predictions,
        labels=class_indices,
    )

    metrics = {
        "model": model_name,
        "accuracy": float(
            accuracy_score(
                split["y_test"],
                predictions,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                split["y_test"],
                predictions,
            )
        ),
        "precision_weighted": float(
            precision_score(
                split["y_test"],
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall_weighted": float(
            recall_score(
                split["y_test"],
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                split["y_test"],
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

    probabilities = None

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(
            split["X_test"],
        )

        if len(label_encoder.classes_) == 2:
            try:
                positive_column = list(
                    pipeline.named_steps["classifier"].classes_
                ).index(positive_class_index)

                metrics["roc_auc"] = float(
                    roc_auc_score(
                        split["y_test"],
                        probabilities[:, positive_column],
                    )
                )

            except (ValueError, IndexError):
                metrics["roc_auc"] = None

    actual_labels = label_encoder.inverse_transform(
        np.asarray(split["y_test"], dtype=int)
    )

    predicted_labels = label_encoder.inverse_transform(
        np.asarray(predictions, dtype=int)
    )

    prediction_data = pd.DataFrame({
        "source_row_index": split["test_indices"],
        "actual": actual_labels,
        "predicted": predicted_labels,
        "correct": (
            np.asarray(actual_labels)
            == np.asarray(predicted_labels)
        ),
    })

    if probabilities is not None:
        classifier_classes = list(
            pipeline.named_steps["classifier"].classes_
        )

        for class_index, encoded_class in enumerate(
            classifier_classes
        ):
            original_class = label_encoder.inverse_transform(
                [int(encoded_class)]
            )[0]

            prediction_data[
                f"probability_{original_class}"
            ] = probabilities[:, class_index]

    return metrics, prediction_data


def evaluate_regression_model(
    model_name,
    estimator,
    split,
):
    """Fit and evaluate one independent regressor."""

    pipeline = Pipeline([
        (
            "preprocessor",
            build_preprocessor(split["X_train"]),
        ),
        (
            "regressor",
            estimator,
        ),
    ])

    pipeline.fit(
        split["X_train"],
        split["y_train"],
    )

    predictions = pipeline.predict(
        split["X_test"],
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                split["y_test"],
                predictions,
            )
        )
    )

    metrics = {
        "model": model_name,
        "mae": float(
            mean_absolute_error(
                split["y_test"],
                predictions,
            )
        ),
        "rmse": rmse,
        "r2": float(
            r2_score(
                split["y_test"],
                predictions,
            )
        ),
    }

    prediction_data = pd.DataFrame({
        "source_row_index": split["test_indices"],
        "actual": split["y_test"],
        "predicted": predictions,
        "absolute_error": np.abs(
            np.asarray(split["y_test"])
            - np.asarray(predictions)
        ),
    })

    return metrics, prediction_data


def safe_filename(value):
    """Create a filesystem-safe filename component."""

    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(value),
    ).strip("_")


def evaluate_target(
    df,
    dataset_path,
    target_column,
    run_id,
):
    """Evaluate one discovered target."""

    print("\n" + "-" * 70)
    print(f"TARGET: {target_column}")
    print("-" * 70)

    result = {
        "target": str(target_column),
        "status": "ERROR",
    }

    provenance = classify_label_provenance(
        dataset_path,
        [target_column],
    )

    result["label_provenance"] = provenance

    if (
        not provenance["eligible_for_evaluation"]
        and not ALLOW_SYNTHETIC_LABEL_EVALUATION
    ):
        result["status"] = "SKIPPED_SYNTHETIC_LABELS"
        result["error"] = (
            "Synthetic/generated labels are excluded from "
            "performance evaluation by default."
        )

        print(result["error"])
        return result

    task = get_target_task(target_column)

    y_original = df[target_column]

    valid_target = y_original.notna()

    X, excluded_columns = prepare_features(
        df,
        target_column,
    )

    X = X.loc[valid_target]
    y_original = y_original.loc[valid_target]

    if X.empty or X.shape[1] == 0:
        result["error"] = "No usable feature rows or columns."
        return result

    if task == "regression":
        y_numeric = pd.to_numeric(
            y_original,
            errors="coerce",
        )

        finite_mask = np.isfinite(
            y_numeric.to_numpy(dtype=float)
        )

        X = X.loc[finite_mask]
        y = y_numeric.loc[finite_mask].to_numpy(dtype=float)

        if len(y) < 10:
            result["error"] = (
                "Insufficient finite regression target records."
            )
            return result

    else:
        y_original = y_original.loc[X.index]

        label_encoder = LabelEncoder()

        y = label_encoder.fit_transform(
            y_original.astype(str)
        )

        class_counts = pd.Series(
            y_original.astype(str)
        ).value_counts()

        if len(class_counts) < 2:
            result["error"] = "Only one target class exists."
            return result

        if class_counts.min() < 2:
            result["error"] = (
                "At least one target class has fewer than "
                "two records."
            )
            return result

        result["classes"] = [
            str(label)
            for label in label_encoder.classes_
        ]

        result["class_distribution"] = {
            str(label): int(count)
            for label, count in class_counts.items()
        }

        positive_class_index = None

        if len(label_encoder.classes_) == 2:
            positive_candidates = [
                index
                for index, label in enumerate(
                    label_encoder.classes_
                )
                if normalise_name(label) in {
                    "1",
                    "true",
                    "yes",
                    "failure",
                    "failed",
                    "positive",
                    "fault",
                }
                or "failure" in normalise_name(label)
                or "fault" in normalise_name(label)
            ]

            positive_class_index = (
                positive_candidates[0]
                if positive_candidates
                else 1
            )

            result["positive_class"] = str(
                label_encoder.classes_[positive_class_index]
            )

            result["positive_class_selection"] = (
                "Name-based mapping"
                if positive_candidates
                else "Fallback to second sorted class; "
                     "confirm this mapping before interpreting "
                     "failure-specific metrics."
            )

    result["task"] = task
    result["usable_rows"] = int(len(X))
    result["feature_count"] = int(X.shape[1])
    result["feature_columns"] = [
        str(column)
        for column in X.columns
    ]
    result["excluded_columns"] = excluded_columns

    try:
        split = make_split(
            X=X,
            y=y,
            df=df,
            task=task,
        )

    except Exception as exc:
        result["error"] = (
            f"Could not create a valid train/test split: {exc}"
        )
        return result

    result["split"] = {
        "method": split["method"],
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "training_rows": int(len(split["X_train"])),
        "testing_rows": int(len(split["X_test"])),
        "training_source_indices": [
            str(value)
            for value in split["train_indices"]
        ],
        "testing_source_indices": [
            str(value)
            for value in split["test_indices"]
        ],
    }

    if "group_column" in split:
        result["split"]["group_column"] = split["group_column"]

    if "time_column" in split:
        result["split"]["time_column"] = split["time_column"]

    if task == "classification":
        models = build_classification_models()
    else:
        models = build_regression_models()

    model_results = []
    prediction_results = {}

    for model_name, estimator in models.items():
        print(f"\nEvaluating {model_name}...")

        try:
            if task == "classification":
                metrics, prediction_data = (
                    evaluate_classification_model(
                        model_name=model_name,
                        estimator=estimator,
                        split=split,
                        label_encoder=label_encoder,
                        positive_class_index=positive_class_index,
                    )
                )

                print(
                    f"Accuracy          : "
                    f"{metrics['accuracy']:.4f}"
                )
                print(
                    f"Balanced accuracy : "
                    f"{metrics['balanced_accuracy']:.4f}"
                )
                print(
                    f"Precision         : "
                    f"{metrics['precision_weighted']:.4f}"
                )
                print(
                    f"Recall            : "
                    f"{metrics['recall_weighted']:.4f}"
                )
                print(
                    f"F1                : "
                    f"{metrics['f1_weighted']:.4f}"
                )
                print("Confusion matrix:")
                print(
                    np.asarray(
                        metrics["confusion_matrix"]
                    )
                )

            else:
                metrics, prediction_data = (
                    evaluate_regression_model(
                        model_name=model_name,
                        estimator=estimator,
                        split=split,
                    )
                )

                print(f"MAE : {metrics['mae']:.4f}")
                print(f"RMSE: {metrics['rmse']:.4f}")
                print(f"R2  : {metrics['r2']:.4f}")

            model_results.append(metrics)
            prediction_results[model_name] = prediction_data

        except Exception as exc:
            print(f"MODEL ERROR: {model_name}: {exc}")

    if not model_results:
        result["error"] = "All model evaluations failed."
        return result

    if task == "classification":
        model_results.sort(
            key=lambda item: item["f1_weighted"],
            reverse=True,
        )

        best_model = model_results[0]
        ranking_metric = "weighted_f1"

    else:
        model_results.sort(
            key=lambda item: item["mae"],
        )

        best_model = model_results[0]
        ranking_metric = "mae"

    safe_name = safe_filename(dataset_path.stem)
    safe_target = safe_filename(target_column)

    for model_name, prediction_data in prediction_results.items():
        safe_model = safe_filename(model_name)

        prediction_file = (
            REPORT_DIR
            / (
                f"{safe_name}_{safe_target}_{safe_model}_"
                f"{run_id}_predictions.csv"
            )
        )

        prediction_data.to_csv(
            prediction_file,
            index=False,
        )

    result.update({
        "status": "EVALUATED",
        "models": model_results,
        "ranking_metric": ranking_metric,
        "best_model": best_model["model"],
        "evaluation_warning": (
            "Metrics measure agreement with supplied labels. "
            "Label authenticity and real-world ground truth "
            "have not been independently verified."
        ),
    })

    return result


def verify_dataset(path, run_id):
    """Inspect and evaluate one external dataset."""

    print("\n" + "=" * 70)
    print(f"DATASET: {path.name}")
    print("=" * 70)

    result = {
        "file": path.name,
        "relative_path": str(
            path.relative_to(DATASET_DIR)
        ),
        "status": "ERROR",
    }

    try:
        df = load_dataset(path)

        if df.empty:
            raise ValueError("Dataset is empty.")

        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        if df.columns.duplicated().any():
            raise ValueError(
                "Duplicate column names found."
            )

        numeric_columns = df.select_dtypes(
            include="number"
        )

        numeric_values = numeric_columns.to_numpy(
            dtype=float
        )

        result.update({
            "sha256": sha256_file(path),
            "rows": int(len(df)),
            "columns": [
                str(column)
                for column in df.columns
            ],
            "missing_values": int(
                df.isna().sum().sum()
            ),
            "duplicate_rows": int(
                df.duplicated().sum()
            ),
            "numeric_columns": int(
                len(numeric_columns.columns)
            ),
            "non_finite_values": int(
                (~np.isfinite(numeric_values)).sum()
            ),
            "schema": inspect_schema(df),
            "status": "INSPECTED",
        })

        targets = discover_target_columns(df)

        result["recognised_targets"] = [
            str(target)
            for target in targets
        ]

        result["label_provenance"] = (
            classify_label_provenance(
                path,
                targets,
            )
        )

        print(f"Rows            : {len(df)}")
        print(f"Columns         : {len(df.columns)}")
        print(
            f"Missing values  : "
            f"{result['missing_values']}"
        )
        print(
            f"Duplicate rows  : "
            f"{result['duplicate_rows']}"
        )
        print(
            f"SHA256          : "
            f"{result['sha256']}"
        )

        print("\nSCHEMA COMPATIBILITY:")

        if result["schema"]["compatible_models"]:
            for item in result["schema"]["compatible_models"]:
                print(f"  [MATCH] {item}")
        else:
            print("  No recognised feature-name schema matched.")

        print("\nRECOGNISED TARGETS:")

        if not targets:
            print("  No recognised supervised target found.")

        target_results = []

        for target in targets:
            target_results.append(
                evaluate_target(
                    df=df,
                    dataset_path=path,
                    target_column=target,
                    run_id=run_id,
                )
            )

        result["target_evaluations"] = target_results

    except Exception as exc:
        result["error"] = str(exc)
        print(f"\nDATASET ERROR: {exc}")

    return result


def main():
    """Run external dataset inspection and evaluation."""

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    print("\nEXTERNAL MULTI-DATASET VERIFICATION")
    print("=" * 70)

    print(
        "Existing AI4I and NASA model artifacts "
        "will not be modified."
    )

    print(
        "Synthetic labels are excluded from evaluation "
        "by default."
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
        and not path.name.startswith("~$")
    )

    if not files:
        print(
            f"\nNo datasets found in:\n{DATASET_DIR}"
        )
        return

    print(f"\nDatasets found: {len(files)}")

    results = [
        verify_dataset(
            path,
            run_id,
        )
        for path in files
    ]

    report = {
        "run_id": run_id,
        "evaluation_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset_folder": str(DATASET_DIR),
        "total_datasets": len(results),
        "synthetic_evaluation_enabled": (
            ALLOW_SYNTHETIC_LABEL_EVALUATION
        ),
        "existing_models_modified": False,
        "models_registered": False,
        "results": results,
    }

    report_file = (
        REPORT_DIR
        / f"external_dataset_verification_{run_id}.json"
    )

    with open(
        report_file,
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
                f"  {evaluation['target']}: "
                f"{evaluation['status']}"
            )

            if evaluation.get("best_model"):
                print(
                    f"  Best model: "
                    f"{evaluation['best_model']}"
                )

    print(f"\nDetailed report saved to:\n{report_file}")

    print(
        "\nExisting AI4I/NASA model artifacts were not modified."
    )
    print("No models were registered.")
    print("EXTERNAL DATASET EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
