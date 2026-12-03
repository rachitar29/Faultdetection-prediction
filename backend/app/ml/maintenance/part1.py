"""
Generic External Multi-Dataset Verification and Evaluation.

- Inspects CSV, TXT, XLSX and XLS datasets.
- Checks AI4I and NASA C-MAPSS feature-name compatibility only.
- Skips synthetic or generated labels by default.
- Excludes every target, synthetic, identifier and failure-mode column from features.
- Evaluates Random Forest, Extra Trees and XGBoost (if installed).
- Reports TP, TN, FP, FN, accuracy, precision, recall, F1, F2, specificity,
  FPR, FNR, ROC-AUC and PR-AUC for binary failure targets.
- Writes timestamped reports. Never loads, modifies, retrains or registers
  existing project models.

Evaluation measures agreement with the supplied labels. It does not
establish real-world ground truth.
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
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

BASE_DIR = Path(__file__).resolve().parents[3]
DATASET_DIR = BASE_DIR / "ml_data" / "external_datasets"
REPORT_DIR = BASE_DIR / "ml_artifacts" / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.25
ALLOW_SYNTHETIC_LABEL_EVALUATION = False

KNOWN_GENERATED_STEMS = {
    "bae_clean",
    "alternative_sensor_clean",
    "alternative_sensor_dirty",
    "sensor_validity_clean",
    "sensor_validity_test",
    "sensor_validity_issues",
    "machine",
}

GENERATED_NAME_TOKENS = ["synthetic", "generated", "sample_test", "test_fixture"]

CLASSIFICATION_TARGETS = {
    "machine_failure", "failure", "target", "label", "class",
    "fault", "fault_category", "machine_fault",
}

IDENTIFIER_TOKENS = [
    "record_id", "equipment_id", "machine_id", "serial_number", "asset_id",
    "unit_id", "timestamp", "date_time", "datetime", "raw_payload",
    "payload_note", "source_endpoint", "destination_endpoint", "udi",
    "product_id",
]

# Failure-mode flags describe the same failure event as the target.
FAILURE_MODE_COLUMNS = {"twf", "hdf", "pwf", "osf", "rnf"}

REPORT_RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def normalise_name(value):
    name = str(value).strip().lower()
    name = re.sub(r"[\s\-]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def safe_filename(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(path):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".txt":
        try:
            df = pd.read_csv(path, sep=None, engine="python")
            if len(df.columns) > 1:
                return df
        except Exception:
            pass
        return pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def is_synthetic_column(column):
    name = normalise_name(column)
    return "synthetic" in name or name.endswith("_generated")


def is_target_column(column):
    name = normalise_name(column)
    base = name
    for suffix in ("_target", "_label", "_synthetic"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return (
        base in CLASSIFICATION_TARGETS
        or name.startswith(("target_", "label_"))
        or name.endswith(("_target", "_label"))
        or is_synthetic_column(column)
        or "fault_category" in name
        or ("failure" in name and "within" in name)
    )


def classify_provenance(path, columns):
    reasons = []
    stem = normalise_name(path.stem)

    if stem in KNOWN_GENERATED_STEMS:
        reasons.append(f"File '{path.name}' is a known generated/test dataset.")
    if any(token in stem for token in GENERATED_NAME_TOKENS):
        reasons.append("Filename indicates generated or test data.")
    for column in columns:
        if is_synthetic_column(column):
            reasons.append(f"Column '{column}' is marked synthetic.")

    if reasons:
        return {
            "classification": "SYNTHETIC_OR_GENERATED",
            "reasons": sorted(set(reasons)),
            "eligible_for_evaluation": ALLOW_SYNTHETIC_LABEL_EVALUATION,
        }
    return {
        "classification": "UNKNOWN_PROVENANCE",
        "reasons": ["No verified source or label-generation evidence established."],
        "eligible_for_evaluation": True,
    }


def get_feature_columns(df, target_column):
    excluded = {target_column}
    for column in df.columns:
        name = normalise_name(column)
        if (
            is_target_column(column)
            or is_synthetic_column(column)
            or any(token in name for token in IDENTIFIER_TOKENS)
            or name in FAILURE_MODE_COLUMNS
        ):
            excluded.add(column)
    return [c for c in df.columns if c not in excluded]