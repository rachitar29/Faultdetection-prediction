
"""
Read-only AI4I failure-mode sensor separability audit.

Compares TWF, HDF, PWF and OSF positive cases against normal machines
in the reconstructed fit and validation partitions.

Methods:
- Mann-Whitney U test
- Cliff's delta effect size
- Bootstrap 95% confidence interval for Cliff's delta
- Benjamini-Hochberg multiple-testing correction

RNF is analysed separately because most RNF-positive rows do not have
Machine failure = 1.

Does not load, retrain, modify, or promote any model.
Does not use the test partition for statistical comparisons.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import mannwhitneyu
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[3]

DATASET_PATH = BASE_DIR / "ml_data" / "raw" / "ai4i2020.csv"
OUTPUT_DIR = BASE_DIR / "ml_artifacts" / "reports"

EXPECTED_DATASET_SHA256 = (
    "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
)

TARGET = "Machine failure"

FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

EVALUATED_MODES = ["TWF", "HDF", "PWF", "OSF"]

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

BOOTSTRAP_REPLICATES = 2000
RANDOM_SEED = 42


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_indices(indices: np.ndarray) -> str:
    values = np.asarray(indices, dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def cliffs_delta(positive: np.ndarray, normal: np.ndarray) -> float:
    """
    Cliff's delta:
        P(positive > normal) - P(positive < normal)

    Positive values mean the failure-mode group tends to have
    larger sensor values than the normal group.
    """

    positive = np.asarray(positive, dtype=float)
    normal = np.sort(np.asarray(normal, dtype=float))

    if len(positive) == 0 or len(normal) == 0:
        return float("nan")

    less = np.searchsorted(normal, positive, side="left")
    less_or_equal = np.searchsorted(normal, positive, side="right")

    greater_count = len(normal) - less_or_equal
    less_count = less

    numerator = np.sum(greater_count - less_count)
    denominator = len(positive) * len(normal)

    return float(numerator / denominator)


def bootstrap_cliffs_delta(
    positive: np.ndarray,
    normal: np.ndarray,
    rng: np.random.Generator,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> tuple[float, float]:
    """Percentile bootstrap 95% confidence interval."""

    positive = np.asarray(positive, dtype=float)
    normal = np.asarray(normal, dtype=float)

    if len(positive) < 2 or len(normal) < 2:
        return float("nan"), float("nan")

    estimates = np.empty(replicates, dtype=float)

    for index in range(replicates):
        positive_sample = rng.choice(
            positive,
            size=len(positive),
            replace=True,
        )

        normal_sample = rng.choice(
            normal,
            size=len(normal),
            replace=True,
        )

        estimates[index] = cliffs_delta(
            positive_sample,
            normal_sample,
        )

    lower, upper = np.percentile(estimates, [2.5, 97.5])

    return float(lower), float(upper)


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values."""

    values = np.asarray(p_values, dtype=float)
    count = len(values)

    if count == 0:
        return []

    order = np.argsort(values)
    sorted_p = values[order]

    adjusted_sorted = np.empty(count, dtype=float)
    running_min = 1.0

    for reverse_index in range(count - 1, -1, -1):
        rank = reverse_index + 1

        adjusted = sorted_p[reverse_index] * count / rank
        running_min = min(running_min, adjusted)

        adjusted_sorted[reverse_index] = min(running_min, 1.0)

    adjusted = np.empty(count, dtype=float)
    adjusted[order] = adjusted_sorted

    return adjusted.tolist()


def validate_dataset(df: pd.DataFrame) -> None:
    required = (
        [TARGET]
        + FAILURE_MODES
        + NUMERIC_FEATURES
        + ["Type"]
    )

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    if len(df) != 10000:
        raise ValueError(
            f"Expected 10,000 AI4I rows, found {len(df)}"
        )

    for column in [TARGET] + FAILURE_MODES:
        values = set(df[column].dropna().unique())

        if not values.issubset({0, 1}):
            raise ValueError(
                f"{column} contains unexpected label values: {values}"
            )

    if df[[TARGET] + FAILURE_MODES].isna().any().any():
        raise ValueError("Missing target or failure-mode labels detected.")

    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="raise")

        if not np.isfinite(df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite numeric values in {column}")


def reconstruct_partitions(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct:
      80% training / 20% test
      75% fit / 25% validation within training

    Both splits use random_state=42 and stratification.
    """

    indices = np.arange(len(df))
    y = df[TARGET].astype(int)

    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    fit_indices, validation_indices = train_test_split(
        train_indices,
        test_size=0.25,
        random_state=42,
        stratify=y.iloc[train_indices],
    )

    fit_set = set(fit_indices.tolist())
    validation_set = set(validation_indices.tolist())
    test_set = set(test_indices.tolist())

    if fit_set & validation_set:
        raise RuntimeError("Fit and validation indices overlap.")

    if fit_set & test_set:
        raise RuntimeError("Fit and test indices overlap.")

    if validation_set & test_set:
        raise RuntimeError("Validation and test indices overlap.")

    if len(fit_indices) != 6000:
        raise RuntimeError("Fit partition is not 6,000 rows.")

    if len(validation_indices) != 2000:
        raise RuntimeError("Validation partition is not 2,000 rows.")

    if len(test_indices) != 2000:
        raise RuntimeError("Test partition is not 2,000 rows.")

    return fit_indices, validation_indices, test_indices


def summarize_rnf(
    partition_name: str,
    partition: pd.DataFrame,
) -> dict:
    rnf_positive = partition["RNF"].eq(1)
    machine_failure = partition[TARGET].eq(1)

    rnf_rows = partition.loc[rnf_positive]

    return {
        "partition": partition_name,
        "total_rows": int(len(partition)),
        "rnf_positive_rows": int(rnf_positive.sum()),
        "rnf_with_machine_failure_1": int(
            (rnf_positive & machine_failure).sum()
        ),
        "rnf_with_machine_failure_0": int(
            (rnf_positive & ~machine_failure).sum()
        ),
        "rnf_machine_type_counts": {
            str(key): int(value)
            for key, value in rnf_rows["Type"].value_counts().items()
        },
        "interpretation": (
            "RNF is not treated as a standard machine-failure class "
            "because most RNF-positive records have Machine failure=0."
        ),
    }


def run_audit() -> None:
    print("=" * 72)
    print("AI4I FAILURE-MODE SEPARABILITY AUDIT")
    print("=" * 72)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    original_hash = sha256_file(DATASET_PATH)

    if original_hash.lower() != EXPECTED_DATASET_SHA256:
        raise RuntimeError(
            "Dataset SHA-256 does not match the expected AI4I dataset. "
            "Audit stopped."
        )

    print("Dataset integrity: VERIFIED")

    df = pd.read_csv(DATASET_PATH)
    validate_dataset(df)

    fit_indices, validation_indices, test_indices = (
        reconstruct_partitions(df)
    )

    partitions = {
        "FIT_TRAINING_PARTITION": df.iloc[fit_indices].copy(),
        "VALIDATION_PARTITION": df.iloc[validation_indices].copy(),
    }

    rng = np.random.default_rng(RANDOM_SEED)

    results = []
    raw_p_values = []

    rnf_results = []

    for partition_name, partition in partitions.items():
        normal_mask = partition[TARGET].eq(0)
        normal_rows = partition.loc[normal_mask]

        if normal_rows.empty:
            raise RuntimeError(
                f"No normal machines in {partition_name}"
            )

        for mode in EVALUATED_MODES:
            positive_mask = (
                partition[mode].eq(1)
                & partition[TARGET].eq(1)
            )

            positive_rows = partition.loc[positive_mask]

            if positive_rows.empty:
                raise RuntimeError(
                    f"No positive {mode} cases in {partition_name}"
                )

            for feature in NUMERIC_FEATURES:
                positive_values = positive_rows[feature].to_numpy(
                    dtype=float
                )

                normal_values = normal_rows[feature].to_numpy(
                    dtype=float
                )

                test_result = mannwhitneyu(
                    positive_values,
                    normal_values,
                    alternative="two-sided",
                    method="auto",
                )

                delta = cliffs_delta(
                    positive_values,
                    normal_values,
                )

                ci_lower, ci_upper = bootstrap_cliffs_delta(
                    positive_values,
                    normal_values,
                    rng,
                )

                p_value = float(test_result.pvalue)
                raw_p_values.append(p_value)

                results.append({
                    "partition": partition_name,
                    "failure_mode": mode,
                    "feature": feature,
                    "positive_rows": int(len(positive_values)),
                    "normal_rows": int(len(normal_values)),
                    "positive_mean": float(np.mean(positive_values)),
                    "normal_mean": float(np.mean(normal_values)),
                    "positive_median": float(np.median(positive_values)),
                    "normal_median": float(np.median(normal_values)),
                    "mean_difference": float(
                        np.mean(positive_values)
                        - np.mean(normal_values)
                    ),
                    "mann_whitney_u": float(test_result.statistic),
                    "p_value": p_value,
                    "cliffs_delta": delta,
                    "cliffs_delta_ci_95_lower": ci_lower,
                    "cliffs_delta_ci_95_upper": ci_upper,
                })

        rnf_results.append(
            summarize_rnf(partition_name, partition)
        )

    adjusted_p_values = benjamini_hochberg(raw_p_values)

    for row, adjusted in zip(results, adjusted_p_values):
        row["p_value_bh_adjusted"] = adjusted
        row["significant_bh_0_05"] = bool(adjusted < 0.05)

    results_df = pd.DataFrame(results)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    csv_path = OUTPUT_DIR / (
        f"failure_mode_separability_{timestamp}.csv"
    )

    json_path = OUTPUT_DIR / (
        f"failure_mode_separability_{timestamp}.json"
    )

    results_df.to_csv(csv_path, index=False)

    report = {
        "audit": "AI4I failure-mode sensor separability audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATASET_PATH),
        "dataset_sha256": original_hash,
        "dataset_rows": int(len(df)),
        "partitions": {
            "fit_rows": int(len(fit_indices)),
            "validation_rows": int(len(validation_indices)),
            "test_rows": int(len(test_indices)),
            "fit_indices_sha256": sha256_indices(fit_indices),
            "validation_indices_sha256": sha256_indices(
                validation_indices
            ),
            "test_indices_sha256": sha256_indices(test_indices),
            "indices_disjoint": True,
            "test_partition_used_for_statistics": False,
        },
        "methods": {
            "statistical_test": "Mann-Whitney U, two-sided",
            "effect_size": "Cliff's delta",
            "confidence_interval": (
                "Percentile bootstrap 95% CI"
            ),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "multiple_testing_correction": (
                "Benjamini-Hochberg"
            ),
            "random_seed": RANDOM_SEED,
            "p_value_significance_level": 0.05,
        },
        "evaluated_failure_modes": EVALUATED_MODES,
        "rnf_separate_analysis": rnf_results,
        "results": results,
        "software_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "limitations": [
            "This is a statistical sensor-distribution audit, "
            "not a model-performance evaluation.",
            "Statistical differences do not establish causation.",
            "Small failure-mode sample sizes limit precision.",
            "Failure-mode labels may overlap.",
            "RNF is reported separately because most RNF-positive "
            "records have Machine failure=0.",
            "Only fit and validation partitions are analysed.",
            "The test partition is reconstructed but not used "
            "for statistical comparisons.",
            "No production model is loaded or modified.",
        ],
        "integrity": {
            "dataset_hash_verified_before": True,
            "dataset_hash_verified_after": (
                sha256_file(DATASET_PATH).lower()
                == original_hash.lower()
            ),
            "production_model_loaded": False,
            "production_model_modified": False,
            "dataset_modified": False,
        },
        "output_csv": str(csv_path),
    }

    if not report["integrity"]["dataset_hash_verified_after"]:
        raise RuntimeError(
            "Dataset integrity changed during audit."
        )

    temporary_path = json_path.with_suffix(".json.tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    temporary_path.replace(json_path)

    # Read-back verification.
    with json_path.open("r", encoding="utf-8") as file:
        verified_report = json.load(file)

    if verified_report["dataset_sha256"] != original_hash:
        raise RuntimeError("Report read-back hash verification failed.")

    if len(verified_report["results"]) != 40:
        raise RuntimeError(
            "Expected 40 statistical comparisons (2 partitions "
            "x 4 modes x 5 numeric features)."
        )

    if not verified_report["integrity"]["dataset_hash_verified_after"]:
        raise RuntimeError("Dataset integrity check failed.")

    print()
    print("=" * 72)
    print("AUDIT COMPLETED SUCCESSFULLY")
    print("=" * 72)

    print(f"Fit rows:        {len(fit_indices)}")
    print(f"Validation rows: {len(validation_indices)}")
    print(f"Test rows:       {len(test_indices)} (not evaluated)")

    print()
    print("Statistical comparisons:", len(results))
    print("BH correction: applied")
    print("Bootstrap replicates:", BOOTSTRAP_REPLICATES)

    print()
    print("RNF SUMMARY")

    for item in rnf_results:
        print(
            item["partition"],
            "| RNF:",
            item["rnf_positive_rows"],
            "| with Machine failure=1:",
            item["rnf_with_machine_failure_1"],
            "| with Machine failure=0:",
            item["rnf_with_machine_failure_0"],
        )

    print()
    print("CSV report:", csv_path)
    print("JSON report:", json_path)

    print()
    print("Dataset integrity after audit: PASSED")
    print("Production model loaded: NO")
    print("Production model modified: NO")
    print("Dataset modified: NO")
    print("Test partition used for statistics: NO")
    print("Report read-back verification: PASSED")


if __name__ == "__main__":
    run_audit()
