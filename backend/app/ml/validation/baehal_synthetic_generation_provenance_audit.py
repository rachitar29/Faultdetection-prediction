
"""
BAeHAL Synthetic Generation and Provenance Audit.

Read-only investigation of:
- Excel workbook metadata and sheet structure.
- Numeric precision, rounding, repeated values and duplicate patterns.
- Similarity of sensor distributions across equipment IDs.
- Operating-hours and maintenance-counter value patterns.
- Relationships between synthetic labels and sensor measurements.
- Supporting PDF documentation and metadata.

This script does NOT:
- Modify source datasets.
- Train or promote models.
- Modify production model artifacts.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BACKEND_DIR = Path(__file__).resolve().parents[3]

EXTERNAL_DIR = (
    BACKEND_DIR
    / "ml_data"
    / "external_datasets"
)

EXCEL_PATH = (
    EXTERNAL_DIR
    / "BAeHAL EQUIPMENTS input data_dataset500.xlsx"
)

CSV_PATH = EXTERNAL_DIR / "bae_clean.csv"

REPORT_DIR = (
    BACKEND_DIR
    / "ml_artifacts"
    / "reports"
    / "baehal_provenance"
)

EQUIPMENT_ID_COLUMN = "equipment_id"

SYNTHETIC_LABELS = [
    "anomaly_score_synthetic",
    "failure_within_7_days_synthetic",
    "fault_category_synthetic",
]

COUNTER_COLUMNS = [
    "operating_hours",
]

MAINTENANCE_CANDIDATES = [
    "maintenance_counter",
    "maintenance_count",
    "maintenance_hours",
    "maintenance_cycles",
    "maintenance_events",
    "maintenance_since_last_service",
]

EXCLUDED_NUMERIC_COLUMNS = {
    "record_id",
    "message_label_id",
    "bus_terminal_node_id",
    "equipment_id",
    "anomaly_score_synthetic",
    "failure_within_7_days_synthetic",
}

IDENTIFIER_COLUMNS = {
    "record_id",
    "equipment_id",
    "timestamp_utc",
    "message_label_id",
    "bus_terminal_node_id",
}


def json_safe(value: Any) -> Any:
    """Convert NumPy, pandas and datetime values into JSON-safe values."""

    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if not np.isfinite(value):
            return None
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            json_safe(payload),
            file,
            indent=4,
            ensure_ascii=False,
        )


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def find_column(
    columns: list[str],
    candidates: list[str],
) -> str | None:
    lookup = {
        normalize_name(column): column
        for column in columns
    }

    for candidate in candidates:
        normalized = normalize_name(candidate)

        if normalized in lookup:
            return lookup[normalized]

    return None


def numeric_precision(series: pd.Series) -> dict[str, Any]:
    """
    Estimate decimal-place patterns from the textual representation
    of numeric values. This is a descriptive check, not proof of generation.
    """

    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        return {
            "count": 0,
            "unique_values": 0,
            "integer_percentage": None,
            "decimal_places_distribution": {},
            "most_common_values": [],
        }

    decimal_counts = Counter()
    integer_count = 0

    for value in values:
        text_value = f"{float(value):.12f}".rstrip("0").rstrip(".")

        if "." not in text_value:
            integer_count += 1
            decimal_counts[0] += 1
        else:
            decimals = len(text_value.split(".")[1])
            decimal_counts[decimals] += 1

    common_values = (
        values.round(6)
        .value_counts()
        .head(10)
    )

    return {
        "count": int(values.count()),
        "unique_values": int(values.nunique()),
        "integer_percentage": round(
            integer_count / len(values) * 100,
            3,
        ),
        "decimal_places_distribution": dict(decimal_counts),
        "most_common_values": [
            {
                "value": float(value),
                "count": int(count),
            }
            for value, count in common_values.items()
        ],
    }


def numeric_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for column in df.select_dtypes(include=[np.number]).columns:
        values = pd.to_numeric(df[column], errors="coerce").dropna()

        if values.empty:
            continue

        counts = values.value_counts()

        rows.append({
            "feature": column,
            "count": int(values.count()),
            "unique_values": int(values.nunique()),
            "unique_percentage": round(
                values.nunique() / len(values) * 100,
                3,
            ),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "std": float(values.std()) if len(values) > 1 else 0.0,
            "median": float(values.median()),
            "most_common_value": float(counts.index[0]),
            "most_common_value_count": int(counts.iloc[0]),
            "most_common_value_percentage": round(
                counts.iloc[0] / len(values) * 100,
                3,
            ),
            "integer_percentage": numeric_precision(values)[
                "integer_percentage"
            ],
        })

    return pd.DataFrame(rows)


def inspect_workbook_metadata(path: Path) -> dict[str, Any]:
    """Inspect workbook metadata and sheet dimensions."""

    result: dict[str, Any] = {
        "file_exists": path.exists(),
        "file_name": path.name,
    }

    if not path.exists():
        return result

    try:
        from openpyxl import load_workbook

        workbook = load_workbook(
            path,
            read_only=True,
            data_only=False,
        )

        properties = workbook.properties

        result.update({
            "sheet_names": workbook.sheetnames,
            "creator": properties.creator,
            "last_modified_by": properties.lastModifiedBy,
            "title": properties.title,
            "subject": properties.subject,
            "description": properties.description,
            "keywords": properties.keywords,
            "category": properties.category,
            "created": properties.created,
            "modified": properties.modified,
            "sheet_dimensions": {
                sheet.title: {
                    "max_row": sheet.max_row,
                    "max_column": sheet.max_column,
                }
                for sheet in workbook.worksheets
            },
        })

        workbook.close()

    except Exception as exc:
        result["inspection_error"] = str(exc)

    return json_safe(result)


def inspect_pdf_files(directory: Path) -> list[dict[str, Any]]:
    """Find PDF documentation and inspect metadata/text when possible."""

    results = []

    pdf_files = sorted(directory.rglob("*.pdf"))

    for path in pdf_files:
        item: dict[str, Any] = {
            "file_name": path.name,
            "path": str(path),
            "size_bytes": path.stat().st_size,
        }

        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            metadata = reader.metadata

            item["page_count"] = len(reader.pages)
            item["metadata"] = {
                "title": getattr(metadata, "title", None),
                "author": getattr(metadata, "author", None),
                "subject": getattr(metadata, "subject", None),
                "creator": getattr(metadata, "creator", None),
                "producer": getattr(metadata, "producer", None),
                "creation_date": getattr(metadata, "creation_date", None),
                "modification_date": getattr(metadata, "modification_date", None),
            }

            snippets = []

            for page_number, page in enumerate(reader.pages[:3]):
                text = page.extract_text() or ""

                snippets.append({
                    "page": page_number + 1,
                    "text_preview": text[:2500],
                })

            item["first_pages_text_preview"] = snippets

        except ImportError:
            item["inspection_note"] = (
                "pypdf is not installed. File was discovered, "
                "but PDF contents and metadata were not extracted."
            )

        except Exception as exc:
            item["inspection_error"] = str(exc)

        results.append(json_safe(item))

    return results


def equipment_distribution_similarity(
    df: pd.DataFrame,
    numeric_columns: list[str],
    equipment_column: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compare equipment-level means and standard deviations.

    High similarity can be a reason for further investigation, but
    does not independently prove synthetic generation.
    """

    working = df.copy()

    working[equipment_column] = (
        working[equipment_column]
        .astype("string")
    )

    valid = working[
        working[equipment_column].notna()
        & (working[equipment_column].str.strip() != "")
    ].copy()

    if valid.empty:
        return pd.DataFrame(), {
            "status": "No valid equipment IDs available."
        }

    means = valid.groupby(equipment_column)[numeric_columns].mean()
    stds = valid.groupby(equipment_column)[numeric_columns].std()

    means = means.dropna(axis=1, how="all")
    stds = stds.reindex(columns=means.columns)

    if means.shape[0] < 2 or means.shape[1] == 0:
        return pd.DataFrame(), {
            "status": "Insufficient equipment groups or numeric features."
        }

    # Standardize each feature across equipment groups.
    feature_std = means.std(axis=0).replace(0, np.nan)
    standardized = (means - means.mean(axis=0)) / feature_std
    standardized = standardized.replace([np.inf, -np.inf], np.nan).fillna(0)

    similarity = standardized.T.corr()

    pairs = []

    equipment_ids = list(similarity.index)

    for i in range(len(equipment_ids)):
        for j in range(i + 1, len(equipment_ids)):
            left = equipment_ids[i]
            right = equipment_ids[j]

            pairs.append({
                "equipment_id_a": str(left),
                "equipment_id_b": str(right),
                "mean_profile_correlation": float(
                    similarity.loc[left, right]
                ),
            })

    pair_df = pd.DataFrame(pairs)

    if not pair_df.empty:
        pair_df = pair_df.sort_values(
            "mean_profile_correlation",
            ascending=False,
        )

    summary = {
        "equipment_group_count": int(means.shape[0]),
        "features_compared": list(means.columns),
        "highest_pairwise_profile_correlations": (
            pair_df.head(20).to_dict(orient="records")
            if not pair_df.empty else []
        ),
        "interpretation_warning": (
            "Similarity is descriptive. Different real assets can have "
            "similar operating profiles, and synthetic data can also have "
            "different profiles. This is not a provenance test by itself."
        ),
    }

    return pair_df, json_safe(summary)


def label_relationship_audit(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Measure simple numeric feature relationships with synthetic labels."""

    rows = []
    summaries = {}

    for label in SYNTHETIC_LABELS:
        if label not in df.columns:
            continue

        target = df[label]

        if label == "fault_category_synthetic":
            summaries[label] = {
                "type": "categorical",
                "value_counts": (
                    target.astype("string")
                    .value_counts(dropna=False)
                    .to_dict()
                ),
            }
            continue

        y = pd.to_numeric(target, errors="coerce")
        valid_target = y.dropna()

        if valid_target.nunique() < 2:
            summaries[label] = {
                "type": "numeric",
                "note": "Target has fewer than two distinct values.",
            }
            continue

        feature_rows = []

        for column in df.select_dtypes(include=[np.number]).columns:
            if column == label or column in EXCLUDED_NUMERIC_COLUMNS:
                continue

            x = pd.to_numeric(df[column], errors="coerce")
            pair = pd.DataFrame({
                "feature": x,
                "target": y,
            }).dropna()

            if len(pair) < 10 or pair["feature"].nunique() < 2:
                continue

            correlation = pair["feature"].corr(pair["target"])

            try:
                from sklearn.metrics import roc_auc_score

                unique_target = sorted(pair["target"].unique())

                auc = None

                if len(unique_target) == 2:
                    auc = roc_auc_score(
                        pair["target"],
                        pair["feature"],
                    )

            except Exception:
                auc = None

            feature_rows.append({
                "label": label,
                "feature": column,
                "rows": int(len(pair)),
                "pearson_correlation": (
                    float(correlation)
                    if pd.notna(correlation) else None
                ),
                "single_feature_auc": (
                    float(auc) if auc is not None else None
                ),
            })

        feature_df = pd.DataFrame(feature_rows)

        if not feature_df.empty:
            feature_df["absolute_correlation"] = (
                feature_df["pearson_correlation"].abs()
            )

            feature_df = feature_df.sort_values(
                "absolute_correlation",
                ascending=False,
            )

        summaries[label] = {
            "type": "numeric",
            "value_counts": y.value_counts(dropna=False).to_dict(),
            "top_feature_relationships": (
                feature_df.head(20).to_dict(orient="records")
                if not feature_df.empty else []
            ),
            "warning": (
                "A weak single-feature relationship does not rule out "
                "multivariate or rule-based synthetic label generation."
            ),
        }

        if not feature_df.empty:
            rows.extend(feature_df.to_dict(orient="records"))

    return pd.DataFrame(rows), json_safe(summaries)


def counter_pattern_audit(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Inspect counter value ranges and repeated/reset-like patterns."""

    results = {}

    candidates = list(COUNTER_COLUMNS)

    for column in df.columns:
        normalized = normalize_name(column)

        if (
            "maintenance" in normalized
            and "synthetic" not in normalized
        ):
            candidates.append(column)

    candidates = list(dict.fromkeys(candidates))

    for column in candidates:
        if column not in df.columns:
            continue

        values = pd.to_numeric(df[column], errors="coerce").dropna()

        if values.empty:
            continue

        counts = values.value_counts()

        results[column] = {
            "count": int(values.count()),
            "unique_values": int(values.nunique()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std()) if len(values) > 1 else 0.0,
            "integer_percentage": numeric_precision(values)[
                "integer_percentage"
            ],
            "most_common_values": [
                {
                    "value": float(value),
                    "count": int(count),
                }
                for value, count in counts.head(15).items()
            ],
            "value_quantiles": {
                str(q): float(values.quantile(q))
                for q in [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
            },
        }

    return json_safe(results)


def compare_excel_csv(
    excel_df: pd.DataFrame,
    csv_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare common columns and common rows without modifying either file."""

    common_columns = sorted(
        set(excel_df.columns).intersection(csv_df.columns)
    )

    result = {
        "excel_rows": int(len(excel_df)),
        "csv_rows": int(len(csv_df)),
        "excel_columns": int(len(excel_df.columns)),
        "csv_columns": int(len(csv_df.columns)),
        "common_columns": common_columns,
        "excel_only_columns": sorted(
            set(excel_df.columns) - set(csv_df.columns)
        ),
        "csv_only_columns": sorted(
            set(csv_df.columns) - set(excel_df.columns)
        ),
    }

    if len(excel_df) == len(csv_df):
        comparisons = {}

        for column in common_columns:
            left = excel_df[column].reset_index(drop=True)
            right = csv_df[column].reset_index(drop=True)

            if pd.api.types.is_numeric_dtype(left) or pd.api.types.is_numeric_dtype(right):
                left_num = pd.to_numeric(left, errors="coerce")
                right_num = pd.to_numeric(right, errors="coerce")

                equal = (
                    left_num.fillna(-999999999)
                    == right_num.fillna(-999999999)
                )
            else:
                equal = (
                    left.astype("string").fillna("<NA>")
                    == right.astype("string").fillna("<NA>")
                )

            comparisons[column] = {
                "matching_rows": int(equal.sum()),
                "mismatching_rows": int((~equal).sum()),
                "match_percentage": round(
                    float(equal.mean() * 100),
                    3,
                ),
            }

        result["common_column_row_comparison"] = comparisons

    else:
        result["row_comparison_note"] = (
            "Row counts differ. Direct positional comparison was skipped."
        )

    return json_safe(result)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"Original Excel dataset not found: {EXCEL_PATH}"
        )

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Clean CSV dataset not found: {CSV_PATH}"
        )

    print("=" * 78)
    print("BAeHAL SYNTHETIC GENERATION AND PROVENANCE AUDIT")
    print("=" * 78)

    excel_df = pd.read_excel(EXCEL_PATH)
    csv_df = pd.read_csv(CSV_PATH)

    # Remove only fully empty rows for analysis. Preserve source files.
    excel_analysis = excel_df.dropna(how="all").copy()
    csv_analysis = csv_df.dropna(how="all").copy()

    print(f"Excel rows loaded: {len(excel_df)}")
    print(f"CSV rows loaded:   {len(csv_df)}")

    # 1. Workbook provenance.
    workbook_metadata = inspect_workbook_metadata(EXCEL_PATH)

    # 2. Dataset reconciliation.
    reconciliation = compare_excel_csv(
        excel_analysis,
        csv_analysis,
    )

    # 3. Numeric distributions and precision.
    numeric_profiles = numeric_profile(excel_analysis)

    precision_report = {
        column: numeric_precision(excel_analysis[column])
        for column in excel_analysis.select_dtypes(
            include=[np.number]
        ).columns
    }

    # 4. Repeated rows and repeated sensor combinations.
    numeric_columns = [
        column
        for column in excel_analysis.select_dtypes(
            include=[np.number]
        ).columns
        if column not in EXCLUDED_NUMERIC_COLUMNS
    ]

    duplicate_report = {
        "exact_duplicate_rows": int(
            excel_analysis.duplicated().sum()
        ),
        "duplicate_numeric_sensor_profiles": int(
            excel_analysis.duplicated(
                subset=numeric_columns
            ).sum()
        ) if numeric_columns else None,
        "numeric_columns_checked": numeric_columns,
    }

    # 5. Equipment ID profile similarity.
    equipment_column = find_column(
        list(excel_analysis.columns),
        [EQUIPMENT_ID_COLUMN],
    )

    if equipment_column and numeric_columns:
        pair_df, similarity_summary = equipment_distribution_similarity(
            excel_analysis,
            numeric_columns,
            equipment_column,
        )
    else:
        pair_df = pd.DataFrame()
        similarity_summary = {
            "status": "Equipment ID or numeric features unavailable."
        }

    # 6. Synthetic label relationships.
    label_relationship_df, label_relationship_summary = (
        label_relationship_audit(excel_analysis)
    )

    # 7. Counter distributions.
    counter_report = counter_pattern_audit(excel_analysis)

    # 8. Categorical distribution summary.
    categorical_summary = {}

    for column in excel_analysis.select_dtypes(
        include=["object", "category", "string"]
    ).columns:
        counts = (
            excel_analysis[column]
            .astype("string")
            .value_counts(dropna=False)
            .head(30)
        )

        categorical_summary[column] = {
            "unique_values": int(
                excel_analysis[column].nunique(dropna=True)
            ),
            "top_values": {
                str(key): int(value)
                for key, value in counts.items()
            },
        }

    # 9. PDF discovery and inspection.
    pdf_report = inspect_pdf_files(EXTERNAL_DIR)

    # 10. Final summary and caveats.
    final_report = {
        "audit_name": (
            "BAeHAL Synthetic Generation and Provenance Audit"
        ),
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_files": {
            "excel": str(EXCEL_PATH),
            "csv": str(CSV_PATH),
        },
        "read_only": True,
        "production_models_modified": False,
        "workbook_metadata": workbook_metadata,
        "dataset_reconciliation": reconciliation,
        "duplicate_patterns": duplicate_report,
        "equipment_profile_similarity": similarity_summary,
        "synthetic_label_relationships": label_relationship_summary,
        "counter_distributions": counter_report,
        "pdf_documentation": pdf_report,
        "interpretation": [
            (
                "Repeated values, rounding patterns, similar distributions, "
                "or label correlations are indicators for investigation, "
                "not proof of synthetic generation."
            ),
            (
                "Workbook metadata can be missing, altered, or inherited "
                "from another file. It is not independent provenance."
            ),
            (
                "A PDF describing a synthetic dataset is relevant evidence "
                "only if its contents and relationship to these exact files "
                "can be established."
            ),
            (
                "The existing synthetic labels must not be treated as "
                "verified real-world failure ground truth."
            ),
        ],
    }

    # Write reports.
    numeric_profiles.to_csv(
        REPORT_DIR / "baehal_numeric_profiles.csv",
        index=False,
    )

    label_relationship_df.to_csv(
        REPORT_DIR / "baehal_synthetic_label_relationships.csv",
        index=False,
    )

    pair_df.to_csv(
        REPORT_DIR / "baehal_equipment_profile_similarity.csv",
        index=False,
    )

    write_json(
        REPORT_DIR / "baehal_workbook_metadata.json",
        workbook_metadata,
    )

    write_json(
        REPORT_DIR / "baehal_numeric_precision.json",
        precision_report,
    )

    write_json(
        REPORT_DIR / "baehal_duplicate_patterns.json",
        duplicate_report,
    )

    write_json(
        REPORT_DIR / "baehal_counter_distributions.json",
        counter_report,
    )

    write_json(
        REPORT_DIR / "baehal_pdf_documentation.json",
        {"pdf_files": pdf_report},
    )

    write_json(
        REPORT_DIR / "baehal_synthetic_generation_provenance_report.json",
        final_report,
    )

    print("\nAUDIT COMPLETE")
    print("-" * 78)
    print(f"Report directory: {REPORT_DIR}")
    print(f"Numeric features profiled: {len(numeric_profiles)}")
    print(f"PDF files discovered: {len(pdf_report)}")
    print(
        "Equipment profile pairs evaluated: "
        f"{len(pair_df)}"
    )
    print(
        "Synthetic label relationship rows: "
        f"{len(label_relationship_df)}"
    )
    print("\nNo source dataset or production model was modified.")


if __name__ == "__main__":
    main()
