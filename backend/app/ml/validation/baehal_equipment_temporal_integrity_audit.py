
"""
BAeHAL Equipment Identity and Temporal Integrity Audit.

Read-only inputs:
    ml_data/external_datasets/BAeHAL EQUIPMENTS input data_dataset500.xlsx
    ml_data/external_datasets/bae_clean.csv

Writes audit reports only to:
    ml_artifacts/reports/baehal_temporal_integrity/

Does not:
    - Train or modify models
    - Modify source datasets
    - Modify model registries or configurations
    - Use synthetic labels as ground truth
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


# backend/app/ml/validation/<this file>
BACKEND_DIR = Path(__file__).resolve().parents[3]

DATA_DIR = BACKEND_DIR / "ml_data" / "external_datasets"
REPORT_DIR = (
    BACKEND_DIR
    / "ml_artifacts"
    / "reports"
    / "baehal_temporal_integrity"
)

EXCEL_PATH = DATA_DIR / "BAeHAL EQUIPMENTS input data_dataset500.xlsx"
CSV_PATH = DATA_DIR / "bae_clean.csv"

ID_COLUMNS = [
    "record_id",
    "equipment_id",
    "equipment_type",
    "subsystem",
]

SENSOR_COLUMNS = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_kpa",
    "voltage_v",
    "current_a",
    "rotational_speed_rpm",
    "frequency_hz",
    "flow_rate_l_min",
    "operating_hours",
    "load_percent",
    "acceleration_x_m_s2",
    "acceleration_y_m_s2",
    "acceleration_z_m_s2",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

TIMESTAMP_COLUMN = "timestamp_utc"
MAINTENANCE_COLUMN = "days_since_maintenance"


def json_safe(value):
    """Convert pandas/numpy values into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, list):
        return [json_safe(v) for v in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if pd.isna(value):
        return None

    return value


def write_csv(df, filename):
    path = REPORT_DIR / filename
    df.to_csv(path, index=False)
    print(f"Created: {path}")


def write_json(data, filename):
    path = REPORT_DIR / filename
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            json_safe(data),
            file,
            indent=4,
            ensure_ascii=False,
        )
    print(f"Created: {path}")


def require_columns(df, columns, dataset_name):
    missing = [column for column in columns if column not in df.columns]

    if missing:
        print(
            f"WARNING: {dataset_name} is missing columns: {missing}"
        )

    return [column for column in columns if column in df.columns]


def load_sources():
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"Excel file not found: {EXCEL_PATH}")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    excel = pd.read_excel(EXCEL_PATH)
    clean = pd.read_csv(CSV_PATH)

    # Preserve source row positions. Do not silently remove records.
    excel.insert(0, "_source_row_number", np.arange(2, len(excel) + 2))
    clean.insert(0, "_source_row_number", np.arange(2, len(clean) + 2))

    return excel, clean


def audit_record_counts(excel, clean):
    """Reconcile workbook and cleaned CSV row counts."""
    excel_timestamp_valid = (
        pd.to_datetime(
            excel[TIMESTAMP_COLUMN],
            errors="coerce",
            utc=True,
        ).notna()
        if TIMESTAMP_COLUMN in excel.columns
        else pd.Series(False, index=excel.index)
    )

    clean_timestamp_valid = (
        pd.to_datetime(
            clean[TIMESTAMP_COLUMN],
            errors="coerce",
            utc=True,
        ).notna()
        if TIMESTAMP_COLUMN in clean.columns
        else pd.Series(False, index=clean.index)
    )

    summary = {
        "excel_file": str(EXCEL_PATH),
        "clean_csv_file": str(CSV_PATH),
        "excel_total_rows": len(excel),
        "csv_total_rows": len(clean),
        "excel_valid_timestamp_rows": int(excel_timestamp_valid.sum()),
        "excel_invalid_or_missing_timestamp_rows": int(
            (~excel_timestamp_valid).sum()
        ),
        "csv_valid_timestamp_rows": int(clean_timestamp_valid.sum()),
        "csv_invalid_or_missing_timestamp_rows": int(
            (~clean_timestamp_valid).sum()
        ),
        "excel_duplicate_record_id_count": None,
        "csv_duplicate_record_id_count": None,
        "excel_missing_record_id_count": None,
        "csv_missing_record_id_count": None,
        "common_columns": sorted(
            set(excel.columns).intersection(clean.columns)
            - {"_source_row_number"}
        ),
        "excel_only_columns": sorted(
            set(excel.columns) - set(clean.columns)
            - {"_source_row_number"}
        ),
        "csv_only_columns": sorted(
            set(clean.columns) - set(excel.columns)
            - {"_source_row_number"}
        ),
    }

    for frame, prefix in [(excel, "excel"), (clean, "csv")]:
        if "record_id" in frame.columns:
            summary[f"{prefix}_duplicate_record_id_count"] = int(
                frame["record_id"].duplicated(keep=False).sum()
            )
            summary[f"{prefix}_missing_record_id_count"] = int(
                frame["record_id"].isna().sum()
            )

    # Compare common columns row-by-row where row counts permit it.
    common = summary["common_columns"]
    row_comparison = {
        "same_row_count": len(excel) == len(clean),
        "compared_common_columns": common,
        "row_by_row_comparison_possible": len(excel) == len(clean),
        "columns_with_differences": [],
    }

    if len(excel) == len(clean):
        for column in common:
            left = excel[column].reset_index(drop=True)
            right = clean[column].reset_index(drop=True)

            if column == TIMESTAMP_COLUMN:
                left = pd.to_datetime(left, errors="coerce", utc=True)
                right = pd.to_datetime(right, errors="coerce", utc=True)
                equal = left.equals(right)
            elif pd.api.types.is_numeric_dtype(left) or pd.api.types.is_numeric_dtype(right):
                left_num = pd.to_numeric(left, errors="coerce")
                right_num = pd.to_numeric(right, errors="coerce")
                equal = np.array_equal(
                    left_num.to_numpy(dtype=float),
                    right_num.to_numpy(dtype=float),
                    equal_nan=True,
                )
            else:
                left_text = left.astype("string").fillna("<NA>")
                right_text = right.astype("string").fillna("<NA>")
                equal = left_text.equals(right_text)

            if not equal:
                row_comparison["columns_with_differences"].append(column)

    summary["row_by_row_comparison"] = row_comparison

    return summary


def audit_equipment_identity(df):
    """Check whether equipment IDs map consistently to equipment metadata."""
    required = require_columns(
        df,
        ["equipment_id", "equipment_type", "subsystem"],
        "Excel workbook",
    )

    if "equipment_id" not in required:
        return pd.DataFrame(), {
            "status": "Cannot assess: equipment_id column missing"
        }

    work = df.copy()

    for column in ["equipment_type", "subsystem"]:
        if column not in work.columns:
            work[column] = pd.NA

    grouped = work.groupby("equipment_id", dropna=False)

    records = []

    for equipment_id, group in grouped:
        type_values = sorted(
            group["equipment_type"].dropna().astype(str).unique().tolist()
        )
        subsystem_values = sorted(
            group["subsystem"].dropna().astype(str).unique().tolist()
        )

        records.append({
            "equipment_id": equipment_id,
            "record_count": len(group),
            "unique_equipment_type_count": len(type_values),
            "equipment_types": " | ".join(type_values),
            "unique_subsystem_count": len(subsystem_values),
            "subsystems": " | ".join(subsystem_values),
            "equipment_type_mapping_consistent": len(type_values) <= 1,
            "subsystem_mapping_consistent": len(subsystem_values) <= 1,
            "missing_equipment_type_count": int(
                group["equipment_type"].isna().sum()
            ),
            "missing_subsystem_count": int(
                group["subsystem"].isna().sum()
            ),
        })

    mapping = pd.DataFrame(records)

    summary = {
        "unique_equipment_ids": int(work["equipment_id"].nunique(dropna=True)),
        "missing_equipment_id_rows": int(work["equipment_id"].isna().sum()),
        "equipment_ids_with_multiple_types": int(
            (mapping["unique_equipment_type_count"] > 1).sum()
        ),
        "equipment_ids_with_multiple_subsystems": int(
            (mapping["unique_subsystem_count"] > 1).sum()
        ),
        "interpretation": (
            "Multiple types or subsystems per ID require source clarification. "
            "They may indicate unstable identifiers, mixed records, or a "
            "non-asset meaning for equipment_id."
        ),
    }

    return mapping, summary


def audit_timestamps(df):
    """Inspect timestamp validity, source ordering, and per-ID intervals."""
    required = require_columns(
        df,
        ["equipment_id", TIMESTAMP_COLUMN],
        "Excel workbook",
    )

    if TIMESTAMP_COLUMN not in required or "equipment_id" not in required:
        return pd.DataFrame(), pd.DataFrame(), {
            "status": "Cannot assess: equipment_id or timestamp column missing"
        }

    work = df.copy()
    work["_parsed_timestamp"] = pd.to_datetime(
        work[TIMESTAMP_COLUMN],
        errors="coerce",
        utc=True,
    )

    work["_timestamp_valid"] = work["_parsed_timestamp"].notna()

    # Check timestamp order as the rows appear in the source workbook.
    original_order_rows = []

    for equipment_id, group in work.groupby("equipment_id", dropna=False):
        valid = group.dropna(subset=["_parsed_timestamp"]).sort_values(
            "_source_row_number"
        )

        original_times = valid["_parsed_timestamp"]
        original_deltas = original_times.diff().dt.total_seconds() / 3600

        original_order_rows.append({
            "equipment_id": equipment_id,
            "valid_timestamp_count": len(valid),
            "source_order_negative_time_steps": int(
                (original_deltas < 0).sum()
            ),
            "source_order_zero_time_steps": int(
                (original_deltas == 0).sum()
            ),
            "source_order_positive_time_steps": int(
                (original_deltas > 0).sum()
            ),
            "source_order_is_chronological": bool(
                (original_deltas.dropna() >= 0).all()
            ),
        })

    source_order = pd.DataFrame(original_order_rows)

    # Calculate time gaps after sorting by timestamp.
    sorted_work = work.dropna(
        subset=["_parsed_timestamp"]
    ).sort_values(["equipment_id", "_parsed_timestamp"])

    sorted_work["_gap_hours"] = (
        sorted_work.groupby("equipment_id")["_parsed_timestamp"]
        .diff()
        .dt.total_seconds()
        / 3600
    )

    interval_rows = []

    for equipment_id, group in sorted_work.groupby("equipment_id"):
        gaps = group["_gap_hours"].dropna()

        interval_rows.append({
            "equipment_id": equipment_id,
            "valid_records": len(group),
            "first_timestamp_utc": group["_parsed_timestamp"].min(),
            "last_timestamp_utc": group["_parsed_timestamp"].max(),
            "median_gap_hours": gaps.median() if len(gaps) else np.nan,
            "maximum_gap_hours": gaps.max() if len(gaps) else np.nan,
            "minimum_gap_hours": gaps.min() if len(gaps) else np.nan,
            "gaps_over_24_hours": int((gaps > 24).sum()),
            "gaps_over_7_days": int((gaps > 168).sum()),
            "duplicate_timestamp_steps": int((gaps == 0).sum()),
        })

    intervals = pd.DataFrame(interval_rows)

    summary = {
        "total_rows": len(work),
        "valid_timestamp_rows": int(work["_timestamp_valid"].sum()),
        "invalid_or_missing_timestamp_rows": int(
            (~work["_timestamp_valid"]).sum()
        ),
        "earliest_timestamp_utc": work["_parsed_timestamp"].min(),
        "latest_timestamp_utc": work["_parsed_timestamp"].max(),
        "equipment_ids_with_source_order_time_reversals": int(
            (~source_order["source_order_is_chronological"]).sum()
        ) if len(source_order) else 0,
        "note": (
            "Chronological ordering is checked against workbook row order. "
            "Large time gaps indicate sparse observations, not necessarily "
            "invalid timestamps."
        ),
    }

    return source_order, intervals, summary


def audit_sensor_deltas(df):
    """Calculate consecutive sensor changes per equipment ID."""
    required = require_columns(
        df,
        ["equipment_id", TIMESTAMP_COLUMN],
        "Excel workbook",
    )

    if "equipment_id" not in required or TIMESTAMP_COLUMN not in required:
        return pd.DataFrame(), {
            "status": "Cannot assess: equipment_id or timestamp missing"
        }

    features = [
        column for column in SENSOR_COLUMNS
        if column in df.columns
    ]

    if not features:
        return pd.DataFrame(), {
            "status": "Cannot assess: no configured sensor columns found"
        }

    work = df.copy()
    work["_parsed_timestamp"] = pd.to_datetime(
        work[TIMESTAMP_COLUMN],
        errors="coerce",
        utc=True,
    )

    work = work.dropna(
        subset=["equipment_id", "_parsed_timestamp"]
    ).sort_values(["equipment_id", "_parsed_timestamp"])

    for column in features:
        work[column] = pd.to_numeric(work[column], errors="coerce")

    grouped = work.groupby("equipment_id", sort=False)

    work["_time_gap_hours"] = (
        grouped["_parsed_timestamp"]
        .diff()
        .dt.total_seconds()
        / 3600
    )

    output = pd.DataFrame({
        "source_row_number": work["_source_row_number"],
        "equipment_id": work["equipment_id"],
        "timestamp_utc": work["_parsed_timestamp"],
        "time_gap_hours": work["_time_gap_hours"],
    })

    for column in features:
        delta = grouped[column].diff()
        output[f"{column}_previous_value"] = grouped[column].shift(1)
        output[f"{column}_current_value"] = work[column]
        output[f"{column}_delta"] = delta
        output[f"{column}_absolute_delta"] = delta.abs()

    return output, {
        "sensor_features_examined": features,
        "rows_with_computed_temporal_deltas": len(output),
        "warning": (
            "Large changes are screening signals only. Without equipment "
            "specifications, operating context, and sampling guarantees, "
            "they cannot be classified as physically impossible."
        ),
    }


def audit_operating_hours(df):
    """Check operating-hour values and changes over elapsed time."""
    required = require_columns(
        df,
        ["equipment_id", TIMESTAMP_COLUMN, "operating_hours"],
        "Excel workbook",
    )

    if len(required) < 3:
        return pd.DataFrame(), {
            "status": "Cannot assess: required columns missing"
        }

    work = df.copy()
    work["_parsed_timestamp"] = pd.to_datetime(
        work[TIMESTAMP_COLUMN],
        errors="coerce",
        utc=True,
    )
    work["operating_hours"] = pd.to_numeric(
        work["operating_hours"],
        errors="coerce",
    )

    work = work.dropna(
        subset=["equipment_id", "_parsed_timestamp"]
    ).sort_values(["equipment_id", "_parsed_timestamp"])

    grouped = work.groupby("equipment_id", sort=False)

    work["previous_operating_hours"] = grouped[
        "operating_hours"
    ].shift(1)

    work["operating_hours_delta"] = (
        work["operating_hours"] - work["previous_operating_hours"]
    )

    work["elapsed_hours"] = (
        grouped["_parsed_timestamp"]
        .diff()
        .dt.total_seconds()
        / 3600
    )

    work["operating_hours_minus_elapsed_hours"] = (
        work["operating_hours_delta"] - work["elapsed_hours"]
    )

    work["operating_hours_decreased"] = (
        work["operating_hours_delta"] < 0
    )

    work["operating_hours_increased_faster_than_elapsed"] = (
        work["operating_hours_delta"] > work["elapsed_hours"] * 1.25
    )

    output_columns = [
        "_source_row_number",
        "equipment_id",
        "_parsed_timestamp",
        "operating_hours",
        "previous_operating_hours",
        "operating_hours_delta",
        "elapsed_hours",
        "operating_hours_minus_elapsed_hours",
        "operating_hours_decreased",
        "operating_hours_increased_faster_than_elapsed",
    ]

    output = work[output_columns].rename(columns={
        "_source_row_number": "source_row_number",
        "_parsed_timestamp": "timestamp_utc",
    })

    summary = {
        "negative_operating_hour_values": int(
            (work["operating_hours"] < 0).sum()
        ),
        "decrease_steps": int(
            work["operating_hours_decreased"].sum()
        ),
        "increase_faster_than_elapsed_steps": int(
            work["operating_hours_increased_faster_than_elapsed"].sum()
        ),
        "note": (
            "Operating-hour decreases can indicate meter resets, replacements, "
            "or inconsistent records. Increases faster than elapsed wall time "
            "may be possible for accumulated engine hours under some recording "
            "definitions. Confirm the source's measurement semantics."
        ),
    }

    return output, summary


def audit_maintenance_consistency(df):
    """Inspect days-since-maintenance values and consecutive changes."""
    required = require_columns(
        df,
        ["equipment_id", TIMESTAMP_COLUMN, MAINTENANCE_COLUMN],
        "Excel workbook",
    )

    if len(required) < 3:
        return pd.DataFrame(), {
            "status": (
                f"Cannot assess: required columns "
                f"equipment_id, {TIMESTAMP_COLUMN}, {MAINTENANCE_COLUMN} "
                "are not all present."
            )
        }

    work = df.copy()
    work["_parsed_timestamp"] = pd.to_datetime(
        work[TIMESTAMP_COLUMN],
        errors="coerce",
        utc=True,
    )
    work[MAINTENANCE_COLUMN] = pd.to_numeric(
        work[MAINTENANCE_COLUMN],
        errors="coerce",
    )

    work = work.dropna(
        subset=["equipment_id", "_parsed_timestamp"]
    ).sort_values(["equipment_id", "_parsed_timestamp"])

    grouped = work.groupby("equipment_id", sort=False)

    work["previous_days_since_maintenance"] = grouped[
        MAINTENANCE_COLUMN
    ].shift(1)

    work["days_since_maintenance_delta"] = (
        work[MAINTENANCE_COLUMN]
        - work["previous_days_since_maintenance"]
    )

    work["elapsed_days"] = (
        grouped["_parsed_timestamp"]
        .diff()
        .dt.total_seconds()
        / 86400
    )

    work["maintenance_counter_decreased"] = (
        work["days_since_maintenance_delta"] < 0
    )

    work["maintenance_counter_increased"] = (
        work["days_since_maintenance_delta"] > 0
    )

    output = work[[
        "_source_row_number",
        "equipment_id",
        "_parsed_timestamp",
        MAINTENANCE_COLUMN,
        "previous_days_since_maintenance",
        "days_since_maintenance_delta",
        "elapsed_days",
        "maintenance_counter_decreased",
        "maintenance_counter_increased",
    ]].rename(columns={
        "_source_row_number": "source_row_number",
        "_parsed_timestamp": "timestamp_utc",
    })

    summary = {
        "missing_maintenance_counter_rows": int(
            work[MAINTENANCE_COLUMN].isna().sum()
        ),
        "negative_maintenance_counter_rows": int(
            (work[MAINTENANCE_COLUMN] < 0).sum()
        ),
        "maintenance_counter_decrease_steps": int(
            work["maintenance_counter_decreased"].sum()
        ),
        "maintenance_counter_increase_steps": int(
            work["maintenance_counter_increased"].sum()
        ),
        "note": (
            "A decreasing days-since-maintenance counter may be consistent "
            "with a maintenance reset, but no maintenance event log or actual "
            "maintenance date is available here to verify that explanation."
        ),
    }

    return output, summary


def main():
    print("=" * 90)
    print("BAeHAL EQUIPMENT IDENTITY AND TEMPORAL INTEGRITY AUDIT")
    print("=" * 90)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    excel, clean = load_sources()

    print("\nLoaded source files")
    print("Excel rows:", len(excel))
    print("Clean CSV rows:", len(clean))
    print("Excel path:", EXCEL_PATH)
    print("CSV path:", CSV_PATH)

    # 1. Record count and row-level reconciliation.
    print("\n1. RECORD COUNT RECONCILIATION")
    reconciliation = audit_record_counts(excel, clean)
    write_json(
        reconciliation,
        "baehal_record_count_reconciliation.json",
    )
    print(json.dumps(json_safe(reconciliation), indent=2))

    # 2. Equipment ID/type/subsystem mapping.
    print("\n2. EQUIPMENT IDENTITY MAPPING")
    identity, identity_summary = audit_equipment_identity(excel)

    if not identity.empty:
        write_csv(
            identity,
            "baehal_equipment_identity_mapping.csv",
        )

    print(json.dumps(json_safe(identity_summary), indent=2))

    # 3. Timestamp validity and time gaps.
    print("\n3. TIMESTAMP INTEGRITY")
    source_order, timestamp_intervals, timestamp_summary = (
        audit_timestamps(excel)
    )

    if not source_order.empty:
        write_csv(
            source_order,
            "baehal_equipment_source_order_timestamps.csv",
        )

    if not timestamp_intervals.empty:
        write_csv(
            timestamp_intervals,
            "baehal_equipment_timestamp_integrity.csv",
        )

    print(json.dumps(json_safe(timestamp_summary), indent=2))

    # 4. Sensor changes over time.
    print("\n4. SENSOR TEMPORAL DELTAS")
    sensor_deltas, sensor_summary = audit_sensor_deltas(excel)

    if not sensor_deltas.empty:
        write_csv(
            sensor_deltas,
            "baehal_sensor_temporal_deltas.csv",
        )

    print(json.dumps(json_safe(sensor_summary), indent=2))

    # 5. Operating-hour consistency.
    print("\n5. OPERATING HOURS CONSISTENCY")
    operating_hours, operating_summary = audit_operating_hours(excel)

    if not operating_hours.empty:
        write_csv(
            operating_hours,
            "baehal_operating_hours_consistency.csv",
        )

    print(json.dumps(json_safe(operating_summary), indent=2))

    # 6. Maintenance counter consistency.
    print("\n6. MAINTENANCE COUNTER CONSISTENCY")
    maintenance, maintenance_summary = audit_maintenance_consistency(excel)

    if not maintenance.empty:
        write_csv(
            maintenance,
            "baehal_maintenance_consistency.csv",
        )

    print(json.dumps(json_safe(maintenance_summary), indent=2))

    # 7. Overall summary. Findings are observations, not automatic verdicts.
    report = {
        "audit_name": "BAeHAL Equipment Identity and Temporal Integrity Audit",
        "source_excel": str(EXCEL_PATH),
        "source_csv": str(CSV_PATH),
        "report_directory": str(REPORT_DIR),
        "source_files_modified": False,
        "models_trained_or_modified": False,
        "synthetic_labels_used_as_ground_truth": False,
        "record_reconciliation": reconciliation,
        "equipment_identity": identity_summary,
        "timestamp_integrity": timestamp_summary,
        "sensor_temporal_deltas": sensor_summary,
        "operating_hours_consistency": operating_summary,
        "maintenance_consistency": maintenance_summary,
        "limitations": [
            "No authoritative equipment master register was provided.",
            "No verified maintenance event log was provided.",
            "No sensor calibration records or equipment operating limits were provided.",
            "Temporal changes cannot be classified as physically impossible without equipment-specific specifications.",
            "This audit does not establish whether the source records are genuine or synthetic.",
            "Synthetic target columns are not used to validate equipment or sensor integrity.",
        ],
        "overall_status": (
            "INVESTIGATION_REQUIRED: do not promote this dataset to "
            "production model training based on this audit alone."
        ),
    }

    write_json(
        report,
        "baehal_equipment_temporal_integrity_report.json",
    )

    print("\n" + "=" * 90)
    print("AUDIT COMPLETE")
    print("Reports saved to:", REPORT_DIR)
    print("Source datasets modified: NO")
    print("Models modified: NO")
    print("=" * 90)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nAUDIT FAILED")
        print(f"{type(exc).__name__}: {exc}")
        sys.exit(1)
