
"""
Equipment Risk Assessment Module.

Combines supervised failure probability with optional anomaly consensus.

Anomaly scores are not probabilities. Detector outputs are boolean flags
based on saved validation thresholds.

Risk escalation is a configurable project heuristic,
not an industrial safety standard.
"""

from datetime import datetime, timezone
import math

import numpy as np


RISK_LEVELS = ["Low", "Medium", "High", "Critical"]

FAILURE_PROBABILITY_THRESHOLDS = {
    "low": 0.25,
    "medium": 0.50,
    "high": 0.75,
}

ANOMALY_DETECTORS = [
    "Isolation Forest",
    "Local Outlier Factor",
    "One-Class SVM",
]


def classify_failure_probability(probability):
    """Classify equipment risk using failure probability."""
    try:
        probability = float(probability)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Failure probability must be numeric."
        ) from exc

    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(
            "Failure probability must be between 0 and 1."
        )

    if probability < FAILURE_PROBABILITY_THRESHOLDS["low"]:
        return "Low"

    if probability < FAILURE_PROBABILITY_THRESHOLDS["medium"]:
        return "Medium"

    if probability < FAILURE_PROBABILITY_THRESHOLDS["high"]:
        return "High"

    return "Critical"


def validate_anomaly_results(anomaly_results):
    """Validate explicit boolean results from all three detectors."""
    if not isinstance(anomaly_results, dict):
        raise TypeError(
            "Anomaly results must be a dictionary containing "
            "all three detector results."
        )

    missing = [
        name for name in ANOMALY_DETECTORS
        if name not in anomaly_results
    ]

    if missing:
        raise ValueError(
            "Incomplete anomaly assessment. Missing detector results: "
            + ", ".join(missing)
        )

    validated = {}

    for name in ANOMALY_DETECTORS:
        result = anomaly_results[name]

        if isinstance(result, dict):
            if "is_anomaly" not in result:
                raise ValueError(
                    f"{name} result is missing the 'is_anomaly' field."
                )
            result = result["is_anomaly"]

        if not isinstance(result, (bool, np.bool_)):
            raise ValueError(
                f"{name} anomaly result must be boolean."
            )

        validated[name] = bool(result)

    return validated


def determine_anomaly_status(anomaly_results):
    """Determine agreement between the three anomaly detectors."""
    anomaly_results = validate_anomaly_results(anomaly_results)

    detected_count = sum(anomaly_results.values())

    if detected_count == 0:
        consensus_level = "None"
        status = "No anomaly detector identified an anomaly."
    elif detected_count == 1:
        consensus_level = "Single"
        status = (
            "One anomaly detector identified unusual sensor behaviour."
        )
    elif detected_count == 2:
        consensus_level = "Majority"
        status = (
            "Two of three anomaly detectors identified unusual "
            "sensor behaviour."
        )
    else:
        consensus_level = "Unanimous"
        status = (
            "All three anomaly detectors identified unusual "
            "sensor behaviour."
        )

    return {
        "isolation_forest_anomaly": anomaly_results["Isolation Forest"],
        "lof_anomaly": anomaly_results["Local Outlier Factor"],
        "one_class_svm_anomaly": anomaly_results["One-Class SVM"],
        "detectors_flagged": detected_count,
        "total_detectors": len(ANOMALY_DETECTORS),
        "anomaly_consensus_level": consensus_level,
        "anomaly_consensus": status,
        "enabled": True,
    }


def classify_probability_input(probability):
    """Convert and validate probability input."""
    try:
        probability = float(probability)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Failure probability must be numeric."
        ) from exc

    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(
            "Failure probability must be between 0 and 1."
        )

    return probability


def assess_equipment_risk(
    failure_probability,
    anomaly_results=None,
):
    """
    Assess risk using classifier probability and optional anomaly results.

    anomaly_results=None means anomaly detection was intentionally disabled.
    A supplied dictionary must contain all three detector results.
    """

    failure_probability = classify_probability_input(
        failure_probability
    )

    classifier_risk = classify_failure_probability(
        failure_probability
    )

    if anomaly_results is None:
        anomaly_info = {
            "enabled": False,
            "detectors_flagged": 0,
            "total_detectors": 0,
            "anomaly_consensus_level": "Disabled",
            "anomaly_consensus": (
                "Anomaly detection was not requested. "
                "Risk is based on supervised failure probability only."
            ),
        }
        overall_risk = classifier_risk

        assessment_method = (
            "Supervised failure probability only; anomaly detection disabled."
        )

    else:
        anomaly_info = determine_anomaly_status(anomaly_results)

        overall_risk = classifier_risk

        if anomaly_info["detectors_flagged"] >= 2:
            current_index = RISK_LEVELS.index(classifier_risk)
            overall_risk = RISK_LEVELS[
                min(current_index + 1, len(RISK_LEVELS) - 1)
            ]

        assessment_method = (
            "Supervised failure probability with "
            "three-detector majority-consensus "
            "anomaly escalation heuristic."
        )

    priority_map = {
        "Low": "Routine",
        "Medium": "Moderate",
        "High": "High",
        "Critical": "Urgent",
    }

    action_map = {
        "Low": (
            "Continue routine monitoring and follow "
            "the manufacturer's maintenance schedule."
        ),
        "Medium": (
            "Increase monitoring frequency and review "
            "recent sensor readings."
        ),
        "High": (
            "Arrange an equipment inspection and investigate "
            "the detected abnormal operating conditions."
        ),
        "Critical": (
            "Arrange urgent equipment inspection. Follow "
            "approved site safety procedures."
        ),
    }

    return {
        "classifier_risk_level": classifier_risk,
        "overall_risk_level": overall_risk,
        "failure_probability": round(failure_probability, 4),
        "failure_probability_percent": round(
            failure_probability * 100, 2
        ),
        "anomaly_assessment": anomaly_info,
        "maintenance_priority": priority_map[overall_risk],
        "maintenance_recommendation": action_map[overall_risk],
        "assessment_method": assessment_method,
        "assessment_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }
