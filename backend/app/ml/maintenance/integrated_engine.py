
"""
Unified Equipment Prediction Engine.

Combines supervised failure prediction, optional anomaly detection,
risk assessment, optional SHAP explanations, and optional NASA C-MAPSS RUL.

AI4I and NASA C-MAPSS inputs remain separate.
RUL risk escalation uses project heuristics, not certified safety limits.
"""

from app.ml.maintenance.engine import predict_equipment_health

from app.ml.maintenance.anomaly_service import (
    detect_machine_anomalies,
    get_anomaly_flags,
)

from app.ml.maintenance.risk_assessment import (
    assess_equipment_risk,
)

from app.ml.maintenance.rul_prediction import (
    predict_single_machine_rul,
)


RISK_LEVELS = ["Low", "Medium", "High", "Critical"]

RUL_CATEGORY_TO_RISK = {
    "LOW": "Low",
    "MEDIUM": "Medium",
    "HIGH": "High",
    "CRITICAL": "Critical",
}

MAINTENANCE_ACTIONS = {
    "Low": (
        "Routine",
        "Continue routine monitoring and follow the "
        "manufacturer's maintenance schedule."
    ),
    "Medium": (
        "Moderate",
        "Increase monitoring frequency and review "
        "recent sensor readings."
    ),
    "High": (
        "High",
        "Arrange an equipment inspection and investigate "
        "the detected abnormal operating conditions."
    ),
    "Critical": (
        "Urgent",
        "Arrange urgent equipment inspection. Follow "
        "approved site safety procedures."
    ),
}


def apply_rul_risk_escalation(current_risk, rul_prediction):
    """Escalate risk based on RUL category; never reduce risk."""
    if current_risk not in RISK_LEVELS:
        raise ValueError(f"Unknown current risk level: {current_risk}")

    if not isinstance(rul_prediction, dict):
        raise TypeError("RUL prediction must be a dictionary.")

    category = rul_prediction.get("rul_category")

    if not isinstance(category, str):
        raise ValueError("RUL prediction has no valid rul_category.")

    category = category.strip().upper()

    if category not in RUL_CATEGORY_TO_RISK:
        raise ValueError(f"Unknown RUL category: {category}")

    rul_risk = RUL_CATEGORY_TO_RISK[category]

    current_index = RISK_LEVELS.index(current_risk)
    rul_index = RISK_LEVELS.index(rul_risk)

    final_risk = RISK_LEVELS[max(current_index, rul_index)]

    return {
        "risk_level_before_rul": current_risk,
        "rul_risk_level": rul_risk,
        "risk_level": final_risk,
        "rul_escalation_applied": final_risk != current_risk,
    }


def predict_equipment_condition(
    sensor_data,
    rul_sensor_data=None,
    include_anomaly=True,
    include_explanation=True,
):
    """
    Generate integrated equipment predictions.

    sensor_data:
        AI4I-compatible sensor readings.

    rul_sensor_data:
        Separate NASA C-MAPSS-compatible input.

    include_anomaly:
        Whether to run all three anomaly detectors.

    include_explanation:
        Whether to calculate SHAP explanations.

    Never pass AI4I sensor_data to the NASA RUL model.
    """

    if not isinstance(include_anomaly, bool):
        raise TypeError("include_anomaly must be a boolean.")

    if not isinstance(include_explanation, bool):
        raise TypeError("include_explanation must be a boolean.")

    # 1. Supervised failure prediction.
    prediction = predict_equipment_health(
        sensor_data,
        include_explanation=include_explanation,
    )

    if not isinstance(prediction, dict):
        raise ValueError(
            "Failure prediction returned an invalid result."
        )

    if "failure_probability" not in prediction:
        raise ValueError(
            "Failure prediction is missing failure_probability."
        )

    # 2. Optional anomaly detection.
    if include_anomaly:
        anomaly_results = detect_machine_anomalies(sensor_data)
        anomaly_flags = get_anomaly_flags(anomaly_results)
    else:
        anomaly_results = {}
        anomaly_flags = None

    # 3. Risk assessment. None explicitly means anomaly detection disabled.
    risk_assessment = assess_equipment_risk(
        failure_probability=prediction["failure_probability"],
        anomaly_results=anomaly_flags,
    )

    result = prediction.copy()

    result["classifier_risk_level"] = (
        risk_assessment["classifier_risk_level"]
    )
    result["risk_level"] = risk_assessment["overall_risk_level"]
    result["maintenance_priority"] = (
        risk_assessment["maintenance_priority"]
    )
    result["maintenance_recommendation"] = (
        risk_assessment["maintenance_recommendation"]
    )
    result["anomaly_results"] = anomaly_results
    result["anomaly_assessment"] = (
        risk_assessment["anomaly_assessment"]
    )
    result["risk_assessment_method"] = (
        risk_assessment["assessment_method"]
    )

    # 4. Optional NASA RUL prediction.
    if rul_sensor_data is not None:
        if not isinstance(rul_sensor_data, dict):
            raise TypeError(
                "rul_sensor_data must be a dictionary or None."
            )

        if not rul_sensor_data:
            raise ValueError(
                "rul_sensor_data cannot be an empty dictionary."
            )

        rul_result = predict_single_machine_rul(rul_sensor_data)

        if not isinstance(rul_result, dict):
            raise ValueError(
                "RUL prediction returned an invalid result."
            )

        escalation = apply_rul_risk_escalation(
            current_risk=result["risk_level"],
            rul_prediction=rul_result,
        )

        result["rul_prediction"] = rul_result
        result["rul_available"] = True
        result.update(escalation)

        if escalation["rul_escalation_applied"]:
            priority, recommendation = MAINTENANCE_ACTIONS[
                escalation["risk_level"]
            ]
            result["maintenance_priority"] = priority
            result["maintenance_recommendation"] = recommendation

        result["risk_assessment_method"] += (
            " RUL-based escalation heuristic also applied."
        )

    else:
        result["rul_prediction"] = None
        result["rul_available"] = False
        result["risk_level_before_rul"] = result["risk_level"]
        result["rul_risk_level"] = None
        result["rul_escalation_applied"] = False

    # 5. Explanation status.
    explanation_status = prediction.get(
        "explanation_status",
        "unavailable",
    )

    result["shap_explanation_status"] = explanation_status

    # 6. Component metadata.
    result["integrated_prediction"] = True
    result["prediction_components"] = {
        "failure_classification": True,
        "anomaly_detection": include_anomaly,
        "combined_risk_assessment": True,
        "shap_explanation": (
            include_explanation
            and explanation_status == "available"
        ),
        "remaining_useful_life": rul_sensor_data is not None,
        "rul_risk_escalation": rul_sensor_data is not None,
    }

    return result
