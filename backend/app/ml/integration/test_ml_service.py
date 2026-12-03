
"""
Central ML service interface.

Connects the integration layer to the existing unified
equipment prediction engine.

No model training or duplicate prediction logic is implemented here.
"""

from typing import Any, Dict, Union

from app.ml.integration.schemas import MLPredictionRequest
from app.ml.integration.response_formatter import (
    format_prediction_response,
)
from app.ml.maintenance.integrated_engine import (
    predict_equipment_condition,
)


class MLService:
    """Main interface for equipment ML predictions."""

    def predict(
        self,
        request: Union[MLPredictionRequest, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Generate an integrated equipment prediction.

        Required:
            sensor_data: AI4I-compatible sensor readings.

        Optional:
            equipment_id: Equipment identifier.
            rul_sensor_data: Separate NASA-compatible input.
            include_anomaly: Enable or disable anomaly detection.
            include_explanation: Enable or disable SHAP.
        """
        # STEP 1: VALIDATE REQUEST TYPE

        if isinstance(request, dict):
            request = MLPredictionRequest(**request)

        if not isinstance(request, MLPredictionRequest):
            raise TypeError(
                "Request must be an MLPredictionRequest "
                "or dictionary."
            )

        # STEP 2: VALIDATE COMPONENT FLAGS

        if not isinstance(request.include_anomaly, bool):
            raise TypeError(
                "include_anomaly must be a boolean."
            )

        if not isinstance(request.include_explanation, bool):
            raise TypeError(
                "include_explanation must be a boolean."
            )

        # STEP 3: VALIDATE SENSOR INPUT

        if not isinstance(request.sensor_data, dict):
            raise TypeError(
                "sensor_data must be a dictionary."
            )

        if not request.sensor_data:
            raise ValueError(
                "sensor_data cannot be empty."
            )

        if request.rul_sensor_data is not None:
            if not isinstance(request.rul_sensor_data, dict):
                raise TypeError(
                    "rul_sensor_data must be a dictionary or None."
                )

            if not request.rul_sensor_data:
                raise ValueError(
                    "rul_sensor_data cannot be an empty dictionary."
                )

        # STEP 4: CALL INTEGRATED ML ENGINE

        raw_prediction = predict_equipment_condition(
            sensor_data=request.sensor_data,
            rul_sensor_data=request.rul_sensor_data,
            include_anomaly=request.include_anomaly,
            include_explanation=request.include_explanation,
        )

        # STEP 5: VALIDATE ENGINE OUTPUT

        if not isinstance(raw_prediction, dict):
            raise TypeError(
                "The integrated prediction engine "
                "must return a dictionary."
            )

        # STEP 6: FORMAT RESPONSE

        formatted_response = format_prediction_response(
            prediction=raw_prediction,
            equipment_id=request.equipment_id,
        )

        return formatted_response


ml_service = MLService()
