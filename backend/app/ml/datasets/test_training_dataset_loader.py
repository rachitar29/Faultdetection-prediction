
"""Isolated tests for the verified training dataset loader."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app.ml.datasets.training_dataset_loader import (
    DatasetValidationError,
    load_training_dataset,
)


class TestTrainingDatasetLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.dataset_path = self.root / "test_sensor_data.csv"
        self.config_path = self.root / "test_sensor_config.json"

        dataframe = pd.DataFrame({
            "sensor_value": [
                10, 12, 14, 16, 18, 20,
                22, 24, 26, 28, 30, 32,
            ],
            "machine_failure": [
                0, 1, 0, 1, 0, 1,
                0, 1, 0, 1, 0, 1,
            ],
        })

        dataframe.to_csv(self.dataset_path, index=False)

        config = {
            "dataset_type": "temporary_loader_test",
            "min_rows": 10,
            "required_columns": [
                "sensor_value",
                "machine_failure",
            ],
            "sensors": {
                "sensor_value": {
                    "enabled": True,
                    "min": 0,
                    "max": 100,
                }
            },
            "categorical_rules": {},
            "missing_value_policy": {
                "sensor_value": "reject",
            },
            "timestamp": {},
            "sensor_status": {},
            "target": {
                "column": "machine_failure",
                "allowed_values": [0, 1],
            },
            "identifier_columns": [],
        }

        self.config_path.write_text(
            json.dumps(config, indent=4),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_clean_direct_dataset_loads(self):
        result = load_training_dataset(
            dataset_path=self.dataset_path,
            config_path=self.config_path,
        )

        self.assertEqual(len(result["dataframe"]), 12)
        self.assertEqual(
            result["target_column"],
            "machine_failure",
        )
        self.assertEqual(
            result["dataset_type"],
            "temporary_loader_test",
        )
        self.assertEqual(
            result["provenance"]["source"],
            "direct_file",
        )
        self.assertEqual(len(result["dataset_sha256"]), 64)
        self.assertEqual(len(result["config_sha256"]), 64)
        self.assertTrue(
            result["validation_reports"]["standard"]["valid"]
        )
        self.assertTrue(
            result["validation_reports"]["configured"]["valid"]
        )

    def test_out_of_range_sensor_is_rejected(self):
        dataframe = pd.read_csv(self.dataset_path)
        dataframe.loc[0, "sensor_value"] = 500
        dataframe.to_csv(self.dataset_path, index=False)

        with self.assertRaises(DatasetValidationError):
            load_training_dataset(
                dataset_path=self.dataset_path,
                config_path=self.config_path,
            )

    def test_invalid_target_label_is_rejected(self):
        dataframe = pd.read_csv(self.dataset_path)
        dataframe.loc[0, "machine_failure"] = 5
        dataframe.to_csv(self.dataset_path, index=False)

        with self.assertRaises(DatasetValidationError):
            load_training_dataset(
                dataset_path=self.dataset_path,
                config_path=self.config_path,
            )

    def test_missing_config_is_rejected(self):
        missing_config = self.root / "missing.json"

        with self.assertRaises(FileNotFoundError):
            load_training_dataset(
                dataset_path=self.dataset_path,
                config_path=missing_config,
            )

    def test_dataset_id_cannot_be_mixed_with_direct_paths(self):
        with self.assertRaises(ValueError):
            load_training_dataset(
                dataset_id="some_dataset",
                dataset_path=self.dataset_path,
                config_path=self.config_path,
            )

    def test_direct_mode_requires_both_paths(self):
        with self.assertRaises(ValueError):
            load_training_dataset(
                dataset_path=self.dataset_path,
            )


if __name__ == "__main__":
    unittest.main()
