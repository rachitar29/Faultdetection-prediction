
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.dummy import DummyClassifier

from app.ml.algorithms import model_registry


class ModelRegistryOverwriteTests(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.registry_path = Path(self.temp_directory.name)

        self.registry_patch = patch.object(
            model_registry,
            "REGISTRY_DIR",
            self.registry_path
        )
        self.registry_patch.start()

        self.cache_patch = patch.object(
            model_registry,
            "clear_all_model_caches"
        )
        self.cache_patch.start()

    def tearDown(self):
        self.cache_patch.stop()
        self.registry_patch.stop()
        self.temp_directory.cleanup()

    @staticmethod
    def make_model():
        model = DummyClassifier(strategy="constant", constant=0)
        model.fit([[0], [1]], [0, 1])
        return model

    def save(self, name, model, overwrite=True):
        return model_registry.save_model_bundle(
            model_name=name,
            model=model,
            threshold=0.5,
            model_type="test_classifier",
            feature_names=["sensor_value"],
            metrics={"test_accuracy": 1.0},
            overwrite=overwrite
        )

    def test_new_model_can_be_saved_without_overwrite(self):
        result = self.save(
            "isolated_test_model",
            self.make_model(),
            overwrite=False
        )

        self.assertTrue(result["model_path"].exists())
        self.assertTrue(result["metadata_path"].exists())

    def test_no_overwrite_refuses_existing_model(self):
        self.save(
            "protected_test_model",
            self.make_model(),
            overwrite=False
        )

        metadata_path = (
            self.registry_path
            / "protected_test_model"
            / "metadata.json"
        )

        original_metadata = metadata_path.read_text(
            encoding="utf-8"
        )

        with self.assertRaises(FileExistsError):
            self.save(
                "protected_test_model",
                self.make_model(),
                overwrite=False
            )

        self.assertEqual(
            metadata_path.read_text(encoding="utf-8"),
            original_metadata
        )

    def test_legacy_default_still_allows_overwrite(self):
        self.save(
            "legacy_compatibility_model",
            self.make_model()
        )

        self.save(
            "legacy_compatibility_model",
            self.make_model()
        )

        metadata_path = (
            self.registry_path
            / "legacy_compatibility_model"
            / "metadata.json"
        )

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        self.assertEqual(
            metadata["model_name"],
            "legacy_compatibility_model"
        )

    def test_model_can_be_loaded_after_registration(self):
        self.save(
            "load_test_model",
            self.make_model(),
            overwrite=False
        )

        result = model_registry.load_model_bundle(
            "load_test_model"
        )

        self.assertIn("model", result)
        self.assertIn("metadata", result)
        self.assertEqual(
            result["metadata"]["model_type"],
            "test_classifier"
        )

    def test_invalid_overwrite_argument_is_rejected(self):
        with self.assertRaises(TypeError):
            self.save(
                "invalid_flag_model",
                self.make_model(),
                overwrite="false"
            )


if __name__ == "__main__":
    unittest.main()
