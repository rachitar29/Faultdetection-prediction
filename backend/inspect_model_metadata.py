import joblib
from pathlib import Path

model_dir = Path("ml_artifacts/trained_models")

for file in sorted(model_dir.glob("*.joblib")):
    bundle = joblib.load(file)

    print("\n" + "=" * 70)
    print("MODEL:", file.name)
    print("FEATURES:", bundle.get("features"))
    print("THRESHOLD SOURCE:", bundle.get("threshold_source"))
    print("VALIDATION METRICS:", bundle.get("validation_metrics"))
    print("THRESHOLD:", bundle.get("threshold"))

    model = bundle.get("model")
    if model and hasattr(model, "named_steps"):
        detector = model.named_steps.get("detector")
        classifier = model.named_steps.get("classifier")
        estimator = detector if detector is not None else classifier

        if estimator is not None:
            print("ESTIMATOR:", type(estimator).__name__)
            print("CLASSES:", getattr(estimator, "classes_", "Not available"))
