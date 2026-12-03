import joblib
from pathlib import Path

model_dir = Path("ml_artifacts/trained_models")

for file in sorted(model_dir.glob("*.joblib")):
    print("\n" + "=" * 65)
    print("FILE:", file.name)

    try:
        bundle = joblib.load(file)

        if isinstance(bundle, dict):
            print("Bundle keys:", list(bundle.keys()))

            for key in ("model_name", "model_type", "threshold"):
                print(f"{key}:", bundle.get(key))

            model = bundle.get("model")
            print("Model class:", type(model).__name__ if model is not None else None)

            if model is not None and hasattr(model, "named_steps"):
                print("Pipeline steps:", list(model.named_steps.keys()))
        else:
            print("Object type:", type(bundle).__name__)

    except Exception as exc:
        print("LOAD ERROR:", repr(exc))
