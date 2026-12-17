from pathlib import Path
import joblib
import json

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

print("=" * 60)
print("TRAINED MODEL VERIFICATION")
print("=" * 60)

model_files = sorted(MODEL_DIR.glob("*.joblib"))

if not model_files:
    print("No exported models found.")

for file in model_files:

    try:
        model = joblib.load(file)

        print(f"\nModel: {file.name}")
        print(f"Type: {type(model).__name__}")
        print("Status: Loaded successfully")

    except Exception as error:

        print(f"\nModel: {file.name}")
        print(f"Status: FAILED - {error}")


metadata_path = MODEL_DIR / "project_metadata.json"

if metadata_path.exists():

    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)

    print("\nProject metadata loaded successfully.")

    print(
        "Classifier:",
        metadata.get("classifier_name")
    )

    print(
        "Classifier features:",
        metadata.get("classifier_features")
    )

else:

    print("\nProject metadata is missing.")