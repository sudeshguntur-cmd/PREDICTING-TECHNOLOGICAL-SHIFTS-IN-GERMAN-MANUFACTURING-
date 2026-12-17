from fastapi import FastAPI, HTTPException, Body
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import sqlite3
import json
import math

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_german_rental_model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"
DATABASE_PATH = BASE_DIR / "german_housing.db"

app = FastAPI(
    title="German Rental Price Prediction API",
    description="Machine learning rental price estimation",
    version="2.0"
)

# Load trained model and metadata
model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    model_metadata = json.load(file)

features = list(model.feature_names_in_)
model_name = model_metadata["model_name"]

if features != model_metadata["features"]:
    raise RuntimeError("Model and metadata features do not match.")


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "German Rental Price Prediction API is running",
        "documentation": "/docs"
    }


# Health check
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": model_name,
        "feature_count": len(features)
    }


# Model metadata
@app.get("/metadata")
def metadata():
    return model_metadata


# Rental price prediction
@app.post("/predict")
def predict_rent(property_data: dict = Body(...)):

    missing_features = [
        feature for feature in features
        if feature not in property_data
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Missing required features",
                "missing_features": missing_features
            }
        )

    validated_data = {}

    # Validate numerical inputs
    for feature in model_metadata["numeric_features"]:

        value = property_data[feature]

        if value is None:
            validated_data[feature] = np.nan
            continue

        try:
            if isinstance(value, bool):
                raise ValueError()

            value = float(value)

            if not math.isfinite(value):
                raise ValueError()

        except (ValueError, TypeError):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid numerical value for {feature}"
            )

        validated_data[feature] = value

    # Validate categorical inputs
    for feature in model_metadata["categorical_features"]:

        value = property_data[feature]

        if value is None:
            value = "Unknown"

        if not isinstance(value, str):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid categorical value for {feature}"
            )

        validated_data[feature] = value

    # Validate essential property details
    living_space = validated_data["livingSpace"]
    rooms = validated_data["noRooms"]

    if not 10 <= living_space <= 300:
        raise HTTPException(
            status_code=400,
            detail="Living space must be between 10 and 300 m²."
        )

    if not 0 < rooms <= 15:
        raise HTTPException(
            status_code=400,
            detail="Number of rooms must be greater than 0 and at most 15."
        )

    # Validate geographical combination
    region = validated_data["regio1"]
    district = validated_data["regio2"]

    valid_districts = model_metadata["region_mapping"].get(
        region, []
    )

    if district not in valid_districts:
        raise HTTPException(
            status_code=400,
            detail="Invalid region and district combination."
        )

    try:

        input_data = pd.DataFrame(
            [validated_data],
            columns=features
        )

        prediction = float(
            model.predict(input_data)[0]
        )

        if not math.isfinite(prediction) or prediction < 0:
            raise ValueError("Invalid model prediction")

        prediction = round(prediction, 2)

        # Store prediction in SQLite
        with sqlite3.connect(DATABASE_PATH) as conn:

            conn.execute(
                """
                INSERT INTO prediction_logs (
                    region,
                    living_space,
                    number_of_rooms,
                    predicted_base_rent,
                    model_name
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"{region} / {district}",
                    living_space,
                    rooms,
                    prediction,
                    model_name
                )
            )

        return {
            "model": model_name,
            "predicted_monthly_base_rent": prediction,
            "currency": "EUR"
        }

    except Exception as error:

        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction processing failed."
        )


# Prediction history
@app.get("/history")
def prediction_history():

    with sqlite3.connect(DATABASE_PATH) as conn:

        history = pd.read_sql_query(
            """
            SELECT *
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT 10
            """,
            conn
        )

    return json.loads(
        history.to_json(orient="records")
    )


# City-specific rental market statistics
@app.get("/city-analysis")
def city_analysis():

    with sqlite3.connect(DATABASE_PATH) as conn:

        data = pd.read_sql_query(
            "SELECT * FROM city_analysis",
            conn
        )

    return json.loads(
        data.to_json(orient="records")
    )


# City-specific model performance
@app.get("/city-performance")
def city_performance():

    with sqlite3.connect(DATABASE_PATH) as conn:

        data = pd.read_sql_query(
            "SELECT * FROM city_model_performance",
            conn
        )

    return json.loads(
        data.to_json(orient="records")
    )