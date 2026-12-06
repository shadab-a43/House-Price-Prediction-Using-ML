
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_gradient_boosting.joblib"


# Required model features
FEATURE_COLUMNS = [
    "City",
    "Locality",
    "Property_Type",
    "BHK",
    "Size_sqft",
    "Year_Built",
    "Furnishing_Status",
    "Parking",
    "Metro_Distance_km",
    "School_Distance_km",
    "Hospital_Distance_km",
    "Location_Rating",
    "Amenities_Score",
]

NUMERICAL_FEATURES = [
    "BHK",
    "Size_sqft",
    "Year_Built",
    "Parking",
    "Metro_Distance_km",
    "School_Distance_km",
    "Hospital_Distance_km",
    "Location_Rating",
    "Amenities_Score",
]

CATEGORICAL_FEATURES = [
    "City",
    "Locality",
    "Property_Type",
    "Furnishing_Status",
]


# Load trained model
model = joblib.load(MODEL_PATH)


def validate_property_data(property_data: dict) -> None:
    """Validate all required property inputs."""

    if not isinstance(property_data, dict):
        raise TypeError("Property data must be provided as a dictionary.")

    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in property_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Validate categorical inputs
    for feature in CATEGORICAL_FEATURES:
        value = property_data[feature]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{feature} must be a non-empty text value."
            )

    # Validate numerical inputs
    for feature in NUMERICAL_FEATURES:
        value = property_data[feature]

        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{feature} must be numeric.")

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{feature} must be numeric.")

        if not np.isfinite(numeric_value):
            raise ValueError(
                f"{feature} must be a finite number."
            )

    # Logical range checks
    if float(property_data["BHK"]) < 1:
        raise ValueError("BHK must be at least 1.")

    if float(property_data["BHK"]) > 5:
        raise ValueError("BHK must not exceed 5.")

    if float(property_data["Size_sqft"]) <= 0:
        raise ValueError("Size_sqft must be greater than 0.")

    year = float(property_data["Year_Built"])

    if not year.is_integer() or not 1900 <= year <= 2026:
        raise ValueError("Year_Built must be a whole year between 1900 and 2026.")

    parking = float(property_data["Parking"])

    if not parking.is_integer() or not 0 <= parking <= 3:
        raise ValueError("Parking must be a whole number between 0 and 3.")

    for feature in [
        "Metro_Distance_km",
        "School_Distance_km",
        "Hospital_Distance_km",
    ]:
        if float(property_data[feature]) < 0:
            raise ValueError(f"{feature} cannot be negative.")

    for feature in ["Location_Rating", "Amenities_Score"]:
        value = float(property_data[feature])

        if not value.is_integer() or not 1 <= value <= 10:
            raise ValueError(
                f"{feature} must be a whole number between 1 and 10."
            )


def predict_price(property_data: dict) -> float:
    """Predict property price after validating input data."""

    validate_property_data(property_data)

    input_data = pd.DataFrame(
        [property_data],
        columns=FEATURE_COLUMNS,
    )

    prediction = model.predict(input_data)

    predicted_price = float(prediction[0])

    if not np.isfinite(predicted_price) or predicted_price <= 0:
        raise ValueError("Model generated an invalid price prediction.")

    return predicted_price
