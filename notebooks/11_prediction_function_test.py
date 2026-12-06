
from pathlib import Path
import sys

import numpy as np


# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_price


# Sample property data
sample_property = {
    "City": "Mumbai",
    "Locality": "Andheri",
    "Property_Type": "Apartment",
    "BHK": 3,
    "Size_sqft": 1500,
    "Year_Built": 2018,
    "Furnishing_Status": "Furnished",
    "Parking": 1,
    "Metro_Distance_km": 1.5,
    "School_Distance_km": 2.0,
    "Hospital_Distance_km": 1.0,
    "Location_Rating": 8,
    "Amenities_Score": 7,
}


# Generate prediction
predicted_price = predict_price(sample_property)


# Validate prediction
assert isinstance(predicted_price, float)
assert np.isfinite(predicted_price)
assert predicted_price > 0


print("=" * 45)
print("PREDICTION FUNCTION TEST")
print("=" * 45)

print(f"Input features: {len(sample_property)}")
print(f"Predicted price: {predicted_price:,.2f}")

print("\nPrediction is a valid positive number.")
print("\nPREDICTION FUNCTION TEST PASSED")
