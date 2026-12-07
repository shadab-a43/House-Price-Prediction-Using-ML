
from pathlib import Path
import sys

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_price


# Valid sample property
valid_property = {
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


# Test 1: Valid input
prediction = predict_price(valid_property)
assert prediction > 0
print("Test 1 PASSED: Valid input accepted.")


# Test 2: Missing feature
invalid_property = valid_property.copy()
del invalid_property["City"]

try:
    predict_price(invalid_property)
    raise AssertionError("Missing feature was not rejected.")
except ValueError as error:
    assert "Missing required features" in str(error)

print("Test 2 PASSED: Missing feature rejected.")


# Test 3: Invalid BHK
invalid_property = valid_property.copy()
invalid_property["BHK"] = 0

try:
    predict_price(invalid_property)
    raise AssertionError("Invalid BHK was not rejected.")
except ValueError as error:
    assert "BHK" in str(error)

print("Test 3 PASSED: Invalid BHK rejected.")


# Test 4: Negative size
invalid_property = valid_property.copy()
invalid_property["Size_sqft"] = -500

try:
    predict_price(invalid_property)
    raise AssertionError("Negative size was not rejected.")
except ValueError as error:
    assert "Size_sqft" in str(error)

print("Test 4 PASSED: Negative size rejected.")


# Test 5: Negative distance
invalid_property = valid_property.copy()
invalid_property["Metro_Distance_km"] = -2

try:
    predict_price(invalid_property)
    raise AssertionError("Negative distance was not rejected.")
except ValueError as error:
    assert "cannot be negative" in str(error)

print("Test 5 PASSED: Negative distance rejected.")


# Test 6: Invalid year
invalid_property = valid_property.copy()
invalid_property["Year_Built"] = 1800

try:
    predict_price(invalid_property)
    raise AssertionError("Invalid year was not rejected.")
except ValueError as error:
    assert "Year_Built" in str(error)

print("Test 6 PASSED: Invalid year rejected.")


print("\nALL INPUT VALIDATION TESTS PASSED")
