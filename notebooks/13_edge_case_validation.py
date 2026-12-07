
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_price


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


def expect_rejection(test_name, property_data, expected_message):
    try:
        predict_price(property_data)
    except (ValueError, TypeError) as error:
        assert expected_message in str(error), (
            f"{test_name}: Unexpected error: {error}"
        )
        print(f"{test_name} PASSED: Invalid input rejected.")
    else:
        raise AssertionError(f"{test_name} FAILED: Input was accepted.")


# Test 1: Negative parking
data = valid_property.copy()
data["Parking"] = -1
expect_rejection("Test 1", data, "Parking")


# Test 2: Invalid location rating
data = valid_property.copy()
data["Location_Rating"] = 11
expect_rejection("Test 2", data, "Location_Rating")


# Test 3: Invalid amenities score
data = valid_property.copy()
data["Amenities_Score"] = 0
expect_rejection("Test 3", data, "Amenities_Score")


# Test 4: Infinite numerical input
data = valid_property.copy()
data["Metro_Distance_km"] = float("inf")
expect_rejection("Test 4", data, "finite number")


# Test 5: Empty categorical input
data = valid_property.copy()
data["City"] = ""
expect_rejection("Test 5", data, "City")


# Test 6: Unknown category should be accepted
data = valid_property.copy()
data["City"] = "Unknown City"
data["Locality"] = "Unknown Locality"

prediction = predict_price(data)

assert prediction > 0
print("Test 6 PASSED: Unknown categories handled successfully.")


print("\nALL EDGE CASE TESTS PASSED")
