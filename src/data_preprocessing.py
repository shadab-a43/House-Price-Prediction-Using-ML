
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. Define Feature Columns
# --------------------------------------------------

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

TARGET_COLUMN = "Price"


def build_preprocessor():
    """
    Creates a fresh preprocessing pipeline.

    Fit only on training data to prevent data leakage.
    """

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return preprocessor
