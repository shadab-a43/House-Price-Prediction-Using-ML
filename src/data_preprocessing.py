
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


def build_preprocessor(additional_numerical_features=None):
    """
    Creates a fresh preprocessing pipeline.

    Additional numerical features can be supplied when needed.
    The pipeline must be fitted only on training data.
    """

    numerical_features = NUMERICAL_FEATURES.copy()

    if additional_numerical_features:
        for feature in additional_numerical_features:
            if feature not in numerical_features:
                numerical_features.append(feature)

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
            (
                "numerical",
                numerical_pipeline,
                numerical_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor
