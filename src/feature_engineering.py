
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional features from existing property data.

    The original DataFrame remains unchanged.
    """

    required_columns = [
        "BHK",
        "Size_sqft",
        "Metro_Distance_km",
        "School_Distance_km",
        "Hospital_Distance_km",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    result = df.copy()

    # 1. Average area available per bedroom
    result["Area_per_BHK"] = (
        result["Size_sqft"] / result["BHK"]
    )

    # 2. Average distance to important facilities
    distance_columns = [
        "Metro_Distance_km",
        "School_Distance_km",
        "Hospital_Distance_km",
    ]

    result["Average_Access_Distance_km"] = (
        result[distance_columns].mean(axis=1)
    )

    # 3. Distance to the nearest important facility
    result["Nearest_Access_Distance_km"] = (
        result[distance_columns].min(axis=1)
    )

    return result
