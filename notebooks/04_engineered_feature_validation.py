
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import build_preprocessor
from src.feature_engineering import add_engineered_features


# 1. Load dataset
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "Indian_House_Price_Dataset.csv"
)

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# 2. Separate features and target
X = df.drop(
    columns=[
        "Price",
        "Property_ID",
        "Property_Age",
    ]
)

y = df["Price"]


# 3. Train, validation and test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
)

print("\nDataset split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# 4. Generate engineered features
X_train_engineered = add_engineered_features(X_train)
X_val_engineered = add_engineered_features(X_val)


# 5. Model configuration
def build_model():
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )


# 6. Define experiments
experiments = [
    (
        "Baseline",
        X_train,
        X_val,
        [],
    ),
    (
        "With_Average_Access_Distance",
        X_train_engineered.drop(
            columns=[
                "Area_per_BHK",
                "Nearest_Access_Distance_km",
            ]
        ),
        X_val_engineered.drop(
            columns=[
                "Area_per_BHK",
                "Nearest_Access_Distance_km",
            ]
        ),
        ["Average_Access_Distance_km"],
    ),
    (
        "With_Nearest_Access_Distance",
        X_train_engineered.drop(
            columns=[
                "Area_per_BHK",
                "Average_Access_Distance_km",
            ]
        ),
        X_val_engineered.drop(
            columns=[
                "Area_per_BHK",
                "Average_Access_Distance_km",
            ]
        ),
        ["Nearest_Access_Distance_km"],
    ),
]

results = []


# 7. Train and evaluate models
for (
    experiment_name,
    train_features,
    val_features,
    additional_features,
) in experiments:

    print(f"\nRunning experiment: {experiment_name}")

    preprocessor = build_preprocessor(
        additional_numerical_features=additional_features
    )

    X_train_processed = preprocessor.fit_transform(
        train_features
    )

    X_val_processed = preprocessor.transform(
        val_features
    )

    print(
        "Processed training shape:",
        X_train_processed.shape,
    )

    print(
        "Processed validation shape:",
        X_val_processed.shape,
    )

    print(
        "Processed feature count:",
        X_train_processed.shape[1],
    )

    model = build_model()

    model.fit(
        X_train_processed,
        y_train,
    )

    predictions = model.predict(
        X_val_processed
    )

    mae = mean_absolute_error(
        y_val,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_val,
            predictions,
        )
    )

    r2 = r2_score(
        y_val,
        predictions,
    )

    results.append({
        "Experiment": experiment_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Processed_Features": X_train_processed.shape[1],
    })


# 8. Display comparison
results_df = pd.DataFrame(results)

print("\n" + "=" * 85)
print("ENGINEERED FEATURE VALIDATION RESULTS")
print("=" * 85)

print(
    results_df.to_string(
        index=False,
        formatters={
            "MAE": "{:,.2f}".format,
            "RMSE": "{:,.2f}".format,
            "R2": "{:.6f}".format,
        },
    )
)


# 9. Compare each engineered model with baseline
baseline_mae = results_df.loc[0, "MAE"]

print("\nMAE Improvement Compared with Baseline:")

for index in range(1, len(results_df)):

    feature_name = results_df.loc[
        index,
        "Experiment",
    ]

    current_mae = results_df.loc[
        index,
        "MAE",
    ]

    improvement = (
        (baseline_mae - current_mae)
        / baseline_mae
    ) * 100

    print(f"{feature_name}: {improvement:.4f}%")


# 10. Verify feature counts
print("\nFeature Count Verification:")

for _, row in results_df.iterrows():
    print(
        f"{row['Experiment']}: "
        f"{row['Processed_Features']} features"
    )

expected_counts = [41, 42, 42]
actual_counts = results_df[
    "Processed_Features"
].tolist()

if actual_counts == expected_counts:
    print("SUCCESS: All feature counts are correct.")
else:
    print("WARNING: Unexpected feature counts.")
