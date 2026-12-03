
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
from sklearn.model_selection import KFold, train_test_split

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

X = df.drop(
    columns=[
        "Price",
        "Property_ID",
        "Property_Age",
    ]
)

y = df["Price"]


# 2. Keep the final test set untouched
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
)

print("Training samples:", len(X_train))
print("Untouched test samples:", len(X_test))


# 3. Generate engineered features
X_train_engineered = add_engineered_features(X_train)


# 4. Define experiments
experiments = [
    ("Baseline", [], []),
    (
        "Area_per_BHK",
        ["Area_per_BHK"],
        [
            "Average_Access_Distance_km",
            "Nearest_Access_Distance_km",
        ],
    ),
    (
        "Average_Access_Distance",
        ["Average_Access_Distance_km"],
        [
            "Area_per_BHK",
            "Nearest_Access_Distance_km",
        ],
    ),
    (
        "Nearest_Access_Distance",
        ["Nearest_Access_Distance_km"],
        [
            "Area_per_BHK",
            "Average_Access_Distance_km",
        ],
    ),
]


# 5. Configure cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)


# 6. Model configuration
def build_model():
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )


# 7. Run experiments
all_results = []

for experiment_name, additional_features, columns_to_drop in experiments:

    print("\n" + "=" * 75)
    print("Experiment:", experiment_name)
    print("=" * 75)

    experiment_X = X_train_engineered.drop(
        columns=columns_to_drop
    )

    fold_results = []

    for fold_number, (train_index, val_index) in enumerate(
        cv.split(experiment_X),
        start=1,
    ):

        X_fold_train = experiment_X.iloc[train_index]
        X_fold_val = experiment_X.iloc[val_index]

        y_fold_train = y_train.iloc[train_index]
        y_fold_val = y_train.iloc[val_index]

        # Fresh preprocessing for every fold
        preprocessor = build_preprocessor(
            additional_numerical_features=additional_features
        )

        X_fold_train_processed = preprocessor.fit_transform(
            X_fold_train
        )

        X_fold_val_processed = preprocessor.transform(
            X_fold_val
        )

        model = build_model()

        model.fit(
            X_fold_train_processed,
            y_fold_train,
        )

        predictions = model.predict(
            X_fold_val_processed
        )

        mae = mean_absolute_error(
            y_fold_val,
            predictions,
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_fold_val,
                predictions,
            )
        )

        r2 = r2_score(
            y_fold_val,
            predictions,
        )

        fold_results.append({
            "Fold": fold_number,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        print(
            f"Fold {fold_number}: "
            f"MAE={mae:,.2f}, "
            f"RMSE={rmse:,.2f}, "
            f"R2={r2:.6f}"
        )

    fold_df = pd.DataFrame(fold_results)

    all_results.append({
        "Experiment": experiment_name,
        "Mean_MAE": fold_df["MAE"].mean(),
        "Std_MAE": fold_df["MAE"].std(),
        "Mean_RMSE": fold_df["RMSE"].mean(),
        "Std_RMSE": fold_df["RMSE"].std(),
        "Mean_R2": fold_df["R2"].mean(),
        "Std_R2": fold_df["R2"].std(),
    })


# 8. Display final comparison
results_df = pd.DataFrame(all_results)

print("\n" + "=" * 100)
print("5-FOLD CROSS-VALIDATION RESULTS")
print("=" * 100)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Mean_MAE": "{:,.2f}".format,
            "Std_MAE": "{:,.2f}".format,
            "Mean_RMSE": "{:,.2f}".format,
            "Std_RMSE": "{:,.2f}".format,
            "Mean_R2": "{:.6f}".format,
            "Std_R2": "{:.6f}".format,
        },
    )
)


# 9. Compare MAE with baseline
baseline_mae = results_df.loc[0, "Mean_MAE"]

print("\nMAE Improvement Compared with Baseline:")

for _, row in results_df.iloc[1:].iterrows():

    improvement = (
        (baseline_mae - row["Mean_MAE"])
        / baseline_mae
    ) * 100

    print(
        f"{row['Experiment']}: "
        f"{improvement:.4f}%"
    )


# 10. Feature count verification
print("\nExpected processed feature counts:")

for name, additional_features, _ in experiments:
    expected_count = 41 + len(additional_features)

    print(
        f"{name}: {expected_count} features"
    )

print("\nCross-validation completed successfully.")
