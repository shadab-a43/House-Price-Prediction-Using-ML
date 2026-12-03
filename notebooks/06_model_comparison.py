
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import (
    KFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import build_preprocessor

# 1. Load dataset
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "Indian_House_Price_Dataset.csv"
)

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# 2. Separate features and target
X = df.drop(
    columns=[
        "Price",
        "Property_ID",
        "Property_Age",
    ]
)

y = df["Price"]

# 3. Split training and untouched test data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
)

print("\nDataset split:")
print("Training samples:", len(X_train))
print("Untouched test samples:", len(X_test))

# 4. Define cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

# 5. Define models
models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(
        alpha=1.0,
    ),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42,
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
    ),
}

# 6. Define evaluation metrics
scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}

# 7. Train and evaluate models
results = []

for model_name, model in models.items():

    print("\n" + "=" * 75)
    print("Training:", model_name)
    print("=" * 75)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    mae_scores = -cv_results["test_MAE"]
    rmse_scores = -cv_results["test_RMSE"]
    r2_scores = cv_results["test_R2"]

    for fold in range(5):
        print(
            f"Fold {fold + 1}: "
            f"MAE={mae_scores[fold]:,.2f}, "
            f"RMSE={rmse_scores[fold]:,.2f}, "
            f"R2={r2_scores[fold]:.6f}"
        )

    results.append({
        "Model": model_name,
        "Mean_MAE": mae_scores.mean(),
        "Std_MAE": mae_scores.std(),
        "Mean_RMSE": rmse_scores.mean(),
        "Std_RMSE": rmse_scores.std(),
        "Mean_R2": r2_scores.mean(),
        "Std_R2": r2_scores.std(),
    })

# 8. Display model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Mean_MAE",
    ascending=True,
)

print("\n" + "=" * 100)
print("FINAL MODEL COMPARISON - 5 FOLD CROSS-VALIDATION")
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

# 9. Identify best model
best_model = results_df.iloc[0]

print("\nBest model based on Mean MAE:")
print("Model:", best_model["Model"])
print("Mean MAE:", f"{best_model['Mean_MAE']:,.2f}")
print("Mean RMSE:", f"{best_model['Mean_RMSE']:,.2f}")
print("Mean R2:", f"{best_model['Mean_R2']:.6f}")

print("\nModel comparison completed successfully.")
print("The test dataset remains untouched.")