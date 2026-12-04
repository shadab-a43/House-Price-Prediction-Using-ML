
from pathlib import Path
import sys

import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline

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

X = df.drop(
    columns=["Price", "Property_ID", "Property_Age"]
)

y = df["Price"]

# 2. Split training and untouched test data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
)

print("Training samples:", len(X_train))
print("Untouched test samples:", len(X_test))

# 3. Build pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor()),
        (
            "model",
            GradientBoostingRegressor(
                random_state=42,
            ),
        ),
    ]
)

# 4. Define hyperparameter search space
param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__learning_rate": [0.05, 0.1],
    "model__max_depth": [2, 3],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2],
}

# 5. Define cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

# 6. Configure GridSearchCV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    return_train_score=True,
)

# 7. Perform hyperparameter tuning
print("\nStarting Gradient Boosting Hyperparameter Tuning...")

grid_search.fit(X_train, y_train)

# 8. Display best results
print("\n" + "=" * 75)
print("HYPERPARAMETER TUNING RESULTS")
print("=" * 75)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation MAE:")
print(f"{-grid_search.best_score_:,.2f}")

# 9. Display top 10 combinations
results_df = pd.DataFrame(grid_search.cv_results_)

results_df["Mean_MAE"] = -results_df["mean_test_score"]
results_df["Std_MAE"] = results_df["std_test_score"]

top_results = results_df[
    [
        "params",
        "Mean_MAE",
        "Std_MAE",
        "mean_fit_time",
    ]
].sort_values(
    by="Mean_MAE",
    ascending=True,
).head(10)

print("\nTop 10 Hyperparameter Combinations:")
print(
    top_results.to_string(
        index=False,
        formatters={
            "Mean_MAE": "{:,.2f}".format,
            "Std_MAE": "{:,.2f}".format,
            "mean_fit_time": "{:.2f}".format,
        },
    )
)

# 10. Save best model
MODEL_PATH = PROJECT_ROOT / "models" / "best_gradient_boosting.joblib"

import joblib

joblib.dump(
    grid_search.best_estimator_,
    MODEL_PATH,
)

print("\nBest model saved to:", MODEL_PATH)
print("\nHyperparameter tuning completed successfully.")
print("The test dataset remains untouched.")