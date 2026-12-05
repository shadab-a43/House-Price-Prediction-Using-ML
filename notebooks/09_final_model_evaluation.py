
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
import numpy as np


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "Indian_House_Price_Dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_gradient_boosting.joblib"


# Load dataset and tuned model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)


# Prepare features and target
X = df.drop(
    columns=["Property_ID", "Property_Age", "Price"]
)
y = df["Price"]


# Recreate the original 70:30 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
)


# Generate predictions on untouched test data
y_pred = model.predict(X_test)


# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)


# Display results
print("=" * 55)
print("FINAL MODEL EVALUATION")
print("=" * 55)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Number of features: {X.shape[1]}")

print("\nEvaluation Metrics")
print("-" * 55)
print(f"Mean Absolute Error (MAE): {mae:,.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:,.2f}")
print(f"R-squared (R2): {r2:.6f}")

print("\nPrediction Validation")
print("-" * 55)
print(f"Total predictions: {len(y_pred)}")
print(f"All predictions finite: {np.isfinite(y_pred).all()}")

assert len(y_pred) == len(y_test)
assert np.isfinite(y_pred).all()

print("\nFINAL EVALUATION COMPLETED")
