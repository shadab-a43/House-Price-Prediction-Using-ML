
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "Indian_House_Price_Dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_gradient_boosting.joblib"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# Load dataset and saved model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)


# Prepare features and target
X = df.drop(
    columns=["Property_ID", "Property_Age", "Price"]
)
y = df["Price"]


# Recreate original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
)


# Generate predictions
y_pred = model.predict(X_test)

# Calculate residuals
residuals = y_test.to_numpy() - y_pred


# 1. Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5)

min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    label="Perfect Prediction",
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=300)
plt.close()


# 2. Residual Distribution
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=40, edgecolor="black")

plt.axvline(0, linestyle="--", label="Zero Error")
plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")
plt.title("Residual Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "residual_distribution.png", dpi=300)
plt.close()


# 3. Residuals vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, alpha=0.5)

plt.axhline(0, linestyle="--", label="Zero Error")
plt.xlabel("Predicted Price")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residuals vs Predicted Prices")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "residuals_vs_predicted.png", dpi=300)
plt.close()


# Summary
print("=" * 50)
print("PREDICTION ANALYSIS")
print("=" * 50)

print(f"Test samples: {len(y_test)}")
print(f"Mean residual: {np.mean(residuals):,.2f}")
print(f"Residual standard deviation: {np.std(residuals):,.2f}")
print(f"Minimum residual: {np.min(residuals):,.2f}")
print(f"Maximum residual: {np.max(residuals):,.2f}")

print("\nGenerated graphs:")
print("1. actual_vs_predicted.png")
print("2. residual_distribution.png")
print("3. residuals_vs_predicted.png")

print(f"\nSaved in: {FIGURES_DIR}")
print("\nPREDICTION ANALYSIS COMPLETED")
