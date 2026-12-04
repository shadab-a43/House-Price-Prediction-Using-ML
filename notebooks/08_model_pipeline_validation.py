
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "Indian_House_Price_Dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_gradient_boosting.joblib"

# Load dataset and saved model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Prepare features and target
X = df.drop(
    columns=["Property_ID", "Property_Age", "Price"]
)
y = df["Price"]

# Recreate the original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
)

# Predict using only a few unseen test samples
sample_X = X_test.head(5)
sample_predictions = model.predict(sample_X)

# Basic validation
assert len(sample_predictions) == 5
assert np.isfinite(sample_predictions).all()
assert model.n_features_in_ == X.shape[1]

print("MODEL PIPELINE VALIDATION")
print("-" * 40)
print("Model loaded successfully")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Input features: {X.shape[1]}")
print(f"Prediction count: {len(sample_predictions)}")
print("All predictions are finite")
print("\nSample predictions:")

for i, prediction in enumerate(sample_predictions, start=1):
    print(f"Sample {i}: {prediction:,.2f}")

print("\nVALIDATION PASSED")