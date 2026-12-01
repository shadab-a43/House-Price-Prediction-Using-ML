
import sys
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from sklearn.model_selection import train_test_split

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

DATA_PATH = PROJECT_ROOT / "data" / "Indian_House_Price_Dataset.csv"

df = pd.read_csv(DATA_PATH)

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

X = df[FEATURE_COLUMNS].copy()
y = df[TARGET_COLUMN].copy()

print("Dataset loaded successfully")
print("Features shape:", X.shape)
print("Target shape:", y.shape)

# ==========================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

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

print("\nDataset Split Results")
print("---------------------")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ==========================================
# 4. CREATE PREPROCESSOR
# ==========================================

preprocessor = build_preprocessor()

print("\nPreprocessor created successfully")

# ==========================================
# 5. FIT ON TRAINING DATA ONLY
# ==========================================

X_train_processed = preprocessor.fit_transform(X_train)

print("\nPreprocessor fitted on training data")

# ==========================================
# 6. TRANSFORM VALIDATION AND TEST DATA
# ==========================================

X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("Validation data transformed successfully")
print("Testing data transformed successfully")

# ==========================================
# 7. CHECK PROCESSED DATA
# ==========================================

def contains_missing_values(data):
    if issparse(data):
        return np.isnan(data.data).any()

    return np.isnan(data).any()


print("\nProcessed Data Shapes")
print("---------------------")
print("Training:", X_train_processed.shape)
print("Validation:", X_val_processed.shape)
print("Testing:", X_test_processed.shape)

print("\nMissing Values After Preprocessing")
print("----------------------------------")
print("Training:", contains_missing_values(X_train_processed))
print("Validation:", contains_missing_values(X_val_processed))
print("Testing:", contains_missing_values(X_test_processed))

# ==========================================
# 8. FINAL VERIFICATION
# ==========================================

assert not contains_missing_values(X_train_processed)
assert not contains_missing_values(X_val_processed)
assert not contains_missing_values(X_test_processed)

assert X_train_processed.shape[0] == 3500
assert X_val_processed.shape[0] == 750
assert X_test_processed.shape[0] == 750

assert X_train_processed.shape[1] == X_val_processed.shape[1]
assert X_train_processed.shape[1] == X_test_processed.shape[1]

print("\nAll preprocessing checks passed!")


# ==========================================
# 9. PROCESSED FEATURE NAMES
# ==========================================

feature_names = preprocessor.get_feature_names_out()

print("\nProcessed Feature Names")
print("-----------------------")

for index, feature in enumerate(feature_names, start=1):
    print(f"{index}. {feature}")

print("\nTotal processed features:", len(feature_names))


# ==========================================
# 10. SAVE FITTED PREPROCESSOR
# ==========================================

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"

joblib.dump(preprocessor, PREPROCESSOR_PATH)

print("\nPreprocessor saved successfully")
print("Saved location:", PREPROCESSOR_PATH)


# ==========================================
# 11. RELOAD AND VERIFY PREPROCESSOR
# ==========================================

loaded_preprocessor = joblib.load(PREPROCESSOR_PATH)

X_test_reloaded = loaded_preprocessor.transform(X_test)

print("\nSaved Preprocessor Verification")
print("--------------------------------")

print("Reload successful:", loaded_preprocessor is not None)
print("Original test shape:", X_test_processed.shape)
print("Reloaded test shape:", X_test_reloaded.shape)

assert X_test_processed.shape == X_test_reloaded.shape

print("Preprocessor reload verification passed!")


# ==========================================
# 12. UNKNOWN CATEGORY VERIFICATION
# ==========================================

unknown_sample = X_test.iloc[[0]].copy()

unknown_sample["City"] = "UnknownCity"
unknown_sample["Locality"] = "UnknownLocality"
unknown_sample["Property_Type"] = "UnknownProperty"
unknown_sample["Furnishing_Status"] = "UnknownStatus"

unknown_processed = loaded_preprocessor.transform(unknown_sample)

print("\nUnknown Category Verification")
print("-----------------------------")
print("Unknown category transformation successful")
print("Output shape:", unknown_processed.shape)

assert unknown_processed.shape[1] == 41

print("Unknown category verification passed!")


