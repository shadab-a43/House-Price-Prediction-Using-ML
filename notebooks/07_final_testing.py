
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.data_preprocessing import (
    X_train_raw,
    y_train,
    X_test_raw,
    y_test
)

from src.preprocessing_pipeline import create_preprocessing_pipeline


# ==========================================
# STEP 1: CREATE FINAL MODEL
# ==========================================

print("\n========== STEP 1: CREATE FINAL MODEL ==========")

preprocessor = create_preprocessing_pipeline(X_train_raw)

final_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    ))
])

print("Final Random Forest Pipeline Created!")


# ==========================================
# STEP 2: TRAIN FINAL MODEL
# ==========================================

print("\n========== STEP 2: TRAIN FINAL MODEL ==========")

final_model.fit(X_train_raw, y_train)

print("Model Training Completed!")


# ==========================================
# STEP 3: PREDICT TEST DATA
# ==========================================

print("\n========== STEP 3: FINAL TEST PREDICTIONS ==========")

test_predictions = final_model.predict(X_test_raw)

print("Test Predictions Generated!")
print("Prediction Shape:", test_predictions.shape)


# ==========================================
# STEP 4: CALCULATE EVALUATION METRICS
# ==========================================

print("\n========== STEP 4: CALCULATE METRICS ==========")

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

test_r2 = r2_score(
    y_test,
    test_predictions
)


# ==========================================
# STEP 5: DISPLAY FINAL RESULTS
# ==========================================

print("\n========== FINAL TEST RESULTS ==========")

print(f"MAE:      {test_mae:.2f}")
print(f"RMSE:     {test_rmse:.2f}")
print(f"R2 Score: {test_r2:.4f}")


# ==========================================
# STEP 6: SAVE TEST RESULTS
# ==========================================

print("\n========== STEP 6: SAVE TEST RESULTS ==========")

test_results = pd.DataFrame({
    "Model": ["Tuned Random Forest"],
    "MAE": [test_mae],
    "RMSE": [test_rmse],
    "R2 Score": [test_r2]
})

test_results.to_csv(
    "models/final_test_results.csv",
    index=False
)

print("Final Test Results Saved Successfully!")
print("Location: models/final_test_results.csv")


# ==========================================
# STEP 7: SAVE TRAINED MODEL
# ==========================================

print("\n========== STEP 7: SAVE TRAINED MODEL ==========")

joblib.dump(
    final_model,
    "models/tuned_random_forest_pipeline.joblib"
)

print("Final Trained Model Saved Successfully!")
print("Location: models/tuned_random_forest_pipeline.joblib")


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========== FINAL PROJECT MODEL SUMMARY ==========")

print("Model: Tuned Random Forest Regressor")
print("Training Records:", len(X_train_raw))
print("Testing Records:", len(X_test_raw))
print("Total Features Before Preprocessing:", X_train_raw.shape[1])
print("Final Test MAE:", round(test_mae, 2))
print("Final Test RMSE:", round(test_rmse, 2))
print("Final Test R2 Score:", round(test_r2, 4))

print("\nPhase 8: Final Testing Completed!")
print("Phase 9: Model Saving Completed!")
