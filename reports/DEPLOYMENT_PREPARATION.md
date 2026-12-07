
# Model Deployment Preparation

## 1. Overview

The purpose of this phase was to prepare the trained house price prediction model for deployment in a web application.

A reusable prediction module was created to load the saved machine learning pipeline, validate user inputs, and generate property price predictions.

## 2. Saved Model

- Model file: `models/best_gradient_boosting.joblib`
- Model type: Gradient Boosting Regressor
- Saved object: Scikit-learn Pipeline
- Input features: 13
- Preprocessing and prediction are combined in one pipeline.

The saved pipeline includes the fitted preprocessing steps and the trained model.

## 3. Prediction Module

File: `src/prediction.py`

The module provides two main functions:

### validate_property_data()

Checks whether the supplied property information is valid.

### predict_price()

Validates the input, prepares it for the saved pipeline, and returns the predicted property price.

## 4. Input Validation

The following checks were implemented:

- All 13 required features must be present.
- Categorical inputs must contain non-empty text.
- Numerical inputs must be valid finite numbers.
- BHK must be between 1 and 5.
- Property size must be greater than zero.
- Construction year must be between 1900 and 2026.
- Parking must be between 0 and 3.
- Facility distances cannot be negative.
- Location rating and amenities score must be between 1 and 10.
- Invalid predictions are rejected.

Unknown categorical values are supported through the preprocessing pipeline's `OneHotEncoder(handle_unknown="ignore")` configuration.

## 5. Testing and Verification

The following tests were completed successfully:

| Test | Result |
|---|---|
| Valid property input | Passed |
| Missing feature rejection | Passed |
| Invalid BHK rejection | Passed |
| Negative property size rejection | Passed |
| Negative distance rejection | Passed |
| Invalid construction year rejection | Passed |
| Negative parking rejection | Passed |
| Invalid location rating rejection | Passed |
| Invalid amenities score rejection | Passed |
| Infinite numerical input rejection | Passed |
| Empty categorical input rejection | Passed |
| Unknown category handling | Passed |
| Python syntax compilation | Passed |
| Saved model loading | Passed |
| Final prediction verification | Passed |

## 6. Sample Prediction

Sample property:

- City: Mumbai
- Locality: Andheri
- Property type: Apartment
- BHK: 3
- Size: 1500 sqft
- Year built: 2018
- Furnishing: Furnished
- Parking: 1
- Metro distance: 1.5 km
- School distance: 2.0 km
- Hospital distance: 1.0 km
- Location rating: 8
- Amenities score: 7

Predicted output: **29,149,672.23**

Note: The dataset's currency and price unit have not been independently verified. Therefore, the prediction is reported without assigning a currency symbol.

## 7. Current Project Structure

```text
House-Price-Prediction-Using-ML/
├── notebooks/
│   ├── 09_final_model_evaluation.py
│   ├── 10_prediction_analysis.py
│   ├── 11_prediction_function_test.py
│   ├── 12_input_validation_test.py
│   └── 13_edge_case_validation.py
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   └── prediction.py
├── models/
│   ├── preprocessor.joblib
│   └── best_gradient_boosting.joblib
└── reports/
    ├── FINAL_MODEL_EVALUATION.md
    ├── HYPERPARAMETER_TUNING.md
    └── DEPLOYMENT_PREPARATION.md
```

## 8. Limitations

- The dataset is intended for educational model development.
- Dataset currency and real-world price provenance are unverified.
- Predictions depend on the patterns present in the training dataset.
- Unknown categorical values are accepted by the encoder but may reduce prediction reliability.
- Model performance on real-world properties has not been independently established.

## 9. Conclusion

Model deployment preparation has been completed successfully.

The trained model can be loaded through a reusable prediction module, user inputs are validated before prediction, and both normal and edge-case tests have passed.

The project is now ready to proceed to the Streamlit web application development phase.
