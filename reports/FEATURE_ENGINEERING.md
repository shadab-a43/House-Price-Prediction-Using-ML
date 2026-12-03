
# Feature Engineering & Feature Selection

## 1. Overview

This phase explored additional features for the Indian House Price Prediction project.

The objective was to determine whether newly engineered features could improve house price prediction performance.

The original dataset was kept unchanged. All engineered features were created programmatically using a reusable function.

## 2. Original Features

The model uses 13 original input features:

### Numerical Features
- BHK
- Size_sqft
- Year_Built
- Parking
- Metro_Distance_km
- School_Distance_km
- Hospital_Distance_km
- Location_Rating
- Amenities_Score

### Categorical Features
- City
- Locality
- Property_Type
- Furnishing_Status

Target variable: `Price`

The columns `Property_ID` and `Property_Age` were excluded from model inputs because they are an identifier and a redundant derived feature, respectively.

## 3. Engineered Features

Three additional features were explored.

### 3.1 Area_per_BHK

Formula:

`Size_sqft / BHK`

Represents the average property area available per bedroom.

### 3.2 Average_Access_Distance_km

Formula:

`Mean(Metro_Distance_km, School_Distance_km, Hospital_Distance_km)`

Represents the average distance to three important facilities.

### 3.3 Nearest_Access_Distance_km

Formula:

`Minimum(Metro_Distance_km, School_Distance_km, Hospital_Distance_km)`

Represents the shortest distance to one of the three facilities.

All three features were implemented in:

`src/feature_engineering.py`

The function returns a new DataFrame without modifying the original DataFrame.

## 4. Correlation Analysis

Correlation with the target variable `Price`:

| Feature | Correlation |
|---|---:|
| Area_per_BHK | +0.243105 |
| Nearest_Access_Distance_km | -0.100727 |
| Average_Access_Distance_km | -0.227264 |

Observations:

- Area_per_BHK showed a weak positive relationship with Price.
- Average_Access_Distance_km showed a weak negative relationship.
- Nearest_Access_Distance_km showed a very weak negative relationship.

Correlation alone was not considered sufficient to select a feature.

## 5. Redundancy Analysis

The engineered features were compared with existing numerical features.

Important observations:

- Area_per_BHK had a correlation of 0.320 with Size_sqft and 0.006 with BHK.
- Average_Access_Distance_km had a correlation of 0.820 with Metro_Distance_km.
- Nearest_Access_Distance_km had correlations of 0.505 with School_Distance_km and 0.521 with Hospital_Distance_km.

The distance-based features showed relationships with existing distance variables, indicating possible redundancy.

## 6. Model-Based Validation

A Random Forest Regressor was used to compare the original feature set against each engineered feature.

### Experimental Configuration

- Training samples: 3,500
- Validation samples: 750
- Test samples: 750
- Train/validation/test ratio: 70:15:15
- Random state: 42
- Number of estimators: 200
- Maximum depth: None
- Minimum samples split: 2
- Minimum samples leaf: 1

The same split and model configuration were used in all experiments.

Preprocessing was fitted only on training data and applied to validation data.

The test set was not used during these experiments.

### Validation Results

| Experiment | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline | 1,705,907.44 | 2,236,210.26 | 0.944378 |
| With Area_per_BHK | 1,717,196.55 | 2,253,707.61 | 0.943504 |
| With Average_Access_Distance | 1,711,582.39 | 2,249,214.37 | 0.943729 |
| With Nearest_Access_Distance | 1,725,563.68 | 2,257,921.33 | 0.943293 |

### MAE Change Compared with Baseline

| Engineered Feature | MAE Change |
|---|---:|
| Area_per_BHK | +0.6618% |
| Average_Access_Distance_km | +0.3327% |
| Nearest_Access_Distance_km | +1.1522% |

A positive MAE change here means prediction error increased.

All three engineered features produced worse validation performance than the baseline model.

## 7. Feature Selection Decisions

| Feature | Decision | Reason |
|---|---|---|
| Area_per_BHK | Excluded | Increased validation error |
| Average_Access_Distance_km | Excluded | Increased validation error and possible redundancy |
| Nearest_Access_Distance_km | Excluded | Highest validation error among tested models |

The original 13 input features were retained for subsequent model development.

## 8. Important Limitations

- Results are based on one fixed train-validation split.
- Feature usefulness may vary across different data splits.
- Correlation does not establish causation.
- The current experiments do not establish that the engineered features are universally unhelpful.
- Cross-validation is recommended before finalizing feature selection.
- The test dataset has not been used for feature selection.

## 9. Conclusion

Three additional features were created and evaluated.

Although they showed some correlation with the target variable, none improved Random Forest validation performance.

Therefore, the original 13 input features were retained as the preferred feature set for the next development stage.

Feature engineering and initial feature validation have been completed. Further cross-validation may be performed to assess the stability of these decisions.


## 10. Five-Fold Cross-Validation

To verify the initial feature selection decisions, five-fold cross-validation was performed.

### Configuration

- Total dataset: 5,000 samples
- Training data: 3,500 samples (70%)
- Untouched test data: 1,500 samples (30%)
- Cross-validation folds: 5
- Shuffle: True
- Random state: 42
- Model: RandomForestRegressor
- Number of estimators: 200

Each fold used a fresh preprocessing pipeline fitted only on that fold's training data.

The untouched test dataset was not used during cross-validation.

### Cross-Validation Results

| Experiment | Mean MAE | Std MAE | Mean RMSE | Mean R² |
|---|---:|---:|---:|---:|
| Baseline | 1,762,089.37 | 27,754.02 | 2,385,124.89 | 0.935258 |
| Area_per_BHK | 1,773,846.33 | 26,952.30 | 2,404,227.83 | 0.934220 |
| Average_Access_Distance | 1,777,413.82 | 36,438.71 | 2,397,790.47 | 0.934552 |
| Nearest_Access_Distance | 1,776,905.42 | 24,619.11 | 2,405,922.53 | 0.934131 |

### MAE Comparison

| Engineered Feature | MAE Change |
|---|---:|
| Area_per_BHK | +0.6672% |
| Average_Access_Distance_km | +0.8697% |
| Nearest_Access_Distance_km | +0.8408% |

Positive values indicate increased prediction error compared with the baseline.

### Final Feature Selection Decision

Five-fold cross-validation confirmed the initial validation experiment:

- Baseline performed best.
- None of the three engineered features improved mean MAE.
- All three engineered features were excluded from the selected model feature set.

The original 13 input features were retained.

This decision is supported by both a separate validation experiment and five-fold cross-validation. However, it does not prove that these features will be unhelpful for every possible model.

## 11. Final Conclusion

Feature engineering and initial feature selection experiments are complete.

The original feature set performed better than the tested engineered-feature alternatives.

The baseline feature set will be used for subsequent model development and comparison.

The untouched test dataset will be reserved for final model evaluation after model selection and tuning are complete.
