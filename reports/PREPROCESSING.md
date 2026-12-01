
# Data Cleaning and Preprocessing

## 1. Overview

This phase prepares the Indian House Price Dataset for machine learning.

The preprocessing workflow includes:
- Feature and target separation
- Training, validation, and testing split
- Numerical feature imputation and scaling
- Categorical feature imputation and encoding
- Prevention of data leakage
- Saving and reloading the fitted preprocessing pipeline

## 2. Dataset Configuration

| Property | Value |
|---|---|
| Dataset | Indian_House_Price_Dataset.csv |
| Original records | 5,000 |
| Original columns | 16 |
| Selected input features | 13 |
| Target variable | Price |
| Missing values | 0 |

### Excluded Columns

| Column | Reason |
|---|---|
| Property_ID | Unique identifier, not useful as a predictive feature |
| Property_Age | Redundant because it is derived from Year_Built |
| Price | Target variable, not an input feature |

## 3. Feature Classification

### Numerical Features

1. BHK
2. Size_sqft
3. Year_Built
4. Parking
5. Metro_Distance_km
6. School_Distance_km
7. Hospital_Distance_km
8. Location_Rating
9. Amenities_Score

Total: 9 numerical features.

### Categorical Features

1. City
2. Locality
3. Property_Type
4. Furnishing_Status

Total: 4 categorical features.

## 4. Data Splitting

The dataset was divided into three subsets.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 3,500 | 70% |
| Validation | 750 | 15% |
| Testing | 750 | 15% |
| Total | 5,000 | 100% |

Configuration:
- Random state: 42
- Splitting method: train_test_split
- No stratification because the target variable is continuous.

## 5. Numerical Preprocessing

A numerical Pipeline was created using:

1. SimpleImputer(strategy="median")
2. StandardScaler()

Median imputation handles missing numerical values.
StandardScaler standardizes numerical features.

## 6. Categorical Preprocessing

A categorical Pipeline was created using:

1. SimpleImputer(strategy="most_frequent")
2. OneHotEncoder(handle_unknown="ignore")

Most-frequent imputation handles missing categorical values.

OneHotEncoder converts categorical values into numerical binary features.

The handle_unknown="ignore" setting allows unseen categories without raising an error.

## 7. Data Leakage Prevention

The preprocessing pipeline was fitted only on the training dataset.

- Training data: fit_transform()
- Validation data: transform()
- Testing data: transform()

This ensures that validation and testing information does not influence the learned preprocessing parameters.

## 8. Processed Feature Results

| Feature Group | Processed Features |
|---|---:|
| Numerical | 9 |
| City | 6 |
| Locality | 18 |
| Property Type | 5 |
| Furnishing Status | 3 |
| Total | 41 |

The original 13 input columns were converted into 41 processed features through numerical preprocessing and One-Hot Encoding.

## 9. Saved Preprocessor

The fitted preprocessing pipeline was saved using Joblib.

File location:

models/preprocessor.joblib

The saved pipeline was successfully reloaded and tested.

## 10. Validation Results

| Validation Check | Result |
|---|---|
| Dataset loading | Passed |
| Feature-target separation | Passed |
| Dataset splitting | Passed |
| Preprocessor creation | Passed |
| Training-only fitting | Passed |
| Validation transformation | Passed |
| Testing transformation | Passed |
| Processed feature count | 41 |
| Missing values after preprocessing | 0 |
| Save and reload verification | Passed |
| Unknown category handling | Passed |

## 11. Project Files

- src/data_preprocessing.py
- notebooks/03_preprocessing_validation.py
- models/preprocessor.joblib
- reports/PREPROCESSING.md

## 12. Conclusion

The data cleaning and preprocessing workflow has been implemented and successfully validated.

The dataset is split into training, validation, and testing subsets. Numerical and categorical transformations are handled through reusable Scikit-learn pipelines.

The fitted preprocessor is saved and can be reused for future model training and application predictions.

**Phase 2: Data Cleaning and Preprocessing — Completed.**
