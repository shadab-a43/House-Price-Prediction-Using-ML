
# Dataset Analysis Report

## 1. Dataset Overview

- Dataset: Indian House Price Dataset
- Rows: 5,000
- Columns: 16
- Cities: 6
- Localities: 18
- Property Types: 5
- Target Variable: Price

## 2. Data Quality

- Missing Values: 0
- Duplicate Rows: 0
- Invalid BHK Values: 0
- Invalid Property Sizes: 0
- Invalid Parking Values: 0
- Property Age Mismatches: 0

## 3. Important Features

Strong positive correlations with Price:

- Size_sqft: 0.838
- BHK: 0.799
- Location_Rating: 0.257

Negative correlations:

- Metro_Distance_km: -0.246
- Property_Age: -0.107

## 4. Outlier Investigation

IQR investigation identified:

- Price: 67 potential outliers
- Size_sqft: 35 potential outliers
- BHK: 0
- Metro_Distance_km: 0
- Location_Rating: 0
- Amenities_Score: 0

After inspecting the records, price and size outliers
were considered plausible based on their property types,
sizes and configurations.

No records were removed.

## 5. Feature Decisions

- Property_ID: Exclude (identifier).
- Property_Age: Exclude (derived from Year_Built).
- Year_Built: Retain initially.
- Price: Prediction target.

## 6. Dataset Limitations

- Price currency and unit are unverified.
- Real-world data provenance is unverified.
- Price collection date is unavailable.
- Dataset is treated as an educational dataset.

## 7. Conclusion

Initial dataset inspection and exploratory analysis
completed successfully.

All 5,000 records are retained for the next phase.
