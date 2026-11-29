
from pathlib import Path

import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Indian_House_Price_Dataset.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("INDIAN HOUSE PRICE DATASET INSPECTION")
print("=" * 60)

# --------------------------------------------------
# 2. Basic Information
# --------------------------------------------------

print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. FIRST 5 ROWS")
print(df.head())

print("\n3. DATASET INFORMATION")
df.info()

print("\n4. COLUMN DATA TYPES")
print(df.dtypes)

# --------------------------------------------------
# 3. Data Quality
# --------------------------------------------------

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())

print("\n6. DUPLICATE ROWS")
print("Duplicate rows:", df.duplicated().sum())

print("\n7. UNIQUE VALUES")
for column in df.columns:
    print(f"{column}: {df[column].nunique()}")

# --------------------------------------------------
# 4. Numerical Analysis
# --------------------------------------------------

print("\n8. NUMERICAL SUMMARY")
print(df.describe().round(2).T)

print("\n9. TARGET VARIABLE: PRICE")
print(df["Price"].describe().round(2))

print("\n10. PRICE PER SQFT")
price_per_sqft = df["Price"] / df["Size_sqft"]
print(price_per_sqft.describe().round(2))

# --------------------------------------------------
# 5. Categorical Analysis
# --------------------------------------------------

print("\n11. CITY DISTRIBUTION")
print(df["City"].value_counts())

print("\n12. LOCALITY DISTRIBUTION")
print(df.groupby("City")["Locality"].value_counts())

print("\n13. PROPERTY TYPE DISTRIBUTION")
print(df["Property_Type"].value_counts())

print("\n14. FURNISHING DISTRIBUTION")
print(df["Furnishing_Status"].value_counts())

# --------------------------------------------------
# 6. Target Analysis
# --------------------------------------------------

print("\n15. MEDIAN PRICE BY CITY")
print(df.groupby("City")["Price"].median().sort_values(ascending=False))

print("\n16. MEDIAN PRICE BY PROPERTY TYPE")
print(df.groupby("Property_Type")["Price"].median().sort_values(ascending=False))

# --------------------------------------------------
# 7. Logical Validation
# --------------------------------------------------

print("\n17. LOGICAL VALIDATION")

print("Invalid BHK:",
      (~df["BHK"].between(1, 5)).sum())

print("Invalid property size:",
      (df["Size_sqft"] <= 0).sum())

print("Invalid parking:",
      (~df["Parking"].between(0, 3)).sum())

print("Year built outside expected range:",
      (~df["Year_Built"].between(1900, 2026)).sum())

print("Property age mismatch:",
      (df["Property_Age"] != 2026 - df["Year_Built"]).sum())

# --------------------------------------------------
# 8. Correlation Analysis
# --------------------------------------------------

print("\n18. NUMERICAL CORRELATION WITH PRICE")

numeric_df = df.select_dtypes(include=np.number)

correlations = (
    numeric_df.corr()["Price"]
    .drop("Price")
    .sort_values(ascending=False)
)

print(correlations.round(3))

# --------------------------------------------------
# 9. Dataset Limitations
# --------------------------------------------------

print("\n19. DATASET LIMITATIONS")
print("- Price currency and unit are not verified.")
print("- Real-world price provenance is not verified.")
print("- Price collection date is not available.")
print("- Dataset will be treated as an educational dataset.")

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)
