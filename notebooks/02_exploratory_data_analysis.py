
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# 1. Load Dataset and Configure Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Indian_House_Price_Dataset.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

# --------------------------------------------------
# 2. Price Distribution
# --------------------------------------------------

plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="Price", kde=True, bins=40)
plt.title("House Price Distribution")
plt.xlabel("Price (dataset units)")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "price_distribution.png", dpi=150)
plt.show()

# --------------------------------------------------
# 3. Numerical Feature Distributions
# --------------------------------------------------

numeric_columns = [
    "BHK",
    "Size_sqft",
    "Year_Built",
    "Parking",
    "Metro_Distance_km",
    "School_Distance_km",
    "Hospital_Distance_km",
    "Location_Rating",
    "Amenities_Score",
]

for column in numeric_columns:
    plt.figure(figsize=(8, 4))
    sns.histplot(data=df, x=column, kde=True, bins=25)
    plt.title(f"Distribution of {column}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{column}_distribution.png", dpi=150)
    plt.show()

# --------------------------------------------------
# 4. Price by City and Property Type
# --------------------------------------------------

plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="City", y="Price")
plt.title("Price Distribution Across Cities")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "price_by_city.png", dpi=150)
plt.show()

plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="Property_Type", y="Price")
plt.title("Price Distribution by Property Type")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "price_by_property_type.png", dpi=150)
plt.show()

# --------------------------------------------------
# 5. Size vs Price
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Size_sqft", y="Price", alpha=0.5)
plt.title("Property Size vs Price")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "size_vs_price.png", dpi=150)
plt.show()

# --------------------------------------------------
# 6. Correlation Heatmap
# --------------------------------------------------

correlation = df.select_dtypes(include="number").drop(
    columns=["Property_ID", "Property_Age"],
    errors="ignore"
).corr()

plt.figure(figsize=(12, 8))
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
plt.show()

# --------------------------------------------------
# 7. Outlier Investigation using IQR
# --------------------------------------------------

print("\nOUTLIER INVESTIGATION (IQR METHOD)")
print("-" * 50)

columns_to_check = [
    "Price",
    "Size_sqft",
    "BHK",
    "Metro_Distance_km",
    "Location_Rating",
    "Amenities_Score",
]

for column in columns_to_check:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_bound) |
        (df[column] > upper_bound)
    ]

    print(f"\n{column}")
    print("Lower bound:", round(lower_bound, 2))
    print("Upper bound:", round(upper_bound, 2))
    print("Potential outliers:", len(outliers))

print("\nEDA COMPLETED")
print("Charts saved in:", FIGURES_DIR)



# --------------------------------------------------
# 8. Inspect Potential Outlier Records
# --------------------------------------------------

print("\nPRICE OUTLIER RECORDS")
print("-" * 60)

Q1 = df["Price"].quantile(0.25)
Q3 = df["Price"].quantile(0.75)
IQR = Q3 - Q1

price_upper = Q3 + 1.5 * IQR

price_outliers = df[df["Price"] > price_upper].sort_values(
    by="Price",
    ascending=False
)

print(
    price_outliers[
        [
            "City",
            "Locality",
            "Property_Type",
            "BHK",
            "Size_sqft",
            "Price",
        ]
    ].to_string(index=False)
)

print("\nSIZE OUTLIER RECORDS")
print("-" * 60)

Q1 = df["Size_sqft"].quantile(0.25)
Q3 = df["Size_sqft"].quantile(0.75)
IQR = Q3 - Q1

size_upper = Q3 + 1.5 * IQR

size_outliers = df[df["Size_sqft"] > size_upper].sort_values(
    by="Size_sqft",
    ascending=False
)

print(
    size_outliers[
        [
            "City",
            "Locality",
            "Property_Type",
            "BHK",
            "Size_sqft",
            "Price",
        ]
    ].to_string(index=False)
)


