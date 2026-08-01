import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# ==========================================
# STEP 1: GENERATE MOCK RAW DATASET (WITH ISSUES)
# ==========================================
np.random.seed(42)
n_rows = 200

raw_data = {
    "Transaction_ID": [f"TXN-{1000 + i}" for i in range(n_rows)],
    "Customer_Age": np.random.choice([18, 25, 30, 45, 50, np.nan, 120, -5], size=n_rows),  # Has NaNs, negative, and outlier (120)
    "Category": np.random.choice(["Electronics", "Clothing", "Home & Kitchen", None], size=n_rows), # Has NaNs
    "Sales_Amount": np.random.choice([50.0, 150.0, 300.0, 1200.0, np.nan, 5000.0], size=n_rows), # Has NaNs & outliers
    "Discount_%": np.random.choice([0, 5, 10, 15, 20], size=n_rows),
    "Region": np.random.choice(["North", "South", "East", "West"], size=n_rows)
}

df = pd.DataFrame(raw_data)

# Introduce duplicate rows intentionally
df = pd.concat([df, df.iloc[:10]], ignore_index=True)

print("--- RAW DATA INITIAL INFO ---")
print(f"Dataset Shape: {df.shape}")
print(df.info())
print("\nFirst 5 rows:")
print(df.head())


# ==========================================
# STEP 2: DATA CLEANING & PREPROCESSING
# ==========================================

print("\n--- STARTING DATA CLEANING ---")

# 1. Remove Duplicate Rows
duplicates_count = df.duplicated().sum()
df = df.drop_duplicates()
print(f"1. Removed {duplicates_count} duplicate rows.")

# 2. Fix Missing Values
# Impute Customer_Age with median
median_age = df["Customer_Age"][(df["Customer_Age"] >= 18) & (df["Customer_Age"] <= 100)].median()
df["Customer_Age"] = df["Customer_Age"].fillna(median_age)

# Impute Sales_Amount with median
df["Sales_Amount"] = df["Sales_Amount"].fillna(df["Sales_Amount"].median())

# Fill missing Category with 'Unknown'
df["Category"] = df["Category"].fillna("Unknown")
print("2. Handled all missing (NaN) values.")

# 3. Handle Outliers and Invalid Data
# Clean Invalid Customer Ages (keep age between 18 and 100)
df = df[(df["Customer_Age"] >= 18) & (df["Customer_Age"] <= 100)]

# Handle Sales Outliers using IQR method
Q1 = df["Sales_Amount"].quantile(0.25)
Q3 = df["Sales_Amount"].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR

df["Sales_Amount"] = np.where(df["Sales_Amount"] > upper_bound, upper_bound, df["Sales_Amount"])
print("3. Filtered age outliers and capped sales outliers.")

print(f"\n--- CLEANED DATA SHAPE: {df.shape} ---")


# ==========================================
# STEP 3: DATA VISUALIZATION
# ==========================================

# Chart 1: Total Sales by Category
plt.figure(figsize=(8, 5))
sales_by_cat = df.groupby("Category")["Sales_Amount"].sum().reset_index()
sns.barplot(data=sales_by_cat, x="Category", y="Sales_Amount", palette="viridis")
plt.title("Total Sales Amount by Product Category", fontsize=14, fontweight="bold")
plt.xlabel("Category", fontsize=12)
plt.ylabel("Total Sales ($)", fontsize=12)
plt.tight_layout()
plt.savefig("sales_by_category.png")
plt.show()

# Chart 2: Customer Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Customer_Age"], bins=15, kde=True, color="skyblue")
plt.title("Customer Age Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Age", fontsize=12)
plt.ylabel("Count", fontsize=12)
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()

# Chart 3: Regional Sales Performance
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Region", y="Sales_Amount", palette="Set2")
plt.title("Sales Distribution Across Regions", fontsize=14, fontweight="bold")
plt.xlabel("Region", fontsize=12)
plt.ylabel("Sales Amount ($)", fontsize=12)
plt.tight_layout()
plt.savefig("regional_sales.png")
plt.show()
