import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------------------
# Create output folder
# ---------------------------
os.makedirs("output", exist_ok=True)

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv("data/dataset.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# ---------------------------
# Convert columns to numeric if possible
# ---------------------------
for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
        pass

# ---------------------------
# 1. Missing Values Analysis
# ---------------------------
missing = df.isnull().sum()

plt.figure(figsize=(10, 5))
missing[missing > 0].sort_values(ascending=False).plot(kind="bar")
plt.title("Missing Values Count")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("output/missing_values.png")
plt.close()

# ---------------------------
# 2. Fill Missing Values
# ---------------------------
for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        if df[col].mode().empty:
            df[col] = df[col].fillna("Unknown")
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

# ---------------------------
# 3. Remove Duplicates
# ---------------------------
before_duplicates = df.shape[0]
df = df.drop_duplicates()
after_duplicates = df.shape[0]

# ---------------------------
# 4. Outlier Detection (IQR)
# ---------------------------
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns

outlier_count = 0
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]
    outlier_count += outliers.shape[0]

# Boxplot for Outliers
if len(numeric_cols) > 0:
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df[numeric_cols])
    plt.xticks(rotation=45)
    plt.title("Outliers Boxplot")
    plt.tight_layout()
    plt.savefig("output/outliers_boxplot.png")
    plt.close()

# ---------------------------
# 5. Correlation Heatmap
# ---------------------------
if len(numeric_cols) > 1:
    plt.figure(figsize=(10, 6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("output/correlation_heatmap.png")
    plt.close()

# ---------------------------
# 6. Save Cleaned Dataset
# ---------------------------
df.to_csv("output/cleaned_dataset.csv", index=False)

# ---------------------------
# 7. Generate Summary Report
# ---------------------------
with open("output/summary_report.txt", "w") as f:
    f.write("DATA CLEANING & VISUALIZATION REPORT\n")
    f.write("====================================\n\n")
    f.write(f"Original Dataset Rows: {before_duplicates}\n")
    f.write(f"Rows After Removing Duplicates: {after_duplicates}\n\n")

    f.write("Missing Values Handled: Yes\n")
    f.write("Duplicates Removed: Yes\n")
    f.write(f"Total Outliers Detected (Approx): {outlier_count}\n\n")

    f.write("Generated Output Files:\n")
    f.write("- cleaned_dataset.csv\n")
    f.write("- missing_values.png\n")
    f.write("- outliers_boxplot.png\n")
    f.write("- correlation_heatmap.png\n")
    f.write("- summary_report.txt\n\n")

    f.write("Project Completed Successfully.\n")

print("Task Completed Successfully!")
print("All outputs saved inside the output folder.")