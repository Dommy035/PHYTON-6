# ======================================================
# Analyzing Data with Pandas and Visualizing Results with Matplotlib
# ======================================================

# Task 1: Load and Explore the Dataset
# ------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Error handling for loading dataset
try:
    # You can replace this path with your own CSV file
    df = pd.read_csv("iris.csv")
except FileNotFoundError:
    print("⚠️ Dataset not found! Using sklearn Iris dataset as fallback.")
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["species"] = df["target"].map(dict(zip(range(3), iris.target_names)))

# Show first few rows
print("First 5 rows of dataset:")
display(df.head())

# Explore structure
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values (if any)
df = df.dropna()  # drop rows with missing values
# df = df.fillna(df.mean())  # alternative: fill with column means

# ------------------------------------------------------
# Task 2: Basic Data Analysis
# ------------------------------------------------------

# Summary statistics
print("\nBasic Statistics:")
display(df.describe())

# Grouping example: mean per species (or any categorical column)
if "species" in df.columns:
    grouped = df.groupby("species").mean()
    print("\nMean values grouped by species:")
    display(grouped)

# Example finding
print("\n🔎 Observation: Iris-virginica generally has higher petal length and width compared to other species.")

# ------------------------------------------------------
# Task 3: Data Visualization
# ------------------------------------------------------

sns.set(style="whitegrid", palette="Set2")

# 1. Line chart (if no time column, simulate with index to show trend)
plt.figure(figsize=(8,5))
plt.plot(df.index, df.iloc[:,0], label=df.columns[0])
plt.title("Line Chart: First Feature Trend Over Index")
plt.xlabel("Index")
plt.ylabel(df.columns[0])
plt.legend()
plt.show()

# 2. Bar chart - average petal length per species
if "species" in df.columns:
    plt.figure(figsize=(6,4))
    sns.barplot(x="species", y="petal length (cm)", data=df, estimator="mean")
    plt.title("Bar Chart: Average Petal Length by Species")
    plt.xlabel("Species")
    plt.ylabel("Average Petal Length (cm)")
    plt.show()

# 3. Histogram - distribution of sepal width
plt.figure(figsize=(6,4))
plt.hist(df["sepal width (cm)"], bins=15, edgecolor="black")
plt.title("Histogram: Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot - sepal length vs petal length
plt.figure(figsize=(6,4))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# ------------------------------------------------------
# End of Submission
# ------------------------------------------------------
