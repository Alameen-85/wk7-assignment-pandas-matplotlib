""" 
Analyzing Data with Pandas and Visualizing Results with Matplotlib
Assignment Solution
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # optional, for prettier plots

# ---------------------------
# Task 1: Load and Explore the Dataset
# ---------------------------

# Load dataset (using Iris dataset via seaborn)
df = sns.load_dataset("iris")

# Display first 5 rows
print("First 5 rows of dataset:")
print(df.head())

# Explore dataset structure
print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# ---------------------------
# Task 2: Basic Data Analysis
# ---------------------------

# Compute basic statistics
print("\nStatistical Summary:")
print(df.describe())

# Grouping: average petal length per species
grouped = df.groupby("species")["petal_length"].mean()
print("\nAverage Petal Length per Species:")
print(grouped)

# ---------------------------
# Task 3: Data Visualization
# ---------------------------

# 1. Line Chart – Sepal Length Across Samples
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal_length"], label="Sepal Length", color="blue")
plt.title("Line Chart of Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart – Average Petal Length per Species
plt.figure(figsize=(6,4))
grouped.plot(kind="bar", color=["skyblue","orange","green"])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram – Distribution of Sepal Width
plt.figure(figsize=(6,4))
plt.hist(df["sepal_width"], bins=15, color="purple", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot – Sepal Length vs Petal Length
plt.figure(figsize=(6,4))
plt.scatter(df["sepal_length"], df["petal_length"], c="red", alpha=0.6)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()

# ---------------------------
# Observations / Findings
# ---------------------------
print("\nFindings:")
print("1. Virginica species has the longest average petal length.")
print("2. Sepal width distribution is roughly normal but slightly skewed.")
print("3. Sepal length and petal length show a strong positive relationship.")
print("4. Variability in sepal length is clearly visible across samples.")
