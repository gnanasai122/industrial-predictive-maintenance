
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create reports directory
os.makedirs("reports", exist_ok=True)

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

sns.set_theme(style="whitegrid")

# -----------------------------------
# 1. Machine Failure Distribution
# -----------------------------------

plt.figure(figsize=(7, 5))

failure_counts = df["Machine failure"].value_counts()

sns.barplot(
    x=failure_counts.index,
    y=failure_counts.values
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Machines")
plt.xticks([0, 1], ["Normal", "Failure"])

plt.tight_layout()
plt.savefig("reports/failure_distribution.png")
plt.show()


# -----------------------------------
# 2. Sensor Reading Distributions
# -----------------------------------

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

df[sensor_columns].hist(
    figsize=(12, 9),
    bins=30
)

plt.suptitle("Sensor Reading Distributions")
plt.tight_layout()
plt.savefig("reports/sensor_distributions.png")
plt.show()


# -----------------------------------
# 3. Sensor Readings vs Machine Failure
# -----------------------------------

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

features = [
    "Air temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for feature, ax in zip(features, axes.flatten()):
    sns.boxplot(
        data=df,
        x="Machine failure",
        y=feature,
        ax=ax
    )

    ax.set_title(f"{feature} vs Machine Failure")
    ax.set_xticks([0, 1], labels=["Normal", "Failure"])

plt.tight_layout()
plt.savefig("reports/sensor_failure_comparison.png")
plt.show()


# -----------------------------------
# 4. Correlation Heatmap
# -----------------------------------

numeric_df = df.select_dtypes(include="number")

# Exclude identifiers and failure-type columns
excluded = ["UDI", "TWF", "HDF", "PWF", "OSF", "RNF"]

correlation_df = numeric_df.drop(
    columns=excluded,
    errors="ignore"
)

plt.figure(figsize=(11, 7))

sns.heatmap(
    correlation_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sensor Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png")
plt.show()


print("\nAll visualizations generated successfully!")
print("Charts saved inside the reports folder.")
