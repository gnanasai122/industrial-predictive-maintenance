
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load dataset and trained model
df = pd.read_csv("data/ai4i2020.csv")
pipeline = joblib.load("models/machine_failure_model.pkl")

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]
y = df["Machine failure"]

# Recreate the same test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Get failure probabilities
probabilities = pipeline.predict_proba(X_test)[:, 1]

# Compare different thresholds
thresholds = [0.5, 0.4, 0.3, 0.2, 0.1]

print("\nFAILURE DETECTION THRESHOLD COMPARISON")
print("-" * 65)

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    matrix = confusion_matrix(y_test, predictions)

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print("Confusion Matrix:")
    print(matrix)

print("\nThreshold evaluation completed!")
