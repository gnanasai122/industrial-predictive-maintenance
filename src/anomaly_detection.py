
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load dataset
df = pd.read_csv("data/ai4i2020.csv")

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

categorical_features = ["Type"]

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Use only normal machines for training
X_train_normal = X_train[y_train == 0]

print("Training normal machine records:", len(X_train_normal))
print("Testing records:", len(X_test))

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# 5. Isolation Forest model
isolation_forest = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

# 6. Create pipeline
anomaly_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("anomaly_detector", isolation_forest)
    ]
)

# 7. Train using normal records only
print("\nTraining Isolation Forest...")
anomaly_pipeline.fit(X_train_normal)

print("Anomaly detection model trained!")

# 8. Predict anomalies on test data
# Isolation Forest: 1 = normal, -1 = anomaly
raw_predictions = anomaly_pipeline.predict(X_test)

# Convert to 1 = anomaly, 0 = normal
anomaly_predictions = (raw_predictions == -1).astype(int)

# 9. Evaluate against known failure labels
# This is an exploratory comparison, not proof that
# every detected anomaly is an actual machine failure.
print("\nANOMALY DETECTION COMPARISON")

print(
    classification_report(
        y_test,
        anomaly_predictions,
        target_names=["Normal", "Failure"],
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, anomaly_predictions))

print("\nADDITIONAL METRICS")
print(
    "Precision:",
    precision_score(y_test, anomaly_predictions, zero_division=0)
)
print(
    "Recall:",
    recall_score(y_test, anomaly_predictions, zero_division=0)
)
print(
    "F1-score:",
    f1_score(y_test, anomaly_predictions, zero_division=0)
)

print(
    "\nAnomaly percentage:",
    round(anomaly_predictions.mean() * 100, 2),
    "%"
)

# 10. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    anomaly_pipeline,
    "models/anomaly_detection_model.pkl"
)

print("\nAnomaly detection model saved successfully!")
print("Location: models/anomaly_detection_model.pkl")
