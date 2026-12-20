import os
import json
import time
import joblib
import pandas as pd

from sqlalchemy import text
from database import engine

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

start_time = time.perf_counter()

# retrieve data from  postgresSql
df = pd.read_sql("SELECT * FROM customers", engine)
# calculate the time
query_time = time.perf_counter() - start_time

print("Customers loaded:", len(df))
print(f"Database query time: {query_time:.4f} seconds")

df["total_charges"] = pd.to_numeric(
    df["total_charges"], errors="coerce"
)
# into binary
df["churn"] = df["churn"].map({
    "Yes": 1,
    "No": 0
})
# remove with no churn status
df = df.dropna(subset=["churn"])
# x input features for prediction
# y churn status
# seperate input and target
X = df.drop(columns=["customer_id", "churn"])
y = df["churn"].astype(int)

# identify all numeric
numeric_features = X.select_dtypes(
    include="number"
).columns.tolist()
# non-numeric
categorical_features = X.select_dtypes(
    exclude="number"
).columns.tolist()

# handle missing value
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])
# Convert categorical data into numerical format
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer,
     categorical_features)
])

# combine data preprocess and train
# Create a Random Forest classification model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])
# split to train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Training Random Forest...")

# mesuring time
start_time = time.perf_counter()
# Train the model using historical customer data
model.fit(X_train, y_train)
training_time = time.perf_counter() - start_time
# Predict churn status using the testing data
y_pred = model.predict(X_test)
# Get the probability of each customer leaving
probabilities = model.predict_proba(X_test)[:, 1]

# Calculate and store model evaluation metrics
metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(
        y_test, y_pred, zero_division=0
    )),
    "recall": float(recall_score(
        y_test, y_pred, zero_division=0
    )),
    "f1_score": float(f1_score(
        y_test, y_pred, zero_division=0
    )),
    "query_time": query_time,
    "training_time": training_time,
    "confusion_matrix": confusion_matrix(
        y_test, y_pred
    ).tolist()
}

print("\nModel Evaluation:")

for name, value in metrics.items():
    print(f"{name}: {value}")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred, zero_division=0
))

os.makedirs("models", exist_ok=True)

# Save the trained model for future predictions
joblib.dump(model, "models/churn_model.pkl")

with open("models/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

results = pd.DataFrame({
    "customer_id": df.loc[
        X_test.index, "customer_id"
    ].values,
    "predicted_churn": y_pred,
    "probability": probabilities,
    "model_name": "Random Forest"
})
# Store prediction results in the PostgreSQL database
with engine.begin() as conn:
    results.to_sql(
        "predictions",
        conn,
        if_exists="append",
        index=False
    )

print("\nModel saved successfully!")
print(f"{len(results)} predictions saved to PostgreSQL!")
