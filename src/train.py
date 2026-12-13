import os
import pickle
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, classification_report, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

# Paths (relative to repository root)
DATA_PATH = os.path.join("data", "ML_TRAINING_DATA_FOR_REASON_Filled.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

# Convert date columns
df["ENTERPRISE_SENIORITY_DATE"] = pd.to_datetime(df["ENTERPRISE_SENIORITY_DATE"], errors="coerce")
df["TERMINATION_DATE"] = pd.to_datetime(df["TERMINATION_DATE"], errors="coerce")
df["PERSON_DATE_OF_BIRTH"] = pd.to_datetime(df["PERSON_DATE_OF_BIRTH"], errors="coerce")
reference_date = datetime.strptime("01-12-2024", "%d-%m-%Y")

# Calculate TENURE_MONTHS and AGE_MONTHS
df["TENURE_MONTHS"] = df.apply(
    lambda row: (row["TERMINATION_DATE"] - row["ENTERPRISE_SENIORITY_DATE"]).days // 30
    if pd.notnull(row["TERMINATION_DATE"])
    else (reference_date - row["ENTERPRISE_SENIORITY_DATE"]).days // 30,
    axis=1,
)
df["AGE_MONTHS"] = df.apply(
    lambda row: (row["TERMINATION_DATE"] - row["PERSON_DATE_OF_BIRTH"]).days // 30
    if pd.notnull(row["TERMINATION_DATE"])
    else (reference_date - row["PERSON_DATE_OF_BIRTH"]).days // 30,
    axis=1,
)

# Fill missing values
df["COMPA-RATIO"] = df["COMPA-RATIO"].fillna(df["COMPA-RATIO"].median())
df[["ASSIGNMENT_CHANGE", "JOB_CHANGE", "MANAGER_CHANGE"]] = df[
    ["ASSIGNMENT_CHANGE", "JOB_CHANGE", "MANAGER_CHANGE"]
].fillna(0)
df["CHANGE_FREQUENCY"] = df[["ASSIGNMENT_CHANGE", "JOB_CHANGE", "MANAGER_CHANGE"]].sum(axis=1)

# Drop PII and unused columns
df.drop(
    columns=["PERSON_NUMBER", "NAME", "MANAGER_NAME", "TERMINATION_DATE", "ENTERPRISE_HIRE_DATE"],
    inplace=True,
    errors="ignore",
)

# Ordinal encoding
performance_order = ["Unknown", "Below", "Average", "Top"]
df["PERFORMANCE_BAND"] = pd.Categorical(
    df["PERFORMANCE_BAND"].fillna("Unknown"), categories=performance_order, ordered=True
).codes

# One-hot encoding
categorical_cols = df.select_dtypes(include="object").columns.tolist()
if "TERMINATION_STATUS" in categorical_cols:
    categorical_cols.remove("TERMINATION_STATUS")
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Fill numeric columns
for col in df.select_dtypes(exclude="object").columns:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median())

# Remove rare classes (< 6 samples)
valid_classes = df["TERMINATION_STATUS"].value_counts()
valid_classes = valid_classes[valid_classes >= 6].index
df = df[df["TERMINATION_STATUS"].isin(valid_classes)]

# Encode target
label_encoder = LabelEncoder()
termination_code = label_encoder.fit_transform(df["TERMINATION_STATUS"])
df = pd.concat(
    [df.reset_index(drop=True), pd.DataFrame({"TERMINATION_REASON_CODE": termination_code})],
    axis=1,
)

# Features and target
X = df.drop(columns=["TERMINATION_STATUS", "TERMINATION_REASON_CODE"])
y = df["TERMINATION_REASON_CODE"]

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, stratify=y_resampled, test_size=0.3, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=42),
}

# Train, evaluate, and plot ROC curves
plt.figure(figsize=(12, 8))
best_model = None
best_f1 = 0
results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)

    report = classification_report(y_test, y_pred, output_dict=True)
    f1_score = report["weighted avg"]["f1-score"]
    results[name] = f1_score
    if f1_score > best_f1:
        best_f1 = f1_score
        best_model = name

    for i in range(len(label_encoder.classes_)):
        fpr, tpr, _ = roc_curve((y_test == i).astype(int), y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} - {label_encoder.classes_[i]} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve for Termination Reason Models")
plt.legend(loc="lower right", fontsize="small")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "roc_curves.png"), dpi=150)
plt.show()

# Print results
for name, score in results.items():
    print(f"{name} Weighted F1 Score: {score:.4f}")
print(f"\nBest Model: {best_model} with F1 Score: {best_f1:.4f}")

# Save artifacts
with open(os.path.join(MODEL_DIR, "best_termination_reason_model.pkl"), "wb") as f:
    pickle.dump(models[best_model], f)
with open(os.path.join(MODEL_DIR, "model_features.pkl"), "wb") as f:
    pickle.dump(X.columns.tolist(), f)
with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
    pickle.dump(label_encoder, f)
print("Model, feature list, and label encoder saved to models/.")
