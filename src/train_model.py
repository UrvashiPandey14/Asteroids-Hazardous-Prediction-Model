# src/train_model.py
import os

# Ensure model folder exists
os.makedirs("../model", exist_ok=True)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.combine import SMOTETomek
from xgboost import XGBClassifier
import joblib
import os

# -----------------------------
# 1. Load Data
# -----------------------------
data_path = "data/neo_v2.csv"  # update path to your CSV
df = pd.read_csv(data_path)

# -----------------------------
# 2. Feature Engineering
# -----------------------------
df["avg_diameter"] = (df["est_diameter_min"] + df["est_diameter_max"]) / 2
df["velocity_ratio"] = df["relative_velocity"] / df["miss_distance"]
df["risk_score"] = df["avg_diameter"] * df["velocity_ratio"]

# -----------------------------
# 3. Features & Target
# -----------------------------
features = [
    "est_diameter_min", "est_diameter_max", "avg_diameter",
    "relative_velocity", "miss_distance", "absolute_magnitude",
    "velocity_ratio", "risk_score"
]

X = df[features]
y = df["hazardous"].astype(int)

# -----------------------------
# 4. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 5. Scaling
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 6. SMOTE-Tomek (Partial)
# -----------------------------
smt = SMOTETomek(sampling_strategy=0.6, random_state=42)
X_res, y_res = smt.fit_resample(X_train_scaled, y_train)

# -----------------------------
# 7. Train XGBoost
# -----------------------------
model = XGBClassifier(
    max_depth=4,
    learning_rate=0.08,
    n_estimators=500,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=6,
    gamma=2,
    scale_pos_weight=1.5,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_res, y_res)

# -----------------------------
# 8. Threshold (for prediction)
# -----------------------------
threshold = 0.5  # safest threshold (high recall)
# you can later tune this with precision-recall curve

# -----------------------------
# 9. Evaluation
# -----------------------------
y_proba = model.predict_proba(X_test_scaled)[:,1]
y_pred = (y_proba >= threshold).astype(int)

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 10. Save Model, Scaler, Threshold
# -----------------------------
# Ensure model folder exists
os.makedirs("../model", exist_ok=True)

joblib.dump(model, "model/optimized_asteroid_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(threshold, "model/best_threshold.pkl")

print("\nModel, scaler, and threshold saved in 'model/' folder successfully!")
