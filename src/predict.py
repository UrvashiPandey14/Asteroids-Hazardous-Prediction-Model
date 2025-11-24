# src/predict.py
import pandas as pd
import numpy as np
import joblib
import os
# 1. Paths
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_folder = os.path.join(project_root, "model")
data_folder = os.path.join(project_root, "data")
# Load saved model, scaler, threshold
model = joblib.load(os.path.join(model_folder, "optimized_asteroid_model.pkl"))
scaler = joblib.load(os.path.join(model_folder, "scaler.pkl"))
threshold = joblib.load(os.path.join(model_folder, "best_threshold.pkl"))
# 2. Load new data
data_path = os.path.join(data_folder, "neo_v2_new.csv")  # replace with your new CSV
df_new = pd.read_csv(data_path)
# 3. Feature Engineering
df_new["avg_diameter"] = (df_new["est_diameter_min"] + df_new["est_diameter_max"]) / 2
df_new["velocity_ratio"] = df_new["relative_velocity"] / df_new["miss_distance"]
df_new["risk_score"] = df_new["avg_diameter"] * df_new["velocity_ratio"]
features = [
    "est_diameter_min", "est_diameter_max", "avg_diameter",
    "relative_velocity", "miss_distance", "absolute_magnitude",
    "velocity_ratio", "risk_score"
]
X_new = df_new[features]
# 4. Scale features
X_new_scaled = scaler.transform(X_new)
# 5. Predict
y_proba = model.predict_proba(X_new_scaled)[:,1]
y_pred = (y_proba >= threshold).astype(int)
df_new["hazardous_pred"] = y_pred
df_new["hazardous_prob"] = y_proba
# 6. Save predictions
output_path = os.path.join(project_root, "data", "neo_v2_predictions.csv")
df_new.to_csv(output_path, index=False)
print(f"Predictions saved to {output_path}")
print(df_new[["hazardous_pred", "hazardous_prob"]].head())
