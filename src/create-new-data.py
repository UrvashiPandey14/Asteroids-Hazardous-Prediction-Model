# create_new_data.py
import pandas as pd

# Load original dataset
df = pd.read_csv("data/neo_v2.csv")

# Take a small random sample for testing
df_new = df.sample(10, random_state=42)  # 10 random rows

# Drop 'hazardous' column if present (so model predicts it)
if 'hazardous' in df_new.columns:
    df_new = df_new.drop(columns=['hazardous'])

# Save to new CSV
df_new.to_csv("data/neo_v2_new.csv", index=False)

print("neo_v2_new.csv created with 10 sample rows in data/ folder.")
print(df_new.head())
