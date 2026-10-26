import pandas as pd
import re

# --------------------
# Load CSV
# --------------------
df = pd.read_csv("treatments.csv")  # change sep if needed

# --------------------
# Collect all treatment columns
# --------------------
treatment_cols = [col for col in df.columns if col.startswith("Treatment_")]

# --------------------
# Gather treatments into one list
# --------------------
all_treatments = []

for col in treatment_cols:
    # Drop NaN values
    treatments = df[col].dropna().tolist()
    
    # Remove (Adjunct) or (adjunct)
    treatments_cleaned = [re.sub(r'\s*\(adjunct\)', '', t, flags=re.IGNORECASE).strip() for t in treatments]
    
    all_treatments.extend(treatments_cleaned)

# --------------------
# Get unique treatments
# --------------------
distinct_treatments = sorted(set(all_treatments))

# --------------------
# Output results
# --------------------
print(f"Number of distinct treatments: {len(distinct_treatments)}\n")
print("Distinct treatments:")
for i,t in enumerate(distinct_treatments):
    print(f"{i+1}: {t}")
