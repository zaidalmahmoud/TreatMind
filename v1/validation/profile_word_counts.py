import pandas as pd
import numpy as np
import re

# Original script supplied by the dataset curator.
df = pd.read_csv("TreatMind.csv")
treatment_indices = range(1, 11)
exclude_prefixes = {"Note"}

def get_treatment_columns(i, columns):
    suffix = f"_{i}"
    return [col for col in columns if col.endswith(suffix)
            and not any(col.startswith(p) for p in exclude_prefixes)]

def word_count(text):
    if pd.isna(text):
        return 0
    return len(re.findall(r"\b\w+\b", str(text)))

treatment_word_counts = []
for _, row in df.iterrows():
    for i in treatment_indices:
        cols = get_treatment_columns(i, df.columns)
        treatment_name = row.get(f"Treatment_{i}")
        if pd.isna(treatment_name):
            continue
        text_parts = [str(row[col]) for col in cols if not pd.isna(row[col])]
        combined_text = " ".join(text_parts)
        treatment_word_counts.append(word_count(combined_text))

wc = np.array(treatment_word_counts)
results = {
    "Number of treatment profiles": len(wc),
    "Mean word count": wc.mean(),
    "Median word count": np.median(wc),
    "25th percentile": np.percentile(wc, 25),
    "75th percentile": np.percentile(wc, 75),
    "Min": wc.min(),
    "Max": wc.max(),
}
for k, v in results.items():
    print(f"{k}: {v:.1f}" if isinstance(v, float) else f"{k}: {v}")
