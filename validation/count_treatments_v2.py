"""
TreatMind V2 - dataset numbers quoted in the manuscript.

Counts distinct treatments with exactly the rule used for Fig. 4
(figures/heatmap/heat_map_v2.py, imported here so the two cannot diverge):
  1. drop any parenthesis, e.g. "Cognitive Behavioral Therapy (Adjunct)"
     -> "Cognitive Behavioral Therapy" (V1 rule);
  2. merge naming variants of the same treatment (SAME_TREATMENT).
Combinations (e.g. "Olanzapine and Fluoxetine") are treatments in their own
right, as in V1.

Also prints the other dataset-level numbers the text quotes.

Run from the TreatMind_Code folder:
    python validation/count_treatments_v2.py
"""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LONG = ROOT / "data" / "TreatMind_long_V2.csv"
WIDE = ROOT / "data" / "TreatMind_V2.csv"

spec = importlib.util.spec_from_file_location("heatmap", ROOT / "figures" / "heatmap" / "heat_map_v2.py")
hm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hm)

df = pd.read_csv(LONG, dtype=str, encoding="utf-8-sig")
wide = pd.read_csv(WIDE, dtype=str, encoding="utf-8-sig")

base = df["Treatment"].map(hm.base_name)
distinct = sorted(base.unique())
single_and = {"Acceptance and Commitment Therapy", "Eye Movement Desensitization and Reprocessing"}
combos = [t for t in distinct if " and " in t and t not in single_and]

print(f"Disorders: {df['Acronym'].nunique()}")
print(f"Treatment profiles: {len(df)}")
print(f"Distinct treatments: {len(distinct)} "
      f"({len(distinct) - len(combos)} single treatments + {len(combos)} combinations)")
print(f"  raw distinct names: {df['Treatment'].nunique()}; "
      f"merged naming variants: {', '.join(f'{k} -> {v}' for k, v in hm.SAME_TREATMENT.items())}")
print(f"Profiles with an SMD: {df['Effect_Size_SMD'].notna().sum()}; "
      f"without: {df['Effect_Size_SMD'].isna().sum()}")
print(f"Drugs.com user ratings: {df['Users_Rating'].notna().sum()} "
      f"(access date: {', '.join(sorted(df['Users_Rating_Access_Date'].dropna().unique()))})")
print(f"Profiles with an FDA application number: {df['FDA_Application_No'].notna().sum()}")
block = [c for c in wide.columns if c.endswith("_1") and not c.startswith("Note")]
print(f"Fields per treatment block (wide file): {len(block)}; "
      f"wide file: {wide.shape[0]} rows x {wide.shape[1]} columns; "
      f"long file: {df.shape[0]} rows x {df.shape[1]} columns")
print()
print("Distinct treatments:")
for i, t in enumerate(distinct, 1):
    print(f"{i:3d}: {t}" + ("  [combination]" if t in combos else ""))
