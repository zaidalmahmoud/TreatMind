"""
TreatMind V2 - length of the treatment profiles, in words.

Two definitions are reported; quote one of them in the manuscript and name it:

  A. Record as retrieved (recommended): the record text exactly as built for
     the RAG evaluation (treatmind_rag_v2, common.record_text): a header line
     "[Record <Treatment_ID>]" followed by "<field>: <value>" for every
     non-empty field except the dataset-level Note_1-Note_4, split on
     white space. This is the unit that was embedded and retrieved, and it
     reproduces the record_validation.md figures (median 334, range 122-653).

  B. V1 rule: values only (field names excluded), words counted with the
     regular expression \\b\\w+\\b over the fields of one treatment block of
     the wide file (Disorder, Acronym and the notes are not part of a block).

Run from the TreatMind_Code folder:
    python validation/profile_word_counts_v2.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LONG = ROOT / "data" / "TreatMind_long_V2.csv"
NOTES = {"Note_1", "Note_2", "Note_3", "Note_4"}

df = pd.read_csv(LONG, dtype=str, encoding="utf-8-sig")
# same number formatting as the RAG package (integers written without ".0")
for c in ["Effect_Size_k_Studies", "Effect_Size_n_Comparisons", "Effect_Size_N_Participants",
          "Users_Rating_N_Reviews", "Effect_Size_Source_PMID"]:
    df[c] = df[c].map(lambda v: v[:-2] if isinstance(v, str) and v.endswith(".0") else v)


def record_text(row):
    lines = [f"[Record {row['Treatment_ID']}]"]
    for col, val in row.items():
        if col in NOTES or pd.isna(val) or str(val).strip() == "":
            continue
        lines.append(f"{col}: {val}")
    return "\n".join(lines)


def values_only(row):
    return " ".join(str(v) for c, v in row.items() if c not in NOTES and not pd.isna(v))


def summary(name, wc):
    wc = np.array(wc)
    print(f"{name}")
    print(f"  profiles: {len(wc)}; median {np.median(wc):g}; mean {wc.mean():.1f}; "
          f"IQR {np.percentile(wc, 25):g}-{np.percentile(wc, 75):g}; range {wc.min()}-{wc.max()}")


summary("A. Record as retrieved (RAG unit)", [len(record_text(r).split()) for _, r in df.iterrows()])
summary("B. V1 rule (values only)",
        [len(re.findall(r"\b\w+\b", values_only(r.drop(["Disorder", "Acronym"])))) for _, r in df.iterrows()])
