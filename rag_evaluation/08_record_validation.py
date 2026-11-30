"""Step 8: self-containment check of ALL 300 profiles (a full census replaces the earlier random sample).

Every record is checked (300 of 300, so no sampling is needed). Rules are fixed in advance and applied by
code to every record; failed and flagged cases are listed for review.
No API calls are needed.

  C1 identity     Treatment_ID, Disorder, Acronym, Treatment, Purpose, Type, rationale and source present
  C2 estimand     if an SMD is given: interval or reason for none, estimator, comparator, age group or population,
                  outcome, phase, assessment time, duration, source, DOI or PMID, provenance and note present
  C3 no-SMD       if no SMD: Effect_Size_Note starts "No SMD available:" and gives a reason
  C4 safety       at least one of side effects, practical limitations or warnings, and a source for them
  C5 rating       if a Drugs.com rating is given: number of reviews, URL and access date present
  C6 cross-ref    FLAG for manual review: the record mentions another record (another Treatment_ID,
                  "see above", "same as", "other profile" ...). Reviewed by hand: does the record still hold
                  all its own information (mention only), or does it depend on the other record?
  C7 length       fits one embedding call (< 8,000 tokens, estimated as words x 1.4)

Outputs: outputs/record_validation.csv (one row per profile), outputs/record_validation.md
"""
import re

import pandas as pd

from common import OUT, load_df, record_text

df = load_df()
ids = set(df.Treatment_ID)
has = lambda r, c: isinstance(r[c], str) and r[c].strip() != ""  # noqa: E731
XREF = re.compile(r"\b(see above|as above|see below|same as (?:the )?(?:previous|above)|previous profile|"
                  r"see profile|see row|other profile)\b", re.I)
ID_RE = re.compile(r"\b[A-Z]{2,5}\d{2}\b")

rows = []
for _, r in df.iterrows():
    fails = []
    if not all(has(r, c) for c in ["Treatment_ID", "Disorder", "Acronym", "Treatment", "Purpose", "Type",
                                   "Treatment_Selection_Rationale", "Source"]):
        fails.append("C1")
    if has(r, "Effect_Size_SMD"):
        need = ["Effect_Size_Estimator", "Effect_Size_Control", "Effect_Size_Outcome", "Effect_Size_Treatment_Phase",
                "Effect_Size_Assessment_Time", "Effect_Size_Treatment_Duration", "Effect_Size_Source",
                "Effect_Size_Provenance", "Effect_Size_Note"]
        ok = all(has(r, c) for c in need)
        ok &= has(r, "Effect_Size_Interval") or "interval" in str(r.Effect_Size_Provenance).lower() or \
            "no interval" in str(r.Effect_Size_Note).lower() or "reports none" in str(r.Effect_Size_Note).lower()
        ok &= has(r, "Effect_Size_Age_Group") or has(r, "Effect_Size_Population")
        ok &= has(r, "Effect_Size_Source_DOI") or has(r, "Effect_Size_Source_PMID")
        if not ok:
            fails.append("C2")
    else:
        if not (has(r, "Effect_Size_Note") and r.Effect_Size_Note.startswith("No SMD available:")
                and len(r.Effect_Size_Note) > 40):
            fails.append("C3")
    if not ((has(r, "Side_Effects") or has(r, "Practical_Limitations") or has(r, "Warnings"))
            and has(r, "Side_Effects_Limitations_Warnings_Source")):
        fails.append("C4")
    if has(r, "Users_Rating") and not all(has(r, c) for c in ["Users_Rating_N_Reviews", "Users_Rating_URL",
                                                              "Users_Rating_Access_Date"]):
        fails.append("C5")
    text = record_text(r)
    other_ids = {m for m in ID_RE.findall(text) if m in ids and m != r.Treatment_ID}
    if XREF.search(text) or other_ids:
        fails.append("C6")
    words = len(text.split())
    if words * 1.4 >= 8000:
        fails.append("C7")
    rows.append({"Treatment_ID": r.Treatment_ID, "words": words, "has_SMD": has(r, "Effect_Size_SMD"),
                 "failed": ";".join(fails), "cross_refs": ";".join(sorted(other_ids)),
                 "xref_phrase": (XREF.search(text).group(0) if XREF.search(text) else "")})

V = pd.DataFrame(rows)
V.to_csv(OUT / "record_validation.csv", index=False)
n = len(V)
md = ["# Self-containment check of all TreatMind profiles", "",
      f"Records checked: {n} of {len(df)} (full census, no sampling). Rules C1-C7 are listed in 08_record_validation.py.", "",
      "| Rule | Applies to | Passed | Failed |", "|---|---|---|---|"]
applies = {"C1": n, "C2": int(V.has_SMD.sum()), "C3": int((~V.has_SMD).sum()), "C4": n,
           "C5": int(df.Users_Rating.notna().sum()), "C6": n, "C7": n}
for c, lab in [("C1", "Identity fields"), ("C2", "Complete estimand (SMD profiles)"), ("C3", "Reason for missing SMD"),
               ("C4", "Safety information with source"), ("C5", "Rating provenance"),
               ("C6", "Mentions another record (flag for manual review)"), ("C7", "Fits one embedding call")]:
    f = int(V.failed.str.contains(c).sum())
    md.append(f"| {c} {lab} | {applies[c]} | {applies[c] - f} | {f} |")
md += ["", f"Records passing all rules C1-C5 and C7: {int((~V.failed.str.contains('C[1-57]')).sum())}/{n}; "
       f"flagged under C6: {int(V.failed.str.contains('C6').sum())}. "
       f"Length: median {int(V.words.median())} words (range {V.words.min()}-{V.words.max()}).", ""]
F = V[V.failed != ""]
if len(F):
    md += ["## Failed or flagged cases", "",
           "C6 flags are reviewed by hand: fill the last column with 'mention only' or 'depends on other record'.", "",
           "| Treatment_ID | Rules | Detail | Manual review |", "|---|---|---|---|"]
    for _, x in F.iterrows():
        md.append(f"| {x.Treatment_ID} | {x.failed} | {x.cross_refs or x.xref_phrase} | |")
(OUT / "record_validation.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
