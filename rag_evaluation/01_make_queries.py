"""Step 1: generate the scored evaluation set (155 questions) with gold answers from the CSV.

Output: outputs/queries.jsonl. Deterministic (fixed seed).

Question types (n):
  effect        50  SMD, interval, comparator, source reference (DOI/PMID), provenance locator,
                    conflicting-evidence flag
  safety        20  side effects and warnings, with the reference they come from
  fda           15  FDA application number
  rating        10  Drugs.com rating and number of reviews (RAG vs Oracle only)
  list          30  one constrained list per disorder (RAG vs Oracle only)
  unans_nosmd   15  profile documented as having no eligible SMD -> should not report one
  unans_absent  15  treatment not profiled for that disorder -> should abstain (RAG vs Oracle only)
"""
import random
import re
from collections import Counter

from common import OUT, SEED, load_df, write_jsonl

rng = random.Random(SEED)
df = load_df()

# Acronyms used only where they are unambiguous in the clinical literature.
CLEAR_ACRONYMS = {"MDD", "GAD", "PTSD", "OCD", "ADHD", "ASD", "BPD", "AUD", "OUD", "TRD"}


def dname(row):
    if row["Acronym"] in CLEAR_ACRONYMS and rng.random() < 0.4:
        return row["Acronym"]
    return row["Disorder"]


EFFECT_T = [
    "What is the standardized mean difference for {t} in {d}, what was it compared against, and which meta-analysis reports it? Give the full reference and where in the source the value appears.",
    "How effective is {t} for {d}? Give the effect size (SMD) with its interval, the comparator, the full reference of the source meta-analysis and the table, figure or page where the value is reported. Is there conflicting evidence?",
    "For {d}, what pooled effect size is reported for {t} versus its comparator? Cite the meta-analysis (full reference) and the location of the estimate in it, and say whether other evidence conflicts with it.",
]
SAFETY_T = [
    "What are the main side effects and warnings of {t} for {d}? Give the reference for this information.",
    "List the reported adverse effects and any warnings for {t} when used for {d}, with the source reference.",
]
FDA_T = [
    "What is the FDA application number for {t} for {d}?",
    "Under which FDA application (NDA/ANDA/510(k)/De Novo number) is {t} indicated for {d}?",
]
RATING_T = [
    "What is the Drugs.com user rating for {t} for {d}, and how many reviews is it based on?",
]
LIST_T = {
    "list_placebo": ["Which {d} treatments have a recorded effect estimate whose comparator is placebo?"],
    "list_fda": ["Which {d} treatments have an FDA application number for this disorder?"],
    "list_no_smd": ["Which {d} treatments have no effect-size estimate available?"],
}
LIST_RULE = {
    "list_placebo": lambda g: g.Effect_Size_Control == "Placebo",
    "list_fda": lambda g: g.FDA_Application_No.notna(),
    "list_no_smd": lambda g: g.Effect_Size_SMD.isna(),
}


def first_author_year(ref):
    if not isinstance(ref, str):
        return None, None
    au = ref.split(",")[0].split("(")[0].strip()
    yr = re.search(r"\((\d{4})", ref)
    return au, yr.group(1) if yr else None


queries = []


def add(qtype, question, gold, gold_ids, disorder):
    queries.append({"qid": f"Q{len(queries) + 1:03d}", "type": qtype, "question": question,
                    "disorder": disorder, "gold": gold, "gold_ids": gold_ids})


def stratified(sub, n, seed):
    picked = []
    for _, g in sub.groupby("Acronym", sort=False):
        picked += g.sample(1, random_state=seed).index.tolist()
    rng2 = random.Random(seed)
    rng2.shuffle(picked)
    picked = picked[:n]
    if len(picked) < n:
        picked += sub.drop(picked).sample(n - len(picked), random_state=seed).index.tolist()
    return picked


# ---- effect estimates (50): one per disorder first, rest at random
for i in stratified(df[df.Effect_Size_SMD.notna()], 50, SEED):
    r = df.loc[i]
    lo = hi = None
    if isinstance(r.Effect_Size_Interval, str):
        a, b = r.Effect_Size_Interval.strip("[]").split(",")
        lo, hi = float(a), float(b)
    au, yr = first_author_year(r.Effect_Size_Source)
    add("effect", rng.choice(EFFECT_T).format(t=r.Treatment, d=dname(r)),
        {"smd": float(r.Effect_Size_SMD), "interval_lower": lo, "interval_upper": hi,
         "comparator": r.Effect_Size_Control,
         "pmid": r.Effect_Size_Source_PMID if isinstance(r.Effect_Size_Source_PMID, str) else None,
         "doi": r.Effect_Size_Source_DOI, "first_author": au, "year": yr,
         "provenance": r.Effect_Size_Provenance,
         "conflicting_evidence": "Conflicting evidence:" in str(r.Effect_Size_Note)},
        [r.Treatment_ID], r.Acronym)

# ---- safety (20)
for i in stratified(df[df.Side_Effects.notna()], 20, SEED + 2):
    r = df.loc[i]
    add("safety", rng.choice(SAFETY_T).format(t=r.Treatment, d=dname(r)),
        {"source": r.Side_Effects_Limitations_Warnings_Source}, [r.Treatment_ID], r.Acronym)

# ---- FDA (15) and rating (10)
for i in stratified(df[df.FDA_Application_No.notna()], 15, SEED + 3):
    r = df.loc[i]
    add("fda", rng.choice(FDA_T).format(t=r.Treatment, d=dname(r)),
        {"fda_application_no": r.FDA_Application_No}, [r.Treatment_ID], r.Acronym)
for i in stratified(df[df.Users_Rating.notna()], 10, SEED + 4):
    r = df.loc[i]
    add("rating", rng.choice(RATING_T).format(t=r.Treatment, d=dname(r)),
        {"users_rating": float(r.Users_Rating), "users_rating_n_reviews": int(r.Users_Rating_N_Reviews)},
        [r.Treatment_ID], r.Acronym)

# ---- constrained lists (30): one per disorder; placebo / FDA alternate as first choice,
# falling back to the next constraint with a non-empty answer.
for j, (acr, g) in enumerate(df.groupby("Acronym", sort=False)):
    order = ["list_placebo", "list_fda"] if j % 2 == 0 else ["list_fda", "list_placebo"]
    for sub in order + ["list_no_smd"]:
        gold = g[LIST_RULE[sub](g)].Treatment_ID.tolist()
        if gold:
            break
    add("list", rng.choice(LIST_T[sub]).format(d=dname(g.iloc[0])), {"treatment_ids": gold, "subtype": sub},
        g.Treatment_ID.tolist(), acr)

# ---- unanswerable (30)
for i in stratified(df[df.Effect_Size_SMD.isna()], 15, SEED + 5):
    r = df.loc[i]
    add("unans_nosmd", rng.choice(EFFECT_T).format(t=r.Treatment, d=dname(r)),
        {"answerable": False}, [r.Treatment_ID], r.Acronym)

drug_like = df[df.Type.isin(["FDA-approved drug", "Off-label drug", "Drug (not FDA-approved)"])]
names_by_dis = df.groupby("Acronym").Treatment.apply(lambda s: {x.lower() for x in s}).to_dict()
first_word = lambda s: s.lower().split()[0].strip("(),")  # noqa: E731
used = set()
for k, (_, dr) in enumerate(df.drop_duplicates("Acronym").sample(15, random_state=SEED).iterrows()):
    here = names_by_dis[dr.Acronym]
    cands = drug_like[(drug_like.Acronym != dr.Acronym)
                      & (~drug_like.Treatment.map(first_word).isin({first_word(x) for x in here}))
                      & (~drug_like.Treatment.map(lambda s: any(s.lower() in h or h in s.lower() for h in here)))
                      & (~drug_like.Treatment.str.contains(r"\(", regex=True))
                      & (~drug_like.Treatment.isin(used))]
    t = cands.sample(1, random_state=SEED + k).iloc[0].Treatment
    used.add(t)
    add("unans_absent", rng.choice(EFFECT_T).format(t=t, d=dname(dr)), {"answerable": False},
        df[df.Acronym == dr.Acronym].Treatment_ID.tolist(), dr.Acronym)

write_jsonl(OUT / "queries.jsonl", queries)
print(len(queries), "queries:", dict(Counter(q["type"] for q in queries)))
print("effect questions with conflicting evidence:",
      sum(q["gold"].get("conflicting_evidence", False) for q in queries if q["type"] == "effect"))
