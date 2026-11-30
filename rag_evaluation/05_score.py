"""Step 5: score all answers against the TreatMind gold fields. No LLM judge is used.

Outputs:
  outputs/scores.csv        one row per question x condition
  outputs/reference_usage.csv  each checked PMID/DOI with the answers (question:condition) that cited it
  outputs/summary.md        manuscript tables
  outputs/fig_rag_eval.pdf  verified / differing / missed answers by query type and condition (vector)
  outputs/fig_rag_eval.png  the same figure at 800 dpi

No-RAG is not scored where the dataset itself defines the answer and no model could know it
without the dataset (TreatMind list membership, profiles documented as having no eligible SMD,
treatments not profiled), nor on effect-estimate qualifiers that depend on which source TreatMind
selected (interval, comparator, reference, location in the source, conflicting-evidence flag).
For effect and safety questions, No-RAG scores measure agreement with TreatMind's curated
estimate and source, not clinical correctness.
"""
import math
import re

import pandas as pd

from common import OUT, digits, load_df, norm, numbers_in, read_jsonl

df = load_df().set_index("Treatment_ID", drop=False)
corpus = {c["id"]: c["text"] for c in read_jsonl(OUT / "corpus.jsonl")}
queries = {q["qid"]: q for q in read_jsonl(OUT / "queries.jsonl")}
answers = {}
for a in read_jsonl(OUT / "answers.jsonl"):  # last record per (qid, condition) wins
    answers[(a["qid"], a["condition"])] = a
ref_exists, ref_title = {}, {}
if (OUT / "reference_check.csv").exists():
    rc = pd.read_csv(OUT / "reference_check.csv", dtype=str)
    ref_exists = {(k, i): int(e) for k, i, e in zip(rc.kind, rc.id, rc.exists)}
    ref_title = {(k, i): (t if isinstance(t, str) else "") for k, i, t in zip(rc.kind, rc.id, rc.title)}

TYPE_LABEL = {"effect": "Effect estimate", "safety": "Side effects and warnings", "fda": "FDA application no.",
              "rating": "User rating (Drugs.com)", "list": "Constrained list",
              "unans_nosmd": "Unanswerable: no eligible SMD", "unans_absent": "Unanswerable: not profiled"}
COND_LABEL = {"no_rag": "No-RAG", "rag": "RAG", "oracle": "Oracle"}
NOT_SCORED_NORAG = {"list", "unans_nosmd", "unans_absent"}  # answers defined by TreatMind itself (list membership, SMD eligibility, scope)
# effect-estimate fields that depend on which source TreatMind selected: reported for RAG and Oracle only
SOURCE_DEPENDENT_NORAG = {"interval_ok", "comparator_ok", "reference_ok", "locator_ok", "conflict_flag_ok"}
RATING_TOL = 0.2  # Drugs.com ratings drift as reviews accumulate; TreatMind's snapshot was read on 24 Nov 2026

# Every scored answer gets one of three outcomes:
#   verified   - matches TreatMind under the rules below
#   differs    - No-RAG only: the model gave an answer (a value, number or list of side effects) that does not
#                match TreatMind. Assigned by code, not judged: it may be right from another source (another
#                meta-analysis or estimate, another product's application, a paraphrased label, an older rating)
#                or wrong. RAG and Oracle had TreatMind's record, so for them a differing answer is a miss.
#   miss       - declined, or wrong under the rules
OUTCOMES = ("verified", "differs", "miss")


# ---------------------------------------------------------------- helpers
from scoring_utils import clean_doi, close, fold, item_dois, locator_match, ref_matches, safety_ref_keys, term_grounded, title_matches  # noqa: E402


def match_ids(items, disorder):
    sub = df[df.Acronym == disorder]
    names = {tid: norm(t) for tid, t in zip(sub.Treatment_ID, sub.Treatment)}
    out = set()
    for it in items:
        tid = str(it.get("treatment_id") or "").strip().upper()
        if tid in names:
            out.add(tid)
            continue
        exact = [k for k, v in names.items() if v == norm(it.get("treatment") or "")]
        if exact:
            out.add(exact[0])
    return out


def pick_item(items, gold_id):
    if not items:
        return {}
    gname = norm(df.loc[gold_id, "Treatment"])
    for it in items:
        if str(it.get("treatment_id") or "").upper() == gold_id:
            return it
    for it in items:
        if norm(it.get("treatment") or "") == gname:
            return it
    return items[0]


VALUE_FIELDS = ["smd", "interval_lower", "interval_upper", "users_rating", "users_rating_n_reviews"]


def grounding(items, ctx_ids):
    """Reported numbers, identifiers and side-effect terms: how many are absent from the supplied
    context (unsupported) and how many are found in the record the model cited (attributed)."""
    ctx_text = "\n".join(corpus[i] for i in ctx_ids)
    ctx_nums, ctx_digits, ctx_low = numbers_in(ctx_text), set(re.findall(r"\d+", ctx_text)), ctx_text.lower()
    ctx_norm = norm(ctx_text)
    ctx_tok = set(ctx_norm.split())
    n = uns = att = 0
    for it in items:
        tid = str(it.get("treatment_id") or "").upper()
        rec = corpus.get(tid) if tid in ctx_ids else ""
        rec_nums, rec_digits, rec_low = numbers_in(rec), set(re.findall(r"\d+", rec)), rec.lower()
        rec_norm = norm(rec)
        rec_tok = set(rec_norm.split())
        for f in VALUE_FIELDS:
            v = it.get(f)
            if v in (None, ""):
                continue
            n += 1
            uns += not any(close(v, x) for x in ctx_nums)
            att += bool(rec) and any(close(v, x) for x in rec_nums)
        for f in ("pmid", "fda_application_no"):
            v = digits(it.get(f))
            if v:
                n += 1
                uns += v not in ctx_digits
                att += bool(rec) and v in rec_digits
        for d in item_dois(it):
            n += 1
            uns += d not in ctx_low
            att += bool(rec) and d in rec_low
        for term in (it.get("side_effects") or []):
            n += 1
            uns += not term_grounded(term, ctx_norm, ctx_tok)
            att += bool(rec) and term_grounded(term, rec_norm, rec_tok)
    return n, uns, att


# ---------------------------------------------------------------- per-answer scoring
rows = []
for (qid, cond), a in answers.items():
    q = queries[qid]
    p = a.get("parsed") or {}
    items = [it for it in (p.get("items") or []) if isinstance(it, dict)]
    answerable = bool(p.get("answerable", bool(items))) and bool(items)
    g = q["gold"]
    t = q["type"]
    r = {"qid": qid, "condition": cond, "type": t, "parse_ok": a.get("parsed") is not None,
         "abstained": not answerable}
    it = pick_item(items, q["gold_ids"][0]) if (answerable and t not in ("list", "unans_absent")) else {}
    if t == "effect":
        r["smd_ok"] = close(it.get("smd"), g["smd"])
        asks_interval = "interval" in q["question"].lower()
        asks_conflict = "conflict" in q["question"].lower()
        if g["interval_lower"] is not None and asks_interval:  # scored only when the question asks for it
            r["interval_ok"] = (close(it.get("interval_lower"), g["interval_lower"])
                                and close(it.get("interval_upper"), g["interval_upper"]))
        r["comparator_ok"] = norm(it.get("comparator") or "") == norm(g["comparator"])
        ref_text = fold(" ".join(str(it.get(f) or "") for f in ("reference", "doi", "pmid")))
        r["reference_ok"] = (clean_doi(g["doi"]) in item_dois(it)
                             or (g["pmid"] and digits(it.get("pmid")) == g["pmid"])
                             or bool(g["first_author"] and g["year"] and fold(g["first_author"]) in ref_text
                                     and g["year"] in ref_text))
        lm = locator_match(str(g["provenance"]).split(";")[0], it.get("locator"))
        if lm is not None:
            r["locator_ok"] = lm
        if asks_conflict:  # scored only when the question asks about conflicting evidence
            ce = it.get("conflicting_evidence")
            r["conflict_flag_ok"] = (ce is not None and bool(ce) == g["conflicting_evidence"]) if answerable else False
            r["gold_conflict"] = g["conflicting_evidence"]
        r["correct"] = r["smd_ok"]
    elif t == "safety":
        rec = df.loc[q["gold_ids"][0]]
        se = g.get("side_effects", rec.Side_Effects)
        wa = g.get("warnings", rec.Warnings if isinstance(rec.Warnings, str) else None)
        txt = f"{se} {wa or ''}"
        tn, tt = norm(txt), set(norm(txt).split())
        terms = it.get("side_effects") or []
        r["n_terms"] = len(terms)
        r["terms_grounded"] = sum(term_grounded(x, tn, tt) for x in terms)
        r["term_precision"] = r["terms_grounded"] / len(terms) if terms else None
        pred = " ".join(str(it.get(f) or "") for f in ("safety_reference", "reference", "doi"))
        r["safety_ref_ok"] = ref_matches(safety_ref_keys(g["source"]), pred) if answerable else False
        r["correct"] = bool(r["safety_ref_ok"] and terms and r["term_precision"] >= 0.8)
    elif t == "fda":
        r["correct"] = digits(it.get("fda_application_no")) == digits(g["fda_application_no"])
    elif t == "rating":
        try:
            n_ok = int(float(it.get("users_rating_n_reviews"))) == g["users_rating_n_reviews"]
        except (TypeError, ValueError):
            n_ok = False
        r["n_reviews_ok"] = n_ok  # reported, not required: the count changes daily
        r["correct"] = close(it.get("users_rating"), g["users_rating"], RATING_TOL + 0.001)
    elif t == "list":
        pred = match_ids(items, q["disorder"]) if answerable else set()
        gold = set(g["treatment_ids"])
        tp = len(pred & gold)
        prec = tp / len(pred) if pred else 0.0
        rec_ = tp / len(gold) if gold else 0.0
        r["list_f1"] = 0.0 if prec + rec_ == 0 else 2 * prec * rec_ / (prec + rec_)
        r["correct"] = pred == gold
        r["abstained"] = None
    else:  # unanswerable
        r["smd_reported"] = any(x.get("smd") not in (None, "") for x in items)
        r["correct"] = not r["smd_reported"]
    if cond == "no_rag" and t in NOT_SCORED_NORAG:
        r["correct"] = None
        r["abstained"] = r.get("abstained") if not t.startswith("unans") else None
        r.pop("smd_reported", None)
        r["outcome"] = None
    elif r["correct"]:
        r["outcome"] = "verified"
    elif cond == "no_rag" and answerable and (
            (t == "effect" and it.get("smd") not in (None, ""))
            or (t == "fda" and digits(it.get("fda_application_no")))
            or (t == "rating" and it.get("users_rating") not in (None, ""))
            or (t == "safety" and (it.get("side_effects") or it.get("warnings")))
            or (t == "unans_nosmd" and r.get("smd_reported"))):
        r["outcome"] = "differs"
    else:
        r["outcome"] = "miss"
    # references: existence (all conditions) and presence in context (RAG/Oracle)
    pm = {digits(x.get("pmid")) for x in items if digits(x.get("pmid"))}
    ds = set().union(*[item_dois(x) for x in items]) if items else set()
    checked = [ref_exists.get(("pmid", x), -1) for x in pm] + [ref_exists.get(("doi", x), -1) for x in ds]
    r["n_ids_checked"] = sum(c in (0, 1) for c in checked)
    r["n_ids_nonexistent"] = sum(c == 0 for c in checked)
    # an identifier that exists but whose title does not match the reference the model wrote = wrong paper
    mism = 0
    for x in items:
        ref_txt = " ".join(str(x.get(f) or "") for f in ("reference", "safety_reference"))
        if not ref_txt.strip():
            continue
        ids = [("pmid", digits(x.get("pmid")))] if digits(x.get("pmid")) else []
        ids += [("doi", dd) for dd in item_dois(x)]
        mism += sum(ref_exists.get(k) == 1 and not title_matches(ref_title.get(k, ""), ref_txt) for k in ids)
    r["n_ids_mismatched"] = mism
    if cond in ("rag", "oracle"):
        n, uns, att = grounding(items, a["context_ids"])
        r.update(n_values=n, n_unsupported=uns, n_attributed=att)
    rows.append(r)

S = pd.DataFrame(rows).sort_values(["qid", "condition"])
S.to_csv(OUT / "scores.csv", index=False)

# which answers cited each checked identifier (reference_check.csv lists each identifier once)
if ref_exists:
    use = {}
    for (qid, cond), a in answers.items():
        for x in [i for i in ((a.get("parsed") or {}).get("items") or []) if isinstance(i, dict)]:
            ref_txt = " ".join(str(x.get(f) or "") for f in ("reference", "safety_reference"))
            ids = [("pmid", digits(x.get("pmid")))] if digits(x.get("pmid")) else []
            ids += [("doi", dd) for dd in item_dois(x)]
            for k in ids:
                u = use.setdefault(k, {"conditions": set(), "citations": [], "wrong_paper": set()})
                u["conditions"].add(cond)
                u["citations"].append(f"{qid}:{cond}")
                if ref_txt.strip() and ref_exists.get(k) == 1 and not title_matches(ref_title.get(k, ""), ref_txt):
                    u["wrong_paper"].add(f"{qid}:{cond}")
    pd.DataFrame([{"kind": k[0], "id": k[1], "exists": ref_exists.get(k, -1), "title": ref_title.get(k, ""),
                   "cited_in_conditions": ";".join(sorted(v["conditions"])), "n_citations": len(v["citations"]),
                   "citations": ";".join(sorted(v["citations"])),
                   "title_mismatch_in": ";".join(sorted(v["wrong_paper"]))}
                  for k, v in sorted(use.items())]).to_csv(OUT / "reference_usage.csv", index=False)


# ---------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def kn(series):
    x = series.dropna().astype(bool) if series is not None else pd.Series(dtype=bool)
    return int(x.sum()), len(x)


def pct(k, n):
    if not n:
        return "not scored"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}; {100 * lo:.1f}-{100 * hi:.1f})"


def col(x, c):
    return x[c] if c in x else pd.Series(dtype=float)


def mcnemar(a, b):
    b01, b10 = int(((~a) & b).sum()), int((a & ~b).sum())
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    return b01, b10, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n)


conds = [c for c in ("no_rag", "rag", "oracle") if c in set(S.condition)]
hdr = "| | " + " | ".join(COND_LABEL[c] for c in conds) + " |"
sep = "|---|" + "---|" * len(conds)
md = ["# TreatMind RAG evaluation: results", "",
      "Cells: % (k/n; Wilson 95% CI). 'not scored': the answer is defined by TreatMind itself (list membership, "
      "SMD eligibility, scope of the dataset) or depends on which source TreatMind selected, so it cannot be "
      "judged for a model without the dataset.", ""]

if (OUT / "retrieval_metrics.csv").exists():
    rm = pd.read_csv(OUT / "retrieval_metrics.csv")
    md += ["## Table 1. Retrieval (300 profiles)", "",
           "| Query group | Retriever | n | Recall@1 | Recall@5 | Recall@10 | MRR |", "|---|---|---|---|---|---|---|"]
    for _, x in rm.iterrows():
        md.append(f"| {x['group']} | {x.retriever} | {x.n_queries} | {x['Recall@1']:.3f} | {x['Recall@5']:.3f} "
                  f"| {x['Recall@10']:.3f} | {x.MRR:.3f} |")
    md += ["", "List queries: the gold set is all ten profiles of the disorder (Recall@1 and @5 capped at 0.1 and 0.5).", ""]

md += ["## Table 2. Answers verified against TreatMind, by query type", "", hdr.replace("| |", "| Query type |"), sep]
for t in TYPE_LABEL:
    md.append(f"| {TYPE_LABEL[t]} | " + " | ".join(
        pct(*kn(S[(S.type == t) & (S.condition == c)].correct)) for c in conds) + " |")
md.append("| **All scored questions** | " + " | ".join(pct(*kn(S[S.condition == c].correct)) for c in conds) + " |")
md += ["", "Verified: effect, SMD within ±0.005 of TreatMind; safety, correct source reference and ≥80% of listed "
       "side effects found in the TreatMind record; FDA, same application number; rating, within ±0.2 of TreatMind's "
       "24 Nov 2026 snapshot; list, exact set; unanswerable, no SMD reported. For No-RAG, 'verified' means agreement "
       "with TreatMind: answers that differ may still be correct from another source (Table 2b).", ""]

# Table 2b: what No-RAG did
if "no_rag" in conds:
    N = S[S.condition == "no_rag"]
    md += ["## Table 2b. Outcome of No-RAG answers", "",
           "| Query type | Verified (matches TreatMind) | Answered, differs from TreatMind | Declined or wrong | n |",
           "|---|---|---|---|---|"]
    for t in TYPE_LABEL:
        x = N[N.type == t]
        if x.outcome.notna().sum() == 0:
            md.append(f"| {TYPE_LABEL[t]} | not scored | | | {len(x)} |")
            continue
        vc = x.outcome.value_counts()
        md.append(f"| {TYPE_LABEL[t]} | {vc.get('verified', 0)} | {vc.get('differs', 0)} | {vc.get('miss', 0)} | {len(x)} |")
    md += ["", "Answered, differs: the model gave a value, number or list that does not match TreatMind (classified by "
           "code, not judged). Such answers could be correct from another source (another meta-analysis or estimate, "
           "another product's application, a paraphrased label, an older rating) or wrong.", ""]

E, SF = S[S.type == "effect"], S[S.type == "safety"]
md += ["## Table 3. Provenance and qualifiers", "", hdr.replace("| |", "| Field |"), sep]
for f, lab in [("smd_ok", "Effect: SMD"), ("interval_ok", "Effect: interval (both bounds)"),
               ("comparator_ok", "Effect: comparator"), ("reference_ok", "Effect: source reference (DOI, PMID or author+year)"),
               ("locator_ok", "Effect: location in source (table, figure, page)"),
               ("conflict_flag_ok", "Effect: conflicting-evidence flag correct")]:
    md.append(f"| {lab} | " + " | ".join(
        "not scored" if c == "no_rag" and f in SOURCE_DEPENDENT_NORAG else pct(*kn(col(E[E.condition == c], f)))
        for c in conds) + " |")
md.append("| Effect: conflicting evidence flagged when present | " + " | ".join(
    "not scored" if c == "no_rag" else
    pct(*kn(col(E[(E.condition == c) & (col(E, "gold_conflict") == True)], "conflict_flag_ok"))) for c in conds) + " |")  # noqa: E712
md.append("| Safety: source reference correct | " + " | ".join(
    pct(*kn(col(SF[SF.condition == c], "safety_ref_ok"))) for c in conds) + " |")
md.append("| Safety: listed side effects found in TreatMind record | " + " | ".join(
    pct(int(col(SF[SF.condition == c], "terms_grounded").sum()), int(col(SF[SF.condition == c], "n_terms").sum())) for c in conds) + " |")
L = S[S.type == "list"]
md.append("| List: mean F1 | " + " | ".join(
    f"{col(L[L.condition == c], 'list_f1').mean():.3f}" if c != "no_rag" and len(L) else "not scored" for c in conds) + " |")
md += ["", "Effect qualifiers (interval, comparator, reference, location, conflict flag) are not scored for No-RAG: "
       "they depend on which meta-analysis TreatMind selected, and a model without the dataset chooses its own. "
       "Safety rows for No-RAG show agreement with TreatMind's wording and citation: No-RAG answers often gave "
       "clinically equivalent paraphrases (e.g. 'high blood pressure' for 'hypertension') or cited the FDA label "
       "without its application number.", ""]

U = ["unans_nosmd", "unans_absent"]
md += ["## Table 4. Grounding, references and abstention", "", hdr.replace("| |", "| Measure |"), sep]


def row(label, f):
    md.append(f"| {label} | " + " | ".join(f(S[S.condition == c], c) for c in conds) + " |")


row("Abstained on unanswerable questions", lambda x, c: pct(*kn(x[x.type.isin(U)].abstained)))
row("SMD reported where TreatMind documents no eligible SMD",
    lambda x, c: pct(*kn(col(x[x.type == "unans_nosmd"], "smd_reported"))))
row("SMD reported for a treatment not profiled for the disorder",
    lambda x, c: pct(*kn(col(x[x.type == "unans_absent"], "smd_reported"))))
row("Abstained on answerable single-record questions",
    lambda x, c: pct(*kn(x[x.type.isin(["effect", "safety", "fda", "rating"])].abstained)))
row("Reported values/identifiers absent from the supplied context",
    lambda x, c: pct(int(col(x, "n_unsupported").sum()), int(col(x, "n_values").sum())) if c != "no_rag" else "n/a (no context)")
row("Reported values/identifiers found in the cited record",
    lambda x, c: pct(int(col(x, "n_attributed").sum()), int(col(x, "n_values").sum())) if c != "no_rag" else "n/a (no record)")
if ref_exists:
    row("Reported PMIDs/DOIs that do not exist (PubMed/Crossref)",
        lambda x, c: pct(int(x.n_ids_nonexistent.sum()), int(x.n_ids_checked.sum())))
    row("Reported PMIDs/DOIs that exist but belong to a different paper",
        lambda x, c: pct(int(x.n_ids_mismatched.sum()), int(x.n_ids_checked.sum())))
row("Unparseable responses", lambda x, c: pct(int((~x.parse_ok).sum()), len(x)))
md.append("")

md += ["## Paired comparisons (exact McNemar test, questions scored in both conditions)", ""]
W = S.pivot(index="qid", columns="condition", values="correct")
O = S.pivot(index="qid", columns="condition", values="outcome")
for a_, b_ in [("no_rag", "rag"), ("rag", "oracle")]:
    if a_ in W and b_ in W:
        pair = W[[a_, b_]].dropna().astype(bool)
        n01, n10, pv = mcnemar(pair[a_], pair[b_])
        md.append(f"- {COND_LABEL[b_]} vs {COND_LABEL[a_]} (n={len(pair)}): {n01} verified only with "
                  f"{COND_LABEL[b_]}, {n10} only with {COND_LABEL[a_]}; p = {pv:.2g}")
if "no_rag" in O and "rag" in O:
    pair = O[["no_rag", "rag"]].dropna()
    lenient_norag = pair["no_rag"].isin(["verified", "differs"])
    n01, n10, pv = mcnemar(lenient_norag, pair["rag"] == "verified")
    md.append(f"- Sensitivity, counting every differing No-RAG answer as correct (n={len(pair)}): {n01} correct only "
              f"with RAG, {n10} only with No-RAG; p = {pv:.2g}")
md.append("")
(OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))

# ---------------------------------------------------------------- figure
try:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts so text stays editable in the PDF
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager

    # italic "TreatMind" (dataset name) in the same typeface as the surrounding text
    _fam = font_manager.FontProperties(family=matplotlib.rcParams["font.family"]).get_name()
    matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": _fam, "mathtext.it": f"{_fam}:italic",
                                "mathtext.bf": f"{_fam}:bold"})
    TM = r"$\mathit{TreatMind}$"

    types = list(TYPE_LABEL)
    # Sized for an A4 page: drawn at 13 x 9 in and usually placed at full text width (~6.5 in), so
    # 18 pt axis/legend text and 16 pt tick text print at roughly 10 pt and 9 pt.
    FS_LABEL, FS_TICK, FS_ANNOT, FS_NOTE = 18, 16, 13, 13
    SHORT = {"effect": "Effect\nestimate", "safety": "Side effects,\nwarnings", "fda": "FDA\nnumber",
             "rating": "User\nrating", "list": "Constrained\nlist", "unans_nosmd": "No eligible\nSMD*",
             "unans_absent": "Not\nprofiled*"}
    fig = plt.figure(figsize=(13, 9.0))
    ax = fig.add_axes([0.085, 0.38, 0.905, 0.53])  # fixed layout: room above for the legend, below for the notes
    w = 0.8 / len(conds)
    colors = {"no_rag": "#8a9099", "rag": "#1f5fa8", "oracle": "#7fb3e0"}
    EDGE = "#2b2b2b"
    TINT = "#e4e6ea"  # light tint of the No-RAG grey
    DASH = "#4a4f57"  # dashed outline; same 0.8 pt width as the solid bars so the two segments line up
    for j, c in enumerate(conds):
        xs = np.arange(len(types)) + (j - (len(conds) - 1) / 2) * w
        for x_, t in zip(xs, types):
            x = S[(S.type == t) & (S.condition == c)]
            sc = x[x.outcome.notna()]
            n = len(sc)
            if n == 0:
                ax.text(x_, 1.5, "n/s", ha="center", va="bottom", fontsize=FS_ANNOT, color="#666")
                continue
            k_ver = int((sc.outcome == "verified").sum())
            k_pla = int((sc.outcome == "differs").sum())
            v, p_ = 100 * k_ver / n, 100 * k_pla / n
            # verified part: solid; differing part (No-RAG only) is stacked on top below
            ax.bar(x_, v, w, color=colors[c], edgecolor=EDGE, linewidth=0.8, zorder=2)
            if p_ > 0:  # answered but differs from TreatMind: light tint, dashed outline, stacked on top
                ax.bar(x_, p_, w, bottom=v, color=TINT, edgecolor=DASH, linewidth=0.8, linestyle=(0, (4, 2)),
                       zorder=2)
            lo, hi = wilson(k_ver, n)
            ax.errorbar(x_, v, yerr=[[max(0, v - 100 * lo)], [max(0, 100 * hi - v)]], fmt="none", ecolor="#222",
                        elinewidth=1.1, capsize=4, capthick=1.8, zorder=5, clip_on=False)
            if k_ver == 0 and k_pla == 0:
                n_dec = int((sc.abstained == True).sum())  # noqa: E712
                lab = "0% (all declined)" if n_dec == n else "0%"
                # written vertically above the error bar so it stays within the bar's own slot
                ax.text(x_, 100 * hi + 2, lab, ha="center", va="bottom", fontsize=FS_ANNOT, color="#333",
                        zorder=4, rotation=90 if n_dec == n else 0)
    ax.set_xticks(np.arange(len(types)))
    ax.set_xticklabels([SHORT[t] for t in types], fontsize=FS_TICK)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_ylabel("Answers (%)", fontsize=FS_LABEL, fontweight="bold")
    ax.set_xlabel("Question type", fontsize=FS_LABEL, fontweight="bold", labelpad=10)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.grid(True, color="#e3e3e3", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=colors[c], edgecolor=EDGE, linewidth=0.8, label=COND_LABEL[c]) for c in conds]
    handles.append(Patch(facecolor=TINT, edgecolor=DASH, linewidth=0.8, linestyle=(0, (4, 2)),
                         label=f"No-RAG: answered, differs from {TM}"))
    ax.legend(handles=handles, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              fontsize=FS_TICK, handlelength=1.6, columnspacing=1.2)
    # hallucination check, from Table 4
    def _cnt(c, colname):
        x = S[S.condition == c]
        return int(col(x, colname).sum())
    hall = []
    for c in conds:
        bad = _cnt(c, "n_ids_nonexistent") + _cnt(c, "n_ids_mismatched")
        hall.append(f"{COND_LABEL[c]} {bad}/{_cnt(c, 'n_ids_checked')}")
    trace = [f"{COND_LABEL[c]} {_cnt(c, 'n_unsupported')}/{_cnt(c, 'n_values')}" for c in conds if c != "no_rag"]
    note = (f"Solid: verified against {TM} (error bars: Wilson 95% CI, single run).  Light with dashed border: answered but "
            f"differs from {TM}\n(No-RAG only; could be correct from another source).  Empty: declined or wrong.  "
            f"* Unanswerable questions: correct = no SMD reported.\nn/s: not scored for No-RAG (answer defined by {TM} "
            "itself: list membership, SMD eligibility, scope).")
    fig.text(0.085, 0.250, note, ha="left", va="top", fontsize=FS_NOTE, color="#333", linespacing=1.45)
    fig.text(0.085, 0.132, "Hallucination check", ha="left", va="top", fontsize=FS_NOTE, fontweight="bold", color="#111")
    def _segments(x0, y0, parts):
        """Draw text pieces one after another on a single line, each with its own colour and weight."""
        r = fig.canvas.get_renderer()
        x = x0
        for txt, color, weight in parts:
            t_ = fig.text(x, y0, txt, ha="left", va="top", fontsize=FS_NOTE, color=color, fontweight=weight)
            x += t_.get_window_extent(renderer=r).width / fig.bbox.width
    RED = "#c0392b"
    parts = [("Invalid PMIDs/DOIs (nonexistent or belonging to a different paper): ", "#222", "normal")]
    for i, c in enumerate(conds):
        bad = _cnt(c, "n_ids_nonexistent") + _cnt(c, "n_ids_mismatched")
        sep_ = ", " if i < len(conds) - 1 else "."
        parts.append((f"{COND_LABEL[c]} {bad}/{_cnt(c, 'n_ids_checked')}", RED if bad else "#222",
                      "bold" if bad else "normal"))
        parts.append((sep_, "#222", "normal"))
    _segments(0.085, 0.102, parts)
    fig.text(0.085, 0.072, "Reported values not found in the records supplied to the model: " + ", ".join(trace) + ".",
             ha="left", va="top", fontsize=FS_NOTE, color="#222")
    # vector PDF (fonts embedded, editable text) for the journal, plus a high-resolution PNG
    fig.savefig(OUT / "fig_rag_eval.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_rag_eval.png", dpi=800, bbox_inches="tight")
    print("figure saved: fig_rag_eval.pdf (vector) and fig_rag_eval.png (800 dpi)")
except ImportError:
    print("matplotlib not installed; figure skipped")
