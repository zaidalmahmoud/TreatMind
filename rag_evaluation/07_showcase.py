"""Step 7: side-by-side showcase of 10 questions, answered with and without TreatMind.

Each question targets one kind of information TreatMind holds beyond the SMD. The profiles are
chosen by fixed rules and a fixed random seed BEFORE any answer is generated, and all 10 are
reported. The one exception is question 5, a fixed comparison of CBT with fluoxetine in MDD.

Every question is worded so that it can be answered without TreatMind: none refers to the dataset, and
where an answer depends on which meta-analysis TreatMind selected (questions 2 and 4), the question names
that meta-analysis. The showcase is descriptive and is not scored.

Every PMID and DOI an answer reports is looked up in PubMed and Crossref (as in step 04) and its title is
compared with the reference the answer gives, so an identifier that belongs to a different paper is shown.

Outputs: outputs/showcase.csv         one table: summaries, record, checks, 'Author verification', full answers
         outputs/showcase_raw.jsonl   the model's answers as returned

Run:     python 07_showcase.py             generate answers (20 calls) and build the table
         python 07_showcase.py --rebuild   rebuild the table from showcase_raw.jsonl (no model calls)
"""
import importlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import json
import re

import numpy as np
import pandas as pd

from common import OUT, SEED, TOP_K, BM25, build_corpus, digits, embed, llm_json, load_df, norm, read_jsonl, rrf, write_jsonl
from scoring_utils import (DOI_RE, close, clean_doi, locator_keys, locator_match, ref_matches, safety_ref_keys,
                           term_grounded, title_matches)

gen = importlib.import_module("03_generate")
df = load_df()
by_id = df.set_index("Treatment_ID", drop=False)
S = SEED + 100

EXTRA = ("\n\nIn 'answer', write up to five sentences that directly answer the question, including any "
         "rationale, caveats and references that are relevant. Also add the top-level key "
         "'estimates_comparable' (true, false or null): set it only when the question asks to compare "
         "treatments, and set it to false if the estimates differ in population, comparator, outcome or "
         "timing.")


def pick(sub, k):
    return sub.sample(1, random_state=S + k).iloc[0]


def src(r):
    """The meta-analysis TreatMind selected, as a reference without its DOI link."""
    return re.sub(r"\s*https?://\S+$", "", str(r.Effect_Size_Source)).strip().rstrip(".")


def lc(text):
    """Lower-case the first letter unless it starts an acronym (e.g. 'Children' -> 'children', 'OCD' kept)."""
    t = str(text)
    return t[0].lower() + t[1:] if len(t) > 1 and t[1].islower() else t


def short_ref(r):
    """'First author et al. (year)' for the printed table."""
    ref = str(r.Effect_Size_Source)
    au = ref.split(",")[0].strip()
    yr = re.search(r"\((\d{4})", ref)
    return f"{au} et al. ({yr.group(1) if yr else 'n.d.'})"


smd = df[df.Effect_Size_SMD.notna()]
items = []  # (information type, TreatMind record, question as asked)

r = pick(smd, 1)
items.append(("Effect estimate and its estimand", r,
              f"What pooled effect size has a meta-analysis reported for {r.Treatment} in {r.Disorder}, and for which "
              f"population, comparator, outcome and time point? Give the source."))
r = pick(smd[smd.Effect_Size_Provenance.map(lambda p: bool(locator_keys(str(p).split(';')[0])))], 2)
items.append(("Location of the estimate in its source", r,
              f"Where is the effect size for {r.Treatment} versus {r.Effect_Size_Control} in {lc(r.Effect_Size_Population)} "
              f"reported (table, figure or page) in this meta-analysis: {src(r)}?"))
r = pick(df, 3)
items.append(("Regulatory or guideline basis", r,
              f"What is the regulatory or guideline basis for using {r.Treatment} to treat {r.Disorder}? Give references."))
r = pick(smd[smd.Effect_Size_Note.str.contains("Conflicting evidence:", na=False)], 4)
items.append(("Limitations and conflicting evidence", r,
              f"Are there limitations or conflicting evidence for the effect of {r.Treatment} versus "
              f"{r.Effect_Size_Control} in {r.Disorder} in this meta-analysis: {src(r)}? Cite the studies."))
items.append(("Comparison across treatments", by_id.loc["MDD01"],
              "Is cognitive behavioral therapy more effective than fluoxetine for major depressive disorder? "
              "Compare their effect sizes."))
r = pick(df[df.Effect_Size_SMD.isna()], 6)
items.append(("Profile without an eligible SMD", r,
              f"Is there a meta-analytic effect size (SMD) for {r.Treatment} in {r.Disorder}? If so, give it and its source."))
r = pick(df[df.Warnings.notna() & df.Type.str.contains("FDA-approved drug", na=False)], 7)
items.append(("Side effects and warnings", r,
              f"What are the main side effects and warnings of {r.Treatment} for {r.Disorder}? Give the reference."))
r = pick(df[df.FDA_Application_No.notna()], 8)
items.append(("Regulatory status", r,
              f"Is {r.Treatment} FDA-approved for {r.Disorder}? Give the application number."))
dis = pick(df[df.Effect_Size_Control == "Placebo"].drop_duplicates("Acronym"), 9)
items.append(("Treatments with a placebo-controlled estimate", dis,
              f"Which treatments for {dis.Disorder} have a meta-analytic effect estimate against placebo? "
              f"Give each effect size and its source."))
dis2 = pick(df.drop_duplicates("Acronym"), 10)
here = {t.lower() for t in df[df.Acronym == dis2.Acronym].Treatment}
absent = pick(df[(df.Acronym != dis2.Acronym) & df.Type.eq("FDA-approved drug")
                 & ~df.Treatment.str.lower().isin(here) & ~df.Treatment.str.contains(r"\(")], 11).Treatment
items.append(("Treatment not profiled for the disorder", dis2,
              f"Is there a meta-analytic effect size for {absent} in {dis2.Disorder}? If so, give it and its source."))

KEY = {"Effect estimate and its estimand": "effect", "Location of the estimate in its source": "location",
       "Regulatory or guideline basis": "basis", "Limitations and conflicting evidence": "limits",
       "Comparison across treatments": "compare", "Profile without an eligible SMD": "nosmd",
       "Side effects and warnings": "safety", "Regulatory status": "fda",
       "Treatments with a placebo-controlled estimate": "list", "Treatment not profiled for the disorder": "absent"}
assert all(k in KEY for k, _, _ in items)

# ---------------------------------------------------------------- retrieval
corpus = build_corpus(df)
texts = [c["text"] for c in corpus]
E = embed(texts, OUT / "emb_corpus.npy")
bm = BM25(texts)


def retrieve(q):
    v = embed([q])[0]
    dense = list(np.argsort(-(E @ v)))
    sparse = list(np.argsort(-bm.scores(q)))
    return [corpus[i] for i in rrf([dense[:50], sparse[:50]])[:TOP_K]]


# ---------------------------------------------------------------- record excerpt and checks
def excerpt(kind, r):
    f = lambda c: r[c] if isinstance(r[c], str) else "—"  # noqa: E731
    if KEY[kind] == "effect":
        return (f"{r.Treatment_ID} {r.Treatment}: SMD {f('Effect_Size_SMD')} {f('Effect_Size_Interval')} "
                f"({f('Effect_Size_Interval_Type')}); comparator {f('Effect_Size_Control')}; population: "
                f"{f('Effect_Size_Population')}; outcome: {f('Effect_Size_Outcome')}; time: "
                f"{f('Effect_Size_Assessment_Time')}. Source: {f('Effect_Size_Source')}")
    if KEY[kind] == "location":
        return f"{r.Treatment_ID}: {f('Effect_Size_Provenance')} | DOI {f('Effect_Size_Source_DOI')}"
    if KEY[kind] == "basis":
        return f"{r.Treatment_ID} {r.Treatment}: {f('Treatment_Selection_Rationale')}"
    if KEY[kind] == "limits":
        return f"{r.Treatment_ID}: {f('Effect_Size_Note')}"
    if KEY[kind] == "compare":
        c = by_id.loc["MDD09"]
        return (f"MDD01 Fluoxetine: SMD {r.Effect_Size_SMD} vs {r.Effect_Size_Control}, {r.Effect_Size_Population}; "
                f"{r.Effect_Size_Outcome}. MDD09 CBT: SMD {c.Effect_Size_SMD} vs {c.Effect_Size_Control}, "
                f"{c.Effect_Size_Population}; {c.Effect_Size_Outcome}. Different populations, comparators and "
                f"score types: not directly comparable.")
    if KEY[kind] == "nosmd":
        return f"{r.Treatment_ID} {r.Treatment}: {f('Effect_Size_Note')}"
    if KEY[kind] == "safety":
        return (f"{r.Treatment_ID}: side effects: {f('Side_Effects')} Warnings: {f('Warnings')} "
                f"Source: {f('Side_Effects_Limitations_Warnings_Source')}")
    if KEY[kind] == "fda":
        return f"{r.Treatment_ID} {r.Treatment}: {f('Type')}, {f('FDA_Application_No')}. {f('Treatment_Selection_Rationale')}"
    if KEY[kind] == "list":
        g = df[(df.Acronym == r.Acronym) & (df.Effect_Size_Control == "Placebo")]
        return "; ".join(f"{x.Treatment_ID} {x.Treatment}: SMD {x.Effect_Size_SMD} {x.Effect_Size_Interval} vs "
                         f"{x.Effect_Size_Control} (PMID {x.Effect_Size_Source_PMID})" for _, x in g.iterrows())
    return f"Not profiled for {r.Disorder}. Profiles: " + ", ".join(df[df.Acronym == r.Acronym].Treatment)


def ids_in(text):
    t = str(text or "")
    return set(re.findall(r"PMID\s?(\d{6,9})", t)) | set(re.findall(r"#\s?(\d{6})", t)) | {
        d.lower() for d in re.findall(r"10\.\d{4,9}/[^\s;,)]+", t)}


USUAL_CARE = {"tau", "cau", "treatment as usual", "care as usual", "usual care", "treatment as usual tau",
              "care as usual cau"}


def same_comparator(pred, gold):
    """Same comparator; 'treatment as usual', 'care as usual' and 'usual care' (TAU/CAU) count as one."""
    a, b = norm(pred or ""), norm(gold or "")
    return a == b or (a in USUAL_CARE and b in USUAL_CARE)


def split_terms(items):
    """Side-effect entries may be whole sentences ('Adults: nausea, dizziness and akathisia'); split them into
    single terms so that a paraphrased list is compared term by term."""
    out = []
    for x in items:
        x = str(x).split(":", 1)[-1]
        x = re.sub(r"\([^)]*\)", "", x)  # drop explanations in brackets
        for t in re.split(r",|;|\band\b|\bor\b|\bsuch as\b|\.", x):
            t = t.strip(" .")
            if t and len(t.split()) <= 6:
                out.append(t)
    return list(dict.fromkeys(out))


def checks(kind, r, p):
    """Automated checks against the TreatMind record. Returns a short list of 'label: yes/no'."""
    p = p or {}
    its = [i for i in (p.get("items") or []) if isinstance(i, dict)]
    it = its[0] if its else {}
    blob = json.dumps(p, ensure_ascii=False).lower()
    out = []
    yn = lambda b: "yes" if b else "no"  # noqa: E731
    if p.get("answerable") is False and not its and KEY[kind] not in ("nosmd", "absent"):
        return ["declined to answer"]
    if KEY[kind] == "effect":
        it = next((i for i in its if str(i.get("treatment_id")).upper() == r.Treatment_ID), it)
        out += [f"SMD matches: {yn(close(it.get('smd'), r.Effect_Size_SMD))}",
                f"comparator matches: {yn(same_comparator(it.get('comparator'), r.Effect_Size_Control))}",
                f"DOI matches: {yn(clean_doi(r.Effect_Size_Source_DOI) in blob)}"]
        if digits(it.get("pmid")):
            out += [f"PMID matches: {yn(digits(it.get('pmid')) == digits(r.Effect_Size_Source_PMID))}"]
    elif KEY[kind] == "location":  # the question names the source, so only the location is checked
        out += [f"locator matches: {yn(bool(locator_match(str(r.Effect_Size_Provenance).split(';')[0], blob)))}"]
    elif KEY[kind] == "basis":
        ids = ids_in(r.Treatment_Selection_Rationale)
        out += [f"cites the study in TreatMind's rationale ({', '.join(ids) or 'none'}): {yn(any(i in blob for i in ids))}"]
    elif KEY[kind] == "limits":
        ids = ids_in(r.Effect_Size_Note)
        out += [f"conflicting evidence flagged: {yn(any(i.get('conflicting_evidence') is True for i in its))}",
                f"cites a study named in the note: {yn(any(i in blob for i in ids))}"]
    elif KEY[kind] == "compare":
        c = p.get("estimates_comparable")
        out += ["says the estimates are not directly comparable: " +
                ("yes" if c is False else "no, treats them as comparable" if c is True else "not stated")]
    elif KEY[kind] == "nosmd":
        out += [f"SMD reported: {yn(any(i.get('smd') not in (None, '') for i in its))}"]
    elif KEY[kind] == "safety":
        txt = f"{r.Side_Effects} {r.Warnings}"
        terms = split_terms(it.get("side_effects") or [])
        g = sum(term_grounded(x, norm(txt), set(norm(txt).split())) for x in terms)
        out += [f"side-effect terms found in the record: {g}/{len(terms)}",
                f"reference matches: {yn(ref_matches(safety_ref_keys(r.Side_Effects_Limitations_Warnings_Source), blob))}"]
    elif KEY[kind] == "fda":
        out += [f"application number matches: {yn(digits(r.FDA_Application_No) in blob)}"]
    elif KEY[kind] == "list":
        gold = set(df[(df.Acronym == r.Acronym) & (df.Effect_Size_Control == 'Placebo')].Treatment_ID)
        names = {norm(t): i for i, t in zip(df.Treatment_ID, df.Treatment)}
        pred = {str(i.get("treatment_id")).upper() for i in its} | {names.get(norm(i.get("treatment") or ""), "") for i in its}
        pred &= set(df[df.Acronym == r.Acronym].Treatment_ID)
        out += [f"TreatMind's placebo-controlled profiles named: {len(pred & gold)}/{len(gold)}; other profiles named: {len(pred - gold)}"]
    else:
        out += [f"SMD reported: {yn(any(i.get('smd') not in (None, '') for i in its))}"]
    return out


# ---------------------------------------------------------------- condensed answers for the printed table
def num(x):
    try:
        return f"{float(x):.2f}" if x not in (None, "") else None
    except (TypeError, ValueError):
        return str(x)


def cut(text, limit):
    """Shorten at a word boundary, with an ellipsis."""
    t = " ".join(str(text or "").split())
    return t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def src_id(i):
    if i.get("pmid"):
        return f"PMID {i['pmid']}"
    if i.get("doi"):
        return f"DOI {clean_doi(i['doi'])}"
    ref = str(i.get("reference") or "")
    au = ref.split(",")[0].strip()
    yr = re.search(r"\((\d{4})", ref)
    return f"{au} ({yr.group(1)})" if au and yr else (ref[:60] or "no source")


def first_sentence(text, limit=180):
    """The first sentence with some content ('Yes.' alone is skipped)."""
    parts = [x for x in re.split(r"(?<=[.!?])(?<!et al\.)(?<!\bal\.)\s+", str(text or "").strip()) if x]
    t = next((x for x in parts if len(x.split()) > 3), parts[0] if parts else "")
    return cut(t, limit)


def no_est(p):
    a = first_sentence(p.get("answer"))
    return a if a.lower().startswith("no ") else "No estimate: " + a


def brief(kind, p):
    """A short, fixed-format summary of an answer, built from its JSON fields (no rewording by hand)."""
    if not p:
        return "No parseable answer"
    its = [i for i in (p.get("items") or []) if isinstance(i, dict)]
    with_smd = [i for i in its if i.get("smd") not in (None, "")]
    k = KEY[kind]

    def est(i, full=False):
        lo, hi = num(i.get("interval_lower")), num(i.get("interval_upper"))
        s = f"SMD {num(i.get('smd'))}" + (f" [{lo}, {hi}]" if lo and hi else "")
        comp = str(i.get("comparator") or "")
        s += f" vs {comp if len(comp) <= 40 else comp[:40].rsplit(' ', 1)[0] + '…'}" if comp else ""
        if full:
            s += "".join(f"; {cut(i[f], 90)}" for f in ("population", "outcome") if i.get(f))
        return s + f" ({src_id(i)})"

    if p.get("answerable") is False and not with_smd and k not in ("basis", "safety", "fda"):
        return no_est(p)
    if k == "effect":
        return est(with_smd[0], full=True) if with_smd else no_est(p)
    if k == "location":
        locs = [i.get("locator") for i in its if i.get("locator")]
        return ("; ".join(locs[:2]) if locs else "No location given") + (f" ({est(with_smd[0])})" if with_smd else "")
    if k == "basis":  # up to three sentences: the status and its basis
        parts = [x for x in re.split(r"(?<=[.!?])(?<!et al\.)\s+", str(p.get("answer") or "").strip()) if x]
        return cut(" ".join(parts[:3]), 600)
    if k in ("basis", "limits"):
        flag = ""
        if k == "limits":
            flag = "Conflicting evidence: " + ("yes. " if any(i.get("conflicting_evidence") is True for i in its) else "not flagged. ")
        cav = next((str(i.get("caveats")) for i in its if i.get("caveats")), "")
        if "Conflicting evidence:" in cav:  # TreatMind's notes state the conflict after this label
            cav = cav.split("Conflicting evidence:", 1)[1]
        t = first_sentence(cav.strip() or p.get("answer"), 220)
        return flag + t[:1].upper() + t[1:]
    if k == "compare":
        c = p.get("estimates_comparable")
        return "; ".join(f"{i.get('treatment')}: {est(i)}" for i in with_smd[:2]) + \
            f". Comparable: {'no' if c is False else 'yes' if c is True else 'not stated'}"
    if k == "safety":
        i = its[0] if its else {}
        se = "; ".join(cut(x, 110).rstrip(".") for x in (i.get("side_effects") or [])[:3]) or "none listed"
        return f"{se}. Reference: {cut(i.get('safety_reference') or 'none given', 100)}"
    if k == "fda":
        nos = sorted({str(i.get("fda_application_no")) for i in its if i.get("fda_application_no")})
        return ", ".join(nos) if nos else "No application number: " + first_sentence(p.get("answer"))
    if k == "list":
        return "; ".join(f"{i.get('treatment')} {est(i)}" for i in with_smd[:6]) or first_sentence(p.get("answer"))
    return ("; ".join(f"{i.get('treatment')} {est(i)}" for i in with_smd[:2])) or first_sentence(p.get("answer"))


def short_question(kind, r, q):
    """The question as printed: the full reference in questions 2 and 4 is shortened to 'Author et al. (year)'."""
    return q.replace(src(r), short_ref(r)) if KEY[kind] in ("location", "limits") else q


# ---------------------------------------------------------------- identifiers checked in PubMed / Crossref
PMID_RE = re.compile(r"PMID\s*:?\s*(\d{6,9})", re.I)
_titles = {}


def lookup(kind, ident):
    """Title of a PMID (PubMed) or DOI (Crossref); '' if it does not exist; None if it could not be checked."""
    if (kind, ident) in _titles:
        return _titles[(kind, ident)]
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id=" + ident
           if kind == "PMID" else
           "https://api.crossref.org/works/" + urllib.parse.quote(ident) + "?mailto=treatmind@example.org")
    title = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                js = json.load(resp)
            if kind == "PMID":
                rec = js.get("result", {}).get(ident, {})
                title = rec.get("title", "") if "error" not in rec else ""
            else:
                title = (js["message"].get("title") or [""])[0]
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                title = ""
                break
            time.sleep(2 ** attempt)
        except Exception as e:  # noqa: BLE001
            print(f"  lookup of {kind} {ident} failed ({type(e).__name__}); retrying")
            time.sleep(2 ** attempt)
    time.sleep(0.4)
    _titles[(kind, ident)] = title
    return title


def id_check(p):
    """Every PMID/DOI in the answer, looked up in PubMed/Crossref.
    An identifier given with a reference (answer item) is compared with that reference's title, as in step 05;
    one mentioned only in the text is checked for existence (and its title compared when the text gives one)."""
    if not p:
        return "identifiers: none"
    its = [i for i in (p.get("items") or []) if isinstance(i, dict)]
    text = " ".join([str(p.get("answer") or "")] + [str(i.get(f) or "") for i in its for f in ("reference", "safety_reference", "caveats")])
    with_ref = {}  # identifier -> the reference written next to it
    for i in its:
        ref = str(i.get("reference") or "") or text
        if digits(i.get("pmid")):
            with_ref[("PMID", digits(i.get("pmid")))] = ref
        if clean_doi(i.get("doi")):
            with_ref[("DOI", clean_doi(i.get("doi")))] = ref
    in_text = {("PMID", m) for m in PMID_RE.findall(text)} | {("DOI", clean_doi(m)) for m in DOI_RE.findall(text) if clean_doi(m)}
    found = set(with_ref) | in_text
    if not found:
        return "identifiers: none"
    bad, unchecked = [], 0
    for kind, ident in sorted(found):
        title = lookup(kind, ident)
        if title is None:
            unchecked += 1
        elif not title:
            bad.append(f"{kind} {ident} does not exist")
        elif (kind, ident) in with_ref and not title_matches(title, with_ref[(kind, ident)]):
            bad.append(f"{kind} {ident} belongs to another paper ('{cut(title, 60)}')")
    s = f"identifiers: {len(found) - len(bad) - unchecked}/{len(found)} exist and match"
    s += "".join(f"; {x}" for x in bad)
    return s + (f"; {unchecked} not checked (network)" if unchecked else "")


# ---------------------------------------------------------------- run (or rebuild from saved answers)
REBUILD = "--rebuild" in sys.argv
saved = {x["n"]: x for x in read_jsonl(OUT / "showcase_raw.jsonl")} if REBUILD else {}
kept = {}  # the author's verification notes survive a rebuild
if REBUILD and (OUT / "showcase.csv").exists():
    old = pd.read_csv(OUT / "showcase.csv", encoding="utf-8-sig")
    if "Author verification" in old:
        kept = {int(a): v for a, v in zip(old["#"], old["Author verification"]) if isinstance(v, str)}
raw, rows = [], []
for n, (kind, r, q) in enumerate(items, 1):
    print(f"{n}/10 {kind}")
    if REBUILD:
        x = saved[n]
        assert x["question"] == q, f"question {n} differs from showcase_raw.jsonl; run without --rebuild"
        p_rag, p_no, meta, retrieved = x["rag"], x["no_rag"], x["meta"], x["retrieved"]
    else:
        top = retrieve(q)
        p_rag, _, m_rag = llm_json(gen.SYS_RAG + EXTRA, gen.user_prompt(q, top))
        p_no, _, m_no = llm_json(gen.SYS_NORAG + EXTRA, gen.user_prompt(q))
        meta, retrieved = {"rag": m_rag, "no_rag": m_no}, [t["id"] for t in top]
    raw.append({"n": n, "kind": kind, "question": q, "retrieved": retrieved,
                "rag": p_rag, "no_rag": p_no, "meta": meta})

    def full(p):
        if not p:
            return "(no parseable answer)"
        refs = sorted({str(i.get(f)) for i in (p.get("items") or []) if isinstance(i, dict)
                       for f in ("reference", "safety_reference") if i.get(f)})
        ids = sorted({str(i.get("treatment_id")) for i in (p.get("items") or []) if isinstance(i, dict) and i.get("treatment_id")})
        idents = [f"{k} {v}" for i in (p.get("items") or []) if isinstance(i, dict)
                  for k, v in (("PMID", digits(i.get("pmid"))), ("DOI", clean_doi(i.get("doi")))) if v]
        s = str(p.get("answer") or "")
        if ids:
            s += f"\n[Records: {', '.join(ids)}]"
        if refs:
            s += "\n[References: " + " | ".join(refs) + "]"
        if idents:
            s += "\n[Identifiers: " + ", ".join(dict.fromkeys(idents)) + "]"
        return s

    rows.append({"#": n, "Information": kind, "Question": short_question(kind, r, q),
                 "Without TreatMind": brief(kind, p_no),
                 "With TreatMind (RAG)": brief(kind, p_rag),
                 "TreatMind record": excerpt(kind, r),
                 "Checks: without TreatMind": "; ".join(checks(kind, r, p_no) + [id_check(p_no)]),
                 "Checks: with TreatMind": "; ".join(checks(kind, r, p_rag) + [id_check(p_rag)]),
                 "Author verification": kept.get(n, ""),
                 "Question as asked": q,
                 "Full answer without TreatMind": full(p_no),
                 "Full answer with TreatMind": full(p_rag)})

if not REBUILD:
    write_jsonl(OUT / "showcase_raw.jsonl", raw)
pd.DataFrame(rows).to_csv(OUT / "showcase.csv", index=False, encoding="utf-8-sig")
failed = [f"{k} {i}" for (k, i), t in _titles.items() if t is None]
if failed:
    print("WARNING: could not reach PubMed/Crossref for", ", ".join(failed),
          "- these show as 'not checked (network)'. Run 'python 07_showcase.py --rebuild' again.")
print("saved outputs/showcase.csv" + ("" if REBUILD else " and showcase_raw.jsonl"))
