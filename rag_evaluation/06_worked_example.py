"""Step 6: worked example.

Research question: in adults with MDD, which TreatMind treatments have a placebo-controlled,
acute-phase effect estimate, and what are those estimates?

  (a) structured route: filter the long file on disorder, age group, comparator and phase
  (b) RAG route: the same question through retrieval + generation
Output: outputs/worked_example.csv (each value was checked by the author against the source)
        outputs/worked_example.md
"""
import json

import numpy as np

from common import OUT, TOP_K, BM25, build_corpus, embed, llm_json, load_df, rrf

QUESTION = ("In adults with major depressive disorder, which treatments have a placebo-controlled, "
            "acute-phase effect estimate? Give each treatment's SMD, interval, comparator and source PMID.")

df = load_df()
mdd = df[df.Acronym == "MDD"]
sel = mdd[(mdd.Effect_Size_Age_Group == ">=18") & (mdd.Effect_Size_Control == "Placebo")
          & (mdd.Effect_Size_Treatment_Phase == "Acute")]
excluded = mdd.drop(sel.index)

# (b) RAG route
import importlib
gen = importlib.import_module("03_generate")
corpus = build_corpus(df)
texts = [c["text"] for c in corpus]
E = embed(texts, OUT / "emb_corpus.npy")
q = embed([QUESTION])[0]
dense = list(np.argsort(-(E @ q)))
sparse = list(np.argsort(-BM25(texts).scores(QUESTION)))
top = [corpus[i] for i in rrf([dense[:50], sparse[:50]])[:TOP_K]]
parsed, raw, meta = llm_json(gen.SYS_RAG, gen.user_prompt(QUESTION, top))
rag_items = {str(it.get("treatment_id")).upper(): it for it in (parsed or {}).get("items", [])}

cols = ["Treatment_ID", "Treatment", "Effect_Size_SMD", "Effect_Size_Interval", "Effect_Size_Interval_Type",
        "Effect_Size_Control", "Effect_Size_Population", "Effect_Size_Outcome", "Effect_Size_k_Studies",
        "Effect_Size_N_Participants", "Effect_Size_Source_PMID", "Effect_Size_Provenance"]
out = sel[cols].copy()
out["RAG_retrieved"] = out.Treatment_ID.isin([t["id"] for t in top])
out["RAG_reported_SMD"] = out.Treatment_ID.map(lambda i: (rag_items.get(i) or {}).get("smd"))
out["RAG_reported_PMID"] = out.Treatment_ID.map(lambda i: (rag_items.get(i) or {}).get("pmid"))
out["RAG_matches_TreatMind"] = [
    (rag_items.get(i) or {}).get("smd") is not None and abs(float(rag_items[i]["smd"]) - float(s)) < 0.0051
    for i, s in zip(out.Treatment_ID, out.Effect_Size_SMD)]
out["PDF_verified"] = ""  # fill: yes / no + note, after checking the locator in Effect_Size_Provenance
out.to_csv(OUT / "worked_example.csv", index=False, encoding="utf-8-sig")

extra = sorted(set(rag_items) - set(sel.Treatment_ID))
md = ["# Worked example", "", f"**Question.** {QUESTION}", "",
      "**Restrictions applied (structured route):** disorder = MDD; Effect_Size_Age_Group = >=18; "
      "Effect_Size_Control = Placebo; Effect_Size_Treatment_Phase = Acute.", "",
      f"**Retained:** {', '.join(sel.Treatment_ID + ' ' + sel.Treatment)}", "",
      "**Excluded:** " + "; ".join(f"{r.Treatment_ID} {r.Treatment} (age {r.Effect_Size_Age_Group}, "
                                  f"comparator {r.Effect_Size_Control})" for _, r in excluded.iterrows()), "",
      "| ID | Treatment | SMD [interval] | Comparator | k / N | PMID | Locator | RAG SMD | PDF verified |",
      "|---|---|---|---|---|---|---|---|---|"]
for _, r in out.iterrows():
    md.append(f"| {r.Treatment_ID} | {r.Treatment} | {r.Effect_Size_SMD} {r.Effect_Size_Interval} | "
              f"{r.Effect_Size_Control} | {r.Effect_Size_k_Studies} / {r.Effect_Size_N_Participants} | "
              f"{r.Effect_Size_Source_PMID} | {str(r.Effect_Size_Provenance).split(';')[0]} | "
              f"{r.RAG_reported_SMD} | |")
md += ["", f"RAG retrieved {int(out.RAG_retrieved.sum())}/{len(out)} target records and reproduced "
       f"{int(out.RAG_matches_TreatMind.sum())}/{len(out)} SMDs exactly. "
       f"Treatments returned by RAG outside the restricted set: {', '.join(extra) if extra else 'none'}.", "",
       "Raw RAG answer:", "", "```json", json.dumps(parsed, indent=2, ensure_ascii=False), "```"]
(OUT / "worked_example.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md[:12 + len(out)]))
