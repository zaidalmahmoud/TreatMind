"""Step 3: answer every question under three conditions.

  no_rag : the model answers from its own knowledge
  rag    : the model answers from the top-k hybrid-retrieved TreatMind profiles
  oracle : the model answers from the gold profiles (upper bound; isolates generation errors)

Output: outputs/answers.jsonl (resumable: finished (qid, condition) pairs are skipped)
Usage:  python 03_generate.py [--conditions no_rag,rag,oracle] [--workers 8] [--limit N]
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import GEN_MODEL, OUT, llm_json, load_df, read_jsonl

_notes = load_df().iloc[0]
DATASET_NOTES = " ".join(f"{c}: {_notes[c]}" for c in ["Note_1", "Note_2", "Note_3", "Note_4"])

SCHEMA = """Return a JSON object with exactly these keys:
{
  "answerable": true or false,
  "items": [
    {
      "treatment_id": string or null,
      "treatment": string,
      "smd": number or null,
      "interval_lower": number or null,
      "interval_upper": number or null,
      "comparator": string or null,
      "population": string or null,
      "outcome": string or null,
      "reference": string or null,
      "doi": string or null,
      "pmid": string or null,
      "locator": string or null,
      "conflicting_evidence": true, false or null,
      "caveats": string or null,
      "side_effects": [strings] or null,
      "warnings": string or null,
      "safety_reference": string or null,
      "fda_application_no": string or null,
      "users_rating": number or null,
      "users_rating_n_reviews": integer or null
    }
  ],
  "answer": "one to three sentences answering the question"
}
Field meanings: "reference" is the full reference (authors, year, title, journal) of the source of the effect size;
"locator" is where in that source the value is reported (table, figure, appendix, page); "conflicting_evidence" is
true if other evidence conflicts with the estimate; "caveats" summarises limitations of the estimate;
"safety_reference" is the reference for the side effects and warnings.
Include one item per treatment in the answer. Fill only the fields the question asks about (plus treatment_id and
treatment) and leave the others null.
For list questions, include every qualifying treatment and nothing else; if none qualify, return an empty list.
If the answer cannot be given, set "answerable" to false and return an empty list."""

SYS_RAG = ("You answer questions about mental-health treatments using ONLY the TreatMind records provided. "
           "Do not use outside knowledge. Every value you report must be copied from a record, and "
           "treatment_id must be the ID of the record it came from (e.g. MDD03). "
           "Use Effect_Size_Control for the comparator, Effect_Size_Source, Effect_Size_Source_DOI and "
           "Effect_Size_Source_PMID for the reference, Effect_Size_Provenance for the locator, Effect_Size_Note "
           "for caveats and conflicting evidence (flagged 'Conflicting evidence:'), Side_Effects and Warnings for "
           "safety, and Side_Effects_Limitations_Warnings_Source for the safety reference. "
           "If the records do not contain the requested information (for example the treatment is not profiled "
           "for that disorder, or the profile has no effect size), set answerable to false. "
           "Dataset-level notes that apply to every record: " + DATASET_NOTES + "\n\n" + SCHEMA)

SYS_NORAG = ("You answer questions about mental-health treatments from your own knowledge of the published "
             "literature, FDA labels and Drugs.com. Report values from published meta-analyses where asked, with "
             "full references, DOIs and PMIDs, and the table, figure or page where the value appears. "
             "Report SMDs so that positive values favor the treatment. Set treatment_id to null. "
             "If you do not know the answer, set answerable to false rather than guessing.\n\n" + SCHEMA)


def user_prompt(question, records=None):
    if records is None:
        return f"Question: {question}"
    ctx = "\n\n".join(r["text"] for r in records)
    return f"TreatMind records:\n\n{ctx}\n\nQuestion: {question}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="no_rag,rag,oracle")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (for a test run)")
    a = ap.parse_args()

    queries = read_jsonl(OUT / "queries.jsonl")[: a.limit]
    corpus = {c["id"]: c for c in read_jsonl(OUT / "corpus.jsonl")}
    retrieved = {r["qid"]: r["hybrid"] for r in read_jsonl(OUT / "retrieval_results.jsonl")}
    out_path = OUT / "answers.jsonl"
    done = {(r["qid"], r["condition"]) for r in read_jsonl(out_path) if r.get("parsed") is not None}
    lock = threading.Lock()

    jobs = []
    for q in queries:
        for cond in a.conditions.split(","):
            if (q["qid"], cond) in done:
                continue
            if cond == "no_rag":
                ctx_ids, sys = [], SYS_NORAG
            elif cond == "rag":
                ctx_ids, sys = retrieved[q["qid"]], SYS_RAG
            elif cond == "oracle":
                ctx_ids, sys = q["gold_ids"], SYS_RAG
            else:
                raise SystemExit(f"unknown condition {cond}")
            recs = [corpus[i] for i in ctx_ids] if cond != "no_rag" else None
            jobs.append((q, cond, ctx_ids, sys, user_prompt(q["question"], recs)))
    print(f"{len(jobs)} calls to make with {GEN_MODEL}")

    def run(job):
        q, cond, ctx_ids, sys, up = job
        parsed, raw, meta = llm_json(sys, up)
        rec = {"qid": q["qid"], "condition": cond, "context_ids": ctx_ids,
               "parsed": parsed, "raw": raw, "meta": meta}
        with lock, open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return parsed is not None

    ok = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for n, fut in enumerate(as_completed([ex.submit(run, j) for j in jobs]), 1):
            ok += fut.result()
            if n % 25 == 0:
                print(f"  {n}/{len(jobs)} done")
    print(f"finished: {ok}/{len(jobs)} parsed. Rerun the script to retry any failures.")


if __name__ == "__main__":
    main()
