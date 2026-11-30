"""Step 2: index the 300 profiles and evaluate BM25, dense and hybrid retrieval.

Outputs:
  outputs/corpus.jsonl            the 300 retrieval units (one per Treatment_ID)
  outputs/emb_corpus.npy          cached embeddings
  outputs/emb_queries.npy
  outputs/retrieval_results.jsonl top-k IDs per query per retriever
  outputs/retrieval_metrics.csv   Recall@1/5/10 and MRR by retriever and query group
"""
import numpy as np
import pandas as pd

from common import OUT, TOP_K, BM25, build_corpus, embed, load_df, read_jsonl, rrf, write_jsonl

df = load_df()
corpus = build_corpus(df)
write_jsonl(OUT / "corpus.jsonl", corpus)
ids = [c["id"] for c in corpus]
texts = [c["text"] for c in corpus]
queries = read_jsonl(OUT / "queries.jsonl")

print("Embedding corpus and queries ...")
E = embed(texts, OUT / "emb_corpus.npy")
Q = embed([q["question"] for q in queries], OUT / "emb_queries.npy")
bm25 = BM25(texts)

results = []
for qi, q in enumerate(queries):
    dense = list(np.argsort(-(E @ Q[qi])))
    sparse = list(np.argsort(-bm25.scores(q["question"])))
    hybrid = rrf([dense[:50], sparse[:50]])
    results.append({"qid": q["qid"],
                    "dense": [ids[i] for i in dense[:TOP_K]],
                    "bm25": [ids[i] for i in sparse[:TOP_K]],
                    "hybrid": [ids[i] for i in hybrid[:TOP_K]]})
write_jsonl(OUT / "retrieval_results.jsonl", results)


def metrics(ranked, gold):
    gold = set(gold)
    first = next((i for i, x in enumerate(ranked) if x in gold), None)
    out = {"MRR": 0.0 if first is None else 1.0 / (first + 1)}
    for k in (1, 5, 10):
        out[f"Recall@{k}"] = len(gold & set(ranked[:k])) / len(gold)
    return out


rows = []
for q, r in zip(queries, results):
    if q["type"] == "unans_absent":
        continue  # no single gold record exists
    group = "list (all 10 profiles of the disorder)" if q["type"] == "list" else "single-record"
    for ret in ("bm25", "dense", "hybrid"):
        rows.append({"qid": q["qid"], "group": group, "retriever": ret, **metrics(r[ret], q["gold_ids"])})
m = pd.DataFrame(rows)
summary = m.groupby(["group", "retriever"])[["Recall@1", "Recall@5", "Recall@10", "MRR"]].mean().round(3)
summary["n_queries"] = m.groupby(["group", "retriever"]).size()
summary.to_csv(OUT / "retrieval_metrics.csv")
m.to_csv(OUT / "retrieval_per_query.csv", index=False)
print(summary.to_string())
