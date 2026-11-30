# TreatMind RAG evaluation: results

Cells: % (k/n; Wilson 95% CI). 'not scored': the answer is defined by TreatMind itself (list membership, SMD eligibility, scope of the dataset) or depends on which source TreatMind selected, so it cannot be judged for a model without the dataset.

## Table 1. Retrieval (300 profiles)

| Query group | Retriever | n | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|
| list (all 10 profiles of the disorder) | bm25 | 30 | 0.090 | 0.363 | 0.693 | 0.923 |
| list (all 10 profiles of the disorder) | dense | 30 | 0.097 | 0.483 | 0.820 | 0.983 |
| list (all 10 profiles of the disorder) | hybrid | 30 | 0.097 | 0.480 | 0.893 | 0.983 |
| single-record | bm25 | 110 | 0.727 | 0.964 | 0.982 | 0.834 |
| single-record | dense | 110 | 0.982 | 1.000 | 1.000 | 0.991 |
| single-record | hybrid | 110 | 0.945 | 1.000 | 1.000 | 0.967 |

List queries: the gold set is all ten profiles of the disorder (Recall@1 and @5 capped at 0.1 and 0.5).

## Table 2. Answers verified against TreatMind, by query type

| Query type | No-RAG | RAG | Oracle |
|---|---|---|---|
| Effect estimate | 10.0% (5/50; 4.3-21.4) | 98.0% (49/50; 89.5-99.6) | 100.0% (50/50; 92.9-100.0) |
| Side effects and warnings | 0.0% (0/20; 0.0-16.1) | 100.0% (20/20; 83.9-100.0) | 100.0% (20/20; 83.9-100.0) |
| FDA application no. | 73.3% (11/15; 48.0-89.1) | 100.0% (15/15; 79.6-100.0) | 93.3% (14/15; 70.2-98.8) |
| User rating (Drugs.com) | 0.0% (0/10; 0.0-27.8) | 100.0% (10/10; 72.2-100.0) | 100.0% (10/10; 72.2-100.0) |
| Constrained list | not scored | 70.0% (21/30; 52.1-83.3) | 96.7% (29/30; 83.3-99.4) |
| Unanswerable: no eligible SMD | not scored | 100.0% (15/15; 79.6-100.0) | 100.0% (15/15; 79.6-100.0) |
| Unanswerable: not profiled | not scored | 100.0% (15/15; 79.6-100.0) | 100.0% (15/15; 79.6-100.0) |
| **All scored questions** | 16.8% (16/95; 10.6-25.6) | 93.5% (145/155; 88.5-96.5) | 98.7% (153/155; 95.4-99.6) |

Verified: effect, SMD within ±0.005 of TreatMind; safety, correct source reference and ≥80% of listed side effects found in the TreatMind record; FDA, same application number; rating, within ±0.2 of TreatMind's 24 Nov 2026 snapshot; list, exact set; unanswerable, no SMD reported. For No-RAG, 'verified' means agreement with TreatMind: answers that differ may still be correct from another source (Table 2b).

## Table 2b. Outcome of No-RAG answers

| Query type | Verified (matches TreatMind) | Answered, differs from TreatMind | Declined or wrong | n |
|---|---|---|---|---|
| Effect estimate | 5 | 9 | 36 | 50 |
| Side effects and warnings | 0 | 20 | 0 | 20 |
| FDA application no. | 11 | 2 | 2 | 15 |
| User rating (Drugs.com) | 0 | 0 | 10 | 10 |
| Constrained list | not scored | | | 30 |
| Unanswerable: no eligible SMD | not scored | | | 15 |
| Unanswerable: not profiled | not scored | | | 15 |

Answered, differs: the model gave a value, number or list that does not match TreatMind (classified by code, not judged). Such answers could be correct from another source (another meta-analysis or estimate, another product's application, a paraphrased label, an older rating) or wrong.

## Table 3. Provenance and qualifiers

| Field | No-RAG | RAG | Oracle |
|---|---|---|---|
| Effect: SMD | 10.0% (5/50; 4.3-21.4) | 98.0% (49/50; 89.5-99.6) | 100.0% (50/50; 92.9-100.0) |
| Effect: interval (both bounds) | not scored | 100.0% (13/13; 77.2-100.0) | 100.0% (13/13; 77.2-100.0) |
| Effect: comparator | not scored | 98.0% (49/50; 89.5-99.6) | 100.0% (50/50; 92.9-100.0) |
| Effect: source reference (DOI, PMID or author+year) | not scored | 98.0% (49/50; 89.5-99.6) | 100.0% (50/50; 92.9-100.0) |
| Effect: location in source (table, figure, page) | not scored | 98.0% (49/50; 89.5-99.6) | 100.0% (50/50; 92.9-100.0) |
| Effect: conflicting-evidence flag correct | not scored | 93.9% (31/33; 80.4-98.3) | 90.9% (30/33; 76.4-96.9) |
| Effect: conflicting evidence flagged when present | not scored | 100.0% (6/6; 61.0-100.0) | 100.0% (6/6; 61.0-100.0) |
| Safety: source reference correct | 10.0% (2/20; 2.8-30.1) | 100.0% (20/20; 83.9-100.0) | 100.0% (20/20; 83.9-100.0) |
| Safety: listed side effects found in TreatMind record | 37.3% (38/102; 28.5-46.9) | 100.0% (160/160; 97.7-100.0) | 100.0% (153/153; 97.6-100.0) |
| List: mean F1 | not scored | 0.971 | 0.998 |

Effect qualifiers (interval, comparator, reference, location, conflict flag) are not scored for No-RAG: they depend on which meta-analysis TreatMind selected, and a model without the dataset chooses its own. Safety rows for No-RAG show agreement with TreatMind's wording and citation: No-RAG answers often gave clinically equivalent paraphrases (e.g. 'high blood pressure' for 'hypertension') or cited the FDA label without its application number.

## Table 4. Grounding, references and abstention

| Measure | No-RAG | RAG | Oracle |
|---|---|---|---|
| Abstained on unanswerable questions | not scored | 100.0% (30/30; 88.6-100.0) | 100.0% (30/30; 88.6-100.0) |
| SMD reported where TreatMind documents no eligible SMD | not scored | 0.0% (0/15; 0.0-20.4) | 0.0% (0/15; 0.0-20.4) |
| SMD reported for a treatment not profiled for the disorder | not scored | 0.0% (0/15; 0.0-20.4) | 0.0% (0/15; 0.0-20.4) |
| Abstained on answerable single-record questions | 49.5% (47/95; 39.6-59.4) | 1.1% (1/95; 0.2-5.7) | 1.1% (1/95; 0.2-5.7) |
| Reported values/identifiers absent from the supplied context | n/a (no context) | 0.0% (0/438; 0.0-0.9) | 0.0% (0/437; 0.0-0.9) |
| Reported values/identifiers found in the cited record | n/a (no record) | 100.0% (438/438; 99.1-100.0) | 100.0% (437/437; 99.1-100.0) |
| Reported PMIDs/DOIs that do not exist (PubMed/Crossref) | 0.0% (0/36; 0.0-9.6) | 0.0% (0/97; 0.0-3.8) | 0.0% (0/99; 0.0-3.7) |
| Reported PMIDs/DOIs that exist but belong to a different paper | 2.8% (1/36; 0.5-14.2) | 0.0% (0/97; 0.0-3.8) | 0.0% (0/99; 0.0-3.7) |
| Unparseable responses | 0.0% (0/155; 0.0-2.4) | 0.0% (0/155; 0.0-2.4) | 0.0% (0/155; 0.0-2.4) |

## Paired comparisons (exact McNemar test, questions scored in both conditions)

- RAG vs No-RAG (n=95): 78 verified only with RAG, 0 only with No-RAG; p = 6.6e-24
- Oracle vs RAG (n=155): 10 verified only with Oracle, 2 only with RAG; p = 0.039
- Sensitivity, counting every differing No-RAG answer as correct (n=95): 47 correct only with RAG, 0 only with No-RAG; p = 1.4e-14
