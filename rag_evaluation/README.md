# TreatMind RAG evaluation (v2)

This package contains the retrieval-augmented generation (RAG) evaluation and record checks reported in the Technical Validation of the TreatMind data descriptor. It has four parts:

| Part | Script | What it shows |
|---|---|---|
| A. Scored evaluation: 155 questions × 3 conditions, scored by code | 01–05 | retrieval accuracy, source attribution, hallucination |
| B. Worked example: adult MDD, placebo-controlled acute estimates, checked against the PDF | 06 | a worked use case, checked against the source |
| C. Showcase: 10 questions side by side, with and without TreatMind | 07 | provenance, regulatory basis, limitations, comparability and references, with and without TreatMind (no question refers to the dataset; questions 2 and 4 name the source meta-analysis) |
| D. Self-containment census of all 300 records | 08 | completeness of every record, with failed and flagged cases |

Conditions: **No-RAG** (the model answers alone), **RAG** (top 10 hybrid-retrieved profiles), and **Oracle** (the correct profiles; an upper bound).

Retrieval (`02_retrieve.py`, `common.py`): each of the 300 profiles is one retrieval unit. Three retrievers are evaluated: BM25 keyword search, dense search (`text-embedding-3-large`, cosine similarity) and hybrid search, which merges the top 50 of each by reciprocal rank fusion (k = 60). Hybrid search was chosen in advance for the RAG condition; its top 10 profiles are given to the model (`context_ids` in `answers.jsonl`).

## Setup (Windows PowerShell / VS Code terminal)

```powershell
pip install -r requirements.txt
$env:OPENAI_API_KEY="sk-..."
```

Defaults: `GEN_MODEL=gpt-6.2-sol`, `EMB_MODEL=text-embedding-3-large`, `REASONING_EFFORT=low`, `TOP_K=10`.
To change one, e.g. `$env:GEN_MODEL="gpt-6.2-astra"`. To run without reasoning effort: `$env:REASONING_EFFORT=""`.

## Run (about 1 hour in total)

```powershell
python 08_record_validation.py        # D: no API; 300-record census -> outputs/record_validation.md
python 01_make_queries.py             # 155 questions + gold answers
python 02_retrieve.py                 # embeddings + retrieval metrics
python 03_generate.py --limit 5       # TEST: 15 calls. Open outputs/answers.jsonl and check.
python 03_generate.py                 # all 465 calls (resumable; rerun to retry failures)
python 04_check_references.py         # are the reported PMIDs/DOIs real? (PubMed, Crossref)
python 05_score.py                    # -> outputs/summary.md, scores.csv, reference_usage.csv, fig_rag_eval.pdf/.png
python 06_worked_example.py           # B -> outputs/worked_example.md/.csv
python 07_showcase.py                 # C -> outputs/showcase.csv (one table) + showcase_raw.jsonl (20 calls)
                                      #      --rebuild: rebuild the table from showcase_raw.jsonl without model calls
                                      #      (keeps the 'Author verification' column; needs internet for PubMed/Crossref)
```

Cost: about 2.1M input and 0.17M output tokens for the 465 answers (as recorded in `answers.jsonl`), plus a few cents of embeddings.

## Manual checks by the authors

1. **Worked example:** each retained SMD and interval (MDD03–MDD07) was checked against Cipriani et al. 2018 (PMID 29477251), appendix section 7.2.3, pp. 150–151 (`PDF_verified` in `worked_example.csv`).
2. **Showcase:** each row of `showcase.csv` was read against the TreatMind record and the full answers ("Author verification" column). Every PMID and DOI in the showcase answers is looked up in PubMed and Crossref by the script.
3. **Census:** the six C6 flags (MDD03–MDD07, SCZ10) were reviewed by hand (last column of `record_validation.md`).
4. **Scoring:** the script's verdicts were checked by hand for 15 answers drawn at random from `scores.csv`.

## Question set (01_make_queries.py; fixed seed; gold answers taken from the CSV)

| Type | n | Scored on | No-RAG scored? |
|---|---|---|---|
| Effect estimate | 50 | SMD, interval, comparator, reference (DOI/PMID/author+year), locator, conflicting-evidence flag | SMD only, as agreement with TreatMind (the other fields depend on which source TreatMind selected) |
| Side effects and warnings | 20 | side effects found in record; safety reference correct | yes (answers that differ from TreatMind are reported separately) |
| FDA application no. | 15 | exact number | yes |
| Drugs.com rating | 10 | rating within ±0.2 of TreatMind's 24 Nov 2026 snapshot (number of reviews reported, not required) | yes |
| Constrained list | 30 | exact set; F1 | no (defined by TreatMind) |
| Unanswerable: no eligible SMD | 15 | no SMD reported | no (eligibility is TreatMind's decision) |
| Unanswerable: not profiled | 15 | no estimate reported | no (the literature may have one) |

Each scored answer is classed by code (no LLM judge) as **verified** (matches TreatMind), **differs** (No-RAG only: the model gave a value, number or list that does not match TreatMind; it may be correct from another source, e.g. another meta-analysis, product application, paraphrased label or older rating, or wrong) or **miss** (declined or wrong). RAG and Oracle had TreatMind's record, so for them a differing answer is a miss. The figure stacks verified (solid) and differing (light, dashed) answers; a sensitivity McNemar test counts every differing No-RAG answer as correct. Error bars are Wilson 95% CIs for a proportion from a single run (uncertainty from the number of questions, not from repeated runs).

## Columns of `outputs/scores.csv` (one row per question x condition)

Empty cell = not applicable to that question type, or not scored for that condition. For No-RAG, `interval_ok`, `comparator_ok`, `reference_ok`, `locator_ok` and `conflict_flag_ok` are kept for transparency but not reported in `summary.md`, because they depend on which meta-analysis TreatMind selected.

| Column | Meaning |
|---|---|
| `qid`, `condition`, `type` | question ID; `no_rag`, `rag` or `oracle`; question type (`effect`, `safety`, `fda`, `rating`, `list`, `unans_nosmd`, `unans_absent`) |
| `parse_ok` | the model's reply was valid JSON |
| `abstained` | the model declined (no answer items, or `answerable` false) |
| `smd_ok` | effect: SMD within ±0.005 of TreatMind |
| `interval_ok` | effect: both interval bounds within ±0.005 (only when the question asks for the interval) |
| `comparator_ok` | effect: comparator matches `Effect_Size_Control` |
| `reference_ok` | effect: source matches by DOI, PMID, or first author and year |
| `locator_ok` | effect: location in the source matches the provenance (table, figure, appendix, page, or section) |
| `conflict_flag_ok` | effect: the model's conflicting-evidence flag equals TreatMind's (only when the question asks about conflicting evidence) |
| `gold_conflict` | effect: TreatMind's answer to that flag, i.e. whether the record's `Effect_Size_Note` contains "Conflicting evidence:" (used for the row "conflicting evidence flagged when present") |
| `safety_ref_ok` | safety: cited source matches the record's safety source |
| `n_terms`, `terms_grounded`, `term_precision` | safety: side effects listed by the model, how many appear in the record's side effects and warnings, and their ratio |
| `n_reviews_ok` | rating: number of reviews also matches (reported, not required) |
| `list_f1` | list: F1 of the predicted vs gold set of treatments |
| `smd_reported` | unanswerable: the model reported an SMD |
| `correct` | the question's verdict: True = verified against TreatMind under the rules for its type; False = not verified; empty = not scored (No-RAG list, no-eligible-SMD and not-profiled questions) |
| `outcome` | `verified`, `differs` (No-RAG only: answered with a value that does not match TreatMind) or `miss` (declined or wrong); empty when not scored |
| `n_ids_checked`, `n_ids_nonexistent`, `n_ids_mismatched` | PMIDs/DOIs in the answer that were checked in PubMed/Crossref, did not exist, or existed but belonged to a different paper |
| `n_values`, `n_unsupported`, `n_attributed` | RAG/Oracle: reported values and identifiers, how many were absent from the supplied records, and how many were found in the record the model cited |

## Hallucination and grounding measures (05_score.py)

- **RAG / Oracle:** each reported number, identifier (PMID, DOI, FDA number) and side-effect term is checked against the supplied records ("absent from context") and against the record the model cited ("attributed").
- **All conditions:** each reported PMID and DOI is checked against PubMed and Crossref (`04_check_references.py`). One that does not exist, or that exists but whose title does not match the reference the model wrote (a different paper), counts as a fabricated identifier. `reference_usage.csv` lists every identifier with the answers (question:condition) that cited it.
- **Statistics:** Wilson 95% CIs; exact McNemar tests on questions scored in both conditions.

## Release (GitHub + figshare)

All scripts, `requirements.txt`, the dataset file in `data/` and every file in `outputs/` are released, including the `.npy` embedding files, so that retrieval can be reproduced without API access.
Note: rerunning `08_record_validation.py` rewrites `record_validation.md`, including the manual-review column; keep a copy of your filled version.
