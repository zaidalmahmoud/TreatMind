# TreatMind: code for the figures, statistics and RAG evaluation

This repository contains the code behind the data descriptor *TreatMind: a structured dataset of treatment efficacy and side effects across common and emerging mental disorders* (Scientific Data). It reproduces the figures and the dataset-level numbers reported in the paper, and the retrieval-augmented generation (RAG) evaluation in the Technical Validation.

**Dataset (version 2.0):** figshare, DOI [10.6084/m9.figshare.30995641.v2](https://doi.org/10.6084/m9.figshare.30995641.v2) (all versions: [10.6084/m9.figshare.30995641](https://doi.org/10.6084/m9.figshare.30995641), which resolves to the latest version).
**Code licence:** MIT (see `LICENSE`). **Dataset licence:** CC BY 4.0 (the copies in `data/` are distributed under the same licence as on figshare).

## Repository layout

| Folder | Content |
|---|---|
| `data/` | Copies of the released dataset: `TreatMind_V2.csv` (wide, one row per disorder) and `TreatMind_long_V2.csv` (long, one row per treatment profile, keyed by `Treatment_ID`). The figshare record is the authoritative release. |
| `figures/efficacy/` | `efficacy_panels_v2.py`: efficacy figures for MDD, BD, SAD, ED and SCZ (one lettered panel per estimand). Outputs in `output/`. |
| `figures/heatmap/` | `heat_map_v2.py`: overview heatmap of disorders × treatments with Drugs.com user ratings. Outputs in `output/`. |
| `validation/` | `count_treatments_v2.py` (distinct treatments and other dataset-level numbers) and `profile_word_counts_v2.py` (profile length). `dataset_numbers_output.txt` is their output. |
| `rag_evaluation/` | The RAG evaluation and the 300-record self-containment census, with all outputs. See `rag_evaluation/README.md`. |
| `audit/` | Pointer to the evidence-audit packages (on figshare). |
| `v1/` | The originally submitted dataset (version 1) and the original scripts, kept unchanged as a record. Not used by the version 2 code. |

## Requirements

Python 3.10 or later.

```
pip install -r requirements.txt
```

The RAG evaluation has its own requirements and needs an OpenAI API key to rerun the model calls; its outputs are included, so the scores can be recomputed without any API access (see `rag_evaluation/README.md`).

The RAG evaluation was run on the dataset snapshot in `rag_evaluation/data/`, which differs from release 2.0 only in two descriptive fields of ASD05 (`Effect_Size_Treatment_Duration`, `Effect_Size_Provenance`); the scores are unaffected. The saved embeddings and answers are reused when present, so to rerun the evaluation on a different dataset, first delete `rag_evaluation/outputs/emb_*.npy` and `rag_evaluation/outputs/answers.jsonl`.

## Reproducing the figures and numbers

Run every command from the repository root.

| Command | Output | Checks built in |
|---|---|---|
| `python figures/efficacy/efficacy_panels_v2.py` | `figures/efficacy/output/Efficacy_<MDD, BD, SAD, ED, SCZ>.pdf/.png`, `efficacy_printed_values.csv` | Every profile in a panel shares the same estimand (comparator, metric, adjustment, interval type, outcome, phase, age group); panel headers are checked against the data; every printed number is compared with the CSV (400 values, 0 mismatches). |
| `python figures/heatmap/heat_map_v2.py` | `figures/heatmap/output/Fig4_heatmap.pdf/.png`, `heatmap_validation.txt` | All 300 profiles drawn; all 102 ratings shown with their CSV value; abbreviations unique. |
| `python validation/count_treatments_v2.py` | printed | Uses the same treatment-naming rule as the heatmap. |
| `python validation/profile_word_counts_v2.py` | printed | Reproduces the record length reported by the RAG census. |

To save the printed output of both scripts in one file:

```
python validation/count_treatments_v2.py > validation/dataset_numbers_output.txt
python validation/profile_word_counts_v2.py >> validation/dataset_numbers_output.txt
```

### Counting rules

- **Distinct treatments (146 = 134 single treatments + 12 combinations).** A treatment name is reduced to its base name by dropping any parenthesis (e.g. "Cognitive Behavioral Therapy (Adjunct)" → "Cognitive Behavioral Therapy"), and four naming variants of the same treatment are merged (`SAME_TREATMENT` in `heat_map_v2.py`: Individual CBT → CBT, Exercise Interventions → Exercise, Mindfulness-Based Interventions → Mindfulness, Guanfacine Extended-Release → Guanfacine). Combinations such as "Olanzapine and Fluoxetine" are counted as treatments in their own right.
- **Profile length.** A profile is counted as the record text used for retrieval: a header line followed by `field: value` for every non-empty field except the four dataset-level notes, split on white space (median 334.5 words, range 122–653).
- **Treatment categories in the heatmap** (antidepressants, antipsychotics, psychological therapies, other) are an illustrative grouping for the figure, not a field of the dataset.

## Citation

Please cite the Data Descriptor and the dataset:

- Almahmoud, Z. et al. TreatMind: a structured dataset of treatment efficacy and side effects across common and emerging mental disorders. *Scientific Data* (under review).
- Almahmoud, Z., Yoo, P. D., Saleh, T. Z., Jin, S. V., Han, D. & Damiani, E. (2026). TreatMind: a structured dataset of treatment efficacy and side effects across common and emerging mental disorders (Version 2.0). figshare. https://doi.org/10.6084/m9.figshare.30995641.v2

## Contact
Questions about the dataset and code: Zaid Almahmoud, zaid.almahmoud@northwestern.edu.

Corresponding authors:
- Zaid Almahmoud, Artificial Intelligence and Media Lab (AIM-Lab), Northwestern University in Qatar, Doha, Qatar. zaid.almahmoud@northwestern.edu
- Seunga Venus Jin, Artificial Intelligence and Media Lab (AIM-Lab), Northwestern University in Qatar, Doha, Qatar. Venus.Jin@northwestern.edu
- Paul D. Yoo, Birkbeck College, University of London, London, UK. p.yoo@bbk.ac.uk
