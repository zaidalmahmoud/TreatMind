# TreatMind: figure and validation scripts

This repository contains scripts associated with the original TreatMind dataset and submitted manuscript figures. The original dataset was curated manually; the scripts here generate visualizations and descriptive summaries.

## Contents

- `data/TreatMind.csv`: original submitted dataset, identical to `treatments.csv` in the two supplied figure archives.
- `figures/heatmap/heat_map.py`: likely source of the submitted heatmap.
- `figures/efficacy/efficacy_legend.py`: likely source of the MDD and bipolar efficacy figures.
- `validation/profile_word_counts.py`: curator-provided script for treatment-profile word counts.
- `validation/count_treatments.py`: script found in the heatmap archive for counting distinct treatments after removing `(adjunct)` suffixes.

## Provenance and limitations

The submitted heatmap and efficacy PDFs were found as exact byte matches in the figure archives. The corresponding scripts were selected by comparing their code, plot structure, and filtering rules with those PDFs. The figure scripts are the strongest candidates, but exact reproduction from these specific scripts has not yet been established. In particular, the efficacy script currently writes to `figures2/4/`, whereas the matching submitted PDFs were stored in `figures2/`. These scripts may be updated during manuscript revision. The word-count script was rerun on the original data and reproduced 300 profiles, median 168, 25th percentile 135, and 75th percentile 229.75 (rounded to 230 in the manuscript).

The original plotting scripts are preserved without changes. They use relative paths and may require adjustments to plotting dependencies, fonts, the execution environment, or output paths to reproduce the submitted files. The exact original package versions are not available. Python 3.12 or later is needed for syntax in the efficacy script. Run the commands below from the repository root in a terminal after installing Python and the required packages (`pandas`, `numpy`, `matplotlib`, `seaborn`, and `networkx`). These package versions are not pinned because the original environment is not known.

To generate the heatmap, copy `data/TreatMind.csv` to `figures/heatmap/treatments.csv`; run `python heat_map.py` from within `figures/heatmap/`. Output is written to `figures_heatmaps/` there.

To generate efficacy figures, copy `data/TreatMind.csv` to `figures/efficacy/treatments.csv`, create the nested directory `figures/efficacy/figures2/4`, then run `python efficacy_legend.py` from within `figures/efficacy/`. The script applies a minimum of three studies and three comparisons where counts are present; other checks also affect plotted records. It may need revisions to match the manuscript figures exactly.

For word counts, copy `data/TreatMind.csv` to `validation/TreatMind.csv` and run `python profile_word_counts.py` from the `validation/` directory. The script counts regex word tokens in populated treatment-specific fields, including source references, but excludes disorder names and note columns. For the distinct-treatment count, copy the same input as `validation/treatments.csv` and run `python count_treatments.py` from `validation/`.

The dataset copy represents the originally submitted version, not a future revised or clinically verified release. Consult the manuscript and formal dataset release for context and updates.
