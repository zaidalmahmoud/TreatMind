# Self-containment check of all TreatMind profiles

Records checked: 300 of 300 (full census, no sampling). Rules C1-C7 are listed in 08_record_validation.py.

| Rule | Applies to | Passed | Failed |
|---|---|---|---|
| C1 Identity fields | 300 | 300 | 0 |
| C2 Complete estimand (SMD profiles) | 229 | 229 | 0 |
| C3 Reason for missing SMD | 71 | 71 | 0 |
| C4 Safety information with source | 300 | 300 | 0 |
| C5 Rating provenance | 102 | 102 | 0 |
| C6 Mentions another record (flag for manual review) | 300 | 294 | 6 |
| C7 Fits one embedding call | 300 | 300 | 0 |

Records passing all rules C1-C5 and C7: 300/300; flagged under C6: 6. Length: median 334 words (range 122-653).

## Failed or flagged cases

C6 flags are reviewed by hand: fill the last column with 'mention only' or 'depends on other record'.

| Treatment_ID | Rules | Detail | Manual review |
|---|---|---|---|
| MDD03 | C6 | MDD07 | mention only |
| MDD04 | C6 | MDD03;MDD07 | mention only |
| MDD05 | C6 | MDD03;MDD07 | mention only |
| MDD06 | C6 | MDD03;MDD07 | mention only |
| MDD07 | C6 | MDD03 | mention only |
| SCZ10 | C6 | other profile | mention only |