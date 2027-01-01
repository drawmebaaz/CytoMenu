# Reading the results

This directory contains all 475 files from the completed analysis, with their original paths and bytes. The two files in [summary](summary/) were calculated from those predictions for this repository. The [original manifest](manifest.csv) covers the other 474 files in the archive and excludes itself.

## Find a result

| File | What to check |
|---|---|
| [verdict.txt](verdict.txt) | Prespecified success rule and the three recorded decisions |
| [worked_calculations.txt](worked_calculations.txt) | Correct counts, paired gains, correlated errors and calculation examples |
| [experiments.csv](experiments.csv) | Catalogue of 28 experiments, E0 through E27 |
| [results_ledger.csv](results_ledger.csv) | 1,270 entries with raw and displayed values, methods, functions and data sources |
| [summary/changes.csv](summary/changes.csv) | Corrections, newly introduced errors, unchanged binary decisions and paired confidence intervals |
| [summary/similarity.csv](summary/similarity.csv) | Accuracy after excluding cells flagged by the cross-fold similarity screen, with no retraining |
| [paper](paper/) | Original generated tables, numeric macros and figures |
| [explain](explain/) | Cell-level contributions, example cards and similarity pairs |

Search the ledger by metric or macro name. For example, rows R0096 and R0237 hold reader accuracy for RIVA and APCData. The experiment catalogue calls this question E2. The ledger records those values in E6 alongside the comparisons against the reader. Percentages come from the full-precision values. Subtracting two rounded display values can give a different last digit.

## Predictions

The four final archives contain one row per scored cell. Use `numpy.load(path, allow_pickle=False)`. The arrays `reader` and `cytomenu` hold class scores normalized across columns. The other arrays give true labels (`y`), photograph indices (`photo`), resampling groups (`unit`) and, for within-collection runs, `fold`. Only the class selected by argmax determines the predicted group.

| Arrays | Row order and class indices |
|---|---|
| [final_riva.npz](final_riva.npz), [final_small.npz](final_small.npz) | [RIVA cohort](riva/mixed_cohort.csv) in file order. ASC-H, ASC-US, SCC, ENDO, HSIL, LSIL, NILM. Normal indices 3 and 6. |
| [final_apc.npz](final_apc.npz), [final_riva_to_apc.npz](final_riva_to_apc.npz) | [APCData cohort](apc/mixed_cohort.csv) in file order. ASC-H, ASC-US, HSIL, LSIL, NILM, SCC. Normal index 4. |
| [SIPaKMeD reader files](sip/) | [SIPaKMeD cohort](sip/cohort.csv) with `fold >= 0`. Dyskeratotic, Koilocytotic, Metaplastic, Parabasal, Superficial-Intermediate. |

Within each dataset, `reader_<fold>_<seed>.npz` stores cell keys and logits. For each seed, assemble the three folds by key and apply softmax to each row. Then average the three probability matrices. Baseline files use `paper_<method>_<fold>.npz`. Their aggregate and per-class CSVs are in [runs](runs/).

- `rivanest0` through `rivanest2` and `apcnest0` through `apcnest2` contain inner-reader predictions used to fit the second stage separately for each outer fold.
- [all](all/) contains joint training results. [rivarandom](rivarandom/) is the random-cell control. [known](known/) is the study's artificial-cell control with a known signal location.
- [missing_riva.npz](missing_riva.npz) and [missing_apc.npz](missing_apc.npz) record sensitivity to removal of neighboring cells and bounds for the menu.
- Region explanations cover [6,048 RIVA](explain/every_cell_riva.csv), [3,579 APCData](explain/every_cell_apc.csv) and [3,652 SIPaKMeD](explain/every_cell_sip.csv) cells. The RIVA accuracy analysis uses all 15,215 cells.

## Audit trail

[Input digests](inputs_verified.csv) · [Prediction audit](prediction_audit.csv) · [Split checks](leakage_check.csv) · [Review notes](review_notes.txt) · [SIPaKMeD image audit](sip/visual_audit.json) · [Analysis log](run_log.txt) · [Environment](environment.txt)

The prediction audit covers 159 files and checks training keys for 93 of them. The separate leakage report counts 78 network training lists under its own checks. No mismatch was recorded. Similarity flags mark candidates for review and do not establish that two cells are duplicates.

The run status describes execution. The verdict describes the scientific result. The two unused range macros for the small reader in the original output are unavailable because the study trained that reader once. The generated TeX fragments in this results directory are historical experiment outputs. The [revised article](../paper/CytoMenu_IEEE_Article.pdf) and [its editable project](../paper/CytoMenu_IEEE_Article_Source.zip) are the manuscript release.

Run `python scripts/verify_results.py` from the repository root. To recalculate the two additional CSVs in a separate directory, run `python scripts/verify_results.py --export build/summary`.
