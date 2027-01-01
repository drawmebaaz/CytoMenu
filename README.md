# CytoMenu

**Controlling Contextual Interference in Cervical Cell Classification With CytoMenu**

[Paper](paper/CytoMenu_IEEE_Article.pdf) · [LaTeX source](paper/CytoMenu_IEEE_Article_Source.zip) · [Results ledger](results/results_ledger.csv) · [Kaggle notebooks](notebooks/README.md) · [Data and folds](data/README.md)

CytoMenu classifies individual cells in Pap smear photographs. A reader first predicts a class from the cell crop. That class fixes the normal or abnormal group. A second stage uses the other cells to choose a class within the group. It averages a **menu**, an estimate of which classes are present, with **attention** over neighboring cells.

This rule preserves the reader’s normal or abnormal decision for every cell. Any mistakes the reader makes at that step also remain. The guarantee applies to the predicted group. The probability mass assigned to that group can change when the implementation enforces the decision.

> This repository contains research software and experimental results. Do not use it for diagnosis.

## What changed when the model used neighboring cells?

| Evaluation | Cells | Reader accuracy | CytoMenu accuracy | Change in percentage points (95% CI) | Net correct |
|---|---:|---:|---:|---:|---:|
| RIVA | 15,215 | 70.90% | 71.27% | +0.37 (−0.21 to +0.98) | +57 |
| APCData | 3,579 | 73.04% | 73.90% | +0.87 (−0.25 to +2.15) | +31 |
| RIVA with the smaller reader | 15,215 | 66.51% | 68.93% | +2.41 (+1.21 to +3.93) | +367 |
| Trained on RIVA, tested on APCData | 3,579 | 66.08% | 66.47% | +0.39 (−0.30 to +1.24) | +14 |

**Neither primary comparison met the prespecified success rule.** The two main confidence intervals included zero. The smaller-reader experiment passed the rule in a single training run. On RIVA the main model corrected 260 errors and introduced 203. On APCData it corrected 100 and introduced 69. The number of normal/abnormal decisions changed was zero in all four comparisons.

[Decision rule and verdict](results/verdict.txt) · [Counts behind the changes](results/summary/changes.csv) · [Worked calculations](results/worked_calculations.txt)

![Changes in accuracy with and without the two-question rule on RIVA and APCData, overall and for cells that differ from their neighbors](results/paper/fig_rule.png)

The diamonds show the methods with the rule. The circles show unrestricted context. On RIVA, unrestricted menu and attention reduced accuracy by 8.58 points on cells whose class differed from the most common neighboring class. Applying the rule narrowed that loss to 0.57 points.

## Comparison on the same folds

| Model | RIVA | APCData | SIPaKMeD |
|---|---:|---:|---:|
| [CERVEX](results/runs/cervex_results.csv) | 67.64% | 68.32% | 94.19% |
| [Multiscale evidential](results/runs/evidential_results.csv) | 64.36% | 70.97% | 94.17% |
| [Pyramid transformer](results/runs/pvt_results.csv) | 68.99% | 71.39% | 96.44% |
| [Swin transformer](results/runs/swin_results.csv) | 68.24% | 70.02% | 95.84% |
| Cell reader | 70.90% | 73.04% | 96.96% |
| CytoMenu | 71.27% | 73.90% | — |

The table reports accuracy from the supplied runs. The four comparison models ran once per fold. The main reader averages probabilities over seeds 42, 137 and 2026. The [paper](paper/CytoMenu_IEEE_Article.pdf) includes single-run comparisons and class-level metrics. SIPaKMeD contributes 3,652 development cells from 869 photographs. Each photograph contains one class in this cohort, so we evaluated the reader alone.

**Split and image checks.** The folds separate 111 RIVA filename groups and 82 APCData filename groups. Neither split establishes patient independence. The three APCData folds contain 118, 1 and 7 SCC cells. The similarity screen flagged 17 APCData and 241 SIPaKMeD cells across folds. Excluding those cells from scoring gave 73.78% and 96.78% accuracy, respectively. The [image audit](results/sip/visual_audit.json) records a difference in resized SIPaKMeD pixels. The analysis used the original predictions for scoring.

## Verify the saved results

From the repository root, use Python 3.10 or newer. The following checks use the files in this repository and run on CPU.

```bash
python -m pip install -r requirements-audit.txt
python scripts/verify_results.py
python examples/use_on_your_data.py --fold 0
```

The verifier checks archive contents, notebook hashes, fold assignments and training records. It reconstructs the three-seed reader from saved logits, checks all four baselines, recalculates the paired intervals and compares the cell explanations with the predicted classes. The example opens a held-out APCData fold.

## Fit the contextual stage

Install the full dependencies with `python -m pip install -r requirements.txt`. Run `python examples/use_on_your_data.py --fold 0 --fit` to fit the second stage on nested reader predictions and compare it with the saved run.

For your own data, use a matrix of class probabilities with one row per cell. Keep class order identical in both matrices. Use out-of-fold training probabilities from readers that never saw the evaluation groups. Give each photograph a unique ID and supply the indices of the normal classes.

```python
from examples.use_on_your_data import refine

q_test = refine(p_train, y_train, photo_train, p_test, photo_test, normal=[0])
```

## Reproduce the study

- [Notebook guide](notebooks/README.md) covers data preparation, training and the final analysis.
- [Source code](code/README.md) maps the reader, contextual stage, explanations and comparison models to the notebooks.
- [Results guide](results/README.md) describes the arrays, cell IDs, 1,270 ledger rows and audit files.
- [Archive guide](provenance/README.md) explains how to restore all seven original outputs from the tracked files.
- The [editable paper](paper/CytoMenu_IEEE_Article_Source.zip) includes the six figures, LaTeX files, references and a prediction audit. Extract it and compile `main.tex` twice with pdfLaTeX, or import the ZIP into Overleaf.

The repository includes predictions, fold lists, selected illustration crops and training logs. The primary results can be verified here. The separate companion analysis for the exploratory interference study in Table VI is outside this release. The original image collections and trained model checkpoints are separate from this release.

## Authors and reuse

Nikhilanand Arya, Sourabh Singh Rawat and Sahil Saini · Indian Institute of Information Technology Allahabad

See [CITATION.cff](CITATION.cff) for attribution. The [MIT license](LICENSE) covers the project code. Dataset material and third-party files retain their original terms. See the [data guide](data/README.md).
