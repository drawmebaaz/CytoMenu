# Datasets and splits

| Collection | Source | Scored sample | Group used for the three folds |
|---|---|---|---|
| RIVA | [Zenodo](https://doi.org/10.5281/zenodo.17288879) | 15,215 cells, 959 photographs | 111 filename groups |
| APCData | [Mendeley Data, version 1](https://data.mendeley.com/datasets/ytd568rh3p/1) | 3,579 cells, 425 photographs | 82 filename groups |
| SIPaKMeD | [Kaggle](https://www.kaggle.com/datasets/marinaeplissiti/sipakmed) | 3,652 cells, 869 photographs | Parent photographs |

## Obtaining the images

Download `riva_1.0.zip` from the RIVA release. Attach a private copy of the ZIP or extracted photographs to [Get_Data](../notebooks/Get_Data.ipynb). It checks the files and downloads APCData. If the download fails, attach the release as `apcdata.zip`. Add the SIPaKMeD dataset to the training and analysis notebooks separately, keeping its CROPPED folders, BMPs and DAT outlines intact.

## Files

- [riva_labels.csv](riva_labels.csv) contains the expert marks from the RIVA release.
- [riva_cells.csv](riva_cells.csv) contains the merged labels and folds grouped by filename prefix after excluding 734 ties.
- [riva_files.csv](riva_files.csv) lists the RIVA image names, sizes and hashes.
- [APC_Folds_v3.csv](APC_Folds_v3.csv) is the fixed assignment shared by Part 2 and the four comparison methods. The legacy column `patient` contains filename proxies. The four unresolved photographs share one group. SCC counts across folds 0, 1 and 2 are 118, 1 and 7.
- [sip_cells.csv](sip_cells.csv) contains 4,024 annotation-valid cells after removal of 25 unusable outlines. Only the 3,652 rows with nonnegative folds are scored. The 372 historical test cells stay excluded.

The column named `patient` in the archived cohort tables represents the grouping used in the run. Neither RIVA nor APCData has verified patient independence in this analysis.

The [results guide](../results/README.md) identifies the row order and class indices for each saved array. Review the [split checks](../results/leakage_check.csv) and [SIPaKMeD image audit](../results/sip/visual_audit.json) when using the example figures or similarity pairs.

## Attribution

The repository contains derived annotations, folds and selected example crops in the paper and explanation figures. Obtain the full image collections from their authors. Cite the original releases and follow their respective terms. RIVA annotations and the derived `riva_labels.csv` and `riva_cells.csv` retain the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms identified in the supplied dataset documentation. The project's MIT license covers its code.
