# Running the study

The 13 notebooks keep their supplied contents. [sources.csv](sources.csv) maps their repository names to the original files and SHA-256 digests. The Results notebook contains its execution output. The other notebooks came as source files, with the training logs and predictions exported separately. The [run logs](../results/runs/) record the training environments and final jobs.

## Inspect results locally

Run `python scripts/verify_results.py` from the repository root after installing [requirements-audit.txt](../requirements-audit.txt). This uses saved predictions and needs neither images nor a GPU.

## Rerun the final analysis on Kaggle

1. Prepare the images with [Get_Data.ipynb](Get_Data.ipynb). Use a CPU session with internet access, attach RIVA as described in the [data guide](../data/README.md), and check for `ALL DATA READY`. The notebook prepares RIVA and APCData. Attach SIPaKMeD separately.
2. Run `python scripts/archives.py --output inputs` locally from the repository root. Keep each of the six generated ZIPs intact or extract each into its own folder.
3. Import [CytoMenu_Results.ipynb](CytoMenu_Results.ipynb) into a fresh Kaggle CPU session. Attach the six run outputs, the Get_Data output and the SIPaKMeD dataset with cropped BMPs and DAT outlines. Keep the outputs separate so their root files cannot overwrite one another. The whole repository is unsuitable as a single mounted input because it also contains historical run markers.
4. Run all cells. The notebook verifies the archives and training keys, prepares images for explanations and similarity checks, and creates `CytoMenu_Results.zip`. Check the final line for `COMPLETE` and inspect `review_notes.txt` and `verdict.txt` separately.

The recorded analysis took about 25 minutes. Runtime and exact floating-point values can vary. The source images and original Kaggle mounts are not bundled.

## Retrain from the source images

Use a separate Kaggle session for each training notebook. The saved runs used two Tesla T4 GPUs with internet enabled. Attach Get_Data and SIPaKMeD to each one. The reader uses pretrained UniCAS weights. The code can fetch them or read a matching `UniCAS.pth` input.

Four final notebooks are continuation runs. They load finished non-APCData jobs from the earlier output, discard legacy APCData and pooled jobs, and apply the fixed v3 folds. For a full rerun from scratch, run the indicated initial notebook first. Then attach only its matching ZIP to the final notebook alongside the image inputs.

| Output for the analysis | Initial notebook needed for a fresh run | Final notebook |
|---|---|---|
| `CytoMenu_Part1.zip` | None | [Part 1](CytoMenu_Part1.ipynb) |
| `CytoMenu_Part2.zip` | [Initial Part 2](initial/CytoMenu_Part2_initial.ipynb) | [Part 2 v3](CytoMenu_Part2.ipynb) |
| `CytoBaseline_cervex.zip` | [Initial CERVEX](initial/Compare_1_cervex_initial.ipynb) | [CERVEX v3](Compare_1_cervex.ipynb) |
| `CytoBaseline_evidential.zip` | [Initial evidential](initial/Compare_2_evidential_initial.ipynb) | [Evidential v3](Compare_2_evidential.ipynb) |
| `CytoBaseline_pvt.zip` | [Initial PVT](initial/Compare_3_pvt_initial.ipynb) | [PVT v3](Compare_3_pvt.ipynb) |
| `CytoBaseline_swin.zip` | None | [Swin v3](Compare_4_swin.ipynb) |

The [earliest CERVEX notebook](initial/Compare_1_cervex_earlier.ipynb) is preserved for provenance. It is outside the recommended sequence. The final analysis uses Part 1 only for the RIVA runs, associated controls and the RIVA-to-APCData transfer predictions. All within-APCData comparisons use the v3 grouping.

For interrupted jobs, attach only the latest output for that notebook in a new session. A completed v3 ZIP already contains finished jobs, so mounting it for a new training run can cause the notebook to skip them. Use the final six complete outputs in step 3 above. The supplied GPU notebooks can switch to a software smoke test outside Kaggle. Smoke-test results are unsuitable for study comparisons.
