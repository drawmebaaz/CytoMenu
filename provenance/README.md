# Restoring the original outputs

The six training archives and the final analysis share many files. [members.csv](members.csv) maps each original ZIP member to its tracked source and records the timestamp and SHA-256 digest. [archives.csv](archives.csv) lists the original ZIP sizes and hashes. [extra](extra/) contains training-only files, including prior logs, completion markers and Part 1’s original APCData cohort. For evaluation use the [final v3 split](../data/APC_Folds_v3.csv).

Run these commands from the repository root with Python 3.10 or newer. They use the standard library.

| Command | Effect |
|---|---|
| `python scripts/archives.py` | Check all archived members and notebook hashes without writing files |
| `python scripts/archives.py --output inputs` | Recreate the six training ZIPs for the Results notebook |
| `python scripts/archives.py --output restored --include-results` | Recreate all seven ZIPs, including the final analysis |

Choose an empty output directory. Each restored ZIP is checked against every recorded member. ZIP compression can vary between Python or zlib versions, so the script separately reports whether the entire ZIP digest matches.

The training manifest files were written before the notebooks filtered out model weights and preparation markers. Those entries describe temporary training files. The archive index records the files the notebooks actually exported. It cannot recreate excluded checkpoints or the full source image datasets.

The original logs and input verification CSV retain Kaggle paths and the run account name for provenance. The notebook runners discover mounted inputs from the files they contain. They do not require access to that account.
