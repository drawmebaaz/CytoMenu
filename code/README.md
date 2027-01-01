# Source map

The Kaggle [notebooks](../notebooks/README.md) are the entry points for a full run. They write their modules into a working directory and supply job configuration and reference tables. Many worker modules expect those arguments at import time.

| Source | Role |
|---|---|
| [cytomenu.py](cytomenu.py) | Menu prior, cross-validation of the menu settings, attention and the within-group rule |
| [explain.py](explain.py) | Regional Shapley values and neighbor contributions |
| [stability.py](stability.py) | Bounds for the menu and exhaustive removal of up to two neighbors |
| [get_data.py](get_data.py), [prepare](prepare/) | Data preparation driver and its original helper modules |
| [jobs.py](jobs.py), [cells.py](cells.py), [cytoio_worker.py](cytoio_worker.py), [small.py](small.py) | Training, cohort preparation, reader and smaller-reader experiments |
| [apc_guard.py](apc_guard.py) | Fixed v3 fold assignment and validation of previous outputs |
| [published.py](published.py), [recipes](recipes/), [table.py](table.py) | Training and reporting for each comparison model. A notebook writes its selected recipe as `recipe.py`. |
| [discovery.py](discovery.py), [sip_visuals.py](sip_visuals.py), [execute_results.py](execute_results.py), [evidence.py](evidence.py) | Input checks, image reconstruction, orchestration and experiment calculations |

The shared training modules come from the final Part 2 and baseline runs. [part1](part1/) holds the earlier Part 1 versions of `cells.py` and `jobs.py`. The exact CPU analysis modules and input tables are together in [results/code](../results/code/). The analysis has its own versions of `jobs.py`, `cytoio_worker.py` and `apc_guard.py`. The [archive index](../provenance/members.csv) maps every original training file to its version.

For a local API example, see [use_on_your_data.py](../examples/use_on_your_data.py). It uses the stored inner-reader logits for the training rows of an outer fold. The example supports either reading the saved output or fitting the contextual model again on CPU.

[Training environment](../results/runs/CytoMenu_Part2_environment.txt) · [Analysis environment](../results/environment.txt) · [Run logs](../results/runs/)
