# MoE-ML-LinkPrediction

This repository contains the **core code** for the proposed Mixture-of-Experts (MoE) gating method for **link prediction in multilayer networks**, plus a **small sample dataset** to run a quick end-to-end demo.

## Paper

Please cite the following paper in any research product whose findings are based on the code or data provided within this repository:

```bibtex
@article{la2026heuristic,
  title={Heuristic-informed mixture of experts for link prediction in multilayer networks},
  author={La Cava, Lucio and Mandaglio, Domenico and Zangari, Lorenzo and Tagarelli, Andrea},
  journal={Information Sciences},
  pages={123106},
  year={2026},
  publisher={Elsevier}
}
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment used (versions)

- **Python**: 3.10.12
- **Core packages**:
  - `torch==1.12.0`
  - `numpy==1.22.1`
  - `pandas==1.4.0`
  - `scikit_learn==1.3.2`
  - `scipy==1.7.3`
  - `networkx==2.6.3`

## Quick run (sample `aucs`)

From the repository root:

```bash
python3 code/run_ml_moe.py \
  --dataset aucs \
  --num_folds 1 \
  --expert_names gatne bphgnn hdmi magma \
  --experts_path experts \
  --heuristic_names MJC MCN MAA MPPR
```

- The sample ships only **fold 1** (`--num_folds 1`) by default for speed; full folds are available in `experts/<expert>/aucs/`.
- Results are written to `outputs/<dataset>/results.json` (ignored by git).

## Project structure + naming conventions

### Entry point

- **Runner**: `code/run_ml_moe.py`
- **MoE model**: `code/ml_moe_beta.py` (`MixtureOfExperts`)
- **Heuristics**: `code/lp_heuristics.py`

### Expert predictions (required)

Path pattern:

`experts/<expert_name>/<dataset>/scores_fold<fold>.csv`

Example:

`experts/gatne/aucs/scores_fold1.csv`

What it represents:

- Each `scores_fold*.csv` contains the **link prediction scores** produced by the corresponding **expert model**.
- For **neural experts**, the model is assumed to be **already trained** (outside this clean repo) and these files are the saved prediction scores used as MoE inputs.

#### CSV format

- **Separator**: whitespace (spaces/tabs)
- **Required columns**:
  - `layer`: layer index (**1-based**)
  - `src`, `dst`: node ids (ints)
  - `true_edge`: 1 for positive (existing) edge, 0 for negative (not-existing) edge
  - `score`: expert score (float; any range is OK, it will be normalized per-expert)
  - `train`, `val`, `test`: split flags (0/1). Each row should belong to exactly one split.

Minimal header:

`layer src dst true_edge score train test val`

Notes:

- Graphs are built as **undirected** (`networkx.Graph()`).
- If an expert is missing a `(src, dst, layer)` entry, the MoE uses a **neutral fallback score** (0.5) for that expert on that edge.

### Heuristic features (auto-generated + cached)

Heuristics are computed from the **training positive edges** only, per layer, and cached to:

`data/prep_nets/<dataset>/heuristics_balanced/heuristics_fold<fold>_alpha<alpha>.csv`

If the file exists, it is reused.

## Supported heuristics

This clean repo keeps only these multilayer heuristics (use them via `--heuristic_names`):

- `MCN`
- `MJC`
- `MAA`
- `MPPR` (uses `--alpha` as damping factor)

Any other heuristic name will raise an error.

## How to add your own dataset / experts

- **Add a new dataset** (e.g. `mydata`):
  - Create `experts/<expert_name>/mydata/scores_fold1.csv` (and more folds if desired).
- **Add a new expert** (e.g. `myexpert`):
  - Create `experts/myexpert/<dataset>/scores_fold<k>.csv` following the same schema.

Then run:

```bash
python3 code/run_ml_moe.py \
  --dataset <dataset> \
  --num_folds <K> \
  --expert_names <expert1> <expert2> ... \
  --experts_path experts \
  --heuristic_names MCN MJC MAA MPPR
```

## Outputs

- Results: `outputs/<dataset>/results.json`

## Notes

- This codebase intentionally focuses on the **core MoE gating method** and its minimal runnable pipeline.
- If you want to run the full benchmark, place the full datasets and full expert predictions using the same folder structure and increase `--num_folds`.

