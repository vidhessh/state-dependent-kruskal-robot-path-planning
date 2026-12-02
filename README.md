# Learning Edge-Weight Coefficients for Kruskal-Tree Path Planning in Warehouses from Simulation-Derived Pareto Labels: A Feasibility Study

Code, data, trained model and results for the paper in [`paper/paper.pdf`](paper/paper.pdf)
(Vidhessh J and R K Rahul, Amrita School of Engineering, Chennai).

A gradient-boosted model predicts the six coefficients of a multi-objective edge cost used by a Kruskal
minimum-spanning-tree router. Labels come from 153,000 simulated rollouts (3,000 decision states x 51 candidate
vectors) filtered by Pareto dominance. Three planners (Kruskal, Enhanced Kruskal, Adaptive Kruskal) are compared on a
100-target sequence. **This is a feasibility study with inconclusive results; see Sections 6-7 of the paper.**

## Repository layout

| Path | What it is | Paper reference |
|---|---|---|
| `warehouse2.py` | Simulator and all three planners; authoritative definition of every method | Sec. 3, 4.6-4.8, Table 6 |
| `datagen.py` | Generates the Pareto-labelled dataset (needs `warehouse2.py`) | Sec. 4.3-4.4 |
| `train.py` | Trains the HistGradientBoosting model, writes `adaptive_model/` | Sec. 4.5, Table 7 |
| `run_experiment.py` | Runs the 100-target synchronized experiment (no GUI) | Sec. 5.4 |
| `analyze_results.py` | Builds summary/paired tables from the raw results | Sec. 6, Tables 10, 12 |
| `adaptive_training_dataset_pareto.csv` | 3,000 labelled decision states | Table 4 |
| `candidate_evaluations_pareto.csv.gz` | All 153,000 candidate rollouts (gzip; `gunzip` to regenerate the CSV) | Sec. 4.3 |
| `pareto_dataset_generation_info.json` | Generation summary (seed 42, 7,749 s) | Table 4 |
| `adaptive_model/` | Trained model, preprocessor, bundle, `training_info.json`, `training_report.txt`, and the scenario-level `train/validation/test_pareto.csv` partitions | Table 7 |
| `experiment_results/target_comparison_results.csv` | Raw 300 records (100 targets x 3 planners) | Sec. 5.4 |
| `experiment_results/experiment_checkpoint.txt` | Run log: 100 completed targets, 0 failed | Sec. 5.7 |
| `experiment_results/analysis/` | Aggregate, paired, coefficient and target-level summaries plus `analysis_report.txt` | Tables 9-13 |
| `adaptive_coeff_history.csv` | Per-target Adaptive coefficient predictions | Table 9 |
| `paper/` | Final paper PDF and Figures 1-8 (`paper/figures/`) | |

## Reproducing

```bash
pip install -r requirements.txt

python datagen.py            # ~2 h; regenerates the dataset from the simulator
python train.py              # retrains the model into adaptive_model/
python run_experiment.py     # re-runs the 100-target experiment, then analyze_results.py
python analyze_results.py    # only re-derive the summary tables from the shipped raw results
```

All scripts resolve paths relative to their own location, so keep them in the repository root next to
`adaptive_model/` and `experiment_results/`. `analyze_results.py` reads `adaptive_coeff_history.csv` from the
current directory, so run it from the repository root.

## Not included

The two diagnostics the paper labels "computed for this manuscript" (constant-mean predictor error over 2,000 random
scenario splits, Table 8; and the static breadth-first shortest-route reference, Table 11) and the scripts that draw
Figures 1-8 are not in this repository. Figures are provided as images only.

## Citation / licence

Add a `LICENSE` file and citation details before making the repository public.
