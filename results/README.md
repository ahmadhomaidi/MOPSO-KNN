# Results

Everything here was produced by the code in `experiments/` (seeds 0–9, 80/20 stratified hold-out, MOPSO 30 particles × 40 iterations).

| Path | Content |
|---|---|
| `summary_all.csv` | Mean ± SD of macro-F1 and minority recall for every method and dataset (14 methods × 4 datasets) |
| `<dataset>/per_seed.csv` | Test metrics per seed for MOPSO-KNN and the KNN-based baselines, balanced RF (all metrics incl. per-class recall) |
| `<dataset>/extra_per_seed.csv` | Threshold-moving KNN and cost-sensitive HGB per seed |
| `<dataset>/summary_mean_sd.csv`, `per_class_recall.csv`, `wilcoxon.csv` | Aggregates and paired Wilcoxon tests (unadjusted; Holm is applied in `experiments/sam_common.py`) |
| `<dataset>/results.json` | Full output: configuration, Pareto archives, convergence history, selected solutions, runtime |
| `hgb/<dataset>_0-9.json` | MOPSO-HGB per seed: results, Pareto fronts, hyperparameters of selected solutions, convergence |

Dataset keys: `fetal` (Fetal Health), `thyroid` (Thyroid Recurrence), `mammo` (Mammography), `credit` (Credit Card, 473 frauds + 10,000 legitimate).
Reproducibility check: re-running Thyroid from this repository reproduced `per_seed.csv` and `extra_per_seed.csv` with a maximum absolute difference of 0.0.
