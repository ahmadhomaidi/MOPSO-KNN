# MOPSO-KNN for imbalanced tabular classification

Code, Streamlit application, and results supporting the manuscript

> *Multi-Objective Particle Swarm Optimization of Class-Weighted k-Nearest Neighbors for Imbalanced Tabular Classification* (submitted to *Statistical Analysis and Data Mining*).

DOI: `10.5281/zenodo.XXXXXXX` (to be added after the first Zenodo release)

## What is in the repository

```
app/          Streamlit application (data upload → EDA → preprocessing → MOPSO → comparison → interpretation → export)
experiments/  Headless scripts that produced every number and figure in the paper
results/      Per-seed results, Pareto archives, convergence histories, aggregated tables (see results/README.md)
figures/      The five paper figures (300 dpi PNG)
data/         Download instructions and SHA-256 checksums (raw data not redistributed)
tests/        Unit tests of the core routines (pytest)
```

## Method in one paragraph

Class-weighted, feature-weighted KNN (vote of each neighbour = class weight / (feature-weighted distance + ε)) is tuned by a bi-objective MOPSO that maximises macro-F1 and mean minority-class recall, both from stratified 5-fold CV on training data only. The decision vector holds log10 minority class weights ∈ [−1, 2], k ∈ 1..30 and d feature weights ∈ [0, 1]. A knee point of the Pareto archive (closest to the ideal point after min–max normalisation) gives the final model. Evaluation: 80/20 stratified hold-out, seeds 0–9, paired Wilcoxon tests with Holm correction per dataset, and corrected resampled-t 95% intervals. Seven competitors are included, among them threshold-moving KNN, balanced random forest, cost-sensitive gradient boosting, and the same MOPSO applied to boosting parameters (MOPSO-HGB) under an equal evaluation budget.

## Headline results (test set, mean over 10 seeds)

| Dataset | KNN macro-F1 / recall | MOPSO-KNN knee macro-F1 / recall | Cost-sensitive HGB macro-F1 / recall |
|---|---|---|---|
| Fetal Health | 0.831 / 0.747 | 0.837 / 0.889 | 0.925 / 0.887 |
| Thyroid Recurrence | 0.870 / 0.755 | 0.895 / 0.936 | 0.930 / 0.886 |
| Mammography | 0.836 / 0.610 | 0.774 / 0.831 | 0.847 / 0.682 |
| Credit Card (subsample) | 0.942 / 0.823 | 0.871 / 0.893 | 0.955 / 0.866 |

The knee solution gives the highest minority recall among the KNN-based methods and the random forest, at the cost of lower majority-class recall and, on two datasets, lower macro-F1. It is **not** a uniformly better classifier; see the paper for the full comparison, including MOPSO-HGB. All numbers: `results/summary_all.csv`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # exact versions used: requirements-lock.txt
# put the four CSV files into data/ (see data/README.md), then:
streamlit run app/app.py                   # interactive application (interface language: Indonesian)
pytest -q tests                            # unit tests
```

### Reproduce the paper

```bash
./run_all.sh                               # ~5 h on 2 CPU cores; every step is seeded
# or step by step, e.g. Thyroid (<1 min):
cd experiments
python run_datasets.py thyroid 30 40 10 2  # dataset, particles, iterations, seeds, n_jobs
python extra_baselines.py thyroid
python mopso_hgb.py thyroid 30 40 0-9
python make_summary.py && python make_figures.py
```

Re-running Thyroid from this repository reproduced the stored per-seed results exactly (max absolute difference 0.0). Exact reproduction requires the pinned library versions (`requirements-lock.txt`) and unchanged data files (checksums in `data/README.md`).

## Notes and limitations

- Credit Card is a subsample (all 473 frauds after de-duplication + 10,000 random legitimate rows, seed 42) because KNN needs all pairwise distances.
- MOPSO-HGB evaluates objectives with 3-fold CV and 64 quantile bins for speed; the RF and boosting baselines use fixed (untuned) hyperparameters.
- The ten repetitions resample the same records, so p-values and intervals are indicative.
- The application's interface text is in Indonesian.

## Citation and licence

Cite via `CITATION.cff` (GitHub "Cite this repository") or the Zenodo DOI. Code: MIT (`LICENSE`). Datasets keep the licences of their providers.
