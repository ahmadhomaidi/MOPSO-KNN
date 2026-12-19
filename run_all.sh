#!/usr/bin/env bash
# Reproduce every reported result. Needs the four CSV files in data/ (see data/README.md).
# Rough wall time on 2 CPU cores: Fetal ~3 min, Thyroid <1 min, Mammography ~40 min, Credit Card ~100 min (chunked),
# MOPSO-HGB (all datasets) ~2.5 h. Results are seeded and bit-identical across reruns with the pinned versions.
set -euo pipefail
cd "$(dirname "$0")/experiments"
for d in thyroid fetal mammo; do python run_datasets.py $d 30 40 10 2; python extra_baselines.py $d; done
# Credit Card: run in 2-seed chunks, then merge
for r in 0-1 2-3 4-5 6-7 8-9; do MODE=chunk SEED_RANGE=$r python run_datasets.py credit 30 40 10 2; done
MODE=merge python run_datasets.py credit 30 40 10 2
python extra_baselines.py credit
for d in thyroid mammo credit fetal; do python mopso_hgb.py $d 30 40 0-9; done
python make_summary.py
python make_figures.py
