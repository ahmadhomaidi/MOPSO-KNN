# Data

Raw datasets are **not redistributed** in this repository (their licences are set by the original providers). Download them and save them under these exact names in this folder:

| File | Source | Used rows after preprocessing |
|---|---|---|
| `fetal_health.csv` | Kaggle, "Fetal Health Classification" (`andrewmvd/fetal-health-classification`), derived from UCI Cardiotocography | 2,113 |
| `thyroid_diff.csv` | UCI ML Repository, "Differentiated Thyroid Cancer Recurrence" (doi:10.24432/C5632J) | 364 |
| `mammography.csv` | Mammography benchmark (Woods et al., 1993), copy distributed in J. Brownlee's public Datasets repository: https://raw.githubusercontent.com/jbrownlee/Datasets/master/mammography.csv (columns `atr1`..`atr6`, `class`; 11,183 rows) | 7,849 |
| `creditcard.csv` | Kaggle, "Credit Card Fraud Detection" (ULB MLG; Dal Pozzolo et al., 2015) | 10,473 (all 473 frauds + 10,000 legitimate, seed 42) |

## Checksums of the files used for the reported results (SHA-256)

```
90bd62b95020ffa466f01a2942a79cf6b8b04cc5ac680144d705002d893f6622  fetal_health.csv
a2c65f7c8fa0e78a65aa4946961aafd45218c92760d10375fe2c778045c97b44  thyroid_diff.csv
94ac2401c0096a9f0beb6cd4de2706ca0c3fa7cd61e397953127e69c03562a86  mammography.csv
76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89  creditcard.csv
```

Verify with `sha256sum -c` after downloading. If a checksum differs, the provider may have changed the file and results may not reproduce exactly.
