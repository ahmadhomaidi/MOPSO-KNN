"""Aggregate all methods into results/summary_all.csv (mean ± SD over 10 seeds) from the per-seed files."""
from sam_common import *
rows = []
for k, lab in DS:
    d = D[k]
    for m in d["model"].unique():
        x = d[d["model"] == m]
        rows.append(dict(dataset=lab, method=m, n_seeds=len(x),
                         macro_f1_mean=x["macro_f1"].mean(), macro_f1_sd=x["macro_f1"].std(),
                         min_recall_mean=x["min_recall"].mean(), min_recall_sd=x["min_recall"].std()))
out = pd.DataFrame(rows).round(4)
out.to_csv(ROOT / "results" / "summary_all.csv", index=False)
print(out.to_string(index=False))
