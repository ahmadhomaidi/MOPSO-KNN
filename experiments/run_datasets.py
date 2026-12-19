"""Jalankan framework MOPSO-KNN (core.py) secara headless pada dataset pilihan.
Pemakaian: python run_datasets.py <fetal|thyroid|mammo|credit> <particles> <iters> <seeds> <n_jobs> [dry]
Env: MODE=all|chunk|merge, SEED_RANGE=a-b
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import core, viz
from core import METRIC_LABELS

name, npart, niter, nseeds, njobs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
out = str(RESULTS / name)
os.makedirs(out, exist_ok=True)

if name == "thyroid":
    df = pd.read_csv(str(DATA / "thyroid_diff.csv")); target = "Recurred"
    cls_names = {"No": "No recurrence", "Yes": "Recurred"}
elif name == "mammo":
    df = pd.read_csv(str(DATA / "mammography.csv")); target = "class"
    df[target] = df[target].str.strip("'")
    cls_names = {"-1": "No microcalcification", "1": "Microcalcification"}
elif name == "fetal":
    df = pd.read_csv(str(DATA / "fetal_health.csv")); target = "fetal_health"
    cls_names = {"1": "Normal", "2": "Suspect", "3": "Pathological"}
elif name == "credit":
    full = pd.read_csv(str(DATA / "creditcard.csv")); target = "Class"
    full = full.drop(columns=["Time"]).drop_duplicates()   # Time = indeks waktu, bukan fitur prediktif
    fr = full[full.Class == 1]
    nm = full[full.Class == 0].sample(10000, random_state=42)
    df = pd.concat([fr, nm]).sample(frac=1, random_state=42).reset_index(drop=True)
    cls_names = {"0": "Legitimate", "1": "Fraud"}
feats = [c for c in df.columns if c != target]
X, y, labels, rep = core.build_dataset(df, target, feats, True, "median", True, 20)
names = [cls_names.get(l, l) for l in labels]
counts = np.bincount(y)
mn = core.auto_minority(counts)
print(name, X.shape, dict(zip(names, counts.tolist())), "IR=%.1f" % (counts.max() / counts.min()), rep, flush=True)

cfg = dict(n_classes=len(names), minority=mn, objectives=["macro_f1", "min_recall"], test_size=0.2, scaler="standard",
           cv_folds=5, n_particles=npart, n_iter=niter, opt_feature_weights=True, k_max=30, lw_range=(-1.0, 2.0),
           baselines=core.BASELINES_ALL, archive_cap=40)
from sklearn.model_selection import StratifiedKFold
Xs = (X.values - X.values.mean(0)) / (X.values.std(0) + 1e-9)
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xs, y))
sp = core.Space(len(names), int(counts.argmax()), Xs.shape[1], cfg)
t = time.time(); core.cv_objectives(sp, sp.baseline(), folds, Xs, y, cfg["objectives"], mn); te = time.time() - t
evals = npart * (niter + 1) * nseeds
print(f"eval={te:.2f}s -> est {te * evals / njobs / 60:.1f} min", flush=True)
if len(sys.argv) > 6 and sys.argv[6] == "dry":
    sys.exit()

MODE = os.environ.get("MODE", "all")          # all | chunk | merge
seeds = list(range(nseeds))
t0 = time.time()
if MODE == "merge":
    res, el = [], 0.0
    for part in sorted(os.listdir(RESULTS)):
        if part.startswith(f"{name}_part"):
            d = json.load(open(RESULTS / part / "results.json"))
            res += d["results"]; el += d["elapsed"]
    res = sorted(res, key=lambda r: r["seed"])
    assert [r["seed"] for r in res] == seeds, f"seed tidak lengkap: {[r['seed'] for r in res]}"
else:
    if MODE == "chunk":
        a, b = map(int, os.environ["SEED_RANGE"].split("-"))
        seeds = list(range(a, b + 1))
        out = f"{out}_part{a}-{b}"; os.makedirs(out, exist_ok=True)
    res = core.run_experiment(X.values, y, cfg, seeds, njobs, lambda d, tot, txt: print(txt, flush=True))
    el = time.time() - t0
    if MODE == "chunk":
        json.dump(dict(cfg=cfg, seeds=seeds, elapsed=el, results=res), open(f"{out}/results.json", "w"), default=str)
        print("chunk selesai", seeds, f"{el / 60:.1f} min"); sys.exit()
dfr = core.results_frame(res, names)
models = list(res[0]["models"])
metrics = ["macro_f1", "bal_acc", "gmean", "min_recall", "min_f1", "mcc"]
summ = core.summary_table(dfr, metrics, models)
summ.to_csv(f"{out}/summary_mean_sd.csv"); dfr.to_csv(f"{out}/per_seed.csv", index=False)
pc = core.summary_table(dfr, [f"recall[{n}]" for n in names], models); pc.to_csv(f"{out}/per_class_recall.csv")
json.dump(dict(cfg=cfg, names=names, counts=counts.tolist(), report=rep, seeds=seeds, elapsed=el, results=res),
          open(f"{out}/results.json", "w"), default=str)
base = [m for m in models if not m.startswith("MOPSO")]
wt = pd.concat([core.wilcoxon_table(dfr, "MOPSO-KNN (knee)", m, base).assign(metric=m) for m in ["macro_f1", "min_recall"]])
wt.to_csv(f"{out}/wilcoxon.csv", index=False)
print("\n", summ.to_string()); print("\n", pc.to_string()); print("\n", wt.round(4).to_string())
print(f"elapsed {el / 60:.1f} min")
