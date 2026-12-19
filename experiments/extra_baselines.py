"""Baseline tambahan: (1) KNN + threshold-moving (vektor skala kelas dituning pada probabilitas OOF), (2) HistGradientBoosting cost-sensitive.
Split, scaler, dan fold identik dengan core.run_seed. Pemakaian: python extra_baselines.py <fetal|thyroid|mammo|credit>"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
import sys, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import core
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

name = sys.argv[1]
if name == "thyroid": df = pd.read_csv(str(DATA / "thyroid_diff.csv")); target = "Recurred"; cn = {"No": "No recurrence", "Yes": "Recurred"}
elif name == "mammo": df = pd.read_csv(str(DATA / "mammography.csv")); target = "class"; df[target] = df[target].str.strip("'"); cn = {"-1": "No microcalcification", "1": "Microcalcification"}
elif name == "fetal": df = pd.read_csv(str(DATA / "fetal_health.csv")); target = "fetal_health"; cn = {"1": "Normal", "2": "Suspect", "3": "Pathological"}
else:
    full = pd.read_csv(str(DATA / "creditcard.csv")).drop(columns=["Time"]).drop_duplicates(); target = "Class"
    df = pd.concat([full[full.Class == 1], full[full.Class == 0].sample(10000, random_state=42)]).sample(frac=1, random_state=42).reset_index(drop=True)
    cn = {"0": "Legitimate", "1": "Fraud"}
feats = [c for c in df.columns if c != target]
X, y, labels, rep = core.build_dataset(df, target, feats, True, "median", True, 20)
X = X.values; names = [cn.get(l, l) for l in labels]; C = len(names); counts = np.bincount(y); mn = core.auto_minority(counts); maj = int(counts.argmax())
GRID = [1, 3, 5, 7, 9, 11, 15, 21, 31]


def objs(yt, pr):
    m = core.metrics_from_cm(core.confusion(yt, pr, C), mn)[0]
    return m["macro_f1"], m["min_recall"]


def one(seed):
    t0 = time.time()
    Xtr_r, Xte_r, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    sc = StandardScaler(); Xtr, Xte = sc.fit_transform(Xtr_r), sc.transform(Xte_r)
    ns = int(max(2, min(5, np.bincount(ytr, minlength=C).min())))
    folds = list(StratifiedKFold(ns, shuffle=True, random_state=seed).split(Xtr, ytr))
    grid = [k for k in GRID if k < len(Xtr) * (ns - 1) / ns] or [1]
    # k via CV (distance-weighted proba)
    best, bk, bP = -1, grid[0], None
    for k in grid:
        P = np.zeros((len(ytr), C))
        for tr, va in folds:
            m = KNeighborsClassifier(k, weights="distance").fit(Xtr[tr], ytr[tr]); pp = np.zeros((len(va), C)); pp[:, m.classes_] = m.predict_proba(Xtr[va]); P[va] = pp
        f1 = objs(ytr, P.argmax(1))[0]
        if f1 > best: best, bk, bP = f1, k, P
    mod = KNeighborsClassifier(bk, weights="distance").fit(Xtr, ytr); Pte = np.zeros((len(yte), C)); Pte[:, mod.classes_] = mod.predict_proba(Xte)
    mins = [c for c in range(C) if c != maj]; ng = 61 if len(mins) == 1 else 25
    ax = np.linspace(-1, 2, ng); cand = []
    for comb in itertools.product(ax, repeat=len(mins)):
        s = np.ones(C); s[mins] = 10 ** np.array(comb)
        cand.append((objs(ytr, (bP * s).argmax(1)), s))
    F = np.array([c[0] for c in cand])
    i_f1 = int(np.lexsort((-F[:, 1], -F[:, 0]))[0])
    nd = [i for i in range(len(F)) if not ((F >= F[i]).all(1) & (F > F[i]).any(1)).any()]
    i_knee = nd[core.pick_knee(F[nd])]
    out = {}
    out["KNN + threshold (max Macro-F1)"] = core.evaluate(yte, (Pte * cand[i_f1][1]).argmax(1), C, mn)
    out["KNN + threshold (knee)"] = core.evaluate(yte, (Pte * cand[i_knee][1]).argmax(1), C, mn)
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced", early_stopping=False, random_state=seed).fit(Xtr, ytr)
    out["Cost-sensitive HGB (balanced)"] = core.evaluate(yte, hgb.predict(Xte), C, mn)
    rows = []
    for nm, m in out.items():
        r = dict(seed=seed, model=nm, **m["metrics"])
        for i, c in enumerate(names): r[f"recall[{c}]"] = m["rec"][i]; r[f"f1[{c}]"] = m["f1"][i]
        rows.append(r)
    print(name, seed, f"{time.time() - t0:.0f}s", flush=True)
    return rows

rows = sum(Parallel(n_jobs=2)(delayed(one)(s) for s in range(10)), [])
pd.DataFrame(rows).to_csv(str(RESULTS / name / "extra_per_seed.csv"), index=False)
print("done", name)
