"""MOPSO untuk parameter gradient boosting (HistGradientBoosting): anggaran sama dengan MOPSO-KNN (30 partikel x 40 iterasi, 2 objektif).
Vektor keputusan: log10 bobot kelas minoritas (C-1), log10 learning rate, jumlah iterasi, max_leaf_nodes, min_samples_leaf, log10 L2.
Pemakaian: python mopso_hgb.py <fetal|thyroid|mammo|credit> <particles> <iters> <seed_a-seed_b>"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
import os
import sys, time, json, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import core
from core import dominates, crowding, update_archive, hypervolume2d, pick_knee, metrics_from_cm, confusion, evaluate
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

def load(name):
    if name == "thyroid": df = pd.read_csv(str(DATA / "thyroid_diff.csv")); t = "Recurred"; cn = {"No": "No recurrence", "Yes": "Recurred"}
    elif name == "mammo": df = pd.read_csv(str(DATA / "mammography.csv")); t = "class"; df[t] = df[t].str.strip("'"); cn = {"-1": "No microcalcification", "1": "Microcalcification"}
    elif name == "fetal": df = pd.read_csv(str(DATA / "fetal_health.csv")); t = "fetal_health"; cn = {"1": "Normal", "2": "Suspect", "3": "Pathological"}
    else:
        full = pd.read_csv(str(DATA / "creditcard.csv")).drop(columns=["Time"]).drop_duplicates(); t = "Class"
        df = pd.concat([full[full.Class == 1], full[full.Class == 0].sample(10000, random_state=42)]).sample(frac=1, random_state=42).reset_index(drop=True)
        cn = {"0": "Legitimate", "1": "Fraud"}
    X, y, labels, rep = core.build_dataset(df, t, [c for c in df.columns if c != t], True, "median", True, 20)
    return X.values, y, [cn.get(l, l) for l in labels]

class HSpace:
    def __init__(self, C, maj, ntr):
        self.C, self.maj = C, maj; self.m = C - 1
        self.lo = np.array([-1.0] * self.m + [-2.0, 20, 4, 5, -3.0]); self.hi = np.array([2.0] * self.m + [-0.5, 150, 31, max(10, min(60, ntr // 10)), 1.0])
    def decode(self, p):
        cw = np.ones(self.C); idx = [c for c in range(self.C) if c != self.maj]; cw[idx] = 10 ** p[:self.m]
        return dict(cw=cw, lr=10 ** p[self.m], it=int(round(p[self.m + 1])), leaves=int(round(p[self.m + 2])), msl=int(round(p[self.m + 3])), l2=10 ** p[self.m + 4])
    def baseline(self, ytr):  # HGB 'balanced' dengan parameter default
        c = np.bincount(ytr, minlength=self.C); inv = len(ytr) / (self.C * c); inv = inv / inv[self.maj]
        return np.array([np.log10(inv[i]) for i in range(self.C) if i != self.maj] + [-1.0, 100, 31, 20, -3.0])

def fit(sp, p, X, y, seed):
    d = sp.decode(p)
    return HistGradientBoostingClassifier(max_iter=d["it"], learning_rate=d["lr"], max_leaf_nodes=d["leaves"], min_samples_leaf=d["msl"], l2_regularization=d["l2"],
                                          early_stopping=False, max_bins=64, random_state=seed).fit(X, y, sample_weight=d["cw"][y])

def cvobj(sp, p, folds, X, y, mn, seed, C):
    pr = np.empty_like(y)
    for tr, va in folds: pr[va] = fit(sp, p, X[tr], y[tr], seed).predict(X[va])
    m = metrics_from_cm(confusion(y, pr, C), mn)[0]
    return np.array([m["macro_f1"], m["min_recall"]])

def run(name, npart, niter, seed):
    t0 = time.time(); X, y, names = load(name); C = len(names); cnt = np.bincount(y); mn = core.auto_minority(cnt)
    Xtr_r, Xte_r, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    sc = StandardScaler(); Xtr, Xte = sc.fit_transform(Xtr_r), sc.transform(Xte_r)
    cuts = [np.unique(np.quantile(Xtr[:, j], np.linspace(0, 1, 64)[1:-1])) for j in range(Xtr.shape[1])]   # pra-binning (training saja): sample_weight memicu binning berbobot yang lambat
    Xtr = np.column_stack([np.searchsorted(c, Xtr[:, j]) for j, c in enumerate(cuts)]).astype(float); Xte = np.column_stack([np.searchsorted(c, Xte[:, j]) for j, c in enumerate(cuts)]).astype(float)
    ns = int(max(2, min(3, np.bincount(ytr, minlength=C).min()))); folds = list(StratifiedKFold(ns, shuffle=True, random_state=seed).split(Xtr, ytr))
    sp = HSpace(C, int(cnt.argmax()), len(ytr)); rng = np.random.default_rng(seed); lo, hi = sp.lo, sp.hi
    pos = rng.uniform(lo, hi, (npart, len(lo))); pos[0] = np.clip(sp.baseline(ytr), lo, hi); vel = np.zeros_like(pos)
    fitv = np.array([cvobj(sp, p, folds, Xtr, ytr, mn, seed, C) for p in pos]); pbest, pfit = pos.copy(), fitv.copy()
    AP, AF = update_archive([], [], pos, fitv, 40); hist = []
    for it in range(niter):
        w = 0.7 - 0.4 * it / niter; cd = crowding(np.array(AF)); fin = ~np.isinf(cd); cd[~fin] = (cd[fin].max() * 2 + 1) if fin.any() else 1.0; prob = cd / cd.sum()
        for i in range(npart):
            g = AP[rng.choice(len(AP), p=prob)]; r1, r2 = rng.random(len(lo)), rng.random(len(lo))
            vel[i] = np.clip(w * vel[i] + 1.5 * r1 * (pbest[i] - pos[i]) + 1.5 * r2 * (g - pos[i]), -(hi - lo) * .25, (hi - lo) * .25)
            pos[i] = pos[i] + vel[i]
            if rng.random() < 0.15: j = rng.integers(len(lo)); pos[i, j] = rng.uniform(lo[j], hi[j])
            pos[i] = np.clip(pos[i], lo, hi); fitv[i] = cvobj(sp, pos[i], folds, Xtr, ytr, mn, seed, C)
            if dominates(fitv[i], pfit[i]) or (not dominates(pfit[i], fitv[i]) and rng.random() < .5): pbest[i], pfit[i] = pos[i].copy(), fitv[i].copy()
        AP, AF = update_archive(AP, AF, pos, fitv, 40); A = np.array(AF)
        hist.append(dict(it=it + 1, hv=hypervolume2d(A), best1=float(A[:, 0].max()), best2=float(A[:, 1].max()), size=len(AP)))
        print(name, seed, "iter", it + 1, f"{time.time() - t0:.0f}s", flush=True)
    AP, AF = np.array(AP), np.array(AF)
    picks = {"MOPSO-HGB (knee)": pick_knee(AF), "MOPSO-HGB (max Macro-F1)": int(np.argmax(AF[:, 0]))}
    rows = []; res = {}
    for nm, i in picks.items():
        m = evaluate(yte, fit(sp, AP[i], Xtr, ytr, seed).predict(Xte), C, mn)
        r = dict(seed=seed, model=nm, **m["metrics"])
        for j, c in enumerate(names): r[f"recall[{c}]"] = m["rec"][j]; r[f"f1[{c}]"] = m["f1"][j]
        rows.append(r)
    res = dict(seed=seed, rows=rows, front_cv=AF.tolist(), front_params=[sp.decode(p) | dict(cw=sp.decode(p)["cw"].tolist()) for p in AP], picks=picks, hist=hist, runtime=time.time() - t0)
    return res

if __name__ == "__main__":
    name, npart, niter = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); a, b = map(int, sys.argv[4].split("-"))
    out = Parallel(n_jobs=int(os.environ.get("NJOBS", 2)))(delayed(run)(name, npart, niter, s) for s in range(a, b + 1))
    os.makedirs(RESULTS / "hgb", exist_ok=True); json.dump(out, open(RESULTS / "hgb" / f"{name}_{a}-{b}.json", "w"), default=float)
    print("done", name, a, b)
