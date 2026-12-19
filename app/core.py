"""core.py - inti algoritma framework MOPSO-KNN (tanpa dependensi Streamlit).

Framework generik untuk klasifikasi tabular tidak seimbang dengan C >= 2 kelas:
  * Class-weighted KNN (suara = bobot_kelas / jarak, jarak Euclid berbobot fitur)
  * MOPSO (arsip Pareto + crowding distance) untuk mengoptimasi bobot kelas, k, dan bobot fitur
  * Dua objektif yang dapat dipilih (maksimasi), dihitung via stratified CV pada data latih
  * Baseline pembanding, evaluasi multi-seed, uji Wilcoxon
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

# --------------------------------------------------------------------------- metrik
METRIC_LABELS = {
    "macro_f1": "Macro-F1",
    "bal_acc": "Balanced accuracy",
    "gmean": "G-mean",
    "min_recall": "Minority recall",
    "min_f1": "Minority F1",
    "min_precision": "Minority precision",
    "mcc": "MCC",
    "accuracy": "Accuracy",
}
OBJECTIVE_CHOICES = ["macro_f1", "bal_acc", "gmean", "min_recall", "min_f1", "mcc"]

BASELINES_ALL = [
    "KNN (k via CV)",
    "KNN distance-weighted (k via CV)",
    "KNN balanced class-weight",
    "SMOTE + KNN",
    "Random Forest (balanced)",
]


def confusion(y, pred, C):
    return np.bincount(np.asarray(y) * C + np.asarray(pred), minlength=C * C).reshape(C, C)


def metrics_from_cm(cm, minority):
    cm = cm.astype(float)
    C = len(cm)
    tp, rs, cs, n = np.diag(cm), cm.sum(1), cm.sum(0), cm.sum()
    z = np.zeros(C)
    rec = np.divide(tp, rs, out=z.copy(), where=rs > 0)
    prec = np.divide(tp, cs, out=z.copy(), where=cs > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=z.copy(), where=(prec + rec) > 0)
    mi = list(minority)
    num = tp.sum() * n - (rs * cs).sum()
    den = np.sqrt(max((n * n - (cs ** 2).sum()) * (n * n - (rs ** 2).sum()), 0.0))
    out = dict(
        macro_f1=float(f1.mean()),
        bal_acc=float(rec.mean()),
        gmean=float(np.prod(rec) ** (1.0 / C)),
        min_recall=float(rec[mi].mean()),
        min_f1=float(f1[mi].mean()),
        min_precision=float(prec[mi].mean()),
        mcc=float(num / den) if den > 0 else 0.0,
        accuracy=float(tp.sum() / n),
    )
    return out, rec, f1


def evaluate(y, pred, C, minority):
    cm = confusion(y, pred, C)
    m, rec, f1 = metrics_from_cm(cm, minority)
    return dict(metrics=m, rec=rec.tolist(), f1=f1.tolist(), cm=cm.tolist())


# --------------------------------------------------------------------------- data
def build_dataset(df, target, features, drop_duplicates=True, impute="median", onehot=True, max_card=20):
    """Bersihkan data -> X (DataFrame float), y (int 0..C-1), class_labels, laporan."""
    rep = {"n_raw": len(df)}
    d = df[list(features) + [target]].copy()
    d = d.dropna(subset=[target])
    rep["n_missing_target"] = rep["n_raw"] - len(d)
    if drop_duplicates:
        before = len(d)
        d = d.drop_duplicates()
        rep["n_duplicates"] = before - len(d)
    else:
        rep["n_duplicates"] = 0
    y_raw = d[target]
    X = d[list(features)]
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    rep["categorical"] = cats
    rep["dropped_cols"] = []
    if cats:
        keep = [c for c in cats if X[c].nunique() <= max_card] if onehot else []
        drop = [c for c in cats if c not in keep]
        rep["dropped_cols"] += drop
        X = X.drop(columns=drop)
        if keep:
            X = pd.get_dummies(X, columns=keep, dtype=float)
    X = X.astype(float)
    rep["n_missing_cells"] = int(X.isna().sum().sum())
    if impute == "drop":
        ok = ~X.isna().any(axis=1)
        rep["n_rows_dropped_na"] = int((~ok).sum())
        X, y_raw = X[ok], y_raw[ok]
    else:
        rep["n_rows_dropped_na"] = 0
        if impute == "median":
            X = X.fillna(X.median())
        elif impute == "mean":
            X = X.fillna(X.mean())
        else:
            X = X.fillna(0.0)
    const = [c for c in X.columns if X[c].nunique() <= 1]
    if const:
        rep["dropped_cols"] += const
        X = X.drop(columns=const)
    codes, uniques = pd.factorize(y_raw, sort=True)
    labels = []
    for u in uniques:
        if isinstance(u, (float, np.floating)) and float(u).is_integer():
            u = int(u)
        labels.append(str(u))
    rep["n_final"] = len(X)
    return X.reset_index(drop=True), codes.astype(int), labels, rep


def auto_minority(counts):
    """Kelas minoritas default: pangsa < 1/C; jika kosong, kelas terkecil."""
    counts = np.asarray(counts)
    C = len(counts)
    idx = [i for i, c in enumerate(counts) if c / counts.sum() < 1.0 / C]
    return idx or [int(counts.argmin())]


def make_scaler(name):
    return {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}.get(name, None)


# --------------------------------------------------------------------------- KNN berbobot
def wknn_predict(Xtr, ytr, Xte, k, cw, fw, C, chunk=1500):
    """Suara tiap tetangga = bobot_kelas / (jarak + eps); jarak Euclid berbobot fitur."""
    ntr = len(Xtr)
    k = int(max(1, min(k, ntr)))
    A = Xtr * fw
    a2 = (A ** 2).sum(1)
    onehot = np.eye(C)[ytr]
    out = np.empty(len(Xte), dtype=int)
    for s in range(0, len(Xte), chunk):
        B = Xte[s:s + chunk] * fw
        d = np.sqrt(np.maximum((B ** 2).sum(1)[:, None] + a2[None, :] - 2 * B @ A.T, 0.0))
        idx = np.argpartition(d, k - 1, axis=1)[:, :k] if k < ntr else np.tile(np.arange(ntr), (len(B), 1))
        nd = np.take_along_axis(d, idx, 1)
        votes = (onehot[idx] / (nd + 1e-6)[..., None]).sum(1)
        out[s:s + chunk] = (votes * cw).argmax(1)
    return out


# --------------------------------------------------------------------------- MOPSO
class Space:
    """Pengodean partikel: [log10 bobot kelas non-mayoritas (C-1), k, bobot fitur (d, opsional)]."""

    def __init__(self, C, maj, d, cfg):
        self.C, self.maj, self.d = C, maj, d
        self.opt_fw = cfg["opt_feature_weights"]
        self.kmax = cfg["k_max"]
        lw_lo, lw_hi = cfg["lw_range"]
        self.lo = np.r_[np.full(C - 1, lw_lo), 1.0, np.zeros(d if self.opt_fw else 0)]
        self.hi = np.r_[np.full(C - 1, lw_hi), float(self.kmax), np.ones(d if self.opt_fw else 0)]
        self.others = [c for c in range(C) if c != maj]

    def decode(self, p, force_uniform_fw=False):
        cw = np.ones(self.C)
        cw[self.others] = 10 ** p[: self.C - 1]
        k = int(np.clip(round(p[self.C - 1]), 1, self.kmax))
        if self.opt_fw and not force_uniform_fw:
            fw = np.asarray(p[self.C:], dtype=float)
            if fw.sum() < 1e-6:
                fw = np.ones(self.d)
        else:
            fw = np.ones(self.d)
        return cw, k, fw

    def baseline(self):
        return np.r_[np.zeros(self.C - 1), min(5, self.kmax), np.ones(self.d if self.opt_fw else 0)]


def cv_objectives(sp, p, folds, X, y, obj_keys, minority):
    cw, k, fw = sp.decode(p)
    pred = np.empty_like(y)
    for tr, va in folds:
        pred[va] = wknn_predict(X[tr], y[tr], X[va], k, cw, fw, sp.C)
    m, _, _ = metrics_from_cm(confusion(y, pred, sp.C), minority)
    return np.array([m[o] for o in obj_keys])


def dominates(a, b):
    return bool(np.all(a >= b) and np.any(a > b))


def crowding(F):
    n = len(F)
    if n <= 2:
        return np.full(n, np.inf)
    cd = np.zeros(n)
    for m in range(F.shape[1]):
        o = np.argsort(F[:, m])
        cd[o[0]] = cd[o[-1]] = np.inf
        rng = F[o[-1], m] - F[o[0], m] + 1e-12
        cd[o[1:-1]] += (F[o[2:], m] - F[o[:-2], m]) / rng
    return cd


def update_archive(P, F, newP, newF, cap):
    P, F = list(P), list(F)
    for p, f in zip(newP, newF):
        if any(dominates(g, f) or np.array_equal(g, f) for g in F):
            continue
        keep = [i for i, g in enumerate(F) if not dominates(f, g)]
        P, F = [P[i] for i in keep], [F[i] for i in keep]
        P.append(p.copy())
        F.append(f.copy())
    if len(P) > cap:
        cd = crowding(np.array(F))
        cd[np.isinf(cd)] = 1e9
        keep = np.argsort(-cd)[:cap]
        P, F = [P[i] for i in keep], [F[i] for i in keep]
    return P, F


def hypervolume2d(F, ref=(0.0, 0.0)):
    F = np.asarray(F)
    P = F[np.argsort(-F[:, 0])]
    hv, prev = 0.0, ref[1]
    for x, y in P:
        if y > prev:
            hv += (x - ref[0]) * (y - prev)
            prev = y
    return float(hv)


def pick_knee(AF):
    AF = np.asarray(AF)
    if len(AF) == 1:
        return 0
    lo, hi = AF.min(0), AF.max(0)
    Z = (AF - lo) / (hi - lo + 1e-12)
    return int(np.argmin(((1 - Z) ** 2).sum(1)))


def mopso(sp, X, y, folds, cfg, minority, seed, cb=None):
    rng = np.random.default_rng(seed)
    obj = cfg["objectives"]
    npart, niter, cap = cfg["n_particles"], cfg["n_iter"], cfg.get("archive_cap", 40)
    lo, hi = sp.lo, sp.hi
    pos = rng.uniform(lo, hi, (npart, len(lo)))
    pos[0] = np.clip(sp.baseline(), lo, hi)  # titik awal = KNN biasa
    vel = np.zeros_like(pos)
    fit = np.array([cv_objectives(sp, p, folds, X, y, obj, minority) for p in pos])
    pbest, pfit = pos.copy(), fit.copy()
    AP, AF = update_archive([], [], pos, fit, cap)
    hist = []
    for it in range(niter):
        w = 0.7 - 0.4 * it / max(niter, 1)
        cd = crowding(np.array(AF))
        fin = ~np.isinf(cd)
        cd[~fin] = (cd[fin].max() * 2 + 1) if fin.any() else 1.0
        prob = cd / cd.sum()
        for i in range(npart):
            g = AP[rng.choice(len(AP), p=prob)]
            r1, r2 = rng.random(len(lo)), rng.random(len(lo))
            vel[i] = w * vel[i] + 1.5 * r1 * (pbest[i] - pos[i]) + 1.5 * r2 * (g - pos[i])
            vel[i] = np.clip(vel[i], -(hi - lo) * 0.25, (hi - lo) * 0.25)
            pos[i] = pos[i] + vel[i]
            if rng.random() < 0.15:  # mutasi untuk keragaman
                j = rng.integers(len(lo))
                pos[i, j] = rng.uniform(lo[j], hi[j])
            pos[i] = np.clip(pos[i], lo, hi)
            fit[i] = cv_objectives(sp, pos[i], folds, X, y, obj, minority)
            if dominates(fit[i], pfit[i]) or (not dominates(pfit[i], fit[i]) and rng.random() < 0.5):
                pbest[i], pfit[i] = pos[i].copy(), fit[i].copy()
        AP, AF = update_archive(AP, AF, pos, fit, cap)
        A = np.array(AF)
        hist.append(dict(it=it + 1, hv=hypervolume2d(A), best1=float(A[:, 0].max()),
                         best2=float(A[:, 1].max()), size=len(AP)))
        if cb:
            cb(it + 1, niter)
    return np.array(AP), np.array(AF), hist


# --------------------------------------------------------------------------- satu seed
def _knn_grid(ntr):
    return [k for k in [1, 3, 5, 7, 9, 11, 15, 21, 31] if k < ntr * 0.8]


def run_seed(X, y, cfg, seed, cb=None):
    t0 = time.time()
    C, minority = cfg["n_classes"], cfg["minority"]
    obj = cfg["objectives"]
    Xtr_r, Xte_r, ytr, yte = train_test_split(X, y, test_size=cfg["test_size"], stratify=y, random_state=seed)
    sc = make_scaler(cfg["scaler"])
    if sc is not None:
        sc = sc()
        Xtr, Xte = sc.fit_transform(Xtr_r), sc.transform(Xte_r)
    else:
        Xtr, Xte = Xtr_r.copy(), Xte_r.copy()
    n_splits = int(max(2, min(cfg["cv_folds"], np.bincount(ytr, minlength=C).min())))
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(Xtr, ytr))
    d = Xtr.shape[1]
    maj = int(np.bincount(ytr, minlength=C).argmax())
    models = {}

    # ---- MOPSO
    sp = Space(C, maj, d, cfg)
    AP, AF, hist = mopso(sp, Xtr, ytr, folds, cfg, minority, seed, cb)
    TF, front_cw, front_k, front_fw = [], [], [], []
    for p in AP:
        cw, k, fw = sp.decode(p)
        pr = wknn_predict(Xtr, ytr, Xte, k, cw, fw, C)
        m, _, _ = metrics_from_cm(confusion(yte, pr, C), minority)
        TF.append([m[o] for o in obj])
        front_cw.append(cw.tolist())
        front_k.append(k)
        front_fw.append(fw.tolist())
    i_knee, i1, i2 = pick_knee(AF), int(np.argmax(AF[:, 0])), int(np.argmax(AF[:, 1]))
    lab = METRIC_LABELS
    picks = {"MOPSO-KNN (knee)": i_knee,
             f"MOPSO-KNN (max {lab[obj[0]]})": i1,
             f"MOPSO-KNN (max {lab[obj[1]]})": i2}
    for name, i in picks.items():
        cw, k, fw = sp.decode(AP[i])
        models[name] = evaluate(yte, wknn_predict(Xtr, ytr, Xte, k, cw, fw, C), C, minority)
    if sp.opt_fw:
        cw, k, fw = sp.decode(AP[i_knee], force_uniform_fw=True)
        models["MOPSO-KNN (knee, no feature weights)"] = evaluate(
            yte, wknn_predict(Xtr, ytr, Xte, k, cw, fw, C), C, minority)
    base_cv = cv_objectives(sp, sp.baseline(), folds, Xtr, ytr, obj, minority).tolist()

    # ---- baselines
    bl = cfg["baselines"]
    grid = _knn_grid(len(Xtr) * (n_splits - 1) / n_splits)

    def cv_pick(fit_predict):
        best, bk = -1, grid[0]
        for k in grid:
            pr = np.empty_like(ytr)
            for tr, va in folds:
                pr[va] = fit_predict(k, Xtr[tr], ytr[tr], Xtr[va])
            sc_ = metrics_from_cm(confusion(ytr, pr, C), minority)[0]["macro_f1"]
            if sc_ > best:
                best, bk = sc_, k
        return bk

    if "KNN (k via CV)" in bl:
        f = lambda k, a, b, t: KNeighborsClassifier(k).fit(a, b).predict(t)
        k = cv_pick(f)
        models["KNN (k via CV)"] = evaluate(yte, f(k, Xtr, ytr, Xte), C, minority)
    if "KNN distance-weighted (k via CV)" in bl:
        f = lambda k, a, b, t: KNeighborsClassifier(k, weights="distance").fit(a, b).predict(t)
        k = cv_pick(f)
        models["KNN distance-weighted (k via CV)"] = evaluate(yte, f(k, Xtr, ytr, Xte), C, minority)
    if "KNN balanced class-weight" in bl:
        inv = len(ytr) / (C * np.maximum(np.bincount(ytr, minlength=C), 1))
        f = lambda k, a, b, t: wknn_predict(a, b, t, k, inv, np.ones(d), C)
        k = cv_pick(f)
        models["KNN balanced class-weight"] = evaluate(yte, f(k, Xtr, ytr, Xte), C, minority)
    if "SMOTE + KNN" in bl:
        try:
            from imblearn.over_sampling import SMOTE

            def f(k, a, b, t):
                kn = int(max(1, min(5, np.bincount(b).min() - 1)))
                a2, b2 = SMOTE(random_state=seed, k_neighbors=kn).fit_resample(a, b)
                return KNeighborsClassifier(k).fit(a2, b2).predict(t)
            k = cv_pick(f)
            models["SMOTE + KNN"] = evaluate(yte, f(k, Xtr, ytr, Xte), C, minority)
        except Exception as e:  # pragma: no cover
            models["SMOTE + KNN"] = None
            cfg.setdefault("_warnings", []).append(f"SMOTE gagal: {e}")
    if "Random Forest (balanced)" in bl:
        rf = RandomForestClassifier(200, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
        models["Random Forest (balanced)"] = evaluate(yte, rf.fit(Xtr, ytr).predict(Xte), C, minority)
    models = {k: v for k, v in models.items() if v is not None}

    return dict(
        seed=seed, models=models, history=hist, base_cv=base_cv,
        front=dict(cv=AF.tolist(), test=TF, cw=front_cw, k=front_k, fw=front_fw),
        picks=picks, n_train=len(ytr), n_test=len(yte), cv_folds=n_splits,
        counts_train=np.bincount(ytr, minlength=C).tolist(),
        counts_test=np.bincount(yte, minlength=C).tolist(),
        runtime=time.time() - t0,
    )


def _worker(args):
    return run_seed(*args)


def run_experiment(X, y, cfg, seeds, n_jobs=1, progress=None):
    """Jalankan semua seed. progress(done, total, text) dipanggil untuk pembaruan UI."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    out = []
    n_jobs = int(max(1, min(n_jobs, len(seeds), os.cpu_count() or 1)))
    if n_jobs == 1:
        for i, s in enumerate(seeds):
            cb = (lambda it, tot, i=i, s=s: progress(i + it / tot, len(seeds),
                                                      f"Seed {s} ({i + 1}/{len(seeds)}) - iterasi {it}/{tot}")) if progress else None
            out.append(run_seed(X, y, cfg, s, cb))
        if progress:
            progress(len(seeds), len(seeds), "Selesai")
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs = [ex.submit(_worker, (X, y, cfg, s, None)) for s in seeds]
            for j, f in enumerate(as_completed(futs)):
                out.append(f.result())
                if progress:
                    progress(j + 1, len(seeds), f"{j + 1}/{len(seeds)} seed selesai")
    return sorted(out, key=lambda r: r["seed"])


# --------------------------------------------------------------------------- tabel & statistik
def results_frame(results, class_names):
    rows = []
    for r in results:
        for name, m in r["models"].items():
            row = dict(seed=r["seed"], model=name, **m["metrics"])
            for i, cn in enumerate(class_names):
                row[f"recall[{cn}]"] = m["rec"][i]
                row[f"f1[{cn}]"] = m["f1"][i]
            rows.append(row)
    return pd.DataFrame(rows)


def summary_table(df, metrics, order):
    g = df.groupby("model")[metrics].agg(["mean", "std"])
    tab = pd.DataFrame({METRIC_LABELS.get(m, m): [f"{g[m]['mean'][n]:.3f} ± {g[m]['std'][n]:.3f}" for n in order]
                        for m in metrics}, index=order)
    tab.index.name = "Model"
    return tab


def wilcoxon_table(df, proposed, metric, baselines):
    from scipy.stats import wilcoxon
    piv = df.pivot(index="seed", columns="model", values=metric)
    rows = []
    for b in baselines:
        if b == proposed or b not in piv:
            continue
        diff = (piv[proposed] - piv[b]).values
        try:
            p = float(wilcoxon(piv[proposed].values, piv[b].values).pvalue)
        except Exception:
            p = float("nan")
        sd = diff.std(ddof=1) if len(diff) > 1 else float("nan")
        rows.append({"Baseline": b, f"{proposed} (mean)": piv[proposed].mean(), "Baseline (mean)": piv[b].mean(),
                     "Mean diff": diff.mean(), "Wins/Ties/Losses": f"{(diff > 1e-12).sum()}/{(abs(diff) <= 1e-12).sum()}/{(diff < -1e-12).sum()}",
                     "Cohen dz": diff.mean() / sd if sd and sd > 0 else float("nan"), "Wilcoxon p": p})
    return pd.DataFrame(rows)
