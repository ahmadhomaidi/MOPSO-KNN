"""Data, statistik, dan konstanta bersama untuk gambar dan naskah SAM. Semua angka dibaca dari hasil eksperimen."""
import json, glob, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon as _wil, t as _t

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = os.environ.get("OUT_DIR", str(ROOT / "results"))
ALL = [("fetal", "Fetal Health"), ("thyroid", "Thyroid Recurrence"), ("mammo", "Mammography"), ("credit", "Credit Card")]
DS = [d for d in ALL if os.path.exists(f"{OUT}/{d[0]}/extra_per_seed.csv") and glob.glob(f"{OUT}/hgb/{d[0]}_*.json")] if os.environ.get("PARTIAL") else ALL
KNEE, KNEE0, MAXF1 = "MOPSO-KNN (knee)", "MOPSO-KNN (knee, no feature weights)", "MOPSO-KNN (max Macro-F1)"
TUN, TUNF, HGB = "MOPSO-HGB (knee)", "MOPSO-HGB (max Macro-F1)", "Cost-sensitive HGB (balanced)"
BASE = ["KNN (k via CV)", "KNN balanced class-weight", "SMOTE + KNN", "KNN + threshold (knee)", "Random Forest (balanced)", HGB, TUN]
KNNB = BASE[:4]
BN = {"KNN (k via CV)": "KNN", "KNN balanced class-weight": "Balanced KNN", "SMOTE + KNN": "SMOTE + KNN", "KNN + threshold (knee)": "Threshold KNN",
      "Random Forest (balanced)": "Balanced RF", HGB: "Balanced HGB", TUN: "MOPSO-HGB", MAXF1: "MOPSO-KNN max-F1", KNEE: "MOPSO-KNN knee", TUNF: "MOPSO-HGB max-F1"}
R = {k: json.load(open(f"{OUT}/{k}/results.json")) for k, _ in DS}
HG = {}
for k, _ in DS:
    rr = sum([json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/hgb/{k}_*.json"))], [])
    assert sorted(r["seed"] for r in rr) == list(range(10)), (k, sorted(r["seed"] for r in rr)); HG[k] = rr
D = {k: pd.concat([pd.read_csv(f"{OUT}/{k}/per_seed.csv"), pd.read_csv(f"{OUT}/{k}/extra_per_seed.csv"),
                   pd.DataFrame([row for r in HG[k] for row in r["rows"]])], ignore_index=True) for k, _ in DS}


def ms(k, m, met="macro_f1"):
    v = D[k][D[k].model == m][met]; return v.mean(), v.std()


def paired(k, a, b, met):
    """Selisih berpasangan a - b atas 10 pengulangan: rerata, Wilcoxon (dua sisi), W/T/L, dan CI 95% t terkoreksi (Nadeau & Bengio 2003)."""
    pv = D[k].pivot(index="seed", columns="model", values=met); d = (pv[a] - pv[b]).values; J = len(d)
    p = _wil(d).pvalue if np.any(d != 0) else 1.0
    r0 = R[k]["results"][0]; ratio = r0["n_test"] / r0["n_train"]
    se = np.sqrt((1.0 / J + ratio) * d.var(ddof=1)); h = _t.ppf(0.975, J - 1) * se
    return dict(diff=d.mean(), p=p, w=int((d > 1e-12).sum()), t=int((np.abs(d) <= 1e-12).sum()), l=int((d < -1e-12).sum()), lo=d.mean() - h, hi=d.mean() + h,
                dz=d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan)


def wx(k, base, met): return paired(k, KNEE, base, met)


def holm(ps):
    idx = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj


HOLM = {}
for met in ["min_recall", "macro_f1"]:
    HOLM[met] = {}
    for k, _ in DS:   # keluarga Holm: tujuh pembanding per dataset dan metrik
        adj = holm(np.array([wx(k, b, met)["p"] for b in BASE])); HOLM[met].update({(k, b): a for b, a in zip(BASE, adj)})

cnt = {k: R[k]["counts"] for k, _ in DS}; names = {k: R[k]["names"] for k, _ in DS}; nfin = {k: sum(cnt[k]) for k, _ in DS}
dfeat = {k: len(R[k]["results"][0]["front"]["fw"][0]) for k, _ in DS}; IR = {k: max(cnt[k]) / min(cnt[k]) for k, _ in DS}
arch = {k: np.mean([len(r["front"]["k"]) for r in R[k]["results"]]) for k, _ in DS}
rt = {k: np.mean([r["runtime"] for r in R[k]["results"]]) / 60 for k, _ in DS}
rt_h = {k: np.mean([r["runtime"] for r in HG[k]]) / 60 for k, _ in DS}
cvte = {}
for k, _ in DS:
    res = R[k]["results"]; kn = [r["picks"][KNEE] for r in res]
    cv = np.array([r["front"]["cv"][i] for r, i in zip(res, kn)]); te = np.array([r["front"]["test"][i] for r, i in zip(res, kn)]); cvte[k] = (cv.mean(0), te.mean(0))
gm = {}
for k, _ in DS:
    res = R[k]["results"]; cw = np.array([r["front"]["cw"][r["picks"][KNEE]] for r in res]); c = np.array(cnt[k]); maj = int(c.argmax())
    inv = c.sum() / (len(c) * c); inv = inv / inv[maj]
    gm[k] = [(names[k][i], 10 ** np.log10(cw[:, i]).mean(), inv[i]) for i in range(len(c)) if i != maj]
