"""viz.py - figur kualitas publikasi (Matplotlib OO API, tanpa state pyplot).

Semua fungsi mengembalikan matplotlib.figure.Figure. Teks pada gambar berbahasa Inggris
agar siap dimasukkan ke naskah jurnal; palet Okabe-Ito (aman untuk buta warna).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure

from core import METRIC_LABELS

PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
RC = {"font.family": "serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
      "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
      "legend.frameon": False, "legend.fontsize": 8}


def _fig(w=6.2, h=3.6, nrows=1, ncols=1, **kw):
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(w, h), dpi=110, layout="constrained")
        axes = fig.subplots(nrows, ncols, **kw)
    return fig, axes


def _color(model, models):
    if model.startswith("MOPSO") and "knee" in model and "no feature" not in model:
        return PAL[1]
    i = list(models).index(model)
    cols = [PAL[0], PAL[2], PAL[3], PAL[5], PAL[4], PAL[7], PAL[6]]
    return cols[i % len(cols)] if not model.startswith("MOPSO") else PAL[4]


def _short(name, n=22):
    return name if len(name) <= n else name[: n - 1] + "…"


# ------------------------------------------------------------------ EDA
def fig_class_distribution(counts, names, minority):
    fig, ax = _fig(5.4, 3.2)
    cols = [PAL[1] if i in minority else PAL[0] for i in range(len(names))]
    b = ax.bar(names, counts, color=cols)
    tot = sum(counts)
    for r, c in zip(b, counts):
        ax.text(r.get_x() + r.get_width() / 2, c, f"{c}\n({c / tot:.1%})", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Number of samples"); ax.set_xlabel("Class")
    ax.set_ylim(0, max(counts) * 1.2)
    ir = max(counts) / max(min(counts), 1)
    ax.set_title(f"Class distribution (imbalance ratio = {ir:.1f}:1; orange = minority)")
    ax.grid(axis="x", visible=False)
    return fig


def fig_missing(df):
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = _fig(5.6, max(2.2, 0.28 * max(len(miss), 1) + 1))
    if len(miss) == 0:
        ax.text(.5, .5, "No missing values", ha="center", va="center"); ax.set_axis_off()
    else:
        ax.barh(miss.index[::-1], miss.values[::-1] * 100, color=PAL[0])
        ax.set_xlabel("Missing (%)"); ax.set_title("Missing values per column")
    return fig


def fig_corr(X, max_features=25):
    cols = list(X.var().sort_values(ascending=False).index[:max_features]) if X.shape[1] > max_features else list(X.columns)
    C = X[cols].corr().values
    n = len(cols)
    s = min(8.5, 3 + 0.28 * n)
    fig, ax = _fig(s + 1, s)
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([_short(c, 18) for c in cols], rotation=90, fontsize=6)
    ax.set_yticklabels([_short(c, 18) for c in cols], fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=.8, label="Pearson r")
    ax.set_title("Feature correlation matrix")
    return fig


def fig_feature_by_class(X, y, names, feature):
    fig, (a1, a2) = _fig(7, 3.2, 1, 2)
    data = [X[feature].values[y == i] for i in range(len(names))]
    bp = a1.boxplot(data, tick_labels=names, patch_artist=True, showfliers=True,
                    flierprops=dict(markersize=2, alpha=.4))
    for p, c in zip(bp["boxes"], PAL):
        p.set_facecolor(c); p.set_alpha(.6)
    a1.set_title("Boxplot by class"); a1.set_ylabel(_short(feature, 30))
    bins = np.histogram_bin_edges(X[feature].values, bins=30)
    for i, d in enumerate(data):
        a2.hist(d, bins=bins, density=True, alpha=.5, color=PAL[i % len(PAL)], label=names[i])
    a2.set_title("Class-conditional density"); a2.set_xlabel(_short(feature, 30)); a2.legend()
    return fig


def fig_split(ctr, cte, names):
    fig, ax = _fig(5.6, 3.2)
    x = np.arange(len(names)); w = .38
    ptr, pte = np.array(ctr) / sum(ctr) * 100, np.array(cte) / sum(cte) * 100
    ax.bar(x - w / 2, ptr, w, label=f"Train (n={sum(ctr)})", color=PAL[0])
    ax.bar(x + w / 2, pte, w, label=f"Test (n={sum(cte)})", color=PAL[2])
    for i in range(len(names)):
        ax.text(i - w / 2, ptr[i], f"{ctr[i]}", ha="center", va="bottom", fontsize=7)
        ax.text(i + w / 2, pte[i], f"{cte[i]}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("Share of split (%)")
    ax.set_title("Stratified hold-out split preserves class proportions"); ax.legend()
    return fig


def fig_scaling(raw, scaled, feature, scaler):
    fig, (a1, a2) = _fig(6.6, 2.8, 1, 2)
    a1.hist(raw, bins=30, color=PAL[0]); a1.set_title("Before scaling")
    a2.hist(scaled, bins=30, color=PAL[2]); a2.set_title(f"After scaling ({scaler})")
    for a in (a1, a2):
        a.set_xlabel(_short(feature, 28)); a.set_ylabel("Count")
    return fig


# ------------------------------------------------------------------ optimasi
def fig_convergence(results, obj):
    fig, ax = _fig(7.2, 3.0, 1, 3)
    H = np.array([[[h["hv"], h["best1"], h["best2"]] for h in r["history"]] for r in results])
    it = np.arange(1, H.shape[1] + 1)
    for j, (t, c) in enumerate(zip(["Hypervolume", f"Best {METRIC_LABELS[obj[0]]}", f"Best {METRIC_LABELS[obj[1]]}"],
                                   [PAL[0], PAL[2], PAL[1]])):
        m, s = H[:, :, j].mean(0), H[:, :, j].std(0)
        for h in H[:, :, j]:
            ax[j].plot(it, h, color=c, alpha=.18, lw=.8)
        ax[j].plot(it, m, color=c, lw=2)
        ax[j].fill_between(it, m - s, m + s, color=c, alpha=.15)
        ax[j].set_title(t); ax[j].set_xlabel("Iteration")
    fig.suptitle("MOPSO convergence (thin = each seed, bold = mean ± SD)", fontsize=9)
    return fig


def fig_pareto(res, obj, base_cv):
    fig, ax = _fig(5.4, 4.0)
    F = np.array(res["front"]["cv"]); o = np.argsort(F[:, 0]); F = F[o]
    ax.step(F[:, 0], F[:, 1], where="post", color=PAL[0], alpha=.4)
    ax.scatter(F[:, 0], F[:, 1], s=26, color=PAL[0], label="Pareto archive", zorder=3)
    picks = res["picks"]
    for (name, i), mk, c in zip(picks.items(), ["*", "^", "v"], [PAL[1], PAL[2], PAL[4]]):
        f = res["front"]["cv"][i]
        ax.scatter(*f, marker=mk, s=120, color=c, edgecolor="k", zorder=4, label=_short(name, 30))
    ax.scatter(*base_cv, marker="X", s=80, color="k", zorder=4, label="Plain KNN (k=5)")
    ax.set_xlabel(f"{METRIC_LABELS[obj[0]]} (CV)"); ax.set_ylabel(f"{METRIC_LABELS[obj[1]]} (CV)")
    ax.set_title(f"Pareto front in objective space (seed {res['seed']})"); ax.legend(fontsize=7)
    return fig


def fig_pareto_gen(res, obj):
    fig, ax = _fig(5.4, 4.0)
    cv, te = np.array(res["front"]["cv"]), np.array(res["front"]["test"])
    ax.scatter(cv[:, 0], cv[:, 1], s=28, color=PAL[0], label="Training CV")
    ax.scatter(te[:, 0], te[:, 1], s=28, color=PAL[1], marker="s", label="Hold-out test")
    for a, b in zip(cv, te):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="grey", alpha=.25, lw=.7)
    ax.set_xlabel(METRIC_LABELS[obj[0]]); ax.set_ylabel(METRIC_LABELS[obj[1]])
    ax.set_title(f"Generalisation of Pareto solutions, CV → test (seed {res['seed']})"); ax.legend()
    return fig


# ------------------------------------------------------------------ perbandingan
def fig_metric_bars(df, metrics, models):
    fig, ax = _fig(max(6.2, 1.1 * len(models) + 2), 3.8)
    n = len(metrics); w = .8 / n; x = np.arange(len(models))
    for j, m in enumerate(metrics):
        g = df.groupby("model")[m].agg(["mean", "std"]).reindex(models)
        ax.bar(x + (j - (n - 1) / 2) * w, g["mean"], w, yerr=g["std"], capsize=2,
               label=METRIC_LABELS.get(m, m), color=PAL[j % len(PAL)], error_kw=dict(lw=.8))
    ax.set_xticks(x); ax.set_xticklabels([_short(m, 16).replace(" (", "\n(") for m in models], fontsize=7, rotation=20, ha="right")
    lo = max(0, df[metrics].min().min() - .15)
    ax.set_ylim(lo, 1.0); ax.set_ylabel("Score (mean ± SD over seeds)")
    ax.set_title("Hold-out test performance"); ax.legend(ncols=min(n, 4))
    ax.grid(axis="x", visible=False)
    return fig


def fig_boxplot(df, metric, models):
    fig, ax = _fig(max(6.2, 1.0 * len(models) + 2), 3.6)
    data = [df[df.model == m][metric].values for m in models]
    bp = ax.boxplot(data, tick_labels=[_short(m, 16).replace(" (", "\n(") for m in models], patch_artist=True)
    for p, m in zip(bp["boxes"], models):
        p.set_facecolor(_color(m, models)); p.set_alpha(.65)
    for i, d in enumerate(data):
        ax.scatter(np.random.default_rng(0).normal(i + 1, .04, len(d)), d, s=10, color="k", alpha=.6, zorder=3)
    ax.tick_params(axis="x", labelsize=7, rotation=20)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric)); ax.set_title(f"{METRIC_LABELS.get(metric, metric)} across seeds")
    return fig


def fig_perclass(df, names, models, kind="recall"):
    fig, ax = _fig(max(6.2, 1.2 * len(models) + 2), 3.8)
    n = len(names); w = .8 / n; x = np.arange(len(models))
    for j, cn in enumerate(names):
        g = df.groupby("model")[f"{kind}[{cn}]"].agg(["mean", "std"]).reindex(models)
        ax.bar(x + (j - (n - 1) / 2) * w, g["mean"], w, yerr=g["std"], capsize=2, label=cn,
               color=PAL[j % len(PAL)], error_kw=dict(lw=.8))
    ax.set_xticks(x); ax.set_xticklabels([_short(m, 16).replace(" (", "\n(") for m in models], fontsize=7, rotation=20, ha="right")
    ax.set_ylim(max(0, df[[f"{kind}[{c}]" for c in names]].min().min() - .15), 1.0)
    ax.set_ylabel(f"Per-class {kind}"); ax.set_title(f"Per-class {kind} (mean ± SD over seeds)"); ax.legend(title="Class", ncols=min(n, 4))
    ax.grid(axis="x", visible=False)
    return fig


def fig_confusion(cm, names, title):
    cm = np.array(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    n = len(names)
    fig, ax = _fig(2.0 + .6 * n, 2.0 + .55 * n)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > .55 else "black")
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(names); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
    ax.set_title(_short(title, 38), fontsize=8)
    return fig


# ------------------------------------------------------------------ interpretasi
def fig_feature_weights(W, names, top=20):
    W = np.array(W)
    m, s = W.mean(0), W.std(0)
    o = np.argsort(m)[::-1][:top][::-1]
    fig, ax = _fig(6.0, max(2.6, .26 * len(o) + 1))
    ax.barh([_short(names[i], 34) for i in o], m[o], xerr=s[o], color=PAL[0], capsize=2, error_kw=dict(lw=.8))
    ax.set_xlabel("Learned feature weight (mean ± SD over seeds, knee solution)")
    ax.set_title(f"Top-{len(o)} feature weights"); ax.set_xlim(0, 1.05)
    return fig


def fig_class_weights(CW, names, counts):
    CW = np.array(CW)
    C = CW.shape[1]
    inv = (counts.sum() / (C * np.maximum(counts, 1)))
    inv = inv / inv[int(counts.argmax())]
    idx = [i for i in range(C) if i != int(counts.argmax())]
    fig, ax = _fig(5.4, 3.4)
    ax.boxplot([CW[:, i] for i in idx], tick_labels=[names[i] for i in idx], patch_artist=True,
               boxprops=dict(facecolor=PAL[1], alpha=.55))
    ax.scatter(range(1, len(idx) + 1), [inv[i] for i in idx], marker="D", color=PAL[0], zorder=4,
               label="Inverse-frequency heuristic")
    ax.set_yscale("log"); ax.set_ylabel("Class weight (majority = 1, log scale)")
    ax.set_title("Learned vs. inverse-frequency class weights"); ax.legend()
    return fig


def fig_k_hist(ks, kmax):
    fig, ax = _fig(4.6, 3.0)
    ax.hist(ks, bins=np.arange(.5, kmax + 1.5, 1 if kmax <= 30 else 2), color=PAL[2])
    ax.set_xlabel("Selected k (knee solution)"); ax.set_ylabel("Seeds"); ax.set_title("Distribution of selected k")
    return fig
