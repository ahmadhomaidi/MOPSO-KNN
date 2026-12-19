"""Gambar untuk naskah SAM (satu kolom, lebar 6.3 in, 300 dpi, teks Inggris)."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from sam_common import *
from sam_common import ROOT

FIG = os.environ.get("FIG_DIR", str(ROOT / "figures")); os.makedirs(FIG, exist_ok=True)
PAL = {"b": "#0072B2", "o": "#D55E00", "g": "#009E73", "p": "#CC79A7", "y": "#E69F00", "s": "#56B4E9", "k": "#000000"}
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "grid.linewidth": .4, "axes.linewidth": .7, "savefig.dpi": 300})
W = 6.3
SHORT = {"fetal": "Fetal Health", "thyroid": "Thyroid", "mammo": "Mammography", "credit": "Credit Card"}


def fig_framework():
    fig, ax = plt.subplots(figsize=(5.2, 4.3)); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 12.4); ax.grid(False)
    boxes = [("Tabular dataset (CSV/XLSX), target column, feature selection", PAL["s"]),
             ("Cleaning: duplicates, imputation, one-hot encoding;\nclass names and minority classes", PAL["s"]),
             ("Stratified train/test split (repeated over seeds);\nscaler fitted on the training part only", PAL["s"]),
             ("MOPSO on training data: particle = class weights, k, feature weights;\n5-fold CV objectives (macro-F1, minority recall)", PAL["y"]),
             ("Pareto archive (crowding distance) and knee-point selection", PAL["y"]),
             ("One-time evaluation on the held-out test set\nagainst seven baselines (incl. boosting tuned with MOPSO)", PAL["g"]),
             ("Statistics: mean ± SD, Wilcoxon signed-rank + Holm,\ncorrected resampled-t intervals, per-class recall, ablation", PAL["g"])]
    h, gap, y0 = 1.28, 0.42, 12.2
    for i, (t, c) in enumerate(boxes):
        y = y0 - i * (h + gap) - h
        ax.add_patch(FancyBboxPatch((0.3, y), 9.4, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=c, ec="k", lw=.6, alpha=.35))
        ax.text(5, y + h / 2, t, ha="center", va="center", fontsize=8)
        if i < len(boxes) - 1: ax.add_patch(FancyArrowPatch((5, y), (5, y - gap), arrowstyle="-|>", mutation_scale=8, lw=.8, color="k"))
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99); fig.savefig(f"{FIG}/fig1_framework.png"); plt.close(fig)


def fig_pareto():
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.9))
    for ax, (k, lab) in zip(axs.ravel(), DS):
        r = max(R[k]["results"], key=lambda q: len(q["front"]["k"]))
        cv, te = np.array(r["front"]["cv"]), np.array(r["front"]["test"]); o = np.argsort(cv[:, 0]); cv, te = cv[o], te[o]
        ax.plot(cv[:, 0], cv[:, 1], "o-", ms=3, lw=.8, color=PAL["b"], label="Archive (training CV)")
        ax.plot(te[:, 0], te[:, 1], "s", ms=3, color=PAL["o"], alpha=.8, label="Same solutions (test)")
        ax.plot(*r["base_cv"], "X", ms=6, color="k", label="Plain KNN, k = 5 (CV)")
        kn = r["picks"][KNEE]; ax.plot(*np.array(r["front"]["cv"])[kn], "*", ms=10, color=PAL["g"], mec="k", mew=.4, label="Knee point (CV)")
        ax.set_title(f"({'abcd'[[d[0] for d in DS].index(k)]}) {SHORT[k]}, seed {r['seed']}"); ax.set_xlabel("Macro-F1"); ax.set_ylabel("Minority recall")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.06, 1, 1), pad=.5, w_pad=1, h_pad=1); fig.savefig(f"{FIG}/fig2_pareto.png"); plt.close(fig)


def fig_convergence():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.9)); cols = [PAL["b"], PAL["o"], PAL["g"], PAL["p"]]
    for (k, lab), c in zip(DS, cols):
        H = np.array([[[h["hv"], h["best2"]] for h in r["history"]] for r in R[k]["results"]]); it = np.arange(1, H.shape[1] + 1)
        for j in range(2):
            m, s = H[:, :, j].mean(0), H[:, :, j].std(0); axs[j].plot(it, m, color=c, lw=1.2, label=SHORT[k]); axs[j].fill_between(it, m - s, m + s, color=c, alpha=.15, lw=0)
    axs[0].set_title("(a) Archive hypervolume"); axs[1].set_title("(b) Best minority recall (CV)")
    for a in axs: a.set_xlabel("MOPSO iteration")
    axs[0].set_ylabel("Hypervolume"); axs[1].set_ylabel("CV minority recall")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1), pad=.5, w_pad=1); fig.savefig(f"{FIG}/fig3_convergence.png"); plt.close(fig)


def fig_tradeoff():
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    meth = [("KNN balanced class-weight", "s"), ("SMOTE + KNN", "^"), ("KNN + threshold (knee)", "v"), ("Random Forest (balanced)", "D"), (HGB, "h"), (TUN, "X"), (MAXF1, "P"), (KNEE, "*")]
    dcol = [PAL["b"], PAL["g"], PAL["o"], PAL["p"]]
    ax.axhline(0, color="k", lw=.5); ax.axvline(0, color="k", lw=.5)
    for (k, lab), c in zip(DS, dcol):
        base = D[k][D[k].model == "KNN (k via CV)"][["macro_f1", "min_recall"]].mean()
        for m, mk in meth:
            v = D[k][D[k].model == m][["macro_f1", "min_recall"]].mean() - base
            ax.scatter(v["macro_f1"], v["min_recall"], marker=mk, s=70 if mk == "*" else 30, color=c, ec="k", lw=.35, zorder=3)
    h = [Line2D([], [], marker=mk, ls="", color="gray", mec="k", mew=.35, ms=8 if mk == "*" else 5, label=BN[m]) for m, mk in meth]
    h += [Line2D([], [], marker="o", ls="", color=c, mec="k", mew=.35, ms=5, label=SHORT[k]) for (k, _), c in zip(DS, dcol)]
    ax.legend(handles=h, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7.5)
    ax.set_xlabel("Change in macro-F1 relative to plain KNN"); ax.set_ylabel("Change in minority recall relative to plain KNN")
    fig.tight_layout(pad=.5); fig.savefig(f"{FIG}/fig4_tradeoff.png"); plt.close(fig)


def fig_weights():
    rows = []
    for k, lab in DS:
        res = R[k]["results"]; nm = R[k]["names"]; c = np.array(R[k]["counts"]); maj = int(c.argmax())
        inv = c.sum() / (len(c) * c); inv = inv / inv[maj]; CW = np.array([r["front"]["cw"][r["picks"][KNEE]] for r in res])
        short = {"fetal": "Fetal", "thyroid": "Thyroid", "mammo": "Mammo.", "credit": "Credit"}[k]; abbr = {"Pathological": "Pathol.", "Microcalcification": "Microcalc."}
        for i in range(len(nm)):
            if i != maj:
                L = np.log10(CW[:, i]); g = 10 ** L.mean(); s = 10 ** L.std(); rows.append((f"{short}\n{abbr.get(nm[i], nm[i])}", g, g / s, g * s, inv[i]))
    fig, ax = plt.subplots(figsize=(W, 2.9)); x = np.arange(len(rows)); w = .38
    ax.bar(x - w / 2, [r[4] for r in rows], w, color=PAL["s"], label="Inverse-frequency heuristic", ec="k", lw=.3)
    ax.bar(x + w / 2, [r[1] for r in rows], w, yerr=[[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]], color=PAL["o"],
           label="MOPSO-KNN knee (geometric mean, ×/÷ geometric SD)", ec="k", lw=.3, error_kw=dict(lw=.6, capsize=1.5))
    ax.set_yscale("log"); ax.set_ylabel("Class weight (majority = 1)"); ax.set_yticks([2, 5, 10, 20, 50]); ax.set_yticklabels(["2", "5", "10", "20", "50"])
    ax.minorticks_off(); ax.set_ylim(1.5, 90); ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=8); ax.legend(loc="upper left")
    fig.tight_layout(pad=.5); fig.savefig(f"{FIG}/fig5_weights.png"); plt.close(fig)


if __name__ == "__main__":
    fig_framework(); fig_pareto(); fig_convergence(); fig_tradeoff(); fig_weights(); print("ok", sorted(os.listdir(FIG)))
