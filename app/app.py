"""app.py - Streamlit framework: MOPSO untuk Class-Weighted KNN pada data tidak seimbang.

Jalankan:  streamlit run app.py
Alur: 1 Data -> 2 EDA -> 3 Pra-pemrosesan -> 4 Konfigurasi & eksekusi -> 5 Optimasi MOPSO
      -> 6 Perbandingan -> 7 Interpretasi -> 8 Ekspor paket publikasi
"""
from __future__ import annotations

import io
import json
import os
import platform
import time
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

import core
import viz
from core import METRIC_LABELS

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "..", "data", "fetal_health.csv")   # unduh sendiri, lihat data/README.md
FETAL_NAMES = {"1": "Normal", "2": "Suspect", "3": "Pathological"}

PRESETS = {
    "Cepat (uji coba)": dict(n_particles=15, n_iter=15, seeds=3),
    "Standar": dict(n_particles=30, n_iter=40, seeds=5),
    "Publikasi": dict(n_particles=40, n_iter=60, seeds=10),
}

st.set_page_config(page_title="MOPSO-KNN Framework", page_icon="📈", layout="wide")
FIGS: dict = {}


def show(name, fig, caption=None):
    """Tampilkan figur dan daftarkan agar masuk paket ekspor."""
    FIGS[name] = fig
    st.pyplot(fig, use_container_width=False)
    if caption:
        st.caption(caption)


@st.cache_data(show_spinner=False)
def load_table(raw: bytes, fname: str):
    if fname.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    return pd.read_csv(io.BytesIO(raw), sep=None, engine="python")


@st.cache_data(show_spinner=False)
def synth(n, d, inf, C, ir, seed):
    # pangsa kelas: geometrik dengan rasio ketidakseimbangan ir (mayoritas : minoritas terkecil)
    w = np.array([ir ** (-i / max(C - 1, 1)) for i in range(C)])
    w = w / w.sum()
    X, y = make_classification(n, d, n_informative=inf, n_redundant=max(0, min(2, d - inf)),
                               n_classes=C, n_clusters_per_class=1, weights=w.tolist(),
                               flip_y=0.02, class_sep=1.0, random_state=seed)
    df = pd.DataFrame(X, columns=[f"f{i + 1}" for i in range(d)])
    df["target"] = y
    return df


@st.cache_data(show_spinner=False)
def prepare(df, target, features, drop_dup, impute, onehot, max_card):
    return core.build_dataset(df, target, list(features), drop_dup, impute, onehot, max_card)


@st.cache_data(show_spinner=False)
def eval_time(_X, _y, key, C, minority, folds_n):
    from sklearn.model_selection import StratifiedKFold
    Xs = (_X - _X.mean(0)) / (_X.std(0) + 1e-9)
    folds = list(StratifiedKFold(folds_n, shuffle=True, random_state=0).split(Xs, _y))
    sp = core.Space(C, int(np.bincount(_y).argmax()), Xs.shape[1],
                    dict(opt_feature_weights=True, k_max=30, lw_range=(-1, 1.5)))
    t = time.time()
    core.cv_objectives(sp, sp.baseline(), folds, Xs, _y, ["macro_f1", "min_recall"], list(minority))
    return time.time() - t


# =============================================================================== header
st.title("MOPSO untuk Class-Weighted KNN pada Dataset Tidak Seimbang")
st.caption("Framework dinamis: unggah dataset tabular apa pun, pilih target, jalankan optimasi multi-objektif, "
           "dan ekspor figur/tabel/teks siap-naskah untuk publikasi.")
with st.expander("Ringkasan metode (untuk bagian *Methods* naskah)"):
    st.markdown("**Class-weighted KNN.** Untuk sampel uji $x$ dengan tetangga terdekat $\\mathcal{N}_k(x)$:")
    st.latex(r"\hat y(x)=\arg\max_{c}\; w_c\sum_{i\in\mathcal N_k(x),\,y_i=c}\frac{1}{d_f(x,x_i)+\varepsilon},\qquad "
             r"d_f(x,x_i)=\sqrt{\textstyle\sum_j f_j^{2}(x_j-x_{ij})^{2}}")
    st.markdown("**Optimasi.** Vektor keputusan $\\theta=(w_c,\\,k,\\,f_j)$ dioptimasi oleh MOPSO (arsip Pareto "
                "dibatasi *crowding distance*, pemilihan pemimpin proporsional terhadap *crowding distance*, mutasi "
                "acak 15%). Dua objektif dimaksimalkan bersamaan melalui *stratified k-fold CV* pada data latih:")
    st.latex(r"\max_{\theta}\;\big(F_1(\theta),F_2(\theta)\big)")
    st.markdown("Solusi *knee* = anggota arsip terdekat ke titik ideal (objektif dinormalisasi). Data uji "
                "*hold-out* tidak pernah dipakai selama optimasi; skala fitur di-*fit* hanya pada data latih.")

tabs = st.tabs(["1 · Data", "2 · EDA", "3 · Pra-pemrosesan", "4 · Konfigurasi & Eksekusi",
                "5 · Optimasi MOPSO", "6 · Perbandingan", "7 · Interpretasi", "8 · Ekspor"])
t1, t2, t3, t4, t5, t6, t7, t8 = tabs

# =============================================================================== 1. DATA
ready = False
with t1:
    st.subheader("Sumber data")
    src = st.radio("Pilih sumber", ["Unggah berkas (CSV/XLSX)", "Contoh: Fetal Health (CTG)", "Data sintetis tak seimbang"],
                   horizontal=True)
    df, dname = None, ""
    if src.startswith("Unggah"):
        up = st.file_uploader("Berkas dataset", type=["csv", "tsv", "txt", "xlsx", "xls"])
        if up is not None:
            try:
                df, dname = load_table(up.getvalue(), up.name), up.name
            except Exception as e:
                st.error(f"Gagal membaca berkas: {e}")
    elif src.startswith("Contoh"):
        if not os.path.exists(SAMPLE):
            st.warning("data/fetal_health.csv belum ada. Unduh dari Kaggle (andrewmvd/fetal-health-classification) dan letakkan di folder data/ (lihat data/README.md).")
        else:
            df, dname = pd.read_csv(SAMPLE), "fetal_health.csv"
        st.caption("Fetal Health Classification (Ayres-de-Campos et al., UCI Cardiotocography; Kaggle: andrewmvd).")
    else:
        c = st.columns(5)
        n = c[0].number_input("Jumlah sampel", 300, 50000, 2000, 100)
        d_ = c[1].number_input("Jumlah fitur", 4, 100, 15)
        C_ = c[2].number_input("Jumlah kelas", 2, 6, 3)
        ir = c[3].number_input("Imbalance ratio", 2.0, 200.0, 15.0, 1.0)
        rs = c[4].number_input("Random state", 0, 9999, 1)
        df, dname = synth(int(n), int(d_), max(2, int(d_) // 2), int(C_), float(ir), int(rs)), "synthetic"

    if df is not None:
        st.success(f"{dname}: {df.shape[0]} baris × {df.shape[1]} kolom")
        st.dataframe(df.head(20), use_container_width=True)
        guess = next((c for c in ["fetal_health", "target", "class", "label", "y"] if c in df.columns), df.columns[-1])
        target = st.selectbox("Kolom target (kelas)", df.columns, index=list(df.columns).index(guess))
        nun = df[target].nunique()
        if pd.api.types.is_float_dtype(df[target]) and nun > 20:
            st.warning(f"Target tampak kontinu ({nun} nilai unik); framework ini untuk klasifikasi.")
        elif nun < 2:
            st.error("Target hanya memiliki satu kelas.")
        elif nun > 12:
            st.warning(f"Target memiliki {nun} kelas; pastikan ini memang klasifikasi.")
        cand = [c for c in df.columns if c != target]
        ids = [c for c in cand if df[c].nunique() == len(df) and not pd.api.types.is_float_dtype(df[c])]
        default_feats = [c for c in cand if c not in ids]
        if ids:
            st.info(f"Kolom bertipe ID dikeluarkan dari fitur default: {', '.join(ids)}")
        features = st.multiselect("Kolom fitur", cand, default=default_feats)
        ready = nun >= 2 and len(features) >= 1

# =============================================================================== 3. PRA-PEMROSESAN (widget)
X = y = names = None
minority = []
with t3:
    if not ready:
        st.info("Lengkapi tahap 1 terlebih dahulu.")
    else:
        st.subheader("Pembersihan & pembagian data")
        c = st.columns(5)
        drop_dup = c[0].checkbox("Hapus duplikat", True)
        impute = c[1].selectbox("Imputasi NaN", ["median", "mean", "zero", "drop"])
        onehot = c[2].checkbox("One-hot kolom kategorik", True)
        max_card = c[3].number_input("Maks. kardinalitas kategori", 2, 100, 20)
        scaler = c[4].selectbox("Penskalaan fitur", ["standard", "minmax", "robust", "none"])
        test_size = st.slider("Proporsi data uji (stratified hold-out)", 0.10, 0.40, 0.20, 0.05)
        try:
            Xdf, y, labels, rep = prepare(df, target, tuple(features), drop_dup, impute, onehot, int(max_card))
        except Exception as e:
            st.error(f"Gagal menyiapkan data: {e}")
            ready = False
    if ready:
        counts_full = np.bincount(y, minlength=len(labels))
        if counts_full.min() < 4:
            st.error("Ada kelas dengan < 4 sampel; tidak cukup untuk split + CV berstrata. "
                     "Gabungkan/hapus kelas tersebut pada data sumber.")
            ready = False

if ready:
    with t3:
        m = st.columns(5)
        m[0].metric("Baris awal", rep["n_raw"])
        m[1].metric("Duplikat dibuang", rep["n_duplicates"])
        m[2].metric("Sel NaN", rep["n_missing_cells"])
        m[3].metric("Baris akhir", rep["n_final"])
        m[4].metric("Fitur akhir", Xdf.shape[1])
        if rep["dropped_cols"]:
            st.warning(f"Kolom dibuang (konstan / kardinalitas tinggi): {', '.join(map(str, rep['dropped_cols']))}")
        st.markdown("**Nama kelas (dapat diubah) dan penentuan kelas minoritas**")
        default_names = [FETAL_NAMES.get(l, l) if target == "fetal_health" else l for l in labels]
        ed = st.data_editor(pd.DataFrame({"label": labels, "name": default_names, "n": counts_full}),
                            disabled=["label", "n"], hide_index=True, key=f"names_{dname}_{target}_{len(labels)}")
        names = [str(s) if str(s).strip() else l for s, l in zip(ed["name"], labels)]
        if len(set(names)) < len(names):
            names = [f"{n_}_{i}" for i, n_ in enumerate(names)]
        auto = core.auto_minority(counts_full)
        mn_names = st.multiselect("Kelas minoritas (dipakai oleh objektif/metrik 'minority')", names,
                                  default=[names[i] for i in auto],
                                  help="Default: kelas dengan pangsa < 1/C.")
        minority = [names.index(n_) for n_ in mn_names] or auto
        X = Xdf.values

with t2:
    if not ready:
        st.info("Lengkapi tahap 1 dan 3 terlebih dahulu.")
    else:
        st.subheader("Eksplorasi data (setelah pembersihan)")
        c1, c2 = st.columns(2)
        with c1:
            show("eda_class_distribution", viz.fig_class_distribution(counts_full.tolist(), names, minority),
                 "Fig. Class distribution of the dataset.")
        with c2:
            tab = pd.DataFrame({"Class": names, "n": counts_full, "Share (%)": (counts_full / counts_full.sum() * 100).round(2),
                                "IR vs majority": (counts_full.max() / counts_full).round(2),
                                "Minority": [i in minority for i in range(len(names))]})
            st.dataframe(tab, hide_index=True, use_container_width=True)
            st.caption("IR = imbalance ratio terhadap kelas mayoritas.")
        c1, c2 = st.columns(2)
        with c1:
            show("eda_missing", viz.fig_missing(df[features]), "Fig. Missing values in the raw selected features.")
        with c2:
            st.markdown("**Statistik deskriptif fitur**")
            st.dataframe(Xdf.describe().T.round(3), use_container_width=True, height=300)
        show("eda_correlation", viz.fig_corr(Xdf), "Fig. Pearson correlation among features.")
        feat = st.selectbox("Fitur untuk dilihat per kelas", list(Xdf.columns))
        show("eda_feature_by_class", viz.fig_feature_by_class(Xdf, y, names, feat),
             f"Fig. Distribution of '{feat}' by class.")

with t3:
    if ready:
        seed0 = 0
        _, _, ytr0, yte0 = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed0)
        c1, c2 = st.columns(2)
        with c1:
            show("prep_split", viz.fig_split(np.bincount(ytr0, minlength=len(names)).tolist(),
                                             np.bincount(yte0, minlength=len(names)).tolist(), names),
                 "Fig. Train/test class counts (illustrated for seed 0).")
        with c2:
            if scaler != "none":
                f2 = st.selectbox("Fitur untuk ilustrasi penskalaan", list(Xdf.columns), key="scalefeat")
                xtr, _, _, _ = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed0)
                j = list(Xdf.columns).index(f2)
                sc_ = core.make_scaler(scaler)().fit(xtr)
                show("prep_scaling", viz.fig_scaling(xtr[:, j], sc_.transform(xtr)[:, j], f2, scaler),
                     "Fig. Effect of feature scaling (fitted on training data only).")

# =============================================================================== 4. KONFIGURASI & EKSEKUSI
with t4:
    if not ready:
        st.info("Lengkapi tahap sebelumnya.")
    else:
        st.subheader("Konfigurasi eksperimen")
        preset = st.selectbox("Preset anggaran komputasi", list(PRESETS), index=1)
        P = PRESETS[preset]
        c = st.columns(4)
        n_particles = c[0].number_input("Jumlah partikel", 6, 200, P["n_particles"], key=f"np{preset}")
        n_iter = c[1].number_input("Jumlah iterasi", 3, 500, P["n_iter"], key=f"ni{preset}")
        n_seeds = c[2].number_input("Jumlah seed (ulangan split)", 2, 50, P["seeds"], key=f"ns{preset}")
        base_seed = c[3].number_input("Seed awal", 0, 10000, 0)
        c = st.columns(4)
        cv_folds = c[0].number_input("Fold CV (objektif)", 2, 10, 5)
        k_max = c[1].number_input("k maksimum", 3, 100, 30)
        lw = c[2].slider("Rentang log10 bobot kelas", -2.0, 3.0, (-1.0, 1.5), 0.25)
        opt_fw = c[3].checkbox("Optimasi bobot fitur", True)
        c = st.columns(3)
        o1 = c[0].selectbox("Objektif 1 (maksimasi)", core.OBJECTIVE_CHOICES, index=0, format_func=METRIC_LABELS.get)
        o2 = c[1].selectbox("Objektif 2 (maksimasi)", core.OBJECTIVE_CHOICES, index=3, format_func=METRIC_LABELS.get)
        n_jobs = c[2].number_input("Proses paralel (seed)", 1, max(1, os.cpu_count() or 1), 1,
                                   help="Progres per-iterasi hanya tampil bila = 1.")
        baselines = st.multiselect("Baseline pembanding", core.BASELINES_ALL, default=core.BASELINES_ALL)
        if o1 == o2:
            st.error("Pilih dua objektif yang berbeda.")
        else:
            te = eval_time(X, y, f"{dname}{target}{X.shape}", len(names), tuple(minority), int(cv_folds))
            evals = int(n_particles) * (int(n_iter) + 1) * int(n_seeds)
            st.caption(f"Perkiraan: {evals:,} evaluasi objektif ≈ {te * evals / int(n_jobs) / 60:.1f} menit "
                       f"(+ baseline). Dimensi partikel = {len(names) - 1 + 1 + (X.shape[1] if opt_fw else 0)}.")
            if st.button("▶ Jalankan eksperimen", type="primary"):
                cfg = dict(n_classes=len(names), minority=list(minority), objectives=[o1, o2], test_size=float(test_size),
                           scaler=scaler, cv_folds=int(cv_folds), n_particles=int(n_particles), n_iter=int(n_iter),
                           opt_feature_weights=bool(opt_fw), k_max=int(k_max), lw_range=tuple(lw),
                           baselines=list(baselines), archive_cap=40)
                seeds = [int(base_seed) + i for i in range(int(n_seeds))]
                bar, msg = st.progress(0.0), st.empty()

                def progress(done, total, text):
                    bar.progress(min(done / total, 1.0))
                    msg.write(text)
                t0 = time.time()
                res = core.run_experiment(X, y, cfg, seeds, int(n_jobs), progress)
                st.session_state["run"] = dict(
                    results=res, cfg=cfg, seeds=seeds, names=names, feature_names=list(Xdf.columns),
                    counts=counts_full.tolist(), dataset=dname, target=target, report=rep, preset=preset,
                    elapsed=time.time() - t0, when=datetime.now().isoformat(timespec="seconds"),
                    prep=dict(drop_duplicates=drop_dup, impute=impute, onehot=onehot, scaler=scaler))
                st.success(f"Selesai dalam {(time.time() - t0) / 60:.1f} menit. Lanjut ke tab 5–8.")

run = st.session_state.get("run")
RUN_OK = bool(run) and ready and run["dataset"] == dname and run["target"] == target


def need_run(tab):
    with tab:
        st.info("Jalankan eksperimen pada tab 4 (atau hasil sebelumnya berasal dari dataset/target lain).")


# =============================================================================== 5. OPTIMASI
if not RUN_OK:
    for t in (t5, t6, t7, t8):
        need_run(t)
else:
    results, cfg, names, fnames = run["results"], run["cfg"], run["names"], run["feature_names"]
    obj = cfg["objectives"]
    dfr = core.results_frame(results, names)
    models = list(results[0]["models"])
    with t5:
        st.subheader("Perilaku optimasi")
        st.caption(f"Dijalankan {run['when']} · preset '{run['preset']}' · {len(run['seeds'])} seed · "
                   f"{run['elapsed'] / 60:.1f} menit · objektif: {METRIC_LABELS[obj[0]]} & {METRIC_LABELS[obj[1]]}")
        show("opt_convergence", viz.fig_convergence(results, obj),
             "Fig. Convergence of MOPSO: hypervolume (reference point (0,0)) and best value of each objective.")
        sd = st.selectbox("Seed yang diperiksa", run["seeds"])
        rs_ = next(r for r in results if r["seed"] == sd)
        c1, c2 = st.columns(2)
        with c1:
            show(f"opt_pareto_seed{sd}", viz.fig_pareto(rs_, obj, rs_["base_cv"]),
                 "Fig. Pareto archive in the (cross-validated) objective space.")
        with c2:
            show(f"opt_pareto_generalisation_seed{sd}", viz.fig_pareto_gen(rs_, obj),
                 "Fig. Each Pareto solution: training-CV vs. hold-out test objective values.")
        fr = rs_["front"]
        arch = pd.DataFrame({f"{METRIC_LABELS[obj[0]]} (CV)": np.array(fr["cv"])[:, 0], f"{METRIC_LABELS[obj[1]]} (CV)": np.array(fr["cv"])[:, 1],
                             f"{METRIC_LABELS[obj[0]]} (test)": np.array(fr["test"])[:, 0], f"{METRIC_LABELS[obj[1]]} (test)": np.array(fr["test"])[:, 1],
                             "k": fr["k"]})
        for j, n_ in enumerate(names):
            arch[f"w[{n_}]"] = [cw[j] for cw in fr["cw"]]
        inv = {i: nm for nm, i in rs_["picks"].items()}
        arch.insert(0, "pick", [inv.get(i, "") for i in range(len(arch))])
        st.dataframe(arch.sort_values(arch.columns[1]).round(4), hide_index=True, use_container_width=True)

    # ============================================================================ 6. PERBANDINGAN
    with t6:
        st.subheader("Perbandingan kinerja pada data uji (hold-out)")
        all_m = list(METRIC_LABELS)
        sel_m = st.multiselect("Metrik pada tabel", all_m, default=all_m, format_func=METRIC_LABELS.get)
        order = st.multiselect("Model ditampilkan", models, default=models)
        if not order or not sel_m:
            st.warning("Pilih minimal satu model dan satu metrik.")
        else:
            summ = core.summary_table(dfr, sel_m, order)
            st.markdown("**Tabel 1.** Mean ± SD pada seluruh seed.")
            st.dataframe(summ, use_container_width=True)
            pc = [f"recall[{n_}]" for n_ in names]
            summ_pc = core.summary_table(dfr, pc, order)
            st.markdown("**Tabel 2.** Recall per kelas.")
            st.dataframe(summ_pc, use_container_width=True)
            bm = st.multiselect("Metrik pada grafik batang", sel_m, default=[m for m in ["macro_f1", "min_recall", "gmean"] if m in sel_m] or sel_m[:2],
                                format_func=METRIC_LABELS.get)
            c1, c2 = st.columns(2)
            with c1:
                if bm:
                    show("cmp_metric_bars", viz.fig_metric_bars(dfr, bm, order), "Fig. Hold-out performance (mean ± SD over seeds).")
            with c2:
                bx = st.selectbox("Metrik untuk boxplot", sel_m, index=0, format_func=METRIC_LABELS.get)
                show("cmp_boxplot", viz.fig_boxplot(dfr, bx, order), "Fig. Variability across random splits.")
            show("cmp_perclass_recall", viz.fig_perclass(dfr, names, order, "recall"), "Fig. Per-class recall.")
            show("cmp_perclass_f1", viz.fig_perclass(dfr, names, order, "f1"), "Fig. Per-class F1-score.")

            st.markdown("#### Uji signifikansi (Wilcoxon signed-rank, berpasangan antar-seed)")
            mop = [m for m in models if m.startswith("MOPSO")]
            c = st.columns(3)
            prop = c[0].selectbox("Model yang diuji (proposed)", mop, index=0)
            wm = c[1].selectbox("Metrik", sel_m, index=0, key="wm", format_func=METRIC_LABELS.get)
            comp = c[2].multiselect("Dibandingkan dengan", [m for m in models if m != prop],
                                    default=[m for m in models if not m.startswith("MOPSO") or "no feature" in m])
            wt = core.wilcoxon_table(dfr, prop, wm, comp)
            if len(wt):
                st.dataframe(wt.style.format({c_: "{:.4f}" for c_ in wt.columns if c_ not in ("Baseline", "Wins/Ties/Losses")}),
                             hide_index=True, use_container_width=True)
            st.caption(f"n = {len(run['seeds'])} seed. Perhatian: split berulang berbagi data yang sama sehingga p-value "
                       "cenderung optimistis; dengan n=5 p-value minimum dua-sisi = 0,0625. Gunakan ≥10 seed untuk klaim signifikansi.")

            cm_model = st.selectbox("Matriks konfusi (akumulasi seluruh seed)", order)
            cm = sum(np.array(r["models"][cm_model]["cm"]) for r in results if cm_model in r["models"])
            show("cmp_confusion", viz.fig_confusion(cm, names, cm_model), "Fig. Row-normalised confusion matrix pooled over seeds.")

    # ============================================================================ 7. INTERPRETASI
    with t7:
        st.subheader("Interpretasi solusi knee")
        knee = "MOPSO-KNN (knee)"
        cw_all = [r["front"]["cw"][r["picks"][knee]] for r in results]
        ks = [r["front"]["k"][r["picks"][knee]] for r in results]
        c1, c2 = st.columns(2)
        with c1:
            show("int_class_weights", viz.fig_class_weights(cw_all, names, np.array(run["counts"])),
                 "Fig. Learned class weights across seeds vs. the inverse-frequency heuristic.")
        with c2:
            show("int_k", viz.fig_k_hist(ks, cfg["k_max"]), "Fig. Selected neighbourhood size k.")
        if cfg["opt_feature_weights"]:
            W = np.array([r["front"]["fw"][r["picks"][knee]] for r in results])
            show("int_feature_weights", viz.fig_feature_weights(W, fnames), "Fig. Learned feature weights.")
            from scipy.stats import spearmanr
            if len(W) > 1:
                rho = [spearmanr(W[i], W[j]).correlation for i in range(len(W)) for j in range(i + 1, len(W))]
                st.caption(f"Stabilitas peringkat bobot fitur antar-seed: Spearman ρ rata-rata = {np.nanmean(rho):.2f}.")
            st.dataframe(pd.DataFrame({"feature": fnames, "mean weight": W.mean(0), "SD": W.std(0)}).sort_values("mean weight", ascending=False).round(3),
                         hide_index=True, use_container_width=True, height=300)
            abl = "MOPSO-KNN (knee, no feature weights)"
            if abl in models:
                st.markdown("**Ablasi bobot fitur (solusi knee)**")
                st.dataframe(core.summary_table(dfr, ["macro_f1", "bal_acc", "gmean", "min_recall"], [knee, abl]), use_container_width=True)
        st.dataframe(pd.DataFrame({"class": names, "mean learned weight": np.mean(cw_all, 0), "SD": np.std(cw_all, 0),
                                   "inverse-frequency": (np.array(run["counts"]).sum() / (len(names) * np.array(run["counts"]))) /
                                   (np.array(run["counts"]).sum() / (len(names) * np.array(run["counts"])))[int(np.argmax(run["counts"]))]}).round(3),
                     hide_index=True, use_container_width=True)

    # ============================================================================ 8. EKSPOR
    with t8:
        st.subheader("Paket publikasi")
        base = [m for m in models if not m.startswith("MOPSO")]
        main_metrics = ["macro_f1", "bal_acc", "gmean", "min_recall", "min_f1", "mcc"]
        summ_all = core.summary_table(dfr, main_metrics, models)
        knee = "MOPSO-KNN (knee)"
        best_base = max(base, key=lambda b: dfr[dfr.model == b]["min_recall"].mean()) if base else None

        def mean_of(mod, met):
            return dfr[dfr.model == mod][met].mean()
        txt = [f"## Draft Methods & Results (edit sebelum dipakai)\n",
               f"**Dataset.** {run['dataset']} ({run['report']['n_raw']} records; {run['report']['n_final']} after removing "
               f"{run['report']['n_duplicates']} duplicates; {len(fnames)} features; {len(names)} classes: "
               + ", ".join(f"{n_} n={c} ({c / sum(run['counts']):.1%})" for n_, c in zip(names, run['counts'])) + f"). "
               f"Imbalance ratio = {max(run['counts']) / min(run['counts']):.1f}:1.\n",
               f"**Protocol.** Each of {len(run['seeds'])} runs (seeds {run['seeds'][0]}-{run['seeds'][-1]}) used a stratified "
               f"{int((1 - cfg['test_size']) * 100)}/{int(cfg['test_size'] * 100)} train/test split; {cfg['scaler']} scaling was fitted on the training "
               f"part only. MOPSO ({cfg['n_particles']} particles, {cfg['n_iter']} iterations, archive ≤ {cfg['archive_cap']}) searched class weights "
               f"(log10 range {cfg['lw_range'][0]} to {cfg['lw_range'][1]}), k ∈ [1, {cfg['k_max']}]"
               + (", and feature weights ∈ [0, 1]" if cfg["opt_feature_weights"] else "")
               + f", maximising {METRIC_LABELS[obj[0]]} and {METRIC_LABELS[obj[1]]} by {cfg['cv_folds']}-fold stratified CV on the training data. "
               f"The knee point of the final Pareto archive was evaluated once on the held-out test set.\n",
               f"**Baselines.** " + ", ".join(base) + ". For k-based baselines, k was selected by CV macro-F1 on the training data.\n"]
        if best_base:
            txt.append(f"**Result summary (numbers only; interpret with care).** Mean over seeds: knee solution macro-F1 = {mean_of(knee, 'macro_f1'):.3f}, "
                       f"minority recall = {mean_of(knee, 'min_recall'):.3f}; strongest baseline by minority recall ({best_base}) macro-F1 = "
                       f"{mean_of(best_base, 'macro_f1'):.3f}, minority recall = {mean_of(best_base, 'min_recall'):.3f}. "
                       f"Statistical tests are provided in the Wilcoxon table; with {len(run['seeds'])} repeated splits, p-values are indicative only.\n")
        draft = "\n".join(txt)
        st.text_area("Draf teks otomatis (Methods/Results)", draft, height=260)
        latex = summ_all.rename(columns=lambda c_: c_).to_latex(caption="Hold-out test performance (mean $\\pm$ SD over seeds).",
                                                                 label="tab:results", escape=True).replace("±", "$\\pm$")
        st.code(latex, language="latex")

        if st.button("📦 Susun paket (ZIP: figur 300 dpi, tabel CSV, LaTeX, konfigurasi, draf)"):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for nme, f in FIGS.items():
                    b = io.BytesIO()
                    f.savefig(b, format="png", dpi=300)
                    z.writestr(f"figures/{nme}.png", b.getvalue())
                    b = io.BytesIO()
                    f.savefig(b, format="pdf")
                    z.writestr(f"figures/{nme}.pdf", b.getvalue())
                z.writestr("tables/summary_mean_sd.csv", summ_all.to_csv())
                z.writestr("tables/summary_all_metrics.csv", core.summary_table(dfr, list(METRIC_LABELS), models).to_csv())
                z.writestr("tables/per_seed_results.csv", dfr.to_csv(index=False))
                z.writestr("tables/summary.tex", latex)
                for r in results:
                    fr = r["front"]
                    a = pd.DataFrame({"obj1_cv": np.array(fr["cv"])[:, 0], "obj2_cv": np.array(fr["cv"])[:, 1],
                                      "obj1_test": np.array(fr["test"])[:, 0], "obj2_test": np.array(fr["test"])[:, 1], "k": fr["k"]})
                    for j, n_ in enumerate(names):
                        a[f"w_{n_}"] = [cw[j] for cw in fr["cw"]]
                    if cfg["opt_feature_weights"]:
                        for j, f_ in enumerate(fnames):
                            a[f"fw_{f_}"] = [w[j] for w in fr["fw"]]
                    z.writestr(f"pareto/pareto_seed{r['seed']}.csv", a.to_csv(index=False))
                meta = dict(config=cfg, seeds=run["seeds"], classes=names, class_counts=run["counts"], features=fnames,
                            dataset=run["dataset"], target=run["target"], preprocessing=run["prep"], report=run["report"],
                            when=run["when"], elapsed_sec=run["elapsed"],
                            env=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__))
                import sklearn
                meta["env"]["scikit-learn"] = sklearn.__version__
                z.writestr("config.json", json.dumps(meta, indent=2, default=str))
                z.writestr("results_raw.json", json.dumps(results, default=str))
                z.writestr("draft_methods_results.md", draft)
            st.session_state["zip"] = buf.getvalue()
        if "zip" in st.session_state:
            st.download_button("⬇ Unduh paket publikasi (.zip)", st.session_state["zip"], "mopso_knn_publication_package.zip", "application/zip")
        st.caption("Rekomendasi pelaporan untuk jurnal: laporkan seluruh konfigurasi (config.json), jumlah seed, dan "
                   "uji statistik; gunakan preset 'Publikasi' (≥10 seed) dan nyatakan batasan (satu dataset, hold-out berulang).")
