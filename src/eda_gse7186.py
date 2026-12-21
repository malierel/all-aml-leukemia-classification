"""EDA 10. adım (B4): üçüncü veri seti GSE7186 (Andersson ve ark. 2007, cDNA, 121 çocuk lösemisi).

Golub ve MILE için yaptığımız EDA adımlarının aynısını bu veri setinde tekrarlıyoruz:
1. Yükleme/doğrulama ve sınıf dağılımı (98 ALL, 23 AML; 6 sağlıklı kemik iliği atıldı).
2. Veri kalitesi: eksik değerler (cDNA'da Golub'dan farklı olarak var), değer aralığı.
3. Dağılım: değerler log oranı olduğu için kırpma + log2 gerekmiyor; örnekler arası ölçek farkı var mı?
4. PCA: etiket vermeden ALL/AML ayrılıyor mu?
5. Ayırt edici genler: Welch t + BH-FDR.
6. Prob → gen sembolü eşlemesi; Golub ve MILE ile ortak gen sayısı.
7. Golub eğitim setinde ayırt edici bulunan genler bu veri setinde de aynı yönde farklı mı?

Bu bir EDA: ayırt edici gen sayıları betimleme için. Modeller genleri her dış katın eğitim kısmından kendisi seçiyor.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, ttest_ind
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from statsmodels.stats.multitest import multipletests

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import CLASS_COLORS, FIG_WIDTH, GSE7186_DIR, PROCESSED, SEED
from src.eda_compare import load_common
from src.load_gse7186 import load_gse7186
from src.plotting import save_fig_tr_en as save_fig  # TR + EN (_en) sürümü birlikte kaydediliyor

ANNOT = GSE7186_DIR / "GPL4861.annot.gz"
FDR = 0.05
CACHE = PROCESSED / "gse7186_genes.pkl"


def probe_symbols():
    """GPL4861 anotasyonundan prob → gen sembolü. Golub/MILE'daki kuralların aynısı: sembolü boş olan ve
    birden fazla gene eşlenen ("A///B") problar atılıyor."""
    # Dosyanın başında "^", "!" ve "#" ile başlayan açıklama satırları var; tablo
    # "!platform_table_begin" satırından sonra başlıyor, o yüzden önce o satırın yerini buluyoruz
    import gzip
    with gzip.open(ANNOT, "rt", encoding="utf-8") as f:
        start = next(i for i, line in enumerate(f) if line.startswith("!platform_table_begin"))
    a = pd.read_csv(ANNOT, sep="\t", skiprows=start + 1, dtype=str, usecols=["ID", "Gene symbol"])
    a = a[a.ID.str.fullmatch(r"\d+", na=False)]
    a = a.set_index(a.ID.astype(int))["Gene symbol"]
    stats = {"n_annot": len(a), "n_empty": int(a.isna().sum()), "n_multi": int(a.str.contains("///", na=False).sum())}
    a = a.dropna()
    return a[~a.str.contains("///")].str.strip(), stats


def collapse_mean(X, sym):
    """Aynı gene düşen probların ORTALAMASINI alıyoruz (Golub/MILE'da "en yüksek ortalamalı prob" seçmiştik).

    Neden farklı kural? cDNA değerleri gen bazında merkezlenmiş log oranlar: her probun ortalaması zaten ~0,
    "en yüksek ortalama" burada bir anlam taşımıyor. Bu dizide aynı klon çoğunlukla iki kez basılmış
    (ör. ID 1 ve 2 aynı ACTB klonu); kopya noktaların ortalaması ölçüm gürültüsünü azaltıyor.
    Ortalama her hastada kendi problarından ayrı ayrı alınıyor: etiket ya da başka hasta bilgisi kullanmıyor,
    yani sızıntı yaratmıyor. Eksik değerler ortalamaya katılmıyor (bir kopya eksikse öbürü kullanılıyor)."""
    probes = [p for p in X.columns if p in sym.index]
    G = X[probes].T.groupby(sym.loc[probes].values).mean().T  # NaN'lar pandas mean'de atlanıyor
    counts = sym.loc[probes].value_counts()
    return G, {"n_probes_used": len(probes), "n_genes": G.shape[1],
               "n_genes_multi_probe": int((counts > 1).sum()), "max_probes_per_gene": int(counts.max())}


def load_gene_matrix():
    """Model deneyleri için gen düzeyindeki GSE7186 matrisi (EDA çalışmamışsa burada üretiliyor)."""
    X, y, meta = load_gse7186()
    if CACHE.exists():
        G = pd.read_pickle(CACHE)
    else:
        G, _ = collapse_mean(X, probe_symbols()[0])
        G.to_pickle(CACHE)
    assert (G.index == X.index).all()
    return G, y, meta


def welch_nan(X, y):
    """Welch t (AML − ALL); eksik değerler o gende atlanıyor."""
    a, b = X[y == 0], X[y == 1]
    t, p = ttest_ind(b, a, equal_var=False, nan_policy="omit")
    t, p = np.nan_to_num(np.asarray(t, float)), np.nan_to_num(np.asarray(p, float), nan=1.0)
    return pd.DataFrame({"t": t, "p": p, "q": multipletests(p, method="fdr_bh")[1],
                         "diff": b.mean() - a.mean()}, index=X.columns)


def plot_eda(X, y, Z, pca, dg, dt, sig):
    """(a) değer dağılımı, (b) hasta başına eksik oranı, (c) PCA, (d) Golub–GSE7186 yön tutarlılığı."""
    fig, ax = plt.subplots(2, 2, figsize=(FIG_WIDTH, 3.2))
    lab = {0: "ALL", 1: "AML"}
    bins = np.linspace(-4, 4, 81)
    for c in (0, 1):
        v = X[y == c].to_numpy().ravel()
        ax[0, 0].hist(v[~np.isnan(v)], bins=bins, density=True, histtype="step", color=CLASS_COLORS[lab[c]],
                      label=lab[c], lw=0.9)
    ax[0, 0].set_xlabel("log oranı (hasta / referans)", fontsize=6); ax[0, 0].set_ylabel("Yoğunluk", fontsize=6)
    ax[0, 0].set_title("(a) Değer dağılımı", fontsize=6.5); ax[0, 0].legend(fontsize=5, frameon=False)
    miss = X.isna().mean(axis=1)
    data = [miss[y == c].values for c in (0, 1)]
    bp = ax[0, 1].boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                          medianprops={"color": "black", "lw": 0.8}, flierprops={"markersize": 2})
    for patch, c in zip(bp["boxes"], (0, 1)):
        patch.set_facecolor(CLASS_COLORS[lab[c]]); patch.set_alpha(0.5)
    ax[0, 1].set_xticks([1, 2]); ax[0, 1].set_xticklabels(["ALL", "AML"])
    ax[0, 1].set_ylabel("Eksik oranı", fontsize=6); ax[0, 1].set_title("(b) Hasta başına eksik", fontsize=6.5)
    for c in (0, 1):
        ax[1, 0].scatter(Z[y == c, 0], Z[y == c, 1], s=5, color=CLASS_COLORS[lab[c]], label=lab[c], lw=0)
    ev = 100 * pca.explained_variance_ratio_
    ax[1, 0].set_xlabel(f"PC1 (%{ev[0]:.1f})".replace(".", ","), fontsize=6)
    ax[1, 0].set_ylabel(f"PC2 (%{ev[1]:.1f})".replace(".", ","), fontsize=6)
    ax[1, 0].set_title("(c) PCA", fontsize=6.5)
    ax[1, 1].scatter(dg.t[~sig], dt.t[~sig], s=2, color="lightgray", lw=0)
    ax[1, 1].scatter(dg.t[sig], dt.t[sig], s=3, color="black", lw=0)
    ax[1, 1].axhline(0, color="gray", lw=0.5); ax[1, 1].axvline(0, color="gray", lw=0.5)
    ax[1, 1].set_xlabel("Golub eğitim t", fontsize=6); ax[1, 1].set_ylabel("GSE7186 t", fontsize=6)
    ax[1, 1].set_title("(d) Fark yönü (ortak genler)", fontsize=6.5)
    for a in ax.ravel():
        a.tick_params(labelsize=5.5)
    fig.tight_layout()
    return save_fig(fig, "fig08d_gse7186_eda")


def gse7186_eda() -> dict:
    X, y, meta = load_gse7186()
    out = {"n": len(X), "n_all": int((y == 0).sum()), "n_aml": int((y == 1).sum()),
           "n_ball": int((meta.diagnosis == "B-lineage ALL").sum()), "n_tall": int((meta.diagnosis == "T-cell ALL").sum()),
           "n_probes": X.shape[1], "n_mll": int((meta.karyotype == "11q23/MLL").sum()),
           "n_mll_aml": int(((meta.karyotype == "11q23/MLL") & (y == 1)).sum())}
    # Veri kalitesi
    miss_g, miss_s = X.isna().mean(), X.isna().mean(axis=1)
    out.update(missing=float(X.isna().to_numpy().mean()), genes_no_missing=int((miss_g == 0).sum()),
               genes_missing_gt20=int((miss_g > 0.2).sum()), gene_missing_max=float(miss_g.max()),
               sample_missing_min=float(miss_s.min()), sample_missing_med=float(miss_s.median()),
               sample_missing_max=float(miss_s.max()),
               miss_mw_p=float(mannwhitneyu(miss_s[y == 0], miss_s[y == 1]).pvalue),
               n_inf=int(np.isinf(X.to_numpy()).sum()))
    v = X.to_numpy().ravel(); v = v[~np.isnan(v)]
    out.update(vmin=float(v.min()), vmax=float(v.max()), q01=float(np.percentile(v, 1)),
               q99=float(np.percentile(v, 99)), sample_median_min=float(X.median(axis=1).min()),
               sample_median_max=float(X.median(axis=1).max()),
               gene_mean_abs_median=float(X.mean().abs().median()))
    # Prob → gen
    sym, s1 = probe_symbols()
    G, s2 = collapse_mean(X, sym)
    out.update({f"map_{k}": v for k, v in {**s1, **s2}.items()})
    out["gene_missing"] = float(G.isna().to_numpy().mean())
    G.to_pickle(CACHE)
    # Golub ve MILE ile ortak genler (Golub–MILE ortak kümesi 4.975 gen, EDA 7. adım)
    g, g_y, g_set, m, m_y = load_common()
    common3 = [c for c in g.columns if c in G.columns]
    out["n_common_golub_mile"] = g.shape[1]
    out["n_common3"] = len(common3)
    # PCA: eksikleri gen medyanıyla doldurup genleri z-skorluyoruz (yalnızca görselleştirme için)
    Gi = G.fillna(G.median())
    Gi = Gi.loc[:, Gi.std() > 0]
    Zs = (Gi - Gi.mean()) / Gi.std()
    pca = PCA(n_components=10, random_state=SEED)
    Z = pca.fit_transform(Zs.to_numpy())
    yv = y.to_numpy()
    out["pc1"], out["pc2"] = 100 * pca.explained_variance_ratio_[:2]
    out["pc1_mw_p"] = float(mannwhitneyu(Z[yv == 0, 0], Z[yv == 1, 0]).pvalue)
    out["sil_class"] = float(silhouette_score(Z[:, :2], yv))
    # Ayırt edici genler (tüm GSE7186 hastaları; betimleyici)
    dt_all = welch_nan(G, yv)
    out["n_sig"] = int((dt_all.q < FDR).sum())
    out["top10"] = list(dt_all.nsmallest(10, "p").index)
    # Yön tutarlılığı: Golub'da YALNIZCA eğitim setinde anlamlı genler GSE7186'da da aynı yönde mi?
    from src.eda_compare import welch as welch_golub
    tr = (g_set == "train").to_numpy()
    dg = welch_golub(g.loc[tr, common3], g_y[tr])
    dt = dt_all.loc[common3]
    sig = (dg.q < FDR).to_numpy()
    same = (np.sign(dg.t.to_numpy()) == np.sign(dt.t.to_numpy()))
    out["golub_sig3"] = int(sig.sum())
    out["same_dir_all3"] = 100 * float(same.mean())
    out["same_dir_sig3"] = 100 * float(same[sig].mean())
    out["same_dir_sig3_gse_sig"] = int((sig & same & (dt.q < FDR).to_numpy()).sum())
    out["rho_t3"] = float(spearmanr(dg.t, dt.t).correlation)
    # (a) ve (b) prob düzeyinde (ham veri), (c) ve (d) gen düzeyinde
    out["fig"] = plot_eda(X, yv, Z, pca, dg, dt, pd.Series(sig, index=common3))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for k, v in gse7186_eda().items():
        print(f"{k}: {v}")
