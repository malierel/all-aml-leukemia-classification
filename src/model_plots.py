"""Model sonuçlarının şekilleri. Her şekil iki dilde üretiliyor: Türkçe (dosya adı olduğu gibi) ve
İngilizce (dosya adının sonuna _en). Türkçe ve İngilizce rapor aynı sayıları gösteren aynı şekli kullanıyor."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from src.config import FIG_WIDTH, METHOD_COLORS
from src.plotting import save_fig

T = {
    "tr": {"ElasticNet-LR": "Elastic-Net LR", "SVM": "SVM", "RandomForest": "Rastgele Orman",
           "short": {"ElasticNet-LR": "EN-LR", "SVM": "SVM", "RandomForest": "RO"},
           "balanced_accuracy": "Dengeli doğruluk", "roc_auc": "ROC-AUC",
           "fpr": "Yanlış pozitif oranı (1 − özgüllük)", "tpr": "Doğru pozitif oranı (duyarlılık)",
           "rec": "Duyarlılık (recall)", "prec": "Kesinlik (precision)", "base": "Şans düzeyi",
           "true": "Gerçek", "pred": "Tahmin", "roc": "(a) ROC", "pr": "(b) Kesinlik–duyarlılık"},
    "en": {"ElasticNet-LR": "Elastic-Net LR", "SVM": "SVM", "RandomForest": "Random Forest",
           "short": {"ElasticNet-LR": "EN-LR", "SVM": "SVM", "RandomForest": "RF"},
           "balanced_accuracy": "Balanced accuracy", "roc_auc": "ROC-AUC",
           "fpr": "False positive rate (1 − specificity)", "tpr": "True positive rate (sensitivity)",
           "rec": "Recall (sensitivity)", "prec": "Precision", "base": "Chance level",
           "true": "True", "pred": "Predicted", "roc": "(a) ROC", "pr": "(b) Precision–recall"},
}


def _name(base, lang):
    return base if lang == "tr" else f"{base}_en"


def _dec(x, lang, d=3):
    s = f"{x:.{d}f}"
    return s.replace(".", ",") if lang == "tr" else s


def plot_cv_box(folds, base, lang="tr", metrics=("balanced_accuracy", "roc_auc")):
    """Dış katlardaki skorların dağılımı: ortalamanın arkasındaki oynaklığı gösteriyor.
    Noktalar tek tek katlar; çok sayıda kat 1,0'da üst üste biniyor, hafif yatay kaydırma ile ayırıyoruz."""
    t = T[lang]
    methods = list(folds["method"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(FIG_WIDTH, 1.8), sharey=False)
    rng = np.random.default_rng(0)  # nokta kaydırması sadece görsel; sabit tutuyoruz ki şekil hep aynı çıksın
    for ax, m in zip(axes, metrics):
        data = [folds[folds.method == k][m].values for k in methods]
        bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 1})
        for patch, k in zip(bp["boxes"], methods):
            patch.set_facecolor(METHOD_COLORS[k]); patch.set_alpha(0.35)
        for i, (d, k) in enumerate(zip(data, methods), start=1):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=6, color=METHOD_COLORS[k],
                       alpha=0.8, linewidths=0, zorder=3)
            ax.scatter(i, d.mean(), marker="D", s=14, color="white", edgecolors="black", zorder=4)
        ax.set_xticks(range(1, len(methods) + 1))
        # Dar sütunda uzun adlar üst üste biniyordu; kısaltmaları şekil altyazısında açacağız
        ax.set_xticklabels([t["short"][k] for k in methods])
        ax.set_ylabel(t[m])
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


def _per_seed_curves(preds, method):
    """Her seed'de 72 hastanın dış kat tahminlerini birleştirip ROC/PR eğrisi çiziyoruz,
    sonra 5 seed'in eğrilerini ortak bir ızgarada ortalıyoruz (gölge = ±1 std)."""
    grid = np.linspace(0, 1, 201)
    rocs, prs, aucs = [], [], []
    for _, g in preds[preds.method == method].groupby("seed"):
        fpr, tpr, _ = roc_curve(g.y_true, g.score)
        tpr_i = np.interp(grid, fpr, tpr); tpr_i[0] = 0
        rocs.append(tpr_i)
        aucs.append(roc_auc_score(g.y_true, g.score))
        prec, rec, _ = precision_recall_curve(g.y_true, g.score)
        # Duyarlılık r'ye ulaşırken elde edilebilen en yüksek kesinlik (standart "interpolated" PR)
        prs.append([prec[rec >= r].max() for r in grid])
    return grid, np.array(rocs), np.array(prs), np.array(aucs)


def plot_roc_pr(preds, base, lang="tr"):
    t = T[lang]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 1.95))
    prevalence = preds.groupby("seed").y_true.mean().iloc[0]
    for m in preds["method"].unique():
        grid, rocs, prs, aucs = _per_seed_curves(preds, m)
        c = METHOD_COLORS[m]
        a1.plot(grid, rocs.mean(0), color=c, lw=1,
                label=f"{t[m]} ({_dec(aucs.mean(), lang)})")
        a1.fill_between(grid, rocs.mean(0) - rocs.std(0), np.minimum(rocs.mean(0) + rocs.std(0), 1),
                        color=c, alpha=0.15, lw=0)
        a2.plot(grid, prs.mean(0), color=c, lw=1)
        a2.fill_between(grid, prs.mean(0) - prs.std(0), np.minimum(prs.mean(0) + prs.std(0), 1),
                        color=c, alpha=0.15, lw=0)
    a1.plot([0, 1], [0, 1], ls=":", color="gray", lw=0.8)
    a2.axhline(prevalence, ls=":", color="gray", lw=0.8, label=t["base"])
    a1.set(xlabel=t["fpr"], ylabel=t["tpr"], title=t["roc"])
    a2.set(xlabel=t["rec"], ylabel=t["prec"], title=t["pr"], ylim=(0, 1.02))
    a1.legend(loc="lower right", fontsize=5.5, frameon=False, handlelength=1.2)
    a2.legend(loc="lower left", fontsize=5.5, frameon=False, handlelength=1.2)
    for ax in (a1, a2):
        ax.xaxis.label.set_size(6.5); ax.yaxis.label.set_size(6.5)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


def plot_confusion(folds, base, lang="tr"):
    """Tüm dış katların toplam karışıklık matrisi; hücrede sayı ve satır yüzdesi
    (satır = gerçek sınıf, yani yüzdeler özgüllük ve duyarlılığı gösteriyor)."""
    t = T[lang]
    methods = list(folds["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(FIG_WIDTH, 1.45))
    for ax, m in zip(axes, methods):
        g = folds[folds.method == m][["tn", "fp", "fn", "tp"]].sum()
        M = np.array([[g.tn, g.fp], [g.fn, g.tp]])
        P = M / M.sum(1, keepdims=True)
        ax.imshow(P, cmap="Greys", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{M[i, j]}\n%{P[i, j]*100:.0f}" if lang == "tr" else f"{M[i, j]}\n{P[i, j]*100:.0f}%",
                        ha="center", va="center", fontsize=6,
                        color="white" if P[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["ALL", "AML"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["ALL", "AML"])
        ax.set_title(t[m], fontsize=7)
        ax.set_xlabel(t["pred"], fontsize=6.5)
        if ax is axes[0]:
            ax.set_ylabel(t["true"], fontsize=6.5)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


T["tr"].update({"k": "Seçilen gen sayısı (k, log ölçek)", "n_train": "Eğitim hastası sayısı",
                "train": "eğitim", "valid": "doğrulama", "inner": "İç CV dengeli doğruluk",
                "imp": "Model önemi (pay)", "C": "C (log ölçek)"})
T["en"].update({"k": "Number of selected genes (k, log scale)", "n_train": "Number of training patients",
                "train": "training", "valid": "validation", "inner": "Inner-CV balanced accuracy",
                "imp": "Model importance (share)", "C": "C (log scale)"})


def plot_k_curve(kc, base, lang="tr"):
    """k-performans eğrisi: her k için 25 dış katın ortalama dengeli doğruluğu."""
    t = T[lang]
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 1.9))
    for m in kc["method"].unique():
        g = kc[kc.method == m].groupby("k")["balanced_accuracy"].agg(["mean", "std"])
        # ±std bantları (0,05–0,13) eğriler arasındaki farktan çok büyük olduğu için şekli boğuyordu;
        # yalnız ortalamayı çiziyoruz, std değerleri tabloda veriliyor
        ax.plot(g.index, g["mean"], marker="o", ms=3, lw=1, color=METHOD_COLORS[m], label=t[m])
    ax.set_xscale("log")
    ax.set_xticks(sorted(kc["k"].unique())); ax.set_xticklabels(sorted(kc["k"].unique()))
    ax.set(xlabel=t["k"], ylabel=t["balanced_accuracy"])
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


def plot_hparam(inner, base, lang="tr"):
    """Hiperparametre duyarlılığı: iç döngüde her ayarın 25 dış kat üzerinden ortalama skoru.
    (a) EN-LR: C, çizgiler l1_ratio (k=50)  (b) doğrusal SVM: C, çizgiler k  (c) RO: k, çizgiler max_features."""
    t = T[lang]
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, 1.75), sharey=True)
    styles = ["-", "--", ":"]
    lr = inner[(inner.method == "ElasticNet-LR") & (inner.select__k == 50)]
    for s, (r, g) in zip(styles, lr.groupby("clf__l1_ratio")):
        g = g.groupby("clf__C")["inner_bacc"].mean()
        axes[0].plot(g.index, g.values, s, color=METHOD_COLORS["ElasticNet-LR"], lw=1,
                     label=f"l1={_dec(r, lang, 1)}")
    sv = inner[(inner.method == "SVM") & (inner.clf__kernel == "linear")]
    for s, (k, g) in zip(styles, sv.groupby("select__k")):
        g = g.groupby("clf__C")["inner_bacc"].mean()
        axes[1].plot(g.index, g.values, s, color=METHOD_COLORS["SVM"], lw=1, label=f"k={int(k)}")
    rf = inner[(inner.method == "RandomForest") & (inner.clf__min_samples_leaf == 1)]
    for s, (mf, g) in zip(styles, rf.groupby("clf__max_features")):
        g = g.groupby("select__k")["inner_bacc"].mean()
        axes[2].plot(g.index, g.values, s, color=METHOD_COLORS["RandomForest"], lw=1, marker="o", ms=2,
                     label=f"mf={mf}")
    ticks = [sorted(lr.clf__C.unique()), sorted(sv.clf__C.unique()), sorted(rf.select__k.unique())]
    for ax, title, tk in zip(axes, ["(a) " + t["short"]["ElasticNet-LR"], "(b) SVM (lin.)",
                                    "(c) " + t["short"]["RandomForest"]], ticks):
        ax.set_xscale("log"); ax.set_title(title, fontsize=7); ax.grid(alpha=0.3)
        ax.set_xticks(tk); ax.minorticks_off()
        ax.set_xticklabels([_dec(v, lang, 0) if v >= 1 else _dec(v, lang, 3).rstrip("0") for v in tk],
                           fontsize=5, rotation=45)
        ax.legend(frameon=False, fontsize=5, handlelength=1.5, loc="lower right")
    axes[0].set_xlabel(t["C"], fontsize=6.5); axes[1].set_xlabel(t["C"], fontsize=6.5)
    axes[2].set_xlabel("k", fontsize=6.5)
    axes[0].set_ylabel(t["inner"], fontsize=6.5)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


def plot_learning(lc, base, lang="tr"):
    """Öğrenme eğrileri: düz çizgi eğitim, kesikli çizgi doğrulama skoru (5 seed ortalaması ± std)."""
    t = T[lang]
    methods = list(lc["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(FIG_WIDTH, 1.6), sharey=True)
    for ax, m in zip(axes, methods):
        g = lc[lc.method == m].groupby("n_train")[["train", "valid"]].agg(["mean", "std"])
        for col, ls in [("train", "-"), ("valid", "--")]:
            mu, sd = g[(col, "mean")], g[(col, "std")]
            ax.plot(g.index, mu, ls, color=METHOD_COLORS[m], lw=1, label=t[col])
            ax.fill_between(g.index, mu - sd, np.minimum(mu + sd, 1), color=METHOD_COLORS[m], alpha=0.12, lw=0)
        ax.set_title(t["short"][m], fontsize=7); ax.grid(alpha=0.3)
        ax.set_xlabel(t["n_train"], fontsize=6)
    axes[0].set_ylabel(t["balanced_accuracy"], fontsize=6.5)
    axes[0].legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


def plot_importance(imp, desc, base, lang="tr", top=8, col="model_importance"):
    """Her yöntemin en önemli `top` geni (38/34 son modeli). Varsayılan: modelin kendi önemi
    (|katsayı| ya da Gini), seçilen genler üzerinde toplamı 1. Permutation importance tabloda veriliyor;
    tek gen karıştırınca AUC neredeyse hiç değişmediği için şekilde ayırt edici değil."""
    t = T[lang]
    methods = list(imp["method"].unique())
    fig, axes = plt.subplots(len(methods), 1, figsize=(FIG_WIDTH, 3.4))
    for ax, m in zip(axes, methods):
        g = imp[imp.method == m]
        use = col if g[col].notna().all() else "importance"  # RBF SVM'de model önemi yok
        g = g.nlargest(top, use).iloc[::-1]
        labels = [f"{gene_label(desc, p)}" for p in g.probe]
        ax.barh(range(len(g)), g[use], color=METHOD_COLORS[m], alpha=0.8)
        ax.set_yticks(range(len(g))); ax.set_yticklabels(labels, fontsize=5.5)
        ax.set_title(t[m], fontsize=7, loc="left", pad=2); ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="x", labelsize=5.5)
    axes[-1].set_xlabel(t["imp"], fontsize=6.5)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


def gene_label(desc, probe):
    """Şekilde kısa etiket: gen sembolü + prob kimliği. Golub açıklamaları çoğunlukla sembolle başlıyor
    ("CST3 Cystatin C ..."); "GB DEF = ..." biçimindekilerde '=' sonrasının son kelimesini alıyoruz."""
    d = str(desc.get(probe, probe))
    if d.startswith("GB DEF"):
        sym = d.split("=", 1)[1].split()[-2] if "=" in d else probe
    else:
        sym = d.split()[0]
    return f"{sym[:12]} ({probe})"


T["tr"].update({"g2m": "Golub → MILE", "m2g": "MILE → Golub", "z_on": "veri seti içi z-skor",
                "z_off": "ham birleştirme"})
T["en"].update({"g2m": "Golub → MILE", "m2g": "MILE → Golub", "z_on": "within-dataset z-score",
                "z_off": "raw merge"})


def plot_transfer(tf, base, lang="tr", metric="balanced_accuracy"):
    """Veri setleri arası aktarım: her yön için yöntem başına dengeli doğruluk (5 seed ort. ± std);
    dolu çubuk = veri seti içi z-skor, taralı çubuk = ham birleştirme."""
    t = T[lang]
    dirs = [d for d in ["g2m", "m2g"] if d in set(tf.direction)]
    methods = list(tf["method"].unique())
    fig, axes = plt.subplots(1, len(dirs), figsize=(FIG_WIDTH, 1.8), sharey=True)
    axes = np.atleast_1d(axes)
    w = 0.38
    for ax, d in zip(axes, dirs):
        for i, m in enumerate(methods):
            for j, z in enumerate([True, False]):
                g = tf[(tf.direction == d) & (tf.method == m) & (tf.within_z == z)][metric]
                if g.empty:
                    continue
                ax.bar(i + (j - 0.5) * w, g.mean(), w, yerr=g.std(ddof=1), color=METHOD_COLORS[m],
                       alpha=0.85 if z else 0.35, hatch=None if z else "///", edgecolor="black", lw=0.4,
                       error_kw={"lw": 0.6, "capsize": 1.5},
                       label=(t["z_on"] if z else t["z_off"]) if i == 0 else None)
        ax.axhline(0.5, ls=":", color="gray", lw=0.8)
        ax.set_xticks(range(len(methods))); ax.set_xticklabels([t["short"][m] for m in methods])
        ax.set_title(t[d], fontsize=7); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(t[metric], fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    # Lejant çubukların üstüne biniyordu; şeklin tepesine, iki sütun halinde alıyoruz
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.0))
    return save_fig(fig, _name(base, lang))


for _lang in ("tr", "en"):
    T[_lang].update({"MLP": "MLP", "TabPFN": "TabPFN v2"})
    T[_lang]["short"].update({"MLP": "MLP", "TabPFN": "TabPFN"})
T["tr"].update({"epoch": "Epoch", "loss": "Kayıp (ağırlıklı BCE)", "tr_loss": "eğitim kaybı",
                "va_loss": "doğrulama kaybı (iç %20)", "golub": "Golub (72)", "mile": "MILE (1.292)"})
T["en"].update({"epoch": "Epoch", "loss": "Loss (weighted BCE)", "tr_loss": "training loss",
                "va_loss": "validation loss (inner 20%)", "golub": "Golub (72)", "mile": "MILE (1,292)"})


def plot_all_methods_box(golub, mile, base, lang="tr", metric="balanced_accuracy"):
    """Ana üç yöntem + iki bonus model, aynı 25 dış katta: solda Golub, sağda MILE."""
    t = T[lang]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 1.9))
    rng = np.random.default_rng(0)
    for ax, df, title in [(axes[0], golub, t["golub"]), (axes[1], mile, t["mile"])]:
        methods = list(df["method"].unique())
        data = [df[df.method == k][metric].values for k in methods]
        bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 1})
        for patch, k in zip(bp["boxes"], methods):
            patch.set_facecolor(METHOD_COLORS[k]); patch.set_alpha(0.35)
        for i, (d, k) in enumerate(zip(data, methods), start=1):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=4, color=METHOD_COLORS[k], alpha=0.8,
                       linewidths=0, zorder=3)
            ax.scatter(i, d.mean(), marker="D", s=12, color="white", edgecolors="black", zorder=4)
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels([t["short"][k] for k in methods], rotation=35, ha="right", fontsize=6)
        ax.set_title(title, fontsize=7); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(t[metric], fontsize=6.5)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


def plot_loss_curves(lc_g, lc_m, base, lang="tr"):
    """MLP eğitim ve doğrulama kaybı (epoch'a göre). Erken durdurma yüzünden katlar farklı epoch'ta
    bitiyor; her epoch'ta o epoch'a ulaşan katların ortalamasını çiziyoruz (sağa doğru kat sayısı azalıyor)."""
    t = T[lang]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 1.75), sharey=False)
    for ax, lc, title in [(axes[0], lc_g, t["golub"]), (axes[1], lc_m, t["mile"])]:
        g = lc.groupby("epoch")[["train_loss", "val_loss"]].mean()
        ax.plot(g.index, g.train_loss, color=METHOD_COLORS["MLP"], lw=1, label=t["tr_loss"])
        ax.plot(g.index, g.val_loss, "--", color=METHOD_COLORS["MLP"], lw=1, label=t["va_loss"])
        be = lc.groupby(["seed", "fold"]).best_epoch.first().median()
        ax.axvline(be, color="gray", ls=":", lw=0.8)
        ax.set_title(title, fontsize=7); ax.grid(alpha=0.3)
        ax.set_xlabel(t["epoch"], fontsize=6.5)
    axes[0].set_ylabel(t["loss"], fontsize=6.5)
    axes[0].legend(frameon=False, fontsize=5.5, loc="upper right")
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


T["tr"].update({"k_short": "Seçilen gen sayısı k (log)", "kpanel": "(a) k eğrisi (nested CV)",
                "losspanel": "(b) MLP kaybı (Golub)"})
T["en"].update({"k_short": "Selected genes k (log)", "kpanel": "(a) k curve (nested CV)",
                "losspanel": "(b) MLP loss (Golub)"})


def plot_k_and_loss(kc, lc_g, base, lang="tr"):
    """Final raporu için iki şekli yan yana koyuyoruz: (a) k-performans eğrisi, (b) Golub'da MLP'nin
    eğitim/doğrulama kaybı. 6 sayfa sınırında iki ayrı şekil yer kaplıyordu; ayrı sürümleri (fig12, fig21)
    ek materyalde duruyor. Çizim mantığı plot_k_curve ve plot_loss_curves ile aynı."""
    t = T[lang]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 1.7))
    ax = axes[0]
    for m in kc["method"].unique():
        g = kc[kc.method == m].groupby("k")["balanced_accuracy"].mean()
        ax.plot(g.index, g.values, marker="o", ms=2, lw=0.9, color=METHOD_COLORS[m], label=t["short"][m])
    ks = sorted(kc["k"].unique())
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks, fontsize=5, rotation=45)
    ax.minorticks_off()
    ax.set_xlabel(t["k_short"], fontsize=6.5); ax.set_ylabel(t["balanced_accuracy"], fontsize=6.5)
    ax.set_title(t["kpanel"], fontsize=7); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=5.5)
    ax = axes[1]
    g = lc_g.groupby("epoch")[["train_loss", "val_loss"]].mean()
    ax.plot(g.index, g.train_loss, color=METHOD_COLORS["MLP"], lw=1, label=t["train"])
    ax.plot(g.index, g.val_loss, "--", color=METHOD_COLORS["MLP"], lw=1, label=t["valid"])
    ax.axvline(lc_g.groupby(["seed", "fold"]).best_epoch.first().median(), color="gray", ls=":", lw=0.8)
    ax.set_xlabel(t["epoch"], fontsize=6.5); ax.set_ylabel(t["loss"], fontsize=6.5)
    ax.set_title(t["losspanel"], fontsize=7); ax.grid(alpha=0.3)
    # dar panelde uzun etiketler eksen yazısına taşıyordu; kısa etiket ("eğitim", "doğrulama") yeterli
    ax.legend(frameon=False, fontsize=5.5, loc="upper right")
    for a in axes:
        a.tick_params(labelsize=5.5)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))


# ---- Hata analizi şekli ----
T["tr"].update({"err_rate": "Hata oranı", "patient": "Hasta no", "err_a": "(a) Golub: en zor hastalar",
                "err_b": "(b) MILE: alt sınıfa göre hata"})
T["en"].update({"err_rate": "Error rate", "patient": "Patient no.", "err_a": "(a) Golub: hardest patients",
                "err_b": "(b) MILE: error by subclass"})

# MILE alt sınıf adları dar sütuna sığmıyor; kısaltıyoruz (iki dilde de aynı, tıbbi kısaltmalar)
SUBCLASS_SHORT = {
    "mature B-ALL with t(8;14)": "mature B-ALL t(8;14)", "T-ALL": "T-ALL",
    "AML with t(11q23)/MLL": "AML t(11q23)/MLL",
    "AML with normal karyotype + other abnormalities": "AML NK + other",
    "c-ALL/Pre-B-ALL without t(9;22)": "c/pre-B-ALL",
    "AML complex aberrant karyotype": "AML complex",
    "c-ALL/Pre-B-ALL with t(9;22)": "c/pre-B-ALL t(9;22)",
    "Pro-B-ALL with t(11q23)/MLL": "pro-B-ALL MLL",
    "ALL with hyperdiploid karyotype": "ALL hyperdiploid", "ALL with t(12;21)": "ALL t(12;21)",
    "ALL with t(1;19)": "ALL t(1;19)", "AML with inv(16)/t(16;16)": "AML inv(16)",
    "AML with t(15;17)": "AML t(15;17)", "AML with t(8;21)": "AML t(8;21)"}


def plot_errors(by_method, overall, sub, base, lang="tr", top=9):
    """(a) Golub'da en az bir kez yanlış sınıflanan hastalar, yöntem başına hata oranı (5 seed).
    (b) MILE'da tanı alt sınıfına göre ortalama hata oranı (5 yöntem × 5 seed)."""
    from src.config import CLASS_COLORS
    t = T[lang]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.3), gridspec_kw={"width_ratios": [0.9, 1.1]})
    ids = overall.sort_values("err_rate", ascending=False).index[:top]
    methods = list(by_method.columns)
    # Isı haritası: satır = hasta, sütun = yöntem, hücre = 5 seed'de yanlış sınıflanma oranı.
    # Çubuk grafikte 9 hasta × 5 yöntem üst üste biniyordu; tabloya benzeyen bu düzen dar sütunda okunuyor
    M = by_method.loc[ids, methods].values
    a1.imshow(M, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(M):
        a1.text(c, r, _dec(v, lang, 1), ha="center", va="center", fontsize=4.5,
                color="white" if v > 0.5 else "black")
    a1.set_xticks(range(len(methods))); a1.set_xticklabels([t["short"][m] for m in methods], fontsize=4.5, rotation=45)
    a1.set_yticks(range(len(ids)))
    a1.set_yticklabels([f"{i} ({'AML' if overall.loc[i, 'y_true'] else 'ALL'})" for i in ids], fontsize=5)
    for lab in a1.get_yticklabels():
        lab.set_color(CLASS_COLORS["AML" if "AML" in lab.get_text() else "ALL"])
    a1.set_title(t["err_a"], fontsize=6.5)
    s = sub.sort_values("err_rate")
    a2.barh(range(len(s)), s.err_rate, color=[CLASS_COLORS[c] for c in s.cancer], lw=0)
    a2.set_yticks(range(len(s))); a2.set_yticklabels([SUBCLASS_SHORT.get(x, x) for x in s.subclass], fontsize=4.5)
    a2.set_xlabel(t["err_rate"]); a2.set_title(t["err_b"], fontsize=6.5); a2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return save_fig(fig, _name(base, lang))
