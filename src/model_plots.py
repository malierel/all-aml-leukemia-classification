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
