"""Yöntem bölümü için sızıntısız pipeline + nested CV diyagramı (fig01_pipeline).

Yönerge Methods bölümünde pipeline'ın diyagramla gösterilmesini istiyor. Diyagramı elle çizmek yerine
burada koddan üretiyoruz: hem diğer şekillerle aynı yazı tipi ve boyutta oluyor, hem de pipeline değişirse
tek yerden güncelleniyor. Kutulardaki adımlar src/pipeline.py içindeki build_pipeline'ın sırasıyla aynı.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from src.config import FIG_WIDTH
from src.plotting import save_fig

T = {
    "tr": {
        "data": "Veri: Golub (72) · MILE (1.292) · GSE7186 (121)",
        "outer": "Dış döngü: tabakalı 5 kat × 5 seed = 25 kat",
        "train": "Eğitim katı (%80)",
        "test": "Test katı (%20)",
        "pipe": "Pipeline (yalnız eğitim katında fit)",
        "steps": ["İmputasyon, medyan (yalnız GSE7186)",
                  "Kırpma 20–16.000 + log$_2$ (yalnız Golub)",
                  "İfade / sabit gen filtresi",
                  "Standartlaştırma (z-skor)",
                  "Welch t ile en iyi k gen",
                  "Sınıflandırıcı: EN-LR · SVM · RO\n(bonus: MLP · TabPFN v2)"],
        "inner": "İç döngü:\n5 katlı CV\nGrid Search\nk ∈ {10, 50, 200}\n+ hiperparam.\n\nSeçim ölçütü:\nBalAcc → AUC",
        "refit": "En iyi ayarla eğitim katının\ntamamında yeniden fit",
        "eval": "Test katında tahmin\n→ 7 metrik + karışıklık matrisi",
    },
    "en": {
        "data": "Data: Golub (72) · MILE (1,292) · GSE7186 (121)",
        "outer": "Outer loop: stratified 5-fold × 5 seeds = 25 folds",
        "train": "Training fold (80%)",
        "test": "Test fold (20%)",
        "pipe": "Pipeline (fit on training fold only)",
        "steps": ["Median imputation (GSE7186 only)",
                  "Clipping 20–16,000 + log$_2$ (Golub only)",
                  "Expression / constant-gene filter",
                  "Standardisation (z-score)",
                  "Top-k genes by Welch t",
                  "Classifier: EN-LR · SVM · RF\n(bonus: MLP · TabPFN v2)"],
        "inner": "Inner loop:\n5-fold CV\ngrid search\nk ∈ {10, 50, 200}\n+ hyperparams.\n\nSelection rule:\nBalAcc → AUC",
        "refit": "Refit with the best setting\non the whole training fold",
        "eval": "Predict the test fold\n→ 7 metrics + confusion matrix",
    },
}


def _box(ax, x, y, w, h, text, fc="white", ec="black", fs=5.4, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=0.6, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def _arrow(ax, x0, y0, x1, y1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.6,
                                 color="black", ls=ls, shrinkA=0, shrinkB=0))


def plot_pipeline(lang="tr"):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4.1))
    ax.set_xlim(0, 10); ax.set_ylim(0, 13.2); ax.axis("off")

    _box(ax, 0.2, 12.2, 9.6, 0.8, t["data"], fc="#eeeeee", bold=True)
    _arrow(ax, 5, 12.2, 5, 11.75)
    _box(ax, 0.2, 10.95, 9.6, 0.8, t["outer"], fc="#eeeeee")
    _arrow(ax, 3.3, 10.95, 3.3, 10.45)
    _arrow(ax, 8.6, 10.95, 8.6, 10.45)
    _box(ax, 0.2, 9.75, 6.2, 0.7, t["train"])
    _box(ax, 7.2, 9.75, 2.6, 0.7, t["test"])

    # Pipeline: kesikli çerçeve "bu kutunun içindeki her şey yalnızca eğitim katını görür" demek
    ax.add_patch(Rectangle((0.2, 2.25), 6.2, 7.2, fill=False, ls="--", lw=0.7))
    # Başlık sola dayalı; eğitim katından gelen ok sağdan iniyor ki üst üste binmesinler
    ax.text(0.4, 9.12, t["pipe"], ha="left", va="center", fontsize=5.4, fontweight="bold")
    y, h, gap = 8.0, 0.82, 0.22
    for i, s in enumerate(t["steps"]):
        hh = h * 1.45 if "\n" in s else h
        y_box = y - hh + h
        _box(ax, 0.45, y_box, 5.7, hh, s, fc="#f7f7f7")
        if i < len(t["steps"]) - 1:
            _arrow(ax, 3.3, y_box, 3.3, y_box - gap)
        y = y_box - gap - h
    _arrow(ax, 5.85, 9.75, 5.85, 8.82)

    # İç döngü: k ve hiperparametreleri seçip pipeline'a geri veriyor
    _box(ax, 6.6, 3.3, 2.6, 5.7, t["inner"], fc="white", ls="--", fs=5.0)
    # Ok pipeline çerçevesine gidiyor: seçilen k ve hiperparametreler bütün zinciri ayarlıyor
    _arrow(ax, 6.6, 6.0, 6.4, 6.0)

    _arrow(ax, 3.3, 2.25, 3.3, 1.95)
    _box(ax, 0.2, 1.15, 6.2, 0.8, t["refit"])
    _arrow(ax, 3.3, 1.15, 3.3, 0.95)
    _box(ax, 0.2, 0.05, 9.6, 0.9, t["eval"], fc="#eeeeee", bold=True)
    # Test katı hiçbir öğrenme adımına girmiyor; doğrudan en sonda değerlendirmeye gidiyor
    _arrow(ax, 9.55, 9.75, 9.55, 0.95, ls=(0, (3, 2)))
    return save_fig(fig, "fig01_pipeline" if lang == "tr" else "fig01_pipeline_en")
