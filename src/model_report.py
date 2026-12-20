"""Deney tablolarından (results/*.csv) rapora girecek özet tabloları ve model_sonuclari.md'yi üretiyor.
Burada hiçbir sayı elle yazılmıyor; hepsi csv'lerden hesaplanıyor."""
import numpy as np
import pandas as pd

from src.metrics import METRICS, bootstrap_ci, corrected_ci

NAMES = {"accuracy": "Acc", "balanced_accuracy": "BalAcc", "precision": "Prec", "recall": "Rec(Sens)",
         "specificity": "Spec", "f1": "F1", "roc_auc": "AUC"}


def tr_num(x, d=3):
    """Türkçe ondalık virgül."""
    return f"{x:.{d}f}".replace(".", ",")


def nested_summary(folds):
    """Her yöntem ve metrik için ortalama, std ve düzeltilmiş %95 Gİ (25 dış kat üzerinden)."""
    rows = []
    for m, g in folds.groupby("method", sort=False):
        n_tr, n_te = g["n_train"].mean(), g["n_test"].mean()
        for k in METRICS:
            lo, hi = corrected_ci(g[k], n_tr, n_te)
            rows.append({"method": m, "metric": k, "mean": g[k].mean(), "std": g[k].std(ddof=1),
                         "ci_lo": max(lo, 0), "ci_hi": min(hi, 1)})
    return pd.DataFrame(rows)


def fixed_summary(folds, preds):
    """38/34: 5 seed üzerinden ortalama ± std; Gİ 34 test hastası üzerinde bootstrap (seed ortalaması)."""
    rows = []
    for m, g in folds.groupby("method", sort=False):
        p = preds[preds.method == m].sort_values(["seed", "id"])
        per_seed = [d for _, d in p.groupby("seed")]
        y_true = per_seed[0].y_true.values
        assert all((d.y_true.values == y_true).all() for d in per_seed)  # hasta sırası her seed'de aynı mı
        runs = [(d.y_pred.values, d.score.values) for d in per_seed]
        ci = bootstrap_ci(y_true, runs)
        for k in METRICS:
            lo, hi = ci[k]
            rows.append({"method": m, "metric": k, "mean": g[k].mean(), "std": g[k].std(ddof=1),
                         "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def md_table(summary):
    """Satır: yöntem, sütun: metrik; hücre: ort ± std [Gİ]."""
    lines = ["| Yöntem | " + " | ".join(NAMES[k] for k in METRICS) + " |",
             "|---|" + "---|" * len(METRICS)]
    for m, g in summary.groupby("method", sort=False):
        g = g.set_index("metric")
        cells = [f"{tr_num(g.loc[k,'mean'])} ± {tr_num(g.loc[k,'std'])} "
                 f"[{tr_num(g.loc[k,'ci_lo'],2)}–{tr_num(g.loc[k,'ci_hi'],2)}]" for k in METRICS]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def confusion_totals(folds):
    """Tüm katlardaki karışıklık matrislerinin toplamı (seed başına her hasta bir kez test ediliyor,
    yani toplam = 5 seed × 72 hasta = 360 tahmin)."""
    return folds.groupby("method", sort=False)[["tn", "fp", "fn", "tp"]].sum()


def chosen_params(folds):
    """Hangi ayarın kaç kez seçildiği: seçimlerin ne kadar kararlı olduğunu gösteriyor."""
    return folds.groupby("method", sort=False)["best_params"].agg(
        lambda s: s.value_counts().head(3).to_dict())
