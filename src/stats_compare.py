"""Yöntemleri istatistiksel olarak karşılaştıran testler.

Neden birden fazla test?
- Nested CV'de üç yöntem aynı 25 dış katta ölçüldü. Yani skorlar eşleşik: "aynı katta LR mi daha iyiydi,
  SVM mi?" diye kat kat karşılaştırabiliyoruz.
- Ama bu 25 kat birbirinden bağımsız değil (eğitim kısımları büyük ölçüde aynı hastalar). Sıradan eşleşik
  t-testi bu yüzden farkları olduğundan daha "anlamlı" gösterir. Bunu düzelten Nadeau–Bengio düzeltmeli
  t-testini ana test olarak kullanıyoruz; Friedman ve Wilcoxon'u parametrik olmayan destek olarak veriyoruz.
- 38/34 bölmesinde her yöntem 34 hastaya tek tahmin verdi; orada iki modelin hatalarını hasta bazında
  karşılaştıran McNemar testi uygun.
Üç ikili karşılaştırma yaptığımız için p değerlerini Holm yöntemiyle düzeltiyoruz (çoklu test).
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) düzeltmeli eşleşik t-testi (tekrarlı CV için)."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0  # her katta fark aynıysa (çoğunlukla hep 0) test anlamsız; fark yok sayıyoruz
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    return t, p


def nested_tests(folds, metric):
    """Bir metrik için: Friedman (3 yöntem birlikte) + ikili düzeltmeli t ve Wilcoxon (Holm)."""
    folds = folds.sort_values(["seed", "fold"])
    methods = list(folds["method"].unique())
    S = {m: folds[folds.method == m][metric].values for m in methods}
    n_tr, n_te = folds["n_train"].mean(), folds["n_test"].mean()

    fr_stat, fr_p = stats.friedmanchisquare(*S.values())
    rows = []
    for a, b in combinations(methods, 2):
        t, p_t = corrected_ttest(S[a], S[b], n_tr, n_te)
        d = S[a] - S[b]
        # zsplit: farkı 0 olan katları atmak yerine iki tarafa bölüştürüyor (bizde çok sayıda eşit kat var)
        p_w = 1.0 if np.all(d == 0) else stats.wilcoxon(S[a], S[b], zero_method="zsplit").pvalue
        rows.append({"metric": metric, "A": a, "B": b, "mean_diff": d.mean(),
                     "wins_A": int((d > 0).sum()), "wins_B": int((d < 0).sum()), "ties": int((d == 0).sum()),
                     "t": t, "p_t": p_t, "p_wilcoxon": p_w})
    df = pd.DataFrame(rows)
    df["p_t_holm"] = multipletests(df["p_t"], method="holm")[1]
    df["p_wilcoxon_holm"] = multipletests(df["p_wilcoxon"], method="holm")[1]
    return df, {"metric": metric, "friedman_chi2": fr_stat, "friedman_p": fr_p}


def mcnemar_tests(preds, seed):
    """38/34: belirli bir seed'in modellerinin 34 test tahmininde ikili McNemar (kesin binom) testi."""
    p = preds[preds.seed == seed].sort_values("id")
    methods = list(p["method"].unique())
    correct = {m: (p[p.method == m].y_pred.values == p[p.method == m].y_true.values) for m in methods}
    rows = []
    for a, b in combinations(methods, 2):
        only_a = int((correct[a] & ~correct[b]).sum())  # A doğru, B yanlış
        only_b = int((~correct[a] & correct[b]).sum())  # B doğru, A yanlış
        n = only_a + only_b
        # Sadece iki modelin anlaşmadığı hastalar bilgi taşıyor; az sayıda olduğu için kesin binom testi
        pv = 1.0 if n == 0 else stats.binomtest(only_a, n, 0.5).pvalue
        rows.append({"A": a, "B": b, "only_A_correct": only_a, "only_B_correct": only_b, "p": pv})
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df["p"], method="holm")[1]
    return df
