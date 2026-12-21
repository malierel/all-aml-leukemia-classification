"""AS1 testi ve aktarımda etiketsiz eşik kalibrasyonu.

1) AS1: "Nested CV dengeli doğruluğu %100'den anlamlı ölçüde düşük mü?"
   Tek örneklem Nadeau–Bengio düzeltmeli t: H0 ortalama = 1. Katlar örtüştüğü için düz t yerine bunu
   kullanıyoruz; raporda verdiğimiz Gİ'lerle aynı varyans düzeltmesi.

2) Eşik kayması: Aktarımda AUC 0,99'un üstündeyken özgüllük düşük kalıyordu. Sıralama doğruysa sorun
   karar eşiğinde olmalı. Bunu sınamak için eşiği hedef setin kendi skorlarından, ETİKETE BAKMADAN
   yeniden seçiyoruz: skorlara 2 bileşenli Gauss karışımı (GMM) oturtup ortalaması yüksek bileşene
   "AML" diyoruz. Yöntem sonuçlara bakmadan önce seçildi ve bütün yönlere aynen uygulanıyor
   (seçip beğendiğimizi raporlamamak için). Etiketler yalnızca sonradan ölçüm için kullanılıyor.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.mixture import GaussianMixture

from src.config import SEED


def as1_test(folds: pd.DataFrame, metric: str = "balanced_accuracy") -> pd.DataFrame:
    """Her yöntem için düzeltmeli tek örneklem t (H0: ortalama = 1) ve kırpılmamış %95 Gİ."""
    rows = []
    for m, g in folds.groupby("method", sort=False):
        s = g[metric].dropna().values
        J, ntr, nte = len(s), g.n_train.iloc[0], g.n_test.iloc[0]
        se = np.sqrt(s.var(ddof=1) * (1 / J + nte / ntr))
        t = (s.mean() - 1) / se
        half = stats.t.ppf(0.975, J - 1) * se
        rows.append({"method": m, "mean": s.mean(), "lo": s.mean() - half, "hi": s.mean() + half,
                     "t": t, "p_one_sided": stats.t.cdf(t, J - 1),
                     "folds_at_1": int((s >= 1 - 1e-12).sum()), "n_folds": J})
    return pd.DataFrame(rows)


def _to_real_line(score: np.ndarray, method: str) -> np.ndarray:
    """Olasılıkları logit'e çeviriyoruz ki iki tepe Gauss'a benzesin; SVM skoru zaten gerçel eksende."""
    if method == "SVM":
        return score
    p = np.clip(score, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def gmm_threshold_predict(score: np.ndarray, method: str, seed: int = SEED) -> tuple[np.ndarray, float]:
    """Etiketsiz eşik: 2 bileşenli GMM, ortalaması büyük bileşenin sonsal olasılığı > 0,5 ise AML.
    İkinci değer GMM'in tahmin ettiği AML oranı (etiketsiz önsel tahmini)."""
    z = _to_real_line(np.asarray(score, float), method).reshape(-1, 1)
    gm = GaussianMixture(2, random_state=seed, n_init=5).fit(z)
    hi = int(np.argmax(gm.means_.ravel()))
    return (gm.predict_proba(z)[:, hi] > 0.5).astype(int), float(gm.weights_[hi])


def threshold_shift(preds: pd.DataFrame) -> pd.DataFrame:
    """Her yön × yöntem × seed için varsayılan eşik ile GMM eşiğini karşılaştırır (yalnız z-skorlu aktarım)."""
    rows = []
    preds = preds[preds.within_z.astype(str) == "True"]
    for (d, m, s), g in preds.groupby(["direction", "method", "seed"], sort=False):
        y, base = g.y_true.values, g.y_pred.values
        cal, prior = gmm_threshold_predict(g.score.values, m)
        for kind, p in (("varsayılan", base), ("GMM", cal)):
            rows.append({"direction": d, "method": m, "seed": s, "threshold": kind,
                         "balanced_accuracy": balanced_accuracy_score(y, p),
                         "recall": recall_score(y, p, zero_division=0),
                         "specificity": recall_score(1 - y, 1 - p, zero_division=0),
                         "pred_aml_rate": p.mean(), "true_aml_rate": y.mean(),
                         "gmm_prior": prior if kind == "GMM" else np.nan})
    return pd.DataFrame(rows)


def threshold_summary(r: pd.DataFrame) -> pd.DataFrame:
    """5 seed ortalaması; varsayılan ve GMM yan yana, fark ve Wilcoxon (seed eşleşik) ile."""
    agg = (r.groupby(["direction", "method", "threshold"], sort=False)
           [["balanced_accuracy", "recall", "specificity", "pred_aml_rate", "true_aml_rate"]].mean().reset_index())
    return agg
