"""MILE (GSE13159) deneyleri ve veri setleri arası aktarım.

1) MILE nested CV (yönerge F3): Golub'daki üç yöntem, aynı arama uzayı ve aynı nested CV protokolü
   (5 seed × 5 dış kat) MILE'ın 1.292 hastasında. MILE'da sabit bir eğitim/test ayrımı yok;
   bu yüzden 38/34'ün karşılığı olarak aşağıdaki "dış veri seti testi"ni kullanıyoruz.
2) Aktarım (AS2): Golub'un 72 hastasında seçilen modeli (iç CV ile ayar) MILE'ın 1.292 hastasında tek
   seferde ölçüyoruz; ters yönde de MILE'da eğitip Golub'da ölçüyoruz.

İki veri seti de EDA 7. adımda üretilen ortak 4.975 gen üzerinde (aynı gen, aynı sıra).
Golub değerleri kırpma+log2 sonrası, MILE değerleri yayımlanan quantile normalize hali (0–1).

Platform farkı: EDA'da ham birleştirmede veri seti farkının sınıf farkını bastırdığını görmüştük.
Bu yüzden aktarımda her veri setini kendi içinde gen bazında z-skora çeviriyoruz: her gen, her platformda
ortalaması 0, std'si 1 olacak şekilde. Bu adım etiket kullanmıyor; ama hedef veri setinin (etiketsiz)
ortalamasını ve std'sini kullandığı için "hedef platformun etiketsiz bir örneklemi elimizde" varsayımına
dayanıyor. Bunu raporda sınırlılık olarak yazacağız ve etkisini z-skorsuz ablasyonla gösteriyoruz.
"""
import numpy as np
import pandas as pd

from src.config import PROCESSED, SEEDS, LABEL_MAP
from src.experiments import _fit, _search
from src.metrics import compute_metrics, continuous_score
from src.models import get_models


def load_common():
    """Ortak genlerdeki Golub (72) ve MILE (1.292) matrisleri; etiketler ALL=0, AML=1."""
    g = pd.read_pickle(PROCESSED / "golub_common_genes.pkl")
    m = pd.read_pickle(PROCESSED / "mile_common_genes.pkl")
    genes = [c for c in m.columns if c != "_cancer"]
    assert list(g.columns[:len(genes)]) == genes  # aynı gen, aynı sıra
    Xg, yg = g[genes].values.astype(float), g["_cancer"].map(LABEL_MAP).values
    Xm, ym = m[genes].values.astype(float), m["_cancer"].map(LABEL_MAP).values
    return Xg, yg, g.index.values, Xm, ym, m.index.values, genes


def zscore_within(X):
    """Gen bazında, veri setinin kendi içinde z-skor (etiket kullanmıyor)."""
    sd = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def run_transfer(X_src, y_src, X_tgt, y_tgt, tgt_ids, direction, within_z=True, seeds=SEEDS,
                 models_fn=get_models, n_jobs=-1):
    """Kaynak veri setinde iç CV ile model seç, hedef veri setinin tamamında tek seferde ölç.
    Hedefteki hiçbir hasta (ne etiketi ne değeri) ayar seçimine girmiyor; z-skor açıksa yalnızca
    hedefin kendi gen ortalaması/std'si kullanılıyor."""
    if within_z:
        X_src, X_tgt = zscore_within(X_src), zscore_within(X_tgt)
    folds, preds = [], []
    for name in models_fn():
        for seed in seeds:
            clf, grid = models_fn(seed)[name]
            gs = _search(clf, grid, seed, dataset="mile", n_jobs=n_jobs)  # kırpma/log yok; filtre yalnız sabit genleri atar
            elapsed, not_conv = _fit(gs, X_src, y_src)
            y_pred, y_score = gs.predict(X_tgt), continuous_score(gs, X_tgt)
            folds.append({"direction": direction, "within_z": within_z, "method": name, "seed": seed,
                          **compute_metrics(y_tgt, y_pred, y_score), "best_params": str(gs.best_params_),
                          "fit_time_s": elapsed, "not_converged": not_conv})
            preds += [{"direction": direction, "within_z": within_z, "method": name, "seed": seed,
                       "id": i, "y_true": t, "y_pred": p, "score": s}
                      for i, t, p, s in zip(tgt_ids, y_tgt, y_pred, y_score)]
        print(f"  [aktarım {direction}, z={within_z}] {name} bitti", flush=True)
    return pd.DataFrame(folds), pd.DataFrame(preds)
