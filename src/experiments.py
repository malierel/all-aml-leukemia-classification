"""Yönergenin zorunlu tuttuğu iki doğrulama protokolü (Bölüm 6.3).

(a) Sabit 38/34 bölme: Model seçimi (hiperparametre + k) yalnızca 38 eğitim hastasında iç CV ile yapılıyor.
    Seçilen model 38 hastanın hepsiyle yeniden eğitiliyor ve 34 test hastasında tek seferde ölçülüyor.
(b) Nested CV (72 hasta): Dış döngü 5 katlı tabakalı CV, her seed için ayrı karıştırma (5 seed = 25 dış kat).
    Her dış katta, sadece o katın eğitim kısmında iç 5 katlı CV ile ayar aranıyor; en iyi ayarla eğitilen
    model dış katın dışarıda bırakılan hastalarında ölçülüyor. Dış katın hastaları ayar seçimine hiç girmiyor.

İki protokolde de aynı Pipeline ve aynı arama uzayı kullanılıyor; farkları sadece veriyi nasıl böldükleri.
Fonksiyonlar veri setinden bağımsız yazıldı, MILE adımında da aynen kullanacağız.
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import SEEDS
from src.metrics import compute_metrics, continuous_score
from src.models import get_models
from src.pipeline import build_pipeline


def pick_best(cv_results):
    """İç döngüde en iyi ayarı seçme kuralı: önce Balanced Accuracy, eşitlikte ROC-AUC,
    o da eşitse ızgarada önce gelen (daha basit) ayar.

    Neden sadece AUC değil? İlk denemede iç skor olarak yalnızca AUC kullandık. Golub'da iç katlarda AUC
    neredeyse hep 1,0 çıktığı için onlarca ayar berabere kaldı ve seçim en küçük C'ye (en sade modele) düştü.
    O SVM hastaları doğru sıralıyordu (AUC 0,99) ama bütün skorları negatif kaldığından neredeyse herkese
    ALL dedi (AML duyarlılığı 0,37). AUC eşikten bağımsız olduğu için bu sorunu göremiyor;
    Balanced Accuracy ise modelin gerçekten verdiği kararı ölçtüğü için görüyor."""
    bacc = np.round(cv_results["mean_test_bacc"], 10)
    auc = np.round(cv_results["mean_test_auc"], 10)
    # lexsort son anahtara göre önce sıralıyor: önce bacc, sonra auc, sonra sıra numarası (küçük olan önde)
    order = np.lexsort((np.arange(len(bacc)), -auc, -bacc))
    return int(order[0])


def _search(clf, grid, seed, dataset, n_jobs=-1):
    """İç döngü: aynı seed'le karıştırılmış 5 katlı tabakalı CV üzerinde ızgara araması."""
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return GridSearchCV(build_pipeline(clf, dataset=dataset), grid, cv=inner,
                        scoring={"bacc": "balanced_accuracy", "auc": "roc_auc"},
                        n_jobs=n_jobs, refit=pick_best)


def _fit(gs, X, y):
    # saga çözücüsü bazı C değerlerinde "yakınsamadı" uyarısı verebiliyor; bu ayarlar zaten iç CV'de
    # kötü skor alıp eleniyor. Uyarıları sayıp kaydediyoruz ki gizlemiş olmayalım.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        t = time.perf_counter()
        gs.fit(X, y)
        elapsed = time.perf_counter() - t
    n_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return elapsed, n_warn


def _inner_table(gs, **keys):
    """İç döngüde denenen her ayarın ortalama skoru (hiperparametre duyarlılık grafiği için)."""
    cv = gs.cv_results_
    return [{**keys, "params": str(p), "inner_bacc": b, "inner_auc": a, **p}
            for p, b, a in zip(cv["params"], cv["mean_test_bacc"], cv["mean_test_auc"])]


def _best_inner(gs):
    """Seçilen ayarın iç döngü skorları (refit kuralımız callable olduğu için best_score_ yok)."""
    i = gs.best_index_
    return {"inner_bacc": gs.cv_results_["mean_test_bacc"][i], "inner_auc": gs.cv_results_["mean_test_auc"][i]}


def run_fixed_split(X, y, is_train, ids, dataset="golub", seeds=SEEDS):
    """(a) 38/34 protokolü. Her seed iç CV'nin karıştırmasını ve modelin rastgeleliğini değiştiriyor;
    test seti hiçbir seçimde kullanılmıyor, sadece seçilmiş son modeli ölçüyor."""
    Xtr, ytr, Xte, yte = X[is_train], y[is_train], X[~is_train], y[~is_train]
    folds, preds, inner = [], [], []
    for name in get_models():
        for seed in seeds:
            clf, grid = get_models(seed)[name]
            gs = _search(clf, grid, seed, dataset)
            elapsed, n_warn = _fit(gs, Xtr, ytr)
            y_pred, y_score = gs.predict(Xte), continuous_score(gs, Xte)
            folds.append({"method": name, "seed": seed, **compute_metrics(yte, y_pred, y_score),
                          "best_params": str(gs.best_params_), **_best_inner(gs),
                          "fit_time_s": elapsed, "conv_warnings": n_warn})
            preds += [{"method": name, "seed": seed, "id": i, "y_true": t, "y_pred": p, "score": s}
                      for i, t, p, s in zip(ids[~is_train], yte, y_pred, y_score)]
            inner += _inner_table(gs, method=name, seed=seed)
            print(f"  [38/34] {name} seed={seed} bitti ({elapsed:.1f} s)", flush=True)
    return pd.DataFrame(folds), pd.DataFrame(preds), pd.DataFrame(inner)


def run_nested_cv(X, y, ids, dataset="golub", seeds=SEEDS, n_outer=5):
    """(b) Nested CV. Dış katlar seed başına bir kez oluşturuluyor ve üç yöntemde AYNI katlar kullanılıyor;
    böylece yöntemleri kat kat eşleştirip istatistiksel olarak karşılaştırabiliyoruz (sonraki adım)."""
    folds, preds, inner = [], [], []
    for seed in seeds:
        outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
        for f, (tr, te) in enumerate(outer.split(X, y)):
            for name, (clf, grid) in get_models(seed).items():
                gs = _search(clf, grid, seed, dataset)
                elapsed, n_warn = _fit(gs, X[tr], y[tr])
                y_pred, y_score = gs.predict(X[te]), continuous_score(gs, X[te])
                folds.append({"method": name, "seed": seed, "fold": f,
                              "n_train": len(tr), "n_test": len(te),
                              **compute_metrics(y[te], y_pred, y_score),
                              "best_params": str(gs.best_params_), **_best_inner(gs),
                              "fit_time_s": elapsed, "conv_warnings": n_warn})
                preds += [{"method": name, "seed": seed, "fold": f, "id": i,
                           "y_true": t, "y_pred": p, "score": s}
                          for i, t, p, s in zip(ids[te], y[te], y_pred, y_score)]
                inner += _inner_table(gs, method=name, seed=seed, fold=f)
            print(f"  [nested] seed={seed} kat={f} bitti", flush=True)
    return pd.DataFrame(folds), pd.DataFrame(preds), pd.DataFrame(inner)
