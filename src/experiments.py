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
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV, StratifiedKFold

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


def _search(clf, grid, seed, dataset, n_jobs=-1, pipe_kwargs=None, random_space=None):
    """İç döngü: aynı seed'le karıştırılmış 5 katlı tabakalı CV üzerinde ızgara araması.
    pipe_kwargs ablasyon için: ör. {"scale": False} ölçeklemeyi kapatıyor.
    random_space verilirse Grid yerine Randomized Search yapılıyor; aday sayısı (bütçe) ızgarayla aynı,
    böylece iki arama yöntemi eşit hesaplama maliyetinde karşılaştırılıyor."""
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pipe = build_pipeline(clf, dataset=dataset, **(pipe_kwargs or {}))
    scoring = {"bacc": "balanced_accuracy", "auc": "roc_auc"}
    if random_space is not None:
        return RandomizedSearchCV(pipe, random_space, n_iter=len(ParameterGrid(grid)), cv=inner,
                                  scoring=scoring, n_jobs=n_jobs, refit=pick_best, random_state=seed)
    return GridSearchCV(pipe, grid, cv=inner, scoring=scoring, n_jobs=n_jobs, refit=pick_best)


def _fit(gs, X, y):
    """Aramayı çalıştırıp süreyi ve seçilen son modelin yakınsayıp yakınsamadığını döndürüyor.

    saga çözücüsü bazı ayarlarda max_iter'e kadar gidip "yakınsamadı" uyarısı veriyor. Arama paralel
    çalıştığı için alt süreçlerdeki uyarılar buraya ulaşmıyor; o yüzden uyarı saymak yerine asıl önemli olanı,
    seçilip yeniden eğitilen son modelin iterasyon sayısını kontrol ediyoruz (1 = yakınsamadı)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        t = time.perf_counter()
        gs.fit(X, y)
        elapsed = time.perf_counter() - t
    clf = gs.best_estimator_["clf"]
    # max_iter <= 0 "sınır yok" demek (SVC'de -1): o modeller sınıra takılamaz
    limit = getattr(clf, "max_iter", -1)
    not_conv = int(hasattr(clf, "n_iter_") and limit > 0 and np.max(clf.n_iter_) >= limit)
    return elapsed, not_conv


def _inner_table(gs, **keys):
    """İç döngüde denenen her ayarın ortalama skoru (hiperparametre duyarlılık grafiği için)."""
    cv = gs.cv_results_
    return [{**keys, "params": str(p), "inner_bacc": b, "inner_auc": a, **p}
            for p, b, a in zip(cv["params"], cv["mean_test_bacc"], cv["mean_test_auc"])]


def _best_inner(gs):
    """Seçilen ayarın iç döngü skorları (refit kuralımız callable olduğu için best_score_ yok)."""
    i = gs.best_index_
    return {"inner_bacc": gs.cv_results_["mean_test_bacc"][i], "inner_auc": gs.cv_results_["mean_test_auc"][i]}


def run_fixed_split(X, y, is_train, ids, dataset="golub", seeds=SEEDS, models_fn=get_models, n_jobs=-1,
                    pipe_kwargs=None):
    """(a) 38/34 protokolü. Her seed iç CV'nin karıştırmasını ve modelin rastgeleliğini değiştiriyor;
    test seti hiçbir seçimde kullanılmıyor, sadece seçilmiş son modeli ölçüyor."""
    Xtr, ytr, Xte, yte = X[is_train], y[is_train], X[~is_train], y[~is_train]
    folds, preds, inner = [], [], []
    for name in models_fn():
        for seed in seeds:
            clf, grid = models_fn(seed)[name]
            gs = _search(clf, grid, seed, dataset, n_jobs=n_jobs, pipe_kwargs=pipe_kwargs)
            elapsed, n_warn = _fit(gs, Xtr, ytr)
            y_pred, y_score = gs.predict(Xte), continuous_score(gs, Xte)
            folds.append({"method": name, "seed": seed, **compute_metrics(yte, y_pred, y_score),
                          "best_params": str(gs.best_params_), **_best_inner(gs),
                          "fit_time_s": elapsed, "not_converged": n_warn})
            preds += [{"method": name, "seed": seed, "id": i, "y_true": t, "y_pred": p, "score": s}
                      for i, t, p, s in zip(ids[~is_train], yte, y_pred, y_score)]
            inner += _inner_table(gs, method=name, seed=seed)
            print(f"  [38/34] {name} seed={seed} bitti ({elapsed:.1f} s)", flush=True)
    return pd.DataFrame(folds), pd.DataFrame(preds), pd.DataFrame(inner)


def fix_k_in_grid(grid, k):
    """k-performans eğrisi için: gen sayısını sabitleyip aramadan çıkarıyoruz, öbür ayarlar aranmaya devam ediyor."""
    if isinstance(grid, list):
        return [fix_k_in_grid(g, k) for g in grid]
    return {**{key: v for key, v in grid.items() if key != "select__k"}, "select__k": [k]}


def run_nested_cv(X, y, ids, dataset="golub", seeds=SEEDS, n_outer=5, pipe_kwargs=None, fix_k=None,
                  verbose=True, models_fn=get_models, n_jobs=-1, random_spaces=None):
    """(b) Nested CV. Dış katlar seed başına bir kez oluşturuluyor ve üç yöntemde AYNI katlar kullanılıyor;
    böylece yöntemleri kat kat eşleştirip istatistiksel olarak karşılaştırabiliyoruz.
    Ablasyonlarda da aynı fonksiyonu kullanıyoruz: pipe_kwargs bir ön işleme adımını kapatıyor,
    fix_k ise gen sayısını sabitliyor. Böylece ablasyon da ana deneyle birebir aynı protokolde."""
    folds, preds, inner = [], [], []
    for seed in seeds:
        outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
        for f, (tr, te) in enumerate(outer.split(X, y)):
            # models_fn: ana üç yöntem (get_models) ya da bonus modeller (get_bonus_models).
            # n_jobs: GPU kullanan bonus modellerde 1 (aynı ekran kartını 12 süreç paylaşmasın)
            for name, (clf, grid) in models_fn(seed).items():
                if fix_k is not None:
                    grid = fix_k_in_grid(grid, fix_k)
                gs = _search(clf, grid, seed, dataset, n_jobs=n_jobs, pipe_kwargs=pipe_kwargs,
                             random_space=None if random_spaces is None else random_spaces[name])
                elapsed, n_warn = _fit(gs, X[tr], y[tr])
                y_pred, y_score = gs.predict(X[te]), continuous_score(gs, X[te])
                folds.append({"method": name, "seed": seed, "fold": f,
                              "n_train": len(tr), "n_test": len(te),
                              **compute_metrics(y[te], y_pred, y_score),
                              "best_params": str(gs.best_params_), **_best_inner(gs),
                              "fit_time_s": elapsed, "not_converged": n_warn})
                preds += [{"method": name, "seed": seed, "fold": f, "id": i,
                           "y_true": t, "y_pred": p, "score": s}
                          for i, t, p, s in zip(ids[te], y[te], y_pred, y_score)]
                inner += _inner_table(gs, method=name, seed=seed, fold=f)
            if verbose:
                print(f"  [nested] seed={seed} kat={f} bitti", flush=True)
    return pd.DataFrame(folds), pd.DataFrame(preds), pd.DataFrame(inner)
