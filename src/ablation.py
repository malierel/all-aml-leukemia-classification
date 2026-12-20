"""Ablasyon deneyleri: pipeline'daki seçimlerin sonuca etkisini ölçüyoruz (yönerge Bölüm 5, Results).

1) k-performans eğrisi: seçilen gen sayısını (k) sabitleyip, diğer ayarlar yine iç döngüde aranırken
   nested CV'yi tekrarlıyoruz. "Kaç gen yeterli?" sorusunun cevabı.
2) Ön işleme ablasyonu: kırpma+log2, ifade filtresi ve ölçeklemeyi teker teker kapatıp aynı nested CV'yi
   çalıştırıyoruz. Bir adımı kapatınca performans düşüyorsa o adım işe yarıyor demektir.
   Hangi modelin ölçeklemeye duyarlı olduğunu da burada görüyoruz (yönerge 6.1).

İki deney de ana deneyle aynı dış katları, aynı seed'leri ve aynı arama uzayını kullanıyor.
"""
import pandas as pd

from src.experiments import run_nested_cv

K_CURVE = [5, 10, 20, 50, 100, 200, 500, 1000]

VARIANTS = {
    "kırpma+log2 yok": {"cliplog": False},
    "ifade filtresi yok": {"expr_filter": False},
    "ölçekleme yok": {"scale": False},
}


# Öznitelik seçimi türü (yönerge 6.1: filtre, gömülü, PCA). "Welch" ana deneyin kendisi.
SELECTORS = {"L1 (gömülü)": "l1", "PCA": "pca"}


def run_selector_ablation(X, y, ids):
    out = []
    for name, sel in SELECTORS.items():
        folds, _, _ = run_nested_cv(X, y, ids, pipe_kwargs={"selector": sel}, verbose=False)
        out.append(folds.assign(selector=name))
        print(f"  [seçici] {name} bitti", flush=True)
    return pd.concat(out, ignore_index=True)


def run_k_curve(X, y, ids):
    out = []
    for k in K_CURVE:
        folds, _, _ = run_nested_cv(X, y, ids, fix_k=k, verbose=False)
        out.append(folds.assign(k=k))
        print(f"  [k-eğrisi] k={k} bitti", flush=True)
    return pd.concat(out, ignore_index=True)


def run_preproc_ablation(X, y, ids):
    out = []
    for name, kw in VARIANTS.items():
        folds, _, _ = run_nested_cv(X, y, ids, pipe_kwargs=kw, verbose=False)
        out.append(folds.assign(variant=name))
        print(f"  [ablasyon] {name} bitti", flush=True)
    return pd.concat(out, ignore_index=True)


def run_search_ablation(X, y, ids):
    """Grid yerine Randomized Search: aynı dış katlar, aynı aday sayısı, sürekli arama uzayı."""
    from src.models import get_random_spaces
    folds, _, _ = run_nested_cv(X, y, ids, random_spaces=get_random_spaces(), verbose=False)
    print("  [arama] Randomized bitti", flush=True)
    return folds.assign(search="Randomized")


# GSE7186 (B4): eksik değer doldurma yöntemi. Ana deney medyan; sonuçlara bakmadan önce seçildi.
IMPUTERS = {"ortalama (modül)": "mean", "KNN (k=5)": "knn"}


def run_impute_ablation(X, y, ids):
    out = []
    for name, kind in IMPUTERS.items():
        folds, _, _ = run_nested_cv(X, y, ids, dataset="gse7186", pipe_kwargs={"impute": kind}, verbose=False)
        out.append(folds.assign(imputer=name))
        print(f"  [imputasyon] {name} bitti", flush=True)
    return pd.concat(out, ignore_index=True)
