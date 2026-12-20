"""Öğrenme eğrileri ve model yorumlanabilirliği (hangi genler karar veriyor?).

- Öğrenme eğrisi: eğitim hastası sayısı arttıkça eğitim ve doğrulama skorunun nasıl değiştiği.
  İki eğri arasındaki açıklık aşırı öğrenmeyi, doğrulama eğrisinin hâlâ yükselmesi "daha çok veri
  işe yarardı" durumunu gösteriyor. (Yönergedeki train/validation eğrisi isteğinin klasik ML karşılığı;
  epoch'a göre loss eğrisi B1 bonusundaki MLP için çizilecek.)
- Seçim kararlılığı: nested CV'nin 25 dış eğitim katının her birinde Welch ile seçilen 50 genin
  hangileri kaç katta seçildi? Hep seçilen genler veri bölünmesine bağlı değil, gerçekten güçlü sinyal.
- Permutation importance: 38/34 bölmesindeki son modelde bir geni test hastaları arasında karıştırınca
  AUC ne kadar düşüyor? Modelin o gene ne kadar dayandığını ölçüyor. Model seçimi bittikten sonra
  yapılıyor; test seti burada yalnızca yorum için kullanılıyor, hiçbir seçime geri dönmüyor.
"""
import ast

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, learning_curve

from src.config import SEED, SEEDS
from src.experiments import _search
from src.load_golub import load_split
from src.metrics import continuous_score
from src.models import get_models
from src.pipeline import build_pipeline


def gene_descriptions():
    """Prob kimliği -> gen açıklaması (Golub CSV'sindeki 'Gene Description' sütunu)."""
    _, _, _, info = load_split("train")
    return info.set_index("Gene Accession Number")["Gene Description"]


def most_chosen_params(nested_folds, method):
    """Nested CV'de en sık seçilen ayar: öğrenme eğrisinde modeli bu ayarla sabitliyoruz."""
    s = nested_folds[nested_folds.method == method]["best_params"].value_counts().index[0]
    return ast.literal_eval(s)


def run_learning_curves(X, y, nested_folds):
    rows = []
    for name, (clf, _) in get_models(SEED).items():
        params = most_chosen_params(nested_folds, name)
        pipe = build_pipeline(clf).set_params(**params)
        for seed in SEEDS:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            # shuffle=True: alt kümeler rastgele seçilsin, yoksa ilk n hasta hep aynı sınıftan gelebilir
            sizes, tr, va = learning_curve(pipe, X, y, cv=cv, scoring="balanced_accuracy",
                                           train_sizes=np.linspace(0.35, 1.0, 6), shuffle=True,
                                           random_state=seed, n_jobs=-1)
            for n, a, b in zip(sizes, tr.mean(1), va.mean(1)):
                rows.append({"method": name, "seed": seed, "n_train": n, "train": a, "valid": b,
                             "params": str(params)})
    return pd.DataFrame(rows)


def selection_stability(X, y, cols, k=50):
    """25 dış eğitim katında seçilen genlerin sıklığı (sınıflandırıcıdan bağımsız, yalnızca seçim adımı)."""
    counts = pd.Series(0, index=cols)
    n = 0
    for seed in SEEDS:
        for tr, _ in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
            pipe = build_pipeline(None, k=k)[:-1].fit(X[tr], y[tr])  # sınıflandırıcısız zincir
            chosen = np.flatnonzero(pipe["filter"].mask_)[pipe["select"].get_support(indices=True)]
            counts.iloc[chosen] += 1
            n += 1
    return counts, n


def model_importance(clf):
    """Modelin kendi önem ölçüsü, seçilen genlerin toplamı 1 olacak şekilde.
    LR ve doğrusal SVM: |katsayı| (genler z-skorlu olduğu için katsayılar karşılaştırılabilir).
    RO: Gini (impurity) önemi. RBF SVM'in gen başına katsayısı yok -> None (yalnız permutation)."""
    if hasattr(clf, "feature_importances_"):
        w = clf.feature_importances_
    elif getattr(clf, "kernel", "linear") == "linear" and hasattr(clf, "coef_"):
        w = np.abs(np.ravel(clf.coef_))
    else:
        return None
    return w / w.sum() if w.sum() > 0 else w


def permutation_importance_fixed(X, y, is_train, cols, n_repeats=50, seed=SEED):
    """Her yöntem için 38'de seçilen son model; 34 testte gen başına permutation importance (AUC düşüşü).
    Sadece modelin seçtiği k gen karıştırılıyor: filtrelenen/seçilmeyen genler modele hiç girmediği için
    önemleri tanım gereği sıfır."""
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte = X[is_train], y[is_train], X[~is_train], y[~is_train]
    rows = []
    for name, (clf, grid) in get_models(seed).items():
        gs = _search(clf, grid, seed, "golub").fit(Xtr, ytr)
        pipe = gs.best_estimator_
        chosen = np.flatnonzero(pipe["filter"].mask_)[pipe["select"].get_support(indices=True)]
        base = roc_auc_score(yte, continuous_score(pipe, Xte))
        model_imp = model_importance(pipe["clf"])
        for pos, j in enumerate(chosen):
            drops = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                drops.append(base - roc_auc_score(yte, continuous_score(pipe, Xp)))
            rows.append({"method": name, "probe": cols[j], "importance": np.mean(drops),
                         "model_importance": np.nan if model_imp is None else model_imp[pos],
                         "importance_std": np.std(drops), "base_auc": base, "k": len(chosen),
                         "params": str(gs.best_params_)})
    return pd.DataFrame(rows)
