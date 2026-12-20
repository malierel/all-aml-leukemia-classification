"""Yönergenin zorunlu tuttuğu metrikler ve güven aralıkları.

Pozitif sınıf AML (=1). Yani Recall (duyarlılık) = AML hastalarının kaçını yakaladık,
Specificity (özgüllük) = ALL hastalarının kaçını doğru ALL dedik.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]


def continuous_score(model, X):
    """ROC-AUC için sınıf etiketi değil, sürekli bir skor lazım.
    Olasılık verebilen modellerde AML olasılığını, SVM'de ise karar sınırına uzaklığı kullanıyoruz.
    (SVM'de olasılık için ayrıca iç CV yapan Platt ölçeklemesi gerekirdi; AUC için sıralama yeterli.)"""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compute_metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        # Hiç AML tahmini yoksa precision tanımsız; 0 sayıyoruz (en kötü durum), uyarı vermesin
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if len(set(y_true)) == 2 else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return out


def corrected_ci(scores, n_train, n_test, alpha=0.05):
    """Tekrarlı CV skorları için %95 güven aralığı (Nadeau & Bengio 2003 düzeltmesi).

    Neden düzeltme? CV katlarının eğitim kısımları büyük ölçüde aynı hastalardan oluşuyor, yani 25 kat
    birbirinden bağımsız 25 deney değil. Düz t-aralığı bu yüzden gereğinden dar çıkar.
    Düzeltme varyansı (1/J + n_test/n_train) ile çarparak aralığı genişletiyor."""
    s = np.asarray(scores, dtype=float)
    s = s[~np.isnan(s)]
    J = len(s)
    var = s.var(ddof=1) * (1 / J + n_test / n_train)
    half = stats.t.ppf(1 - alpha / 2, J - 1) * np.sqrt(var)
    return s.mean() - half, s.mean() + half


def _fast_metrics(y, p, s):
    """compute_metrics'in numpy ile hızlı hali (bootstrap'te on binlerce kez çağrılıyor).
    Sonuçlar sklearn'le aynı; AUC'yi Mann–Whitney sıra formülüyle hesaplıyoruz."""
    tp = np.sum((p == 1) & (y == 1)); tn = np.sum((p == 0) & (y == 0))
    fp = np.sum((p == 1) & (y == 0)); fn = np.sum((p == 0) & (y == 1))
    rec = tp / (tp + fn); spec = tn / (tn + fp)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    ranks = stats.rankdata(s)
    n1, n0 = np.sum(y == 1), np.sum(y == 0)
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return {"accuracy": (tp + tn) / len(y), "balanced_accuracy": (rec + spec) / 2, "precision": prec,
            "recall": rec, "specificity": spec, "f1": f1, "roc_auc": auc}


def bootstrap_ci(y_true, runs, n_boot=2000, seed=42, alpha=0.05):
    """Tek bir test seti (38/34 bölmesindeki 34 hasta) için güven aralığı.
    Test hastalarını yerine koyarak yeniden örnekleyip metriği tekrar tekrar hesaplıyoruz;
    ortadaki %95'lik dilim aralığımız oluyor. 34 hastayla aralığın ne kadar geniş olduğunu görmek önemli.

    runs: her seed'in (y_pred, y_score) tahminleri. Her yeniden örneklemede aynı hastaları bütün seed'lere
    uygulayıp metriğin seed ortalamasını alıyoruz; böylece aralık tablodaki ortalamayla aynı şeyi ölçüyor."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    runs = [(np.asarray(p), np.asarray(s)) for p, s in runs]
    vals = {k: [] for k in METRICS}
    for _ in range(n_boot):
        i = rng.integers(0, len(y_true), len(y_true))
        if len(set(y_true[i])) < 2:
            continue  # tek sınıflı örneklemde AUC/specificity tanımsız
        per_seed = [_fast_metrics(y_true[i], p[i], s[i]) for p, s in runs]
        for k in METRICS:
            vals[k].append(np.mean([m[k] for m in per_seed]))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {k: tuple(np.percentile(v, q)) for k, v in vals.items()}
