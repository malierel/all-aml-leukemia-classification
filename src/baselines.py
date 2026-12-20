"""Taban çizgileri (baseline): kendi yöntemlerimizi neyle kıyaslıyoruz?

1) "DT-modül": ders modülündeki adımların aynısı. Ham değerler (kırpma/log yok, filtre yok, ölçekleme yok,
   gen seçimi yok), varsayılan ayarlı karar ağacı. Projenin başlangıç noktası buydu.
2) "DT-pipeline": aynı karar ağacı, ama bizim sızıntısız pipeline'ımızın içinde ve iç döngüde ayarlanarak.
   1 ile 2 arasındaki fark, pipeline'ın (ön işleme + gen seçimi + ayar) katkısını gösteriyor.
3) "Golub-WV": Golub ve ark. (1999)'un orijinal yöntemi. Sinyal-gürültü oranıyla (SNR) seçilen 50 gen
   (25'i AML'de, 25'i ALL'de yüksek) ve ağırlıklı oylama. Ayarlanacak bir şeyi yok.

Üçü de ana yöntemlerle aynı katlarda, aynı metriklerle ölçülüyor.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier

from src.models import K_GRID


class GolubWeightedVoting(BaseEstimator, ClassifierMixin):
    """Golub ve ark. (1999) ağırlıklı oylama.

    Her gen için SNR: a = (μ_AML − μ_ALL) / (σ_AML + σ_ALL). En büyük pozitif 25 ve en küçük negatif 25
    gen seçiliyor. Yeni bir hastada her gen bir oy veriyor: v = a · (x − b), b = (μ_AML + μ_ALL) / 2.
    Oy pozitifse AML, negatifse ALL yönünde. Toplam oy > 0 ise AML.
    Tahmin gücü (prediction strength): PS = (V_kazanan − V_kaybeden) / (V_kazanan + V_kaybeden).
    Golub PS < 0,3 olan tahminleri "belirsiz" saymıştı; biz bunu ayrıca raporluyoruz.
    Genler fit içinde, yalnızca eğitim katından seçiliyor (sızıntı yok)."""

    def __init__(self, n_genes=50):
        self.n_genes = n_genes

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        m1, m0 = X[y == 1].mean(0), X[y == 0].mean(0)
        s1, s0 = X[y == 1].std(0, ddof=1), X[y == 0].std(0, ddof=1)
        snr = (m1 - m0) / (s1 + s0 + 1e-12)
        h = self.n_genes // 2
        order = np.argsort(snr)
        self.genes_ = np.concatenate([order[-h:], order[:h]])
        self.a_ = snr[self.genes_]
        self.b_ = ((m1 + m0) / 2)[self.genes_]
        self.classes_ = np.array([0, 1])
        return self

    def _votes(self, X):
        return self.a_ * (np.asarray(X, float)[:, self.genes_] - self.b_)

    def decision_function(self, X):
        return self._votes(X).sum(axis=1)

    def prediction_strength(self, X):
        v = self._votes(X)
        v_aml, v_all = np.clip(v, 0, None).sum(1), -np.clip(v, None, 0).sum(1)
        return np.abs(v_aml - v_all) / (v_aml + v_all)

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def get_baselines(seed=0):
    """run_nested_cv / run_fixed_split için {ad: (sınıflandırıcı, ızgara)} — get_models ile aynı biçim."""
    return {
        "DT-pipeline": (
            DecisionTreeClassifier(class_weight="balanced", random_state=seed),
            {"select__k": K_GRID,
             # Derinlik ağacın karmaşıklığı: 1 = tek gen, tek soru (bias yüksek); None = sınır yok (varyans yüksek)
             "clf__max_depth": [1, 2, 3, None],
             "clf__min_samples_leaf": [1, 3]},
        ),
        # Golub'un yönteminin kendi gen seçimi var (SNR, 50 gen); SelectKBest'i "all" ile devre dışı bırakıyoruz
        "Golub-WV": (GolubWeightedVoting(n_genes=50), {"select__k": ["all"]}),
    }


def get_module_baseline(seed=0):
    # Modüldeki gibi varsayılan karar ağacı: class_weight yok, ayar yok
    return {"DT-modül": (DecisionTreeClassifier(random_state=seed), {"select__k": ["all"]})}


# Modül taban çizgisi için pipeline adımlarını kapatıyoruz (yalnızca sabit genleri atan filtre kalıyor)
MODULE_PIPE = {"cliplog": False, "expr_filter": False, "scale": False}
