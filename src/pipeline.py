"""Sızıntısız ön işleme + öznitelik seçimi + sınıflandırıcı zinciri (sklearn Pipeline).

Buradaki ana fikir şu: veriden bir şey "öğrenen" her adım (hangi genin ifade edildiği, genlerin ortalaması
ve standart sapması, en ayırt edici k gen) Pipeline'ın içinde duruyor. Pipeline'ı bir eğitim katında
fit edince bu adımların hepsi yalnızca o katın hastalarına bakıyor. Doğrulama/test hastaları hiçbir
karara karışmıyor. Ambroise & McLachlan (2002) tam olarak bunun yapılmadığı çalışmalarda %100'e yakın
sahte doğruluklar çıktığını göstermişti.

Zincir sırası:
  1. ClipLog2            -> [20, 16000] kırpma + log2 (yalnızca Golub; her değere tek tek uygulanır, öğrenmez)
  2. ExpressedFilter     -> eğitim katındaki hastaların en az %10'unda ifade edilen genleri tutar (öğrenir)
  3. StandardScaler      -> her geni z-skora çevirir; ortalama/std eğitim katından gelir (öğrenir)
  4. SelectKBest(Welch)  -> eğitim katında sınıfları en iyi ayıran k geni seçer (öğrenir)
  5. sınıflandırıcı
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy import stats

from src.preprocess import LOW, HIGH


class ClipLog2(BaseEstimator, TransformerMixin):
    """EDA'daki kırpma + log2 dönüşümünün Pipeline'a uyan hali.
    fit hiçbir şey öğrenmiyor; sadece sklearn'ün beklediği arayüzü sağlıyor."""

    def __init__(self, low=LOW, high=HIGH):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log2(np.clip(np.asarray(X, dtype=float), self.low, self.high))


class ExpressedFilter(BaseEstimator, TransformerMixin):
    """Hiç ifade edilmeyen genleri atıyoruz.

    Kırpmadan sonra 20'nin altındaki her şey log2(20)'ye eşitlendi. Bir gen hastaların neredeyse
    hepsinde bu tabanda duruyorsa o gen bize bilgi vermiyor, sadece gürültü ekliyor.
    Eşiği %10 tuttuk, çünkü AML eğitim setinin yaklaşık %29'u: yalnızca AML'de açılan bir gen
    %50 gibi yüksek bir eşikle yanlışlıkla atılırdı.
    floor=None verilirse (MILE gibi zaten normalize edilmiş veride) yalnızca sabit genler atılır.
    """

    def __init__(self, floor=float(np.log2(LOW)), min_frac=0.10):
        self.floor = floor
        self.min_frac = min_frac

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        not_constant = X.max(axis=0) > X.min(axis=0)
        if self.floor is None:
            self.mask_ = not_constant
        else:
            # Tabanın biraz üstünü "ifade edildi" sayıyoruz (kayan nokta hatasına karşı küçük pay)
            expressed = (X > self.floor + 1e-9).mean(axis=0) >= self.min_frac
            self.mask_ = expressed & not_constant
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.mask_]


def welch_score(X, y):
    """SelectKBest için Welch t-testi: skor |t|, yanında p değeri.

    sklearn'ün hazır f_classif'i iki sınıfta varyansları eşit sayan t-testine denk geliyor.
    EDA'da da Welch kullanmıştık (ALL 27, AML 11; varyanslar eşit değil), tutarlı olsun diye aynısı.
    """
    y = np.asarray(y)
    # Neredeyse sabit genlerde scipy "hassasiyet kaybı" uyarısı veriyor; bu genler zaten düşük skor
    # alıyor, ekranı uyarıyla doldurmasın diye susturuyoruz
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t, p = stats.ttest_ind(X[y == 1], X[y == 0], equal_var=False)
    t = np.nan_to_num(t, nan=0.0)  # iki sınıfta da sabit kalan gen olursa skoru 0 olsun
    p = np.nan_to_num(p, nan=1.0)
    return np.abs(t), p


def build_pipeline(clf, k=50, dataset="golub", cliplog=True, expr_filter=True, scale=True):
    """Bir sınıflandırıcıyı ön işleme zincirine takıp tek bir model haline getiriyor.

    dataset="golub" -> ham MAS5 değerler, kırpma + log2 gerekli.
    dataset="mile"  -> veri zaten quantile normalize (EDA 7. adım), kırpma/log yok.
    cliplog / expr_filter / scale: ablasyon için adımları tek tek kapatabiliyoruz. Kapatılan adımın yerine
    hiçbir şey konmuyor (sabit genleri atan en basit filtre hariç; sabit gen t-testinde 0/0 verir).
    """
    steps = []
    if dataset == "golub" and cliplog:
        steps.append(("cliplog", ClipLog2()))
    if dataset == "golub" and expr_filter:
        # Kırpma kapalıysa taban log2(20) değil 20 olur; eşiği ona göre veriyoruz
        steps.append(("filter", ExpressedFilter(floor=float(np.log2(LOW)) if cliplog else float(LOW))))
    else:
        steps.append(("filter", ExpressedFilter(floor=None)))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps += [
        ("select", SelectKBest(welch_score, k=k)),
        ("clf", clf),
    ]
    return Pipeline(steps)
