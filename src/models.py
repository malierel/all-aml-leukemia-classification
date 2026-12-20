"""Karşılaştırdığımız üç yöntem ve her birinin hiperparametre arama uzayı.

Ara raporda bu üçünü seçmiştik:
- Elastic-Net lojistik regresyon: doğrusal, yorumlanabilir; L1 kısmı gereksiz genlerin ağırlığını sıfırlıyor.
- SVM (doğrusal ve RBF): Golub literatüründe en çok kullanılan yöntem (Furey 2000, Guyon 2002).
- Rastgele Orman: doğrusal olmayan ilişkileri yakalıyor, ölçeklemeye duyarsız, gen önem skoru veriyor.

Üçünde de class_weight="balanced": ALL/AML oranı yaklaşık 65/35. Bunu vermezsek model azınlık sınıfı
(AML) daha ucuza harcıyor. "balanced" her hatayı sınıfın sıklığıyla ters orantılı ağırlıklandırıyor.

Arama uzaylarını bilerek küçük tuttuk: iç döngüde 38 ya da ~58 hasta var, çok geniş bir ızgara bu kadar az
veride "şansa iyi çıkan" ayarı seçmeye (iç döngüde aşırı öğrenme) yol açar. Ayrıca her değer
"basitten karmaşığa" sıralı: GridSearchCV eşit skorda listede ilk gelen ayarı seçiyor, yani beraberlikte
daha basit model kazanıyor.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.config import SEED

# Seçilecek gen sayısı (k). Golub 50 gen kullanmıştı; daha az ve daha çok geni de deniyoruz.
K_GRID = [10, 50, 200]


def get_models(seed=SEED):
    """Her yöntem için (sınıflandırıcı, arama uzayı) döndürüyor.
    Arama uzayındaki anahtarlar Pipeline adımlarına göre: 'select__k' seçilen gen sayısı, 'clf__...' modelin ayarı."""
    return {
        "ElasticNet-LR": (
            LogisticRegression(penalty="elasticnet", solver="saga", class_weight="balanced",
                               max_iter=5000, random_state=seed),
            {
                "select__k": K_GRID,
                # C küçüldükçe ceza büyüyor, model sadeleşiyor (logaritmik ölçekte 0,01 ... 100)
                "clf__C": list(np.logspace(-2, 2, 5)),
                # 0'a yakın: ridge gibi (tüm genler küçük ağırlık), 1'e yakın: lasso gibi (az gen, seyrek)
                "clf__l1_ratio": [0.1, 0.5, 0.9],
            },
        ),
        "SVM": (
            SVC(class_weight="balanced", random_state=seed),
            [
                {"select__k": K_GRID, "clf__kernel": ["linear"],
                 "clf__C": list(np.logspace(-3, 1, 5))},
                {"select__k": K_GRID, "clf__kernel": ["rbf"],
                 "clf__C": list(np.logspace(-1, 2, 4)),
                 # gamma büyüdükçe karar sınırı kıvrımlı hale geliyor (aşırı öğrenme riski artıyor)
                 "clf__gamma": [0.001, 0.01, 0.1]},
            ],
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   # n_jobs=1: paralelliği zaten GridSearchCV yapıyor; içte de paralel
                                   # çalıştırırsak işlemciler birbirini bekleyip yavaşlıyor
                                   random_state=seed, n_jobs=1),
            {
                "select__k": K_GRID,
                # Her bölünmede bakılan gen oranı: az olursa ağaçlar birbirinden daha farklı olur
                "clf__max_features": ["sqrt", 0.3],
                # Yapraktaki en az örnek: büyüdükçe ağaçlar sığlaşır, varyans düşer
                "clf__min_samples_leaf": [1, 3],
            },
        ),
    }


# ---- Randomized Search için sürekli arama uzayları (yönerge 6.4: arama yöntemleri denenmeli) ----
# Grid'de C gibi ayarlara yalnızca 4-5 sabit değer verebiliyoruz. Randomized Search ise aynı bütçeyle
# (aynı sayıda aday) değerleri sürekli bir dağılımdan çekiyor, yani aralığın arasını da deneyebiliyor.
# Bergstra & Bengio (2012): ayarlardan yalnızca birkaçı önemliyse rastgele arama daha verimli.
# k için ızgaradan daha geniş bir liste veriyoruz (5 ... 500); 500, TabPFN'in de sınırı.
K_RANDOM = [5, 10, 20, 50, 100, 200, 500]


def get_random_spaces():
    """Her yöntem için Randomized Search dağılımları. loguniform: 0,01 ile 100 arasını logaritmik
    ölçekte eşit olasılıkla tarıyor (C'nin etkisi çarpımsal olduğu için)."""
    from scipy.stats import loguniform, randint, uniform
    return {
        "ElasticNet-LR": {"select__k": K_RANDOM, "clf__C": loguniform(1e-2, 1e2),
                          "clf__l1_ratio": uniform(0.05, 0.9)},
        "SVM": [{"select__k": K_RANDOM, "clf__kernel": ["linear"], "clf__C": loguniform(1e-3, 1e1)},
                {"select__k": K_RANDOM, "clf__kernel": ["rbf"], "clf__C": loguniform(1e-1, 1e2),
                 "clf__gamma": loguniform(1e-4, 1e0)}],
        "RandomForest": {"select__k": K_RANDOM, "clf__max_features": uniform(0.02, 0.48),
                         "clf__min_samples_leaf": randint(1, 6)},
    }
