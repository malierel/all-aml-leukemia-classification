# Model Deneyleri — Sonuçlar (Final)

Bu dosya `python scripts/run_models.py` ile her seferinde baştan yazılır; her sayı koddan gelir.

## 1. Sızıntısız pipeline ve sızıntı kontrolü

Zincir (`src/pipeline.py`): ClipLog2 (20–16.000 kırpma + log2) → ExpressedFilter (eğitim katındaki
hastaların ≥%10'unda tabanın üstünde) → StandardScaler → SelectKBest (Welch |t|) → sınıflandırıcı.
Öğrenen her adım Pipeline içinde; yalnızca eğitim katında fit edilir. AFFX kontrol probları dışarıda.

| Bulgu | Sayı | Kaynak |
|---|---|---|
| 38 eğitim hastasında filtre sonrası gen sayısı | 6100 | `src/leakage_check.py` |
| Test seti tahmini filtre/ölçek/seçim kararlarını değiştirdi mi | Hayır | `src/leakage_check.py` |
| 38 eğitimle seçilen 50 gen ile 72 hastanın tümüyle seçilen 50 genin ortağı | 21 / 50 | `src/leakage_check.py` |
| Rastgele etiket, doğru pipeline (seçim kat içinde), ROC-AUC | 0,418 ± 0,041 | `src/leakage_check.py` (5 permütasyon, 5×5 CV, k=50) |
| Rastgele etiket, sızıntılı yol (seçim tüm 72 hastada), ROC-AUC | 0,911 ± 0,039 | `src/leakage_check.py` |

## 2. Arama uzayları (`src/models.py`)

| Yöntem | Aday ayar sayısı | Izgara |
|---|---|---|
| ElasticNet-LR | 45 | `{'select__k': [10, 50, 200], 'clf__C': [0.01, 0.1, 1.0, 10.0, 100.0], 'clf__l1_ratio': [0.1, 0.5, 0.9]}` |
| SVM | 51 | `[{'select__k': [10, 50, 200], 'clf__kernel': ['linear'], 'clf__C': [0.001, 0.01, 0.1, 1.0, 10.0]}, {'select__k': [10, 50, 200], 'clf__kernel': ['rbf'], 'clf__C': [0.1, 1.0, 10.0, 100.0], 'clf__gamma': [0.001, 0.01, 0.1]}]` |
| RandomForest | 12 | `{'select__k': [10, 50, 200], 'clf__max_features': ['sqrt', 0.3], 'clf__min_samples_leaf': [1, 3]}` |

Tüm yöntemlerde `class_weight="balanced"`. Arama: Grid Search; iç döngü 5 katlı tabakalı CV. Seçim kuralı: en yüksek Balanced Accuracy, eşitlikte ROC-AUC, o da eşitse ızgarada önce gelen (daha basit) ayar (`src/experiments.py: pick_best`).

## 3. Golub sabit 38/34 bölme

Model seçimi 38 eğitim hastasında (iç CV), ölçüm 34 test hastasında tek seferde. Değerler 5 seed üzerinden ortalama ± std; köşeli parantez: 34 test hastası üzerinde %95 bootstrap Gİ (2.000 örnekleme, seed ortalaması).

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,971 ± 0,000 [0,91–1,00] | 0,964 ± 0,000 [0,88–1,00] | 1,000 ± 0,000 [1,00–1,00] | 0,929 ± 0,000 [0,75–1,00] | 1,000 ± 0,000 [1,00–1,00] | 0,963 ± 0,000 [0,86–1,00] | 0,997 ± 0,002 [0,98–1,00] |
| SVM | 0,947 ± 0,013 [0,86–1,00] | 0,944 ± 0,011 [0,85–1,00] | 0,943 ± 0,032 [0,82–1,00] | 0,929 ± 0,000 [0,75–1,00] | 0,960 ± 0,022 [0,87–1,00] | 0,935 ± 0,015 [0,81–1,00] | 0,996 ± 0,000 [0,98–1,00] |
| RandomForest | 0,906 ± 0,013 [0,79–0,99] | 0,886 ± 0,016 [0,76–0,99] | 1,000 ± 0,000 [1,00–1,00] | 0,771 ± 0,032 [0,53–0,98] | 1,000 ± 0,000 [1,00–1,00] | 0,871 ± 0,021 [0,69–0,99] | 0,994 ± 0,005 [0,97–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| ElasticNet-LR | 100 | 0 | 5 | 65 |
| SVM | 96 | 4 | 5 | 65 |
| RandomForest | 100 | 0 | 16 | 54 |

En sık seçilen ayarlar (seçilme sayısı):

- ElasticNet-LR: {"{'clf__C': 0.1, 'clf__l1_ratio': 0.1, 'select__k': 50}": 4, "{'clf__C': 0.1, 'clf__l1_ratio': 0.1, 'select__k': 200}": 1}
- SVM: {"{'clf__C': 0.001, 'clf__kernel': 'linear', 'select__k': 50}": 4, "{'clf__C': 0.01, 'clf__kernel': 'linear', 'select__k': 50}": 1}
- RandomForest: {"{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1, 'select__k': 10}": 3, "{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1, 'select__k': 200}": 1, "{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 3, 'select__k': 200}": 1}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsama uyarısı (toplam) |
|---|---|---|
| ElasticNet-LR | 3,3 | 0 |
| SVM | 1,1 | 0 |
| RandomForest | 3,3 | 0 |

## 4. Golub nested CV (72 hasta)

Dış döngü 5 katlı tabakalı CV × 5 seed = 25 dış kat; iç döngü 5 katlı CV ile ayar. Değerler dış katlar üzerinden ortalama ± std; köşeli parantez: Nadeau–Bengio düzeltmeli %95 Gİ.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,958 ± 0,050 [0,90–1,00] | 0,955 ± 0,062 [0,89–1,00] | 0,945 ± 0,082 [0,85–1,00] | 0,944 ± 0,123 [0,81–1,00] | 0,965 ± 0,052 [0,91–1,00] | 0,938 ± 0,079 [0,85–1,00] | 0,991 ± 0,014 [0,98–1,00] |
| SVM | 0,961 ± 0,036 [0,92–1,00] | 0,961 ± 0,039 [0,92–1,00] | 0,940 ± 0,082 [0,85–1,00] | 0,960 ± 0,082 [0,87–1,00] | 0,961 ± 0,053 [0,90–1,00] | 0,945 ± 0,050 [0,89–1,00] | 0,995 ± 0,011 [0,98–1,00] |
| RandomForest | 0,958 ± 0,058 [0,89–1,00] | 0,945 ± 0,073 [0,86–1,00] | 0,975 ± 0,069 [0,90–1,00] | 0,904 ± 0,131 [0,76–1,00] | 0,987 ± 0,037 [0,95–1,00] | 0,934 ± 0,091 [0,83–1,00] | 0,992 ± 0,020 [0,97–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| ElasticNet-LR | 227 | 8 | 7 | 118 |
| SVM | 226 | 9 | 5 | 120 |
| RandomForest | 232 | 3 | 12 | 113 |

En sık seçilen ayarlar (seçilme sayısı):

- ElasticNet-LR: {"{'clf__C': 0.01, 'clf__l1_ratio': 0.1, 'select__k': 10}": 7, "{'clf__C': 0.01, 'clf__l1_ratio': 0.1, 'select__k': 50}": 7, "{'clf__C': 100.0, 'clf__l1_ratio': 0.1, 'select__k': 10}": 2}
- SVM: {"{'clf__C': 0.001, 'clf__kernel': 'linear', 'select__k': 200}": 11, "{'clf__C': 0.1, 'clf__gamma': 0.1, 'clf__kernel': 'rbf', 'select__k': 10}": 2, "{'clf__C': 0.001, 'clf__kernel': 'linear', 'select__k': 50}": 2}
- RandomForest: {"{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1, 'select__k': 50}": 8, "{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1, 'select__k': 10}": 8, "{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 3, 'select__k': 200}": 5}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsama uyarısı (toplam) |
|---|---|---|
| ElasticNet-LR | 3,6 | 0 |
| SVM | 1,7 | 0 |
| RandomForest | 3,6 | 0 |

## 5. Ablasyon: iç döngü seçim ölçütü (nested CV, 25 dış kat)

| Yöntem | İç ölçüt | BalAcc | Rec(Sens) | AUC |
|---|---|---|---|---|
| ElasticNet-LR | yalnız AUC | 0,951 ± 0,066 | 0,936 ± 0,125 | 0,994 ± 0,012 |
| ElasticNet-LR | BalAcc → AUC | 0,955 ± 0,062 | 0,944 ± 0,123 | 0,991 ± 0,014 |
| SVM | yalnız AUC | 0,768 ± 0,151 | 0,584 ± 0,305 | 0,993 ± 0,012 |
| SVM | BalAcc → AUC | 0,961 ± 0,039 | 0,960 ± 0,082 | 0,995 ± 0,011 |
| RandomForest | yalnız AUC | 0,933 ± 0,078 | 0,888 ± 0,142 | 0,992 ± 0,020 |
| RandomForest | BalAcc → AUC | 0,945 ± 0,073 | 0,904 ± 0,131 | 0,992 ± 0,020 |
