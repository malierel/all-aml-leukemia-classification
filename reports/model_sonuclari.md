# Model Deneyleri — Sonuçlar (Final)

Bu dosya `python scripts/run_models.py` ile her seferinde baştan yazılır; her sayı koddan gelir.

Pipeline diyagramı: `figures/fig01_pipeline.pdf`, `figures/fig01_pipeline_en.pdf`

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

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| ElasticNet-LR | 3,2 | 0 / 5 |
| SVM | 1,1 | 0 / 5 |
| RandomForest | 3,3 | 0 / 5 |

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

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| ElasticNet-LR | 3,3 | 0 / 25 |
| SVM | 1,5 | 0 / 25 |
| RandomForest | 3,3 | 0 / 25 |

## 5. Ablasyon: iç döngü seçim ölçütü (nested CV, 25 dış kat)

| Yöntem | İç ölçüt | BalAcc | Rec(Sens) | AUC |
|---|---|---|---|---|
| ElasticNet-LR | yalnız AUC | 0,951 ± 0,066 | 0,936 ± 0,125 | 0,994 ± 0,012 |
| ElasticNet-LR | BalAcc → AUC | 0,955 ± 0,062 | 0,944 ± 0,123 | 0,991 ± 0,014 |
| SVM | yalnız AUC | 0,768 ± 0,151 | 0,584 ± 0,305 | 0,993 ± 0,012 |
| SVM | BalAcc → AUC | 0,961 ± 0,039 | 0,960 ± 0,082 | 0,995 ± 0,011 |
| RandomForest | yalnız AUC | 0,933 ± 0,078 | 0,888 ± 0,142 | 0,992 ± 0,020 |
| RandomForest | BalAcc → AUC | 0,945 ± 0,073 | 0,904 ± 0,131 | 0,992 ± 0,020 |

## 6. İstatistiksel karşılaştırma

Nested CV: aynı 25 dış katta eşleşik karşılaştırma. Ana test Nadeau–Bengio düzeltmeli t-testi (katlar bağımsız olmadığı için); destek olarak Wilcoxon işaretli sıra testi. Üç ikili karşılaştırma için Holm düzeltmesi (`src/stats_compare.py`).

**balanced_accuracy** — Friedman χ² = 1,68, p = 0,433

| A | B | Ort. fark (A−B) | A iyi / B iyi / eşit (kat) | Düzeltmeli t | p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| ElasticNet-LR | SVM | -0,006 | 2 / 3 / 20 | -0,33 | 1,000 | 1,000 |
| ElasticNet-LR | RandomForest | 0,009 | 6 / 4 / 15 | 0,28 | 1,000 | 1,000 |
| SVM | RandomForest | 0,015 | 7 / 3 / 15 | 0,55 | 1,000 | 0,844 |

**roc_auc** — Friedman χ² = 1,36, p = 0,507

| A | B | Ort. fark (A−B) | A iyi / B iyi / eşit (kat) | Düzeltmeli t | p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| ElasticNet-LR | SVM | -0,004 | 1 / 4 / 20 | -0,56 | 1,000 | 0,885 |
| ElasticNet-LR | RandomForest | -0,001 | 3 / 5 / 17 | -0,07 | 1,000 | 1,000 |
| SVM | RandomForest | 0,003 | 3 / 3 / 19 | 0,24 | 1,000 | 1,000 |

38/34 bölmesi: 34 test hastasında ikili McNemar (kesin binom) testi, her seed ayrı; 'yalnız A doğru' = A'nın doğru, B'nin yanlış bildiği hasta sayısı.

| Seed | A | B | Yalnız A doğru | Yalnız B doğru | p (Holm) |
|---|---|---|---|---|---|
| 42 | ElasticNet-LR | RandomForest | 2 | 0 | 1,000 |
| 42 | ElasticNet-LR | SVM | 1 | 0 | 1,000 |
| 42 | RandomForest | SVM | 1 | 2 | 1,000 |
| 43 | ElasticNet-LR | RandomForest | 2 | 0 | 1,000 |
| 43 | ElasticNet-LR | SVM | 1 | 0 | 1,000 |
| 43 | RandomForest | SVM | 1 | 2 | 1,000 |
| 44 | ElasticNet-LR | RandomForest | 3 | 0 | 0,750 |
| 44 | ElasticNet-LR | SVM | 0 | 0 | 1,000 |
| 44 | RandomForest | SVM | 0 | 3 | 0,750 |
| 45 | ElasticNet-LR | RandomForest | 2 | 0 | 1,000 |
| 45 | ElasticNet-LR | SVM | 1 | 0 | 1,000 |
| 45 | RandomForest | SVM | 1 | 2 | 1,000 |
| 46 | ElasticNet-LR | RandomForest | 2 | 0 | 1,000 |
| 46 | ElasticNet-LR | SVM | 1 | 0 | 1,000 |
| 46 | RandomForest | SVM | 1 | 2 | 1,000 |

## 7. Şekiller

- `fig09_cv_kutu`: nested CV dış kat skorları (dengeli doğruluk, ROC-AUC); elmas = ortalama.
- `fig10_roc_pr`: nested CV, her seed'de 72 hastanın dış kat tahminlerinden ROC ve PR eğrisi; 5 seed ortalaması ± std. Lejanttaki AUC: seed başına birleştirilmiş tahminlerin AUC ortalaması.
- `fig11_karisiklik`: nested CV toplam karışıklık matrisi (5 seed × 72 = 360 tahmin), satır yüzdeleri.

Üretilen dosyalar: `figures/fig09_cv_kutu.pdf`, `figures/fig10_roc_pr.pdf`, `figures/fig11_karisiklik.pdf`, `figures/fig09_cv_kutu_en.pdf`, `figures/fig10_roc_pr_en.pdf`, `figures/fig11_karisiklik_en.pdf`

## 8. Ablasyon: ön işleme adımları (nested CV, 25 dış kat, aynı protokol)

| Yöntem | Tam pipeline | kırpma+log2 yok | ifade filtresi yok | ölçekleme yok |
|---|---|---|---|---|
| ElasticNet-LR | 0,955 ± 0,062 | 0,946 ± 0,061 | 0,955 ± 0,062 | 0,952 ± 0,046 |
| SVM | 0,961 ± 0,039 | 0,957 ± 0,052 | 0,961 ± 0,039 | 0,955 ± 0,042 |
| RandomForest | 0,945 ± 0,073 | 0,957 ± 0,047 | 0,945 ± 0,073 | 0,945 ± 0,073 |

Değerler dengeli doğruluk (ortalama ± std).

## 9. Ablasyon: seçilen gen sayısı k (nested CV, diğer ayarlar iç döngüde aranıyor)

| Yöntem | k=5 | k=10 | k=20 | k=50 | k=100 | k=200 | k=500 | k=1000 |
|---|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,951 | 0,952 | 0,952 | 0,957 | 0,960 | 0,960 | 0,958 | 0,963 |
| SVM | 0,945 | 0,954 | 0,944 | 0,954 | 0,963 | 0,965 | 0,965 | 0,976 |
| RandomForest | 0,961 | 0,937 | 0,955 | 0,950 | 0,962 | 0,968 | 0,968 | 0,956 |

Değerler dengeli doğruluk ortalaması (25 dış kat). Şekil: `fig12_k_egrisi`.

## 9b. Ablasyon: öznitelik seçimi türü (nested CV, 25 dış kat, aynı protokol)

Aynı k ızgarası [10, 50, 200] iç döngüde aranıyor. L1 en fazla eğitim hastası kadar gen seçebiliyor; PCA bileşen sayısı n−1 ile sınırlı (k=200 pratikte ~56).

| Yöntem | Metrik | Welch (filtre, ana) | L1 (gömülü) | PCA |
|---|---|---|---|---|
| ElasticNet-LR | BalAcc | 0,955 ± 0,062 | 0,955 ± 0,052 | 0,930 ± 0,060 |
| ElasticNet-LR | AUC | 0,991 ± 0,014 | 0,994 ± 0,012 | 0,987 ± 0,031 |
| SVM | BalAcc | 0,961 ± 0,039 | 0,950 ± 0,057 | 0,980 ± 0,041 |
| SVM | AUC | 0,995 ± 0,011 | 0,990 ± 0,017 | 0,991 ± 0,026 |
| RandomForest | BalAcc | 0,945 ± 0,073 | 0,943 ± 0,072 | 0,842 ± 0,128 |
| RandomForest | AUC | 0,992 ± 0,020 | 0,996 ± 0,011 | 0,976 ± 0,037 |

Welch ile her alternatif arasında düzeltmeli eşleştirilmiş t-testi (BalAcc, aynı 25 kat):

| Yöntem | Seçici | Ort. fark (alternatif − Welch) | p |
|---|---|---|---|
| ElasticNet-LR | L1 (gömülü) | 0,000 | 0,993 |
| ElasticNet-LR | PCA | -0,024 | 0,392 |
| SVM | L1 (gömülü) | -0,010 | 0,620 |
| SVM | PCA | 0,019 | 0,195 |
| RandomForest | L1 (gömülü) | -0,002 | 0,938 |
| RandomForest | PCA | -0,103 | 0,205 |

## 9c. Ablasyon: hiperparametre arama yöntemi (nested CV, 25 dış kat)

Randomized Search, Grid ile aynı aday sayısını (LR 45, SVM 51, RF 12) sürekli dağılımlardan çekiyor (C ve gamma log-düzgün, l1_ratio ve max_features düzgün, k ∈ {5, 10, 20, 50, 100, 200, 500}).

| Yöntem | Arama | BalAcc | AUC | Ort. süre (s) | En sık seçilen k |
|---|---|---|---|---|---|
| ElasticNet-LR | Grid | 0,955 ± 0,062 | 0,991 ± 0,014 | 3,3 | 10 (12/25) |
| ElasticNet-LR | Randomized | 0,958 ± 0,047 | 0,993 ± 0,012 | 5,1 | 5 (7/25) |
| SVM | Grid | 0,961 ± 0,039 | 0,995 ± 0,011 | 1,5 | 200 (13/25) |
| SVM | Randomized | 0,961 ± 0,047 | 0,993 ± 0,012 | 1,5 | 5 (7/25) |
| RandomForest | Grid | 0,945 ± 0,073 | 0,992 ± 0,020 | 3,3 | 10 (9/25) |
| RandomForest | Randomized | 0,947 ± 0,066 | 0,996 ± 0,011 | 3,3 | 100 (6/25) |

| Yöntem | Ort. fark BalAcc (Randomized − Grid) | Düzeltmeli t p |
|---|---|---|
| ElasticNet-LR | 0,004 | 0,834 |
| SVM | 0,000 | 1,000 |
| RandomForest | 0,002 | 0,926 |

## 10. Öğrenme eğrileri

Model en sık seçilen ayarla sabit; 5 katlı CV × 5 seed, dengeli doğruluk (`src/interpret.py`).

| Yöntem | Ayar | Eğitim (en büyük n) | Doğrulama (en küçük n) | Doğrulama (en büyük n) |
|---|---|---|---|---|
| ElasticNet-LR | `{'clf__C': 0.01, 'clf__l1_ratio': 0.1, 'select__k': 10}` | 0,984 | 0,534 (n=19) | 0,955 (n=57) |
| SVM | `{'clf__C': 0.001, 'clf__kernel': 'linear', 'select__k': 200}` | 0,999 | 0,902 (n=19) | 0,965 (n=57) |
| RandomForest | `{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1, 'select__k': 50}` | 1,000 | 0,855 (n=19) | 0,952 (n=57) |

## 11. Gen seçim kararlılığı (25 dış eğitim katı, k=50)

- Her katta seçilen gen sayısı: 22
- En az bir katta seçilen farklı gen sayısı: 126
- 25 katın hepsinde seçilen genlerden EDA'nın (yalnız 38 eğitim) Welch ilk 50'sinde olan: 10 / 22

| Prob | Seçildiği kat | Açıklama |
|---|---|---|
| M92287_at | 25 / 25 | CCND3 Cyclin D3 |
| M27891_at | 25 / 25 | CST3 Cystatin C (amyloid angiopathy and cerebral hemorrhage) |
| U46499_at | 25 / 25 | GLUTATHIONE S-TRANSFERASE; MICROSOMAL |
| M84371_rna1_s_at | 25 / 25 | CD19 gene |
| U05259_rna1_at | 25 / 25 | MB-1 gene |
| L09209_s_at | 25 / 25 | APLP2 Amyloid beta (A4) precursor-like protein 2 |
| Z49194_at | 25 / 25 | OBF-1 mRNA for octamer binding factor 1 |
| X62654_rna1_at | 25 / 25 | ME491  gene extracted from H.sapiens gene for Me491/CD63 antigen |
| M84526_at | 25 / 25 | DF D component of complement (adipsin) |
| X61587_at | 25 / 25 | ARHG Ras homolog gene family; member G (rho G) |
| M23197_at | 25 / 25 | CD33 CD33 antigen (differentiation antigen) |
| X95735_at | 25 / 25 | Zyxin |
| M19507_at | 25 / 25 | MPO Myeloperoxidase |
| M31523_at | 25 / 25 | TCF3 Transcription factor 3 (E2A immunoglobulin enhancer binding factors E12/E47) |
| Z15115_at | 25 / 25 | TOP2B Topoisomerase (DNA) II beta (180kD) |

## 12. Gen önemleri (38/34 son modeli, seed=42)

Model önemi: LR/doğrusal SVM'de |katsayı|, RO'da Gini; seçilen genler üzerinde toplam 1. Permutation importance: 34 testte genin değerlerini karıştırınca AUC düşüşü (50 tekrar).

**ElasticNet-LR** — seçilen gen: 200, test AUC: 1,000, önemi > 0 olan gen: 11

| Prob | Model önemi (pay) | AUC düşüşü (ort ± std) | 25 katta seçilme | Açıklama |
|---|---|---|---|---|
| Y12670_at | 0,021 | 0,0002 ± 0,0008 | 0 | LEPR Leptin receptor |
| M23197_at | 0,020 | 0,0002 ± 0,0008 | 25 | CD33 CD33 antigen (differentiation antigen) |
| M27891_at | 0,019 | 0,0000 ± 0,0000 | 25 | CST3 Cystatin C (amyloid angiopathy and cerebral hemorrhage) |
| M27783_s_at | 0,018 | 0,0004 ± 0,0012 | 8 | ELA2 Elastatse 2; neutrophil |
| U50136_rna1_at | 0,018 | 0,0001 ± 0,0007 | 0 | Leukotriene C4 synthase (LTC4S) gene |
| M81933_at | 0,016 | 0,0006 ± 0,0014 | 0 | CDC25A Cell division cycle 25A |
| U82759_at | 0,016 | 0,0000 ± 0,0000 | 5 | GB DEF = Homeodomain protein HoxA9 mRNA |
| M92287_at | 0,015 | 0,0003 ± 0,0010 | 25 | CCND3 Cyclin D3 |

**SVM** — seçilen gen: 50, test AUC: 0,996, önemi > 0 olan gen: 20

| Prob | Model önemi (pay) | AUC düşüşü (ort ± std) | 25 katta seçilme | Açıklama |
|---|---|---|---|---|
| Y12670_at | 0,027 | 0,0002 ± 0,0008 | 0 | LEPR Leptin receptor |
| M27783_s_at | 0,027 | 0,0042 ± 0,0028 | 8 | ELA2 Elastatse 2; neutrophil |
| M27891_at | 0,024 | 0,0002 ± 0,0008 | 25 | CST3 Cystatin C (amyloid angiopathy and cerebral hemorrhage) |
| M23197_at | 0,024 | 0,0003 ± 0,0010 | 25 | CD33 CD33 antigen (differentiation antigen) |
| M19507_at | 0,024 | 0,0016 ± 0,0022 | 25 | MPO Myeloperoxidase |
| U22376_cds2_s_at | 0,024 | 0,0000 ± 0,0000 | 13 | C-myb gene extracted from Human (c-myb) gene; complete primary cds; and five complete alternatively spliced cds |
| M81933_at | 0,023 | 0,0004 ± 0,0011 | 0 | CDC25A Cell division cycle 25A |
| X85116_rna1_s_at | 0,023 | 0,0002 ± 0,0008 | 5 | Epb72 gene exon 1 |

**RandomForest** — seçilen gen: 200, test AUC: 1,000, önemi > 0 olan gen: 69

| Prob | Model önemi (pay) | AUC düşüşü (ort ± std) | 25 katta seçilme | Açıklama |
|---|---|---|---|---|
| X95735_at | 0,054 | 0,0012 ± 0,0017 | 25 | Zyxin |
| M55150_at | 0,042 | 0,0007 ± 0,0014 | 17 | FAH Fumarylacetoacetate |
| M27891_at | 0,039 | 0,0007 ± 0,0014 | 25 | CST3 Cystatin C (amyloid angiopathy and cerebral hemorrhage) |
| U46499_at | 0,036 | 0,0046 ± 0,0035 | 25 | GLUTATHIONE S-TRANSFERASE; MICROSOMAL |
| L09209_s_at | 0,035 | 0,0010 ± 0,0016 | 25 | APLP2 Amyloid beta (A4) precursor-like protein 2 |
| M31166_at | 0,033 | 0,0009 ± 0,0019 | 0 | PTX3 Pentaxin-related gene; rapidly induced by IL-1 beta |
| X62654_rna1_at | 0,026 | 0,0011 ± 0,0017 | 25 | ME491  gene extracted from H.sapiens gene for Me491/CD63 antigen |
| X70297_at | 0,025 | 0,0004 ± 0,0011 | 3 | CHRNA7 Cholinergic receptor; nicotinic; alpha polypeptide 7 |

Üretilen dosyalar: `figures/fig12_k_egrisi.pdf`, `figures/fig13_hiperparametre.pdf`, `figures/fig14_ogrenme_egrisi.pdf`, `figures/fig15_gen_onemi.pdf`, `figures/fig12_k_egrisi_en.pdf`, `figures/fig13_hiperparametre_en.pdf`, `figures/fig14_ogrenme_egrisi_en.pdf`, `figures/fig15_gen_onemi_en.pdf`

## 13. MILE nested CV (1.292 hasta, ortak 4.975 gen)

Golub ile aynı yöntemler, arama uzayı ve protokol (5 katlı dış CV × 5 seed, iç 5 katlı CV). Kırpma/log yok (veri yayımlandığı haliyle quantile normalize). Köşeli parantez: Nadeau–Bengio düzeltmeli %95 Gİ.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,986 ± 0,008 [0,98–0,99] | 0,986 ± 0,008 [0,98–0,99] | 0,980 ± 0,011 [0,97–0,99] | 0,986 ± 0,010 [0,98–1,00] | 0,985 ± 0,008 [0,98–0,99] | 0,983 ± 0,009 [0,97–0,99] | 0,997 ± 0,003 [0,99–1,00] |
| SVM | 0,984 ± 0,007 [0,98–0,99] | 0,984 ± 0,007 [0,98–0,99] | 0,977 ± 0,013 [0,96–0,99] | 0,984 ± 0,010 [0,97–0,99] | 0,983 ± 0,010 [0,97–0,99] | 0,981 ± 0,008 [0,97–0,99] | 0,997 ± 0,003 [0,99–1,00] |
| RandomForest | 0,978 ± 0,010 [0,97–0,99] | 0,978 ± 0,011 [0,97–0,99] | 0,973 ± 0,015 [0,96–0,99] | 0,975 ± 0,016 [0,96–0,99] | 0,981 ± 0,011 [0,97–0,99] | 0,974 ± 0,012 [0,96–0,99] | 0,996 ± 0,004 [0,99–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| ElasticNet-LR | 3694 | 56 | 37 | 2673 |
| SVM | 3688 | 62 | 44 | 2666 |
| RandomForest | 3677 | 73 | 68 | 2642 |

En sık seçilen ayarlar (seçilme sayısı):

- ElasticNet-LR: {"{'clf__C': 1.0, 'clf__l1_ratio': 0.1, 'select__k': 200}": 6, "{'clf__C': 10.0, 'clf__l1_ratio': 0.5, 'select__k': 200}": 4, "{'clf__C': 1.0, 'clf__l1_ratio': 0.5, 'select__k': 200}": 4}
- SVM: {"{'clf__C': 0.01, 'clf__kernel': 'linear', 'select__k': 200}": 10, "{'clf__C': 10.0, 'clf__gamma': 0.001, 'clf__kernel': 'rbf', 'select__k': 200}": 6, "{'clf__C': 0.1, 'clf__kernel': 'linear', 'select__k': 200}": 4}
- RandomForest: {"{'clf__max_features': 0.3, 'clf__min_samples_leaf': 3, 'select__k': 200}": 10, "{'clf__max_features': 0.3, 'clf__min_samples_leaf': 1, 'select__k': 200}": 5, "{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1, 'select__k': 200}": 5}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| ElasticNet-LR | 34,3 | 0 / 25 |
| SVM | 17,2 | 0 / 25 |
| RandomForest | 20,3 | 0 / 25 |

## 14. MILE istatistiksel karşılaştırma (Nadeau–Bengio t, Friedman, Wilcoxon; Holm)

**balanced_accuracy** — Friedman χ² = 15,61, p = <0,001

| A | B | Ort. fark (A−B) | A iyi / B iyi / eşit (kat) | Düzeltmeli t | p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| ElasticNet-LR | SVM | 0,002 | 16 / 5 / 4 | 0,60 | 0,556 | 0,049 |
| ElasticNet-LR | RandomForest | 0,008 | 18 / 4 / 3 | 1,61 | 0,361 | 0,003 |
| SVM | RandomForest | 0,006 | 17 / 4 / 4 | 1,37 | 0,364 | 0,004 |

**roc_auc** — Friedman χ² = 12,02, p = 0,002

| A | B | Ort. fark (A−B) | A iyi / B iyi / eşit (kat) | Düzeltmeli t | p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| ElasticNet-LR | SVM | -0,000 | 9 / 13 / 3 | -0,24 | 0,809 | 0,397 |
| ElasticNet-LR | RandomForest | 0,001 | 18 / 6 / 1 | 1,40 | 0,470 | 0,003 |
| SVM | RandomForest | 0,001 | 20 / 5 / 0 | 1,46 | 0,470 | 0,001 |

## 15. Veri setleri arası aktarım (AS2)

Model seçimi kaynak veri setinde (iç 5 katlı CV), ölçüm hedef veri setinin tamamında tek seferde. Ortak 4.975 gen. 'z' = her veri seti kendi içinde gen bazında z-skor (etiketsiz); 'ham' = z-skorsuz. 5 seed ortalaması ± std; köşeli parantez: hedef hastalar üzerinde %95 bootstrap Gİ (seed ortalaması).

**Golub (72) → MILE (1.292), z**

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,955 ± 0,008 [0,94–0,97] | 0,956 ± 0,008 [0,95–0,97] | 0,935 ± 0,015 [0,91–0,95] | 0,961 ± 0,004 [0,94–0,98] | 0,951 ± 0,012 [0,94–0,97] | 0,947 ± 0,009 [0,93–0,96] | 0,988 ± 0,003 [0,98–0,99] |
| SVM | 0,955 ± 0,006 [0,95–0,96] | 0,955 ± 0,005 [0,95–0,96] | 0,938 ± 0,015 [0,92–0,96] | 0,956 ± 0,007 [0,94–0,97] | 0,954 ± 0,012 [0,94–0,97] | 0,947 ± 0,006 [0,93–0,96] | 0,986 ± 0,003 [0,98–0,99] |
| RandomForest | 0,950 ± 0,005 [0,94–0,96] | 0,946 ± 0,006 [0,93–0,96] | 0,951 ± 0,008 [0,93–0,97] | 0,927 ± 0,018 [0,91–0,95] | 0,966 ± 0,006 [0,95–0,98] | 0,939 ± 0,006 [0,93–0,95] | 0,987 ± 0,001 [0,98–0,99] |

**Golub (72) → MILE (1.292), ham**

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,624 ± 0,201 [0,61–0,64] | 0,593 ± 0,207 [0,59–0,59] | 0,270 ± 0,412 [0,26–0,28] | 0,396 ± 0,542 [0,39–0,40] | 0,790 ± 0,442 [0,79–0,79] | 0,309 ± 0,443 [0,30–0,32] | 0,989 ± 0,002 [0,98–0,99] |
| SVM | 0,516 ± 0,088 [0,51–0,52] | 0,500 ± 0,000 [0,50–0,50] | 0,168 ± 0,230 [0,16–0,18] | 0,400 ± 0,548 [0,40–0,40] | 0,600 ± 0,548 [0,60–0,60] | 0,236 ± 0,324 [0,23–0,25] | 0,981 ± 0,015 [0,98–0,99] |
| RandomForest | 0,580 ± 0,000 [0,55–0,61] | 0,500 ± 0,000 [0,50–0,50] | 0,000 ± 0,000 [0,00–0,00] | 0,000 ± 0,000 [0,00–0,00] | 1,000 ± 0,000 [1,00–1,00] | 0,000 ± 0,000 [0,00–0,00] | 0,500 ± 0,000 [0,50–0,50] |

**MILE (1.292) → Golub (72), z**

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,881 ± 0,008 [0,81–0,95] | 0,882 ± 0,006 [0,80–0,95] | 0,794 ± 0,021 [0,64–0,93] | 0,888 ± 0,018 [0,77–0,99] | 0,877 ± 0,018 [0,78–0,96] | 0,838 ± 0,008 [0,72–0,93] | 0,955 ± 0,004 [0,90–0,99] |
| SVM | 0,908 ± 0,019 [0,84–0,96] | 0,904 ± 0,010 [0,82–0,97] | 0,857 ± 0,051 [0,72–0,97] | 0,888 ± 0,018 [0,75–1,00] | 0,919 ± 0,038 [0,84–0,98] | 0,871 ± 0,020 [0,76–0,95] | 0,981 ± 0,007 [0,95–1,00] |
| RandomForest | 0,983 ± 0,006 [0,95–1,00] | 0,985 ± 0,009 [0,96–1,00] | 0,961 ± 0,001 [0,87–1,00] | 0,992 ± 0,018 [0,97–1,00] | 0,979 ± 0,000 [0,93–1,00] | 0,976 ± 0,009 [0,93–1,00] | 0,998 ± 0,001 [0,99–1,00] |

**MILE (1.292) → Golub (72), ham**

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,828 ± 0,076 [0,76–0,89] | 0,774 ± 0,124 [0,71–0,84] | 0,870 ± 0,022 [0,71–0,98] | 0,600 ± 0,280 [0,48–0,73] | 0,949 ± 0,032 [0,89–0,99] | 0,676 ± 0,197 [0,55–0,79] | 0,947 ± 0,017 [0,89–0,99] |
| SVM | 0,503 ± 0,087 [0,40–0,61] | 0,619 ± 0,067 [0,57–0,67] | 0,414 ± 0,037 [0,30–0,53] | 1,000 ± 0,000 [1,00–1,00] | 0,238 ± 0,133 [0,14–0,35] | 0,585 ± 0,039 [0,46–0,69] | 0,886 ± 0,216 [0,86–0,90] |
| RandomForest | 0,531 ± 0,167 [0,51–0,55] | 0,500 ± 0,000 [0,50–0,50] | 0,139 ± 0,190 [0,09–0,18] | 0,400 ± 0,548 [0,40–0,40] | 0,600 ± 0,548 [0,60–0,60] | 0,206 ± 0,282 [0,15–0,25] | 0,500 ± 0,000 [0,50–0,50] |

Üretilen dosyalar: `figures/fig16_mile_cv_kutu.pdf`, `figures/fig17_mile_roc_pr.pdf`, `figures/fig18_mile_karisiklik.pdf`, `figures/fig19_aktarim.pdf`, `figures/fig16_mile_cv_kutu_en.pdf`, `figures/fig17_mile_roc_pr_en.pdf`, `figures/fig18_mile_karisiklik_en.pdf`, `figures/fig19_aktarim_en.pdf`

## 16. Bonus modeller: B1 (MLP) ve B2 (TabPFN v2)

Aynı Pipeline (filtre → z-skor → Welch k gen), aynı arama mantığı (iç CV, BalAcc → AUC), aynı dış katlar, aynı metrikler (`src/bonus_models.py`). MLP: 2 gizli katman, dropout, AdamW weight decay, eğitim katının içinden ayrılan %20 ile erken durdurma. TabPFN: önceden eğitilmiş tablo transformer'ı, yalnız k aranıyor.

### 16a. Golub 38/34

38'de seçim, 34'te tek ölçüm; 5 seed.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| MLP | 0,959 ± 0,016 [0,89–1,00] | 0,956 ± 0,016 [0,88–1,00] | 0,958 ± 0,038 [0,86–1,00] | 0,943 ± 0,032 [0,80–1,00] | 0,970 ± 0,027 [0,90–1,00] | 0,950 ± 0,019 [0,85–1,00] | 0,996 ± 0,003 [0,98–1,00] |
| TabPFN | 0,912 ± 0,000 [0,82–0,98] | 0,893 ± 0,000 [0,79–0,98] | 1,000 ± 0,000 [1,00–1,00] | 0,786 ± 0,000 [0,57–0,96] | 1,000 ± 0,000 [1,00–1,00] | 0,880 ± 0,000 [0,72–0,98] | 0,994 ± 0,006 [0,98–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| MLP | 97 | 3 | 4 | 66 |
| TabPFN | 100 | 0 | 15 | 55 |

En sık seçilen ayarlar (seçilme sayısı):

- MLP: {"{'clf__dropout': 0.2, 'clf__hidden': 128, 'clf__weight_decay': 0.0001, 'select__k': 50}": 2, "{'clf__dropout': 0.2, 'clf__hidden': 32, 'clf__weight_decay': 0.0001, 'select__k': 200}": 2, "{'clf__dropout': 0.2, 'clf__hidden': 32, 'clf__weight_decay': 0.01, 'select__k': 50}": 1}
- TabPFN: {"{'select__k': 50}": 2, "{'select__k': 200}": 2, "{'select__k': 10}": 1}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| MLP | 14,8 | 0 / 5 |
| TabPFN | 11,0 | 0 / 5 |

### 16b. Golub nested CV

25 dış kat; ana yöntemlerle aynı katlar.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| MLP | 0,952 ± 0,049 [0,90–1,00] | 0,954 ± 0,050 [0,90–1,00] | 0,919 ± 0,096 [0,81–1,00] | 0,960 ± 0,082 [0,87–1,00] | 0,948 ± 0,064 [0,88–1,00] | 0,935 ± 0,066 [0,86–1,00] | 0,995 ± 0,012 [0,98–1,00] |
| TabPFN | 0,961 ± 0,050 [0,90–1,00] | 0,959 ± 0,059 [0,89–1,00] | 0,944 ± 0,084 [0,85–1,00] | 0,952 ± 0,105 [0,84–1,00] | 0,965 ± 0,052 [0,91–1,00] | 0,943 ± 0,075 [0,86–1,00] | 0,994 ± 0,012 [0,98–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| MLP | 223 | 12 | 5 | 120 |
| TabPFN | 227 | 8 | 6 | 119 |

En sık seçilen ayarlar (seçilme sayısı):

- MLP: {"{'clf__dropout': 0.2, 'clf__hidden': 32, 'clf__weight_decay': 0.0001, 'select__k': 10}": 7, "{'clf__dropout': 0.2, 'clf__hidden': 128, 'clf__weight_decay': 0.0001, 'select__k': 10}": 7, "{'clf__dropout': 0.2, 'clf__hidden': 128, 'clf__weight_decay': 0.0001, 'select__k': 50}": 3}
- TabPFN: {"{'select__k': 200}": 13, "{'select__k': 10}": 8, "{'select__k': 50}": 4}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| MLP | 10,3 | 0 / 25 |
| TabPFN | 8,8 | 0 / 25 |

### 16c. Golub: bonus modeller vs ana yöntemler (aynı 25 kat)

| Bonus (A) | Ana yöntem (B) | Ort. fark BalAcc (A−B) | Düzeltmeli t | p (Holm) |
|---|---|---|---|---|
| MLP | ElasticNet-LR | -0,001 | -0,04 | 1,000 |
| MLP | SVM | -0,007 | -0,45 | 1,000 |
| MLP | RandomForest | 0,008 | 0,28 | 1,000 |
| TabPFN | ElasticNet-LR | 0,004 | 0,25 | 1,000 |
| TabPFN | SVM | -0,002 | -0,12 | 1,000 |
| TabPFN | RandomForest | 0,013 | 0,51 | 1,000 |

### 16d. MILE nested CV

25 dış kat; ana yöntemlerle aynı katlar.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| MLP | 0,978 ± 0,014 [0,96–0,99] | 0,979 ± 0,013 [0,96–0,99] | 0,966 ± 0,028 [0,93–1,00] | 0,983 ± 0,012 [0,97–1,00] | 0,974 ± 0,022 [0,95–1,00] | 0,974 ± 0,016 [0,96–0,99] | 0,996 ± 0,004 [0,99–1,00] |
| TabPFN | 0,983 ± 0,010 [0,97–0,99] | 0,983 ± 0,010 [0,97–0,99] | 0,976 ± 0,014 [0,96–0,99] | 0,983 ± 0,013 [0,97–1,00] | 0,982 ± 0,011 [0,97–0,99] | 0,979 ± 0,011 [0,97–0,99] | 0,998 ± 0,002 [1,00–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| MLP | 3653 | 97 | 46 | 2664 |
| TabPFN | 3684 | 66 | 46 | 2664 |

En sık seçilen ayarlar (seçilme sayısı):

- MLP: {"{'clf__dropout': 0.2, 'clf__hidden': 32, 'clf__weight_decay': 0.0001, 'select__k': 200}": 10, "{'clf__dropout': 0.2, 'clf__hidden': 128, 'clf__weight_decay': 0.0001, 'select__k': 200}": 5, "{'clf__dropout': 0.2, 'clf__hidden': 32, 'clf__weight_decay': 0.01, 'select__k': 200}": 3}
- TabPFN: {"{'select__k': 200}": 23, "{'select__k': 50}": 2}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| MLP | 15,3 | 0 / 25 |
| TabPFN | 29,4 | 0 / 25 |

### 16e. MILE: bonus modeller vs ana yöntemler (aynı 25 kat)

| Bonus (A) | Ana yöntem (B) | Ort. fark BalAcc (A−B) | Düzeltmeli t | p (Holm) |
|---|---|---|---|---|
| MLP | ElasticNet-LR | -0,007 | -1,24 | 1,000 |
| MLP | SVM | -0,005 | -0,83 | 1,000 |
| MLP | RandomForest | 0,001 | 0,15 | 1,000 |
| TabPFN | ElasticNet-LR | -0,003 | -0,69 | 1,000 |
| TabPFN | SVM | -0,001 | -0,25 | 1,000 |
| TabPFN | RandomForest | 0,005 | 1,33 | 1,000 |

### 16f. Aktarım (veri seti içi z-skor)

**Golub → MILE**

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| MLP | 0,942 ± 0,007 [0,93–0,95] | 0,946 ± 0,008 [0,94–0,96] | 0,900 ± 0,011 [0,88–0,92] | 0,969 ± 0,021 [0,96–0,98] | 0,922 ± 0,011 [0,91–0,94] | 0,933 ± 0,008 [0,92–0,95] | 0,984 ± 0,001 [0,98–0,99] |
| TabPFN | 0,964 ± 0,001 [0,95–0,97] | 0,962 ± 0,001 [0,95–0,97] | 0,966 ± 0,001 [0,95–0,98] | 0,948 ± 0,003 [0,93–0,97] | 0,976 ± 0,001 [0,96–0,99] | 0,957 ± 0,001 [0,94–0,97] | 0,991 ± 0,000 [0,99–1,00] |

**MILE → Golub**

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| MLP | 0,944 ± 0,020 [0,89–0,98] | 0,944 ± 0,025 [0,90–0,98] | 0,901 ± 0,021 [0,78–0,99] | 0,944 ± 0,046 [0,88–1,00] | 0,945 ± 0,012 [0,87–1,00] | 0,922 ± 0,029 [0,85–0,98] | 0,978 ± 0,007 [0,94–1,00] |
| TabPFN | 0,956 ± 0,006 [0,90–1,00] | 0,955 ± 0,009 [0,90–1,00] | 0,922 ± 0,001 [0,80–1,00] | 0,952 ± 0,018 [0,86–1,00] | 0,957 ± 0,000 [0,89–1,00] | 0,937 ± 0,009 [0,85–1,00] | 0,980 ± 0,003 [0,94–1,00] |

### 16g. MLP kayıp eğrileri

- Golub, ayar `{'clf__dropout': 0.2, 'clf__hidden': 32, 'clf__weight_decay': 0.0001, 'select__k': 10}`: en iyi epoch medyanı 488
- MILE, ayar `{'clf__dropout': 0.2, 'clf__hidden': 32, 'clf__weight_decay': 0.0001, 'select__k': 200}`: en iyi epoch medyanı 200

### 16h. Ablasyon: MLP epoch sınırı (300 → 1000)

| Veri | Sınır | BalAcc (ort ± std) | AUC | En iyi epoch medyanı (kayıp eğrisi) |
|---|---|---|---|---|
| golub | 300 | 0,952 ± 0,049 | 0,995 | 300 |
| golub | 1000 | 0,954 ± 0,050 | 0,995 | 488 |
| mile | 300 | 0,979 ± 0,012 | 0,996 | 200 |
| mile | 1000 | 0,979 ± 0,013 | 0,996 | 200 |

Üretilen dosyalar: `figures/fig20_tum_yontemler.pdf`, `figures/fig21_mlp_kayip.pdf`, `figures/fig26_k_ve_kayip.pdf`, `figures/fig20_tum_yontemler_en.pdf`, `figures/fig21_mlp_kayip_en.pdf`, `figures/fig26_k_ve_kayip_en.pdf`

## 17. Hata analizi (nested CV dış kat tahminleri; 3 ana + 2 bonus yöntem × 5 seed = hasta başına 25 tahmin)

Golub: 63 / 72 hasta hiçbir tahminde yanlış değil; 1 hasta 25 tahminin hepsinde yanlış; 3 hasta tahminlerin yarısından fazlasında yanlış.

| Hasta | Set | Gerçek | Hata oranı | ElasticNet-LR | MLP | RandomForest | SVM | TabPFN | Present oranı | Ham medyan | Marj | AML-yüksek gen z | ALL-yüksek gen z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 66 | test | AML | 1,00 | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 | 0,272 | 73 | 0,49 | -0,14 | -0,44 |
| 67 | test | ALL | 0,76 | 0,6 | 1,0 | 0,6 | 0,8 | 0,8 | 0,310 | 102 | -0,99 | 0,09 | -0,78 |
| 17 | train | ALL | 0,64 | 0,8 | 0,8 | 0,0 | 0,8 | 0,8 | 0,324 | 201 | 0,33 | 0,28 | 0,69 |
| 28 | train | AML | 0,20 | 0,4 | 0,0 | 0,4 | 0,0 | 0,2 | 0,300 | 150 | 1,77 | 0,85 | -0,75 |
| 12 | train | ALL | 0,16 | 0,2 | 0,4 | 0,0 | 0,2 | 0,0 | 0,240 | 70 | -0,57 | -0,37 | -0,80 |
| 32 | train | AML | 0,08 | 0,0 | 0,0 | 0,4 | 0,0 | 0,0 | 0,298 | 155 | 1,81 | 0,91 | -0,67 |
| 38 | train | AML | 0,08 | 0,0 | 0,0 | 0,4 | 0,0 | 0,0 | 0,265 | 133 | 1,77 | 0,79 | -0,99 |
| 14 | train | ALL | 0,04 | 0,0 | 0,2 | 0,0 | 0,0 | 0,0 | 0,339 | 142 | 0,88 | -0,19 | 0,55 |
| 61 | test | AML | 0,04 | 0,0 | 0,0 | 0,2 | 0,0 | 0,0 | 0,255 | 117 | 1,13 | 0,31 | -0,69 |
| tüm ALL (medyan) | | | 0,00 |  |  |  |  |  | 0,295 | 124 | 0,78 | -0,45 | 0,22 |
| tüm AML (medyan) | | | 0,00 |  |  |  |  |  | 0,269 | 129 | 1,70 | 0,91 | -0,93 |

Marj: EDA'da 38 eğitim hastasından seçilen en iyi 50 Welch geninde, hastanın kendi sınıf ortalamasına korelasyonu − öbür sınıfa korelasyonu (eğitim hastası kendi ortalamasından çıkarıldı). Negatif = öbür sınıfa daha benzer. z değerleri eğitim setinin ortalama/std'siyle.

AML hastaları içinde 66'nın marj yüzdelik sırası: 0,08; marjı negatif hastalar: 2, 10, 12, 25, 67.

Hata oranı ile göstergeler arasında Spearman korelasyonu (72 hasta):

| Gösterge | ρ | p |
|---|---|---|
| Present oranı | 0,102 | 0,395 |
| Ölçek sapması (log2 medyanın tipikten mutlak farkı) | 0,142 | 0,233 |
| Marj | -0,099 | 0,409 |

MILE: 1210 / 1292 hasta hiç yanlış değil; 19 hasta yarıdan fazla yanlış; 5 hasta hep yanlış.

| Alt sınıf | Sınıf | n | Ort. hata oranı | Yarıdan fazla yanlış (hasta) | Fisher p | p (Holm) |
|---|---|---|---|---|---|---|
| mature B-ALL with t(8;14) | ALL | 13 | 0,194 | 3 | <0,001 | 0,010 |
| T-ALL | ALL | 174 | 0,041 | 5 | 0,163 | 1,000 |
| AML with t(11q23)/MLL | AML | 38 | 0,038 | 1 | 0,435 | 1,000 |
| AML with normal karyotype + other abnormalities | AML | 351 | 0,022 | 7 | 0,435 | 1,000 |
| c-ALL/Pre-B-ALL without t(9;22) | ALL | 237 | 0,011 | 2 | 0,553 | 1,000 |
| AML complex aberrant karyotype | AML | 48 | 0,010 | 0 | 1,000 | 1,000 |
| c-ALL/Pre-B-ALL with t(9;22) | ALL | 122 | 0,010 | 0 | 0,246 | 1,000 |
| Pro-B-ALL with t(11q23)/MLL | ALL | 70 | 0,009 | 1 | 1,000 | 1,000 |
| ALL with hyperdiploid karyotype | ALL | 40 | 0,000 | 0 | 1,000 | 1,000 |
| ALL with t(12;21) | ALL | 58 | 0,000 | 0 | 1,000 | 1,000 |
| ALL with t(1;19) | ALL | 36 | 0,000 | 0 | 1,000 | 1,000 |
| AML with inv(16)/t(16;16) | AML | 28 | 0,000 | 0 | 1,000 | 1,000 |
| AML with t(15;17) | AML | 37 | 0,000 | 0 | 1,000 | 1,000 |
| AML with t(8;21) | AML | 40 | 0,000 | 0 | 1,000 | 1,000 |

Doku türüne göre (MILE): bone marrow 0,019 (n=1211); peripheral blood 0,014 (n=81)

Üretilen dosyalar: `figures/fig22_hata_analizi.pdf`, `figures/fig22_hata_analizi_en.pdf`

## 18. Taban çizgileri (baseline)

DT-modül: ders modülündeki gibi ham değerler + varsayılan karar ağacı (ön işleme, gen seçimi, ayar yok). DT-pipeline: aynı ağaç bizim pipeline'ımızda, iç döngüde k, max_depth ∈ {1, 2, 3, sınırsız}, min_samples_leaf ∈ {1, 3} aranıyor. Golub-WV: Golub ve ark. (1999) SNR ile 50 gen + ağırlıklı oylama (kırpma+log2+filtre+ölçekleme sonrası; genler eğitim katından seçiliyor).

### 18a. Golub 38/34

38'de seçim, 34'te tek ölçüm; 5 seed.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| DT-modül | 0,912 ± 0,000 [0,82–1,00] | 0,914 ± 0,000 [0,81–1,00] | 0,867 ± 0,000 [0,67–1,00] | 0,929 ± 0,000 [0,75–1,00] | 0,900 ± 0,000 [0,76–1,00] | 0,897 ± 0,000 [0,75–1,00] | 0,914 ± 0,000 [0,81–1,00] |
| DT-pipeline | 0,912 ± 0,000 [0,82–1,00] | 0,914 ± 0,000 [0,81–1,00] | 0,867 ± 0,000 [0,67–1,00] | 0,929 ± 0,000 [0,75–1,00] | 0,900 ± 0,000 [0,76–1,00] | 0,897 ± 0,000 [0,75–1,00] | 0,914 ± 0,000 [0,81–1,00] |
| Golub-WV | 0,941 ± 0,000 [0,85–1,00] | 0,939 ± 0,000 [0,84–1,00] | 0,929 ± 0,000 [0,77–1,00] | 0,929 ± 0,000 [0,75–1,00] | 0,950 ± 0,000 [0,83–1,00] | 0,929 ± 0,000 [0,80–1,00] | 0,996 ± 0,000 [0,98–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| DT-modül | 90 | 10 | 5 | 65 |
| DT-pipeline | 90 | 10 | 5 | 65 |
| Golub-WV | 95 | 5 | 5 | 65 |

En sık seçilen ayarlar (seçilme sayısı):

- DT-modül: {"{'select__k': 'all'}": 5}
- DT-pipeline: {"{'clf__max_depth': 1, 'clf__min_samples_leaf': 1, 'select__k': 200}": 3, "{'clf__max_depth': 1, 'clf__min_samples_leaf': 1, 'select__k': 50}": 1, "{'clf__max_depth': 1, 'clf__min_samples_leaf': 1, 'select__k': 10}": 1}
- Golub-WV: {"{'select__k': 'all'}": 5}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| DT-modül | 1,3 | 0 / 5 |
| DT-pipeline | 0,6 | 0 / 5 |
| Golub-WV | 0,2 | 0 / 5 |

### 18b. Golub nested CV

25 dış kat; ana yöntemlerle aynı katlar.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| DT-modül | 0,841 ± 0,087 [0,74–0,94] | 0,826 ± 0,097 [0,72–0,93] | 0,789 ± 0,153 [0,62–0,96] | 0,776 ± 0,167 [0,59–0,96] | 0,875 ± 0,099 [0,77–0,98] | 0,770 ± 0,127 [0,63–0,91] | 0,826 ± 0,097 [0,72–0,93] |
| DT-pipeline | 0,877 ± 0,099 [0,77–0,99] | 0,866 ± 0,102 [0,75–0,98] | 0,847 ± 0,162 [0,67–1,00] | 0,832 ± 0,149 [0,67–1,00] | 0,900 ± 0,119 [0,77–1,00] | 0,827 ± 0,131 [0,68–0,97] | 0,873 ± 0,098 [0,76–0,98] |
| Golub-WV | 0,955 ± 0,045 [0,90–1,00] | 0,956 ± 0,049 [0,90–1,00] | 0,924 ± 0,088 [0,83–1,00] | 0,960 ± 0,082 [0,87–1,00] | 0,952 ± 0,055 [0,89–1,00] | 0,938 ± 0,063 [0,87–1,00] | 0,998 ± 0,006 [0,99–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| DT-modül | 206 | 29 | 28 | 97 |
| DT-pipeline | 212 | 23 | 21 | 104 |
| Golub-WV | 224 | 11 | 5 | 120 |

En sık seçilen ayarlar (seçilme sayısı):

- DT-modül: {"{'select__k': 'all'}": 25}
- DT-pipeline: {"{'clf__max_depth': 2, 'clf__min_samples_leaf': 1, 'select__k': 10}": 11, "{'clf__max_depth': 1, 'clf__min_samples_leaf': 1, 'select__k': 10}": 4, "{'clf__max_depth': 2, 'clf__min_samples_leaf': 1, 'select__k': 50}": 4}
- Golub-WV: {"{'select__k': 'all'}": 25}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| DT-modül | 0,3 | 0 / 25 |
| DT-pipeline | 0,8 | 0 / 25 |
| Golub-WV | 0,2 | 0 / 25 |

### 18c. Taban çizgileri vs ana yöntemler (aynı 25 kat)

| Taban (A) | Ana yöntem (B) | Ort. fark BalAcc (A−B) | Düzeltmeli t | p (Holm) |
|---|---|---|---|---|
| DT-modül | ElasticNet-LR | -0,129 | -2,62 | 0,105 |
| DT-modül | SVM | -0,135 | -2,84 | 0,081 |
| DT-modül | RandomForest | -0,120 | -2,71 | 0,098 |
| DT-pipeline | ElasticNet-LR | -0,088 | -2,16 | 0,217 |
| DT-pipeline | SVM | -0,094 | -2,22 | 0,217 |
| DT-pipeline | RandomForest | -0,079 | -2,00 | 0,229 |
| Golub-WV | ElasticNet-LR | 0,002 | 0,08 | 1,000 |
| Golub-WV | SVM | -0,004 | -0,37 | 1,000 |
| Golub-WV | RandomForest | 0,011 | 0,36 | 1,000 |

### 18d. Golub-WV tahmin gücü (38/34, deterministik)

PS ≥ 0,3 (kesin) tahmin: 30 / 34; bunların doğru olanı: 30. Belirsiz (PS < 0,3) 4 hastanın doğru olanı: 2. Golub ve ark. (1999): 29 / 34 kesin, hepsi doğru.

## 19. B4: GSE7186 nested CV (121 hasta, 9677 gen)

Aynı yöntemler, arama uzayı ve protokol (5 katlı dış CV × 5 seed, iç 5 katlı CV). Pipeline: medyan imputasyon (eğitim katından) → sabit gen filtresi → ölçekleme → Welch k gen → model. Kırpma/log yok (veri log oranı). Köşeli parantez: Nadeau–Bengio düzeltmeli %95 Gİ.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,977 ± 0,027 [0,95–1,00] | 0,986 ± 0,017 [0,97–1,00] | 0,901 ± 0,111 [0,78–1,00] | 1,000 ± 0,000 [1,00–1,00] | 0,971 ± 0,033 [0,93–1,00] | 0,944 ± 0,064 [0,87–1,00] | 1,000 ± 0,002 [1,00–1,00] |
| SVM | 0,982 ± 0,038 [0,94–1,00] | 0,982 ± 0,037 [0,94–1,00] | 0,948 ± 0,118 [0,82–1,00] | 0,982 ± 0,063 [0,91–1,00] | 0,981 ± 0,047 [0,93–1,00] | 0,959 ± 0,077 [0,87–1,00] | 0,999 ± 0,004 [0,99–1,00] |
| RandomForest | 0,977 ± 0,032 [0,94–1,00] | 0,946 ± 0,075 [0,86–1,00] | 0,984 ± 0,055 [0,92–1,00] | 0,896 ± 0,150 [0,73–1,00] | 0,996 ± 0,014 [0,98–1,00] | 0,930 ± 0,101 [0,82–1,00] | 0,999 ± 0,005 [0,99–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| ElasticNet-LR | 476 | 14 | 0 | 115 |
| SVM | 481 | 9 | 2 | 113 |
| RandomForest | 488 | 2 | 12 | 103 |

En sık seçilen ayarlar (seçilme sayısı):

- ElasticNet-LR: {"{'clf__C': 1.0, 'clf__l1_ratio': 0.1, 'select__k': 50}": 7, "{'clf__C': 0.1, 'clf__l1_ratio': 0.5, 'select__k': 200}": 5, "{'clf__C': 1.0, 'clf__l1_ratio': 0.5, 'select__k': 50}": 2}
- SVM: {"{'clf__C': 0.01, 'clf__kernel': 'linear', 'select__k': 200}": 9, "{'clf__C': 0.1, 'clf__kernel': 'linear', 'select__k': 50}": 4, "{'clf__C': 0.01, 'clf__kernel': 'linear', 'select__k': 50}": 4}
- RandomForest: {"{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1, 'select__k': 50}": 6, "{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 1, 'select__k': 10}": 5, "{'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 3, 'select__k': 50}": 5}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| ElasticNet-LR | 6,9 | 0 / 25 |
| SVM | 5,6 | 0 / 25 |
| RandomForest | 4,2 | 0 / 25 |

### 19a. GSE7186 istatistiksel karşılaştırma (Nadeau–Bengio t, Friedman, Wilcoxon; Holm)

**balanced_accuracy** — Friedman χ² = 4,68, p = 0,096

| A | B | Ort. fark (A−B) | A iyi / B iyi / eşit (kat) | Düzeltmeli t | p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| ElasticNet-LR | SVM | 0,004 | 3 / 6 / 16 | 0,22 | 0,984 | 0,532 |
| ElasticNet-LR | RandomForest | 0,040 | 10 / 5 / 10 | 1,00 | 0,984 | 0,172 |
| SVM | RandomForest | 0,036 | 10 / 3 / 12 | 0,78 | 0,984 | 0,172 |

**roc_auc** — Friedman χ² = 1,20, p = 0,549

| A | B | Ort. fark (A−B) | A iyi / B iyi / eşit (kat) | Düzeltmeli t | p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| ElasticNet-LR | SVM | 0,001 | 2 / 0 / 23 | 0,53 | 1,000 | 1,000 |
| ElasticNet-LR | RandomForest | 0,001 | 2 / 1 / 22 | 0,30 | 1,000 | 1,000 |
| SVM | RandomForest | -0,000 | 2 / 3 / 20 | -0,03 | 1,000 | 1,000 |

### 19b. Ablasyon: eksik değer doldurma (nested CV, aynı 25 kat)

| Yöntem | Medyan (ana) | ortalama (modül) | KNN (k=5) |
|---|---|---|---|
| ElasticNet-LR | 0,986 ± 0,017 | 0,985 ± 0,020 | 0,986 ± 0,020 |
| SVM | 0,982 ± 0,037 | 0,982 ± 0,037 | 0,980 ± 0,037 |
| RandomForest | 0,946 ± 0,075 | 0,945 ± 0,076 | 0,950 ± 0,077 |

Değerler dengeli doğruluk (ortalama ± std). Düzeltmeli t (alternatif − medyan):

| Yöntem | İmputasyon | Ort. fark | p |
|---|---|---|---|
| ElasticNet-LR | ortalama (modül) | -0,001 | 0,832 |
| ElasticNet-LR | KNN (k=5) | 0,000 | 0,995 |
| SVM | ortalama (modül) | 0,000 | 1,000 |
| SVM | KNN (k=5) | -0,002 | 0,925 |
| RandomForest | ortalama (modül) | -0,001 | 0,956 |
| RandomForest | KNN (k=5) | 0,004 | 0,865 |

### 19c. Aktarım: Golub → GSE7186 ve MILE → GSE7186 (üç sette ortak 3356 gen, veri seti içi z-skor)

Model seçimi kaynakta (iç 5 katlı CV), ölçüm GSE7186'nın 121 hastasında tek seferde; 5 seed. GSE7186 eksikleri kendi gen medyanıyla dolduruldu (etiketsiz).

**Golub (72) → GSE7186 (121)**

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,929 ± 0,005 [0,88–0,97] | 0,956 ± 0,003 [0,93–0,98] | 0,728 ± 0,013 [0,57–0,87] | 1,000 ± 0,000 [1,00–1,00] | 0,912 ± 0,006 [0,86–0,96] | 0,843 ± 0,008 [0,73–0,93] | 0,998 ± 0,002 [0,99–1,00] |
| SVM | 0,936 ± 0,004 [0,89–0,98] | 0,960 ± 0,002 [0,93–0,98] | 0,747 ± 0,011 [0,59–0,90] | 1,000 ± 0,000 [1,00–1,00] | 0,920 ± 0,005 [0,87–0,97] | 0,855 ± 0,007 [0,74–0,95] | 0,998 ± 0,001 [0,99–1,00] |
| RandomForest | 0,955 ± 0,005 [0,92–0,99] | 0,969 ± 0,009 [0,94–0,99] | 0,814 ± 0,012 [0,66–0,95] | 0,991 ± 0,019 [0,97–1,00] | 0,947 ± 0,005 [0,90–0,99] | 0,894 ± 0,011 [0,79–0,97] | 0,996 ± 0,001 [0,99–1,00] |

**MILE (1.292) → GSE7186 (121)**

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| ElasticNet-LR | 0,926 ± 0,010 [0,88–0,97] | 0,954 ± 0,006 [0,93–0,98] | 0,720 ± 0,027 [0,57–0,86] | 1,000 ± 0,000 [1,00–1,00] | 0,908 ± 0,012 [0,85–0,96] | 0,837 ± 0,018 [0,72–0,93] | 0,999 ± 0,000 [0,99–1,00] |
| SVM | 0,959 ± 0,010 [0,92–0,99] | 0,974 ± 0,006 [0,95–0,99] | 0,823 ± 0,035 [0,68–0,95] | 1,000 ± 0,000 [1,00–1,00] | 0,949 ± 0,012 [0,91–0,99] | 0,902 ± 0,021 [0,81–0,97] | 0,998 ± 0,001 [0,99–1,00] |
| RandomForest | 0,967 ± 0,000 [0,93–0,99] | 0,980 ± 0,000 [0,96–1,00] | 0,852 ± 0,000 [0,70–0,96] | 1,000 ± 0,000 [1,00–1,00] | 0,959 ± 0,000 [0,92–0,99] | 0,920 ± 0,000 [0,83–0,98] | 0,999 ± 0,001 [1,00–1,00] |

### 19d. GSE7186: bonus modeller (MLP, TabPFN v2) nested CV

25 dış kat; ana yöntemlerle aynı katlar.

| Yöntem | Acc | BalAcc | Prec | Rec(Sens) | Spec | F1 | AUC |
|---|---|---|---|---|---|---|---|
| MLP | 0,972 ± 0,037 [0,93–1,00] | 0,980 ± 0,028 [0,95–1,00] | 0,897 ± 0,134 [0,75–1,00] | 0,992 ± 0,040 [0,95–1,00] | 0,967 ± 0,046 [0,92–1,00] | 0,936 ± 0,081 [0,85–1,00] | 0,998 ± 0,004 [0,99–1,00] |
| TabPFN | 0,978 ± 0,024 [0,95–1,00] | 0,965 ± 0,054 [0,91–1,00] | 0,956 ± 0,080 [0,87–1,00] | 0,942 ± 0,112 [0,82–1,00] | 0,988 ± 0,022 [0,96–1,00] | 0,942 ± 0,068 [0,87–1,00] | 0,999 ± 0,003 [0,99–1,00] |

Toplam karışıklık matrisi (pozitif = AML):

| Yöntem | TN | FP | FN | TP |
|---|---|---|---|---|
| MLP | 474 | 16 | 1 | 114 |
| TabPFN | 484 | 6 | 7 | 108 |

En sık seçilen ayarlar (seçilme sayısı):

- MLP: {"{'clf__dropout': 0.2, 'clf__hidden': 32, 'clf__weight_decay': 0.0001, 'select__k': 10}": 6, "{'clf__dropout': 0.2, 'clf__hidden': 128, 'clf__weight_decay': 0.0001, 'select__k': 10}": 6, "{'clf__dropout': 0.2, 'clf__hidden': 128, 'clf__weight_decay': 0.0001, 'select__k': 50}": 6}
- TabPFN: {"{'select__k': 10}": 12, "{'select__k': 50}": 10, "{'select__k': 200}": 3}

| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |
|---|---|---|
| MLP | 9,9 | 0 / 25 |
| TabPFN | 10,5 | 0 / 25 |

### 19e. GSE7186: bonus modeller vs ana yöntemler (aynı 25 kat)

| Bonus (A) | Ana yöntem (B) | Ort. fark BalAcc (A−B) | Düzeltmeli t | p (Holm) |
|---|---|---|---|---|
| MLP | ElasticNet-LR | -0,006 | -0,41 | 1,000 |
| MLP | SVM | -0,002 | -0,12 | 1,000 |
| MLP | RandomForest | 0,034 | 0,83 | 1,000 |
| TabPFN | ElasticNet-LR | -0,021 | -0,66 | 1,000 |
| TabPFN | SVM | -0,017 | -0,57 | 1,000 |
| TabPFN | RandomForest | 0,019 | 0,38 | 1,000 |

Üretilen dosyalar: `figures/fig23_gse7186_cv_kutu.pdf`, `figures/fig24_gse7186_roc_pr.pdf`, `figures/fig25_gse7186_karisiklik.pdf`, `figures/fig23_gse7186_cv_kutu_en.pdf`, `figures/fig24_gse7186_roc_pr_en.pdf`, `figures/fig25_gse7186_karisiklik_en.pdf`

## 20. AS1 testi ve aktarımda etiketsiz eşik kalibrasyonu

### 20a. Golub nested BalAcc %100'den anlamlı ölçüde düşük mü? (tek örneklem düzeltmeli t, H0: ort. = 1)

| Yöntem | Ortalama | %95 Gİ (kırpılmamış) | Tek yönlü p | Holm p | 1,0 olan kat |
|---|---|---|---|---|---|
| ElasticNet-LR | 0,955 | [0,884–1,026] | 0,100 | 0,280 | 13/25 |
| SVM | 0,961 | [0,916–1,005] | 0,041 | 0,207 | 11/25 |
| RandomForest | 0,945 | [0,862–1,028] | 0,093 | 0,280 | 14/25 |
| MLP | 0,954 | [0,897–1,011] | 0,054 | 0,217 | 11/25 |
| TabPFN | 0,959 | [0,892–1,026] | 0,107 | 0,280 | 14/25 |

Nadeau–Bengio düzeltmeli varyansla; `src/threshold_shift.py::as1_test`.

### 20b. Etiketsiz eşik: hedef skorlarına 2 bileşenli GMM (yalnız z-skorlu aktarım, 5 seed ortalaması)

Eşik hedefin kendi skorlarından etiket kullanmadan seçilir; etiketler yalnız ölçümde kullanılır. Yöntem sonuçlardan önce seçildi ve bütün yön ve yöntemlere aynen uygulandı.

| Yön | Yöntem | Eşik | BalAcc | Recall | Specificity | Tahmini AML oranı | Gerçek AML oranı |
|---|---|---|---|---|---|---|---|
| g2m | ElasticNet-LR | varsayılan | 0,956 | 0,961 | 0,951 | 0,431 | 0,420 |
| g2m | ElasticNet-LR | GMM | 0,956 | 0,971 | 0,942 | 0,441 | 0,420 |
| g2m | SVM | varsayılan | 0,955 | 0,956 | 0,954 | 0,428 | 0,420 |
| g2m | SVM | GMM | 0,955 | 0,981 | 0,928 | 0,453 | 0,420 |
| g2m | RandomForest | varsayılan | 0,946 | 0,927 | 0,966 | 0,409 | 0,420 |
| g2m | RandomForest | GMM | 0,771 | 0,915 | 0,627 | 0,600 | 0,420 |
| m2g | ElasticNet-LR | varsayılan | 0,882 | 0,888 | 0,877 | 0,389 | 0,347 |
| m2g | ElasticNet-LR | GMM | 0,881 | 0,928 | 0,834 | 0,431 | 0,347 |
| m2g | SVM | varsayılan | 0,904 | 0,888 | 0,919 | 0,361 | 0,347 |
| m2g | SVM | GMM | 0,904 | 0,888 | 0,919 | 0,361 | 0,347 |
| m2g | RandomForest | varsayılan | 0,985 | 0,992 | 0,979 | 0,358 | 0,347 |
| m2g | RandomForest | GMM | 0,989 | 1,000 | 0,979 | 0,361 | 0,347 |
| g2a | ElasticNet-LR | varsayılan | 0,956 | 1,000 | 0,912 | 0,261 | 0,190 |
| g2a | ElasticNet-LR | GMM | 0,964 | 0,991 | 0,937 | 0,240 | 0,190 |
| g2a | SVM | varsayılan | 0,960 | 1,000 | 0,920 | 0,255 | 0,190 |
| g2a | SVM | GMM | 0,974 | 1,000 | 0,949 | 0,231 | 0,190 |
| g2a | RandomForest | varsayılan | 0,969 | 0,991 | 0,947 | 0,231 | 0,190 |
| g2a | RandomForest | GMM | 0,912 | 0,852 | 0,971 | 0,185 | 0,190 |
| m2a | ElasticNet-LR | varsayılan | 0,954 | 1,000 | 0,908 | 0,264 | 0,190 |
| m2a | ElasticNet-LR | GMM | 0,956 | 0,913 | 0,998 | 0,175 | 0,190 |
| m2a | SVM | varsayılan | 0,974 | 1,000 | 0,949 | 0,231 | 0,190 |
| m2a | SVM | GMM | 0,982 | 0,974 | 0,990 | 0,193 | 0,190 |
| m2a | RandomForest | varsayılan | 0,980 | 1,000 | 0,959 | 0,223 | 0,190 |
| m2a | RandomForest | GMM | 0,880 | 0,965 | 0,794 | 0,350 | 0,190 |

GMM eşiğinin varsayılandan iyi olduğu seed sayısı (5 üzerinden): g2a/ElasticNet-LR: 4, g2a/RandomForest: 1, g2a/SVM: 5, g2m/ElasticNet-LR: 4, g2m/RandomForest: 0, g2m/SVM: 2, m2a/ElasticNet-LR: 3, m2a/RandomForest: 0, m2a/SVM: 3, m2g/ElasticNet-LR: 4, m2g/RandomForest: 1, m2g/SVM: 0
