# ALL / AML Lösemi Alt Tip Sınıflandırması

[![tests](https://github.com/malierel/all-aml-leukemia-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/malierel/all-aml-leukemia-classification/actions/workflows/tests.yml)

Makine Öğrenmesi ve Anomali Tespiti dersi dönem projesi. Gen ifadesi mikrodizi verisinden iki lösemi alt tipini, ALL ve AML'yi ayırmaya çalışıyorum. Ana veri seti Golub ve ark. (1999). Dış doğrulama için MILE'ı (GEO GSE13159), üçüncü veri seti olarak da farklı bir teknolojiyle (iki kanallı cDNA) ölçülmüş GSE7186'yı (Andersson ve ark., 2007) kullandım.

Ara rapor (`reports/ara_rapor.tex`, EDA) teslim edildi. Final aşamasında sızıntısız pipeline'ı, nested CV'yi, üç ana yöntemi (Elastic-Net LR, SVM, Rastgele Orman), iki bonus modeli (MLP, TabPFN v2) ve üç veri setindeki deneyleri ekledim.

## Veri setleri

| Veri seti | Kaynak | Platform | Hasta (ALL / AML) | Lisans |
|---|---|---|---|---|
| Golub ve ark. (1999) | Kaggle `crawford/gene-expression` | Affymetrix Hu6800 (GPL80) | 72 (47 / 25) | CC0 |
| MILE Aşama I | GEO GSE13159 | Affymetrix HG-U133 Plus 2.0 (GPL570) | 1.292 (750 / 542) | GEO kamuya açık veri |
| Andersson ve ark. (2007) | GEO GSE7186 | 27K cDNA, iki kanallı (GPL4861) | 121 (98 / 23) | GEO kamuya açık veri |

Ham veriyi depoya koymadım. Aşağıdaki dosyaları elle indirip tablodaki klasörlere, aynı adlarla koymanız yeterli.

| Klasör | Dosya | Nereden |
|---|---|---|
| `data/raw/golub/` | `data_set_ALL_AML_train.csv`, `data_set_ALL_AML_independent.csv`, `actual.csv` | [Kaggle: crawford/gene-expression](https://www.kaggle.com/datasets/crawford/gene-expression) |
| `data/raw/mile/` | `GSE13159_series_matrix.txt.gz` (sıkıştırılmış haliyle kalsın) | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE13nnn/GSE13159/matrix/ |
| `data/raw/mile/` | `GPL570-55999.txt` | [GEO GPL570](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570) sayfasının altındaki *Download full table* düğmesi |
| `data/raw/mile/` | `GPL80-30376.txt` | [GEO GPL80](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL80) sayfasının altındaki *Download full table* düğmesi |
| `data/raw/gse7186/` | `GSE7186_series_matrix.txt.gz` (sıkıştırılmış haliyle kalsın) | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE7nnn/GSE7186/matrix/ |
| `data/raw/gse7186/` | `GPL4861.annot.gz` (sıkıştırılmış haliyle kalsın) | https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL4nnn/GPL4861/annot/ |

Dosyaların yerinde olup olmadığını şu komut kontrol ediyor; eksik varsa nereden indirileceğini yazıyor:

```bash
python scripts/download_data.py
```

Kaggle API anahtarınız (`~/.kaggle/kaggle.json`) varsa Golub dosyalarını `python scripts/download_data.py golub` ile otomatik de indirebilirsiniz.

## Kurulum

Python 3.12 ile çalıştırdım. Daha yeni sürümlerde `requirements.txt` içindeki sabit numpy sürümü kurulmayabilir.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux/macOS'ta ortamı `source .venv/bin/activate` ile açın.

`requirements.txt`, PyTorch'un CUDA 12.4 sürümünü kuruyor. Ekran kartı yoksa her şey CPU'da da çalışıyor, sadece TabPFN daha yavaş oluyor. Ben bonus modelleri bir RTX 2070 SUPER ile çalıştırdım: TabPFN GPU'da, MLP ise küçük bir ağ olduğu için CPU'da paralel çalışıyor (`src/bonus_models.py`). TabPFN v2 ilk kullanımda model ağırlıklarını kendisi indiriyor.

## Çalıştırma

İki komut var. Önce EDA, sonra modeller:

```bash
python scripts/run_eda.py
python scripts/run_models.py
```

`run_eda.py` şunları üretiyor:

- `figures/fig02`–`fig08d`: EDA şekilleri (PDF + 300 dpi PNG); her biri Türkçe ve İngilizce (`_en` ekli) iki sürümde
- `reports/eda_sonuclari.md`: her sayının değeri ve hangi betikten ya da şekilden geldiği
- `reports/eda_latex_taslak.tex`: kod çıktılarından otomatik oluşan EDA metni taslağı
- `data/processed/`: ara çıktılar (MILE ve GSE7186 önbelleği, ortak gen matrisleri, t-testi sonuçları)

`run_models.py` şunları üretiyor:

- `results/*.csv`: her deneyin kat bazında metrikleri, hasta bazında tahminleri ve iç döngü seçimleri
- `figures/fig09`–`fig25`: model şekilleri; her biri Türkçe ve İngilizce (`_en` ekli) iki sürümde
- `reports/model_sonuclari.md`: rapordaki bütün model sayıları ve hangi deneyden geldikleri

Deneyler uzun sürdüğü için `run_models.py` sonuçları `results/` altına kaydediyor ve sonraki çalıştırmalarda oradan okuyor. Böylece tabloları ve şekilleri birkaç dakikada yeniden üretebiliyorsunuz. Her şeyi sıfırdan hesaplamak için:

```bash
python scripts/run_models.py --force
```

Sıfırdan çalıştırma uzun sürüyor; en uzun parçalar MILE nested CV (1.292 hasta), bonus modeller ve GSE7186'daki KNN imputasyon ablasyonu.

Rapora sığmayan bütün tabloları tek bir ek materyal PDF'inde topluyorum:

```bash
python scripts/make_supplement.py
```

Bu betik hiçbir sayı hesaplamıyor; `eda_sonuclari.md` ve `model_sonuclari.md` dosyalarını LaTeX'e çevirip `reports/ek_materyal.tex` ve (pdflatex kuruluysa) `reports/ek_materyal.pdf` dosyalarını üretiyor. Böylece ek materyaldeki sayılar kodun çıktısıyla birebir aynı kalıyor.
Final raporuna sığmayan şekiller de (gen önemi, hata analizi, MILE ve GSE7186 ROC/kutu grafikleri vb.) aynı PDF'in sonunda "Şekil S1, S2, ..." olarak yer alıyor.

Final raporundaki sonuç tabloları da elle yazılmıyor; doğrudan `results/*.csv` dosyalarından üretiliyor:

```bash
python scripts/make_report_tables.py
```

Bu betik `reports/tablolar/` altına Türkçe ve İngilizce `.tex` tabloları yazıyor; `final_rapor_tr.tex` ve `final_rapor_en.tex` bunları `\input` ile çağırıyor.

## Deney protokolü

- **Sızıntısız pipeline** (`src/pipeline.py`): kırpma + log2 → ifade filtresi → ölçekleme → Welch t-testi ile k gen → model. Veriden bir şey öğrenen her adım sklearn `Pipeline` içinde ve yalnızca eğitim katında `fit` ediliyor. GSE7186'da baştaki adım eksik değer doldurma, kırpma ve log yok (veri zaten log oranı).
- **Sabit bölme:** Golub'un orijinal 38 eğitim / 34 test bölmesi. Test seti model seçimi bittikten sonra bir kez kullanılıyor.
- **Nested CV:** dış döngüde 5 katlı tabakalı CV × 5 seed (42–46) = 25 kat; iç döngüde 5 katlı CV ile hiperparametre araması. Aynı protokol MILE'da ve GSE7186'da da uygulanıyor.
- **Metrikler:** Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1, ROC-AUC ve karışıklık matrisi; ortalama ± std ve Nadeau–Bengio düzeltmeli %95 güven aralığı.
- **İstatistiksel karşılaştırma:** düzeltmeli t-testi, Friedman, Wilcoxon (Holm düzeltmeli) ve sabit bölmede McNemar.
- **Sızıntı kontrolleri:** rastgele etiketle eğitim (başarı şans düzeyine inmeli) ve test verisini değiştirince eğitilmiş pipeline'ın değişmediği kontrolü (`src/leakage_check.py`).

Kod dosyaları:

| Konu | Dosya |
|---|---|
| Pipeline ve seçiciler (Welch, L1, PCA), imputasyon | `src/pipeline.py` |
| Yöntemler ve arama uzayları (grid + randomized) | `src/models.py` |
| Sabit bölme ve nested CV | `src/experiments.py` |
| Metrikler ve güven aralıkları | `src/metrics.py` |
| İstatistiksel testler | `src/stats_compare.py` |
| Sızıntı kontrolleri | `src/leakage_check.py` |
| Ablasyonlar (ön işleme, k, seçici türü, arama yöntemi, iç seçim ölçütü, imputasyon) | `src/ablation.py` |
| Öğrenme eğrileri, gen seçim kararlılığı, gen önemleri | `src/interpret.py` |
| MILE ve veri setleri arası aktarım | `src/cross_dataset.py` |
| Bonus modeller: B1 MLP, B2 TabPFN v2 | `src/bonus_models.py` |
| Taban çizgileri (karar ağacı, Golub ağırlıklı oylama) | `src/baselines.py` |
| Hasta ve alt sınıf bazında hata analizi | `src/error_analysis.py` |
| B4: GSE7186 yükleme, prob → gen eşlemesi, EDA | `src/load_gse7186.py`, `src/eda_gse7186.py` |
| Tablolar ve şekiller | `src/model_report.py`, `src/model_plots.py` |
| Ek materyal (md → LaTeX) | `src/supplement.py`, `scripts/make_supplement.py` |
| Rapor tabloları (csv → LaTeX) | `src/report_tables.py`, `scripts/make_report_tables.py` |

EDA adımları:

| EDA adımı | Dosya |
|---|---|
| 1. Yükleme ve etiket doğrulaması | `src/load_golub.py`, `src/validate_golub.py` |
| 2. Veri kalitesi | `src/eda_quality.py` |
| 3. Dağılım, kırpma ve log2 | `src/preprocess.py`, `src/eda_distribution.py` |
| 4. PCA, t-SNE, UMAP | `src/eda_dimred.py` |
| 5. Ayırt edici genler (yalnızca eğitim seti) | `src/eda_degenes.py` |
| 6. Golub eğitim–test batch analizi | `src/eda_batch.py` |
| 7. MILE ve prob → gen eşlemesi | `src/load_mile.py`, `src/gene_mapping.py`, `src/eda_mile.py` |
| 8. Golub–MILE karşılaştırması | `src/eda_compare.py` |
| 9. Özet ve LaTeX taslağı | `src/report_summary.py` |
| 10. Üçüncü veri seti GSE7186 | `src/eda_gse7186.py` |

## Tekrarlanabilirlik

- Rastgelelik içeren her işlem `src/config.py` içindeki `SEED = 42` ile, tekrarlı CV ise `SEEDS = [42, 43, 44, 45, 46]` ile çalışıyor.
- Kütüphane sürümleri `requirements.txt` içinde sabit.
- Rapordaki bütün şekiller ve sayılar bu depodaki kodun çıktısı; `reports/eda_sonuclari.md` ve `reports/model_sonuclari.md` her sayının nereden geldiğini gösteriyor.
- Golub'un 34 hastalık bağımsız test setini EDA'da gen seçimi için kullanmadım; modellemede de yalnızca model seçimi bittikten sonra bir kez kullandım.

## Testler

`tests/test_leakage.py` pipeline'ın sızıntısız olduğunu otomatik olarak kontrol ediyor. Ham veri depoda olmadığı için testler Golub'a benzeyen sentetik veriyle çalışıyor ve birkaç saniye sürüyor:

```bash
python -m unittest discover -s tests -t . -v
```

Kontrol edilenler:
- Rastgele etiketlerde doğru pipeline AUC ≈ 0,5 veriyor, genleri bütün hastalara bakarak seçen sızıntılı yol ise yüksek AUC veriyor (testin sızıntıyı yakalayabildiğinin kanıtı).
- Tahmin sırasında filtre, ölçekleme, seçilen genler ve model katsayıları değişmiyor.
- Bir test hastasının tahmini öteki test hastalarının değerlerine bağlı değil.
- Eğitim katında fit edilen model, test satırları değişse de birebir aynı çıkıyor.
- Kırpma/log, ifade filtresi (%10 eşiği yalnız AML'de açılan geni tutuyor), Welch skoru, AS1 testi ve etiketsiz eşik kalibrasyonu.

Testler her push'ta GitHub Actions'ta da çalışıyor (`.github/workflows/tests.yml`, paketler `requirements-ci.txt`).

## Klasörler

```
tests/     sızıntı ve pipeline testleri (sentetik veri)
scripts/   veri kontrolü, EDA ve model deneylerini tek komutla çalıştıran betikler
src/       yükleme, ön işleme, model ve analiz kodu
figures/   üretilen şekiller (PDF + PNG, TR ve EN)
results/   model deneylerinin csv çıktıları
reports/   ara rapor, final raporu ve sonuç dosyaları
data/      ham ve işlenmiş veri (git'e eklenmiyor)
```

## GenAI kullanımı

Kodun ve rapor metninin hazırlanmasında Claude Opus 5.5'ten, literatürdeki makalelerden bilgi edinmede Google NotebookLM'den yararlandım. Kodu ve sonuçları gözden geçirip doğruladım. Ayrıntılı beyan ve kullanım günlüğü final raporunun Ek A bölümünde.
