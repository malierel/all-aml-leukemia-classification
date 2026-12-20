# Proje: ALL/AML Lösemi Alt Tip Sınıflandırması (Dönem Projesi)

Bu, bireysel bir ders projesidir. Ara rapor (EDA) teslim edildi. Şu an **final raporu** aşamasındayız:
sızıntısız pipeline, nested CV, en az 3 ML yöntemi, MILE'da aynı protokol, bonuslar (B1, B2) ve
IEEE formatında 6 sayfalık final raporu (Türkçe ve İngilizce iki sürüm).

## Referans dosyalar (önce bunları oku)
- `Donem_projesi_rapor_rehber.pdf`: dersin yönergesi. Final için Bölüm 5 (rapor yapısı), Bölüm 6
  (değerlendirme kriterleri), Bölüm 8 (bonuslar), Bölüm 9 (GenAI ve özgünlük) esas alınır.
- `reports/ara_rapor.tex`: teslim edilmiş ara rapor. Artık **değiştirilmez**; final raporu ayrı dosyadadır.
- `reports/eda_sonuclari.md`: EDA sayıları (final raporundaki Datasets/EDA bölümü buradan beslenir).
- `src/` altındaki EDA modülleri ve `scripts/run_eda.py`: EDA'yı yeniden üretir.

## Çalışma kuralları (özgünlük, yönerge gereği)
1. **Git commit ATMA.** Commit'leri öğrenci kendisi atar; Git geçmişi özgünlük kanıtı olarak puanlanıyor.
   Her adımın sonunda bir commit mesajı **öner**, o kadar.
2. **Küçük adımlarla ilerle.** Bir adımı bitir, ne yaptığını ve **neden** yaptığını sade Türkçeyle açıkla,
   sonra dur ve onay bekle. Öğrenci videoda kodu kendi sesiyle anlatacak; anlamadığı kod işine yaramaz.
3. **Sayı uydurma.** Rapora girecek her sayı koddan gelmeli. Model sonuçları
   `reports/model_sonuclari.md` dosyasına yazılır (bulgu · sayı · hangi betik/şekil üretti).
4. Bir varsayım (sütun yapısı, ölçek, dosya biçimi, kütüphane davranışı) doğrulanmadan kullanılmaz.

## Teknik kurallar
- Ortam: Windows + VS Code + `.venv` (Python 3.12). Bağımlılıklar `requirements.txt` içinde sabit;
  yeni paket gerekirse sürümüyle oraya ekle.
- Sabit seed: `src/config.py` içindeki `SEED`; tekrarlı CV için en az 5 farklı seed (`SEEDS`).
- Ham veri `data/raw/` altında kalır, git'e girmez. Ara çıktılar `data/processed/`, model sonuçları
  `results/` altına.
- Kod `src/` (fonksiyonlar) ve `scripts/` (çalıştırılabilir adımlar) altında.
  `python scripts/run_eda.py` EDA'yı, `python scripts/run_models.py` tüm model deneylerini, tabloları,
  şekilleri ve `model_sonuclari.md` dosyasını tek komutla yeniden üretebilmeli.
- Şekiller: `figures/` altına **PDF** + 300 dpi PNG; Türkçe ve İngilizce rapor için etiket dili ayarlanabilir;
  IEEE tek sütun (~3.5 inç); sınıf renkleri tüm şekillerde aynı.
- Kod yorumları Türkçe, günlük konuşma dilinde, "neden"i anlatan türden (öğrenci videoda anlatacak).
- Etiket kodlaması: ALL = 0, AML = 1; etiketler hasta **numarasına** göre eşlenir.

## Sızıntı ve doğrulama kuralları (yönerge Bölüm 6)
- Veriden bir şey öğrenen her adım (filtre, ölçekleme, öznitelik seçimi, yeniden örnekleme) sklearn
  `Pipeline` içinde olur ve yalnızca eğitim katında `fit` edilir.
- Golub bağımsız test seti (34) yalnızca **bir kez**, model seçimi bittikten sonra kullanılır.
- Zorunlu protokol: (a) 38/34 sabit bölme, (b) 72 örnekte nested stratified CV (dış 5×5 tekrarlı,
  iç döngü hiperparametre ayarı), en az 5 seed; ikisinin farkı tartışılır. MILE'da aynı protokol.
- Zorunlu metrikler: Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1, ROC-AUC ve
  karışıklık matrisi; ortalama ± std ve %95 Gİ. Yöntemler istatistiksel testle karşılaştırılır.
- Bonus modeller (MLP, TabPFN) aynı dış katlarla ve aynı metriklerle değerlendirilir.

## Rapor
- `reports/final_rapor_tr.tex` ve `reports/final_rapor_en.tex`: IEEEtran conference, en fazla 6 sayfa
  (kaynaklar dahil), Abstract (150–200 kelime) + Index Terms, en az 20 kaynak, ilk sayfada dipnot olarak
  video ve kod deposu URL'si.
- Türkçe metin `turkish-humanizer`, İngilizce metin `humanizer` skill'iyle insan elinden çıkmış gibi yazılır.
- Ek A (GenAI beyanı ve günlüğü) için taslak hazırlanabilir; Ek B ("kendi sözlerimle") öğrencinin kendisi
  tarafından yazılır.
