"""Bütün model deneylerini çalıştırıp results/*.csv tablolarını ve reports/model_sonuclari.md dosyasını üretiyor.

Kullanım:
  python scripts/run_models.py           # daha önce hesaplanmış deneyleri csv'den okur, eksikleri çalıştırır
  python scripts/run_models.py --force   # her şeyi sıfırdan hesaplar (Golub nested CV ~5-6 dk)

Deneyler uzun sürdüğü için sonuçları csv'ye kaydedip tekrar kullanıyoruz; --force ile hepsi yeniden üretilir.
Rapordaki her model sayısı bu betiğin çıktısından geliyor (yönerge 6.9).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from src.config import RESULTS, ROOT, SEEDS
from src.bonus_models import BONUS_JOBS, bonus_models_fn, mlp_loss_curves
from src.cross_dataset import load_common, run_transfer
from src.interpret import most_chosen_params
from src.stats_compare import corrected_ttest
from statsmodels.stats.multitest import multipletests
from src.experiments import run_fixed_split, run_nested_cv
from src.leakage_check import fit_only_on_train_test, random_label_test
from src.load_golub import load_all
from src.model_report import (chosen_params, confusion_totals, fixed_summary, md_table, nested_summary,
                              tr_num)
from src.ablation import (K_CURVE, SELECTORS, VARIANTS, run_k_curve, run_preproc_ablation, run_search_ablation,
                          run_selector_ablation, IMPUTERS, run_impute_ablation)
from src.interpret import (gene_descriptions, permutation_importance_fixed, run_learning_curves,
                           selection_stability)
from src.model_plots import (plot_all_methods_box, plot_confusion, plot_cv_box, plot_hparam, plot_importance,
                             plot_errors, plot_k_and_loss, plot_k_curve, plot_learning, plot_loss_curves, plot_roc_pr,
                             plot_transfer)
from src.models import get_models
from src.baselines import MODULE_PIPE, get_baselines, get_module_baseline
from src.pipeline import build_pipeline
from src.error_analysis import (golub_correlations, golub_profile, load_preds, mile_subclass_errors,
                                 patient_errors)
from src.load_mile import read_metadata, select_all_aml
from src.stats_compare import mcnemar_tests, nested_tests
from src.threshold_shift import as1_test, threshold_shift, threshold_summary

REPORT = ROOT / "reports" / "model_sonuclari.md"
FORCE = "--force" in sys.argv
RESULTS.mkdir(exist_ok=True)


def cached(name, fn):
    """fn birden fazla tablo döndürüyor; her birini results/<name>_<i>.csv olarak saklıyoruz."""
    parts = ["folds", "preds", "inner"]
    paths = [RESULTS / f"{name}_{p}.csv" for p in parts]
    if not FORCE and all(p.exists() for p in paths):
        print(f"{name}: kayıtlı sonuçlar okunuyor")
        return [pd.read_csv(p) for p in paths]
    print(f"{name}: hesaplanıyor...")
    out = fn()
    for df, p in zip(out, paths):
        df.to_csv(p, index=False)
    return out


def section_leakage():
    a, b = fit_only_on_train_test(), random_label_test()
    return [
        "## 1. Sızıntısız pipeline ve sızıntı kontrolü", "",
        "Zincir (`src/pipeline.py`): ClipLog2 (20–16.000 kırpma + log2) → ExpressedFilter (eğitim katındaki",
        "hastaların ≥%10'unda tabanın üstünde) → StandardScaler → SelectKBest (Welch |t|) → sınıflandırıcı.",
        "Öğrenen her adım Pipeline içinde; yalnızca eğitim katında fit edilir. AFFX kontrol probları dışarıda.", "",
        "| Bulgu | Sayı | Kaynak |", "|---|---|---|",
        f"| 38 eğitim hastasında filtre sonrası gen sayısı | {a['n_gen_filtre_sonrasi']} | `src/leakage_check.py` |",
        f"| Test seti tahmini filtre/ölçek/seçim kararlarını değiştirdi mi | "
        f"{'Hayır' if a['test_tahmini_kararlari_degistirmedi'] else 'EVET'} | `src/leakage_check.py` |",
        f"| 38 eğitimle seçilen 50 gen ile 72 hastanın tümüyle seçilen 50 genin ortağı | "
        f"{a['egitim_ile_72_secimi_ortak_gen']} / 50 | `src/leakage_check.py` |",
        f"| Rastgele etiket, doğru pipeline (seçim kat içinde), ROC-AUC | "
        f"{tr_num(b['auc_dogru_ort'])} ± {tr_num(b['auc_dogru_std'])} | "
        f"`src/leakage_check.py` ({b['n_perm']} permütasyon, 5×5 CV, k={b['k']}) |",
        f"| Rastgele etiket, sızıntılı yol (seçim tüm 72 hastada), ROC-AUC | "
        f"{tr_num(b['auc_sizintili_ort'])} ± {tr_num(b['auc_sizintili_std'])} | `src/leakage_check.py` |", "",
    ]


def section_search_space():
    lines = ["## 2. Arama uzayları (`src/models.py`)", "",
             "| Yöntem | Aday ayar sayısı | Izgara |", "|---|---|---|"]
    for name, (_, grid) in get_models().items():
        n = len(ParameterGrid(grid))
        lines.append(f"| {name} | {n} | `{grid}` |")
    lines += ["", "Tüm yöntemlerde `class_weight=\"balanced\"`. Arama: Grid Search; iç döngü 5 katlı "
              "tabakalı CV. Seçim kuralı: en yüksek Balanced Accuracy, eşitlikte ROC-AUC, o da eşitse "
              "ızgarada önce gelen (daha basit) ayar (`src/experiments.py: pick_best`).", ""]
    return lines


def section_results(title, summ, folds, note):
    cm = confusion_totals(folds)
    lines = [title, "", note, "", md_table(summ), "",
             "Toplam karışıklık matrisi (pozitif = AML):", "",
             "| Yöntem | TN | FP | FN | TP |", "|---|---|---|---|---|"]
    lines += [f"| {m} | {r.tn} | {r.fp} | {r.fn} | {r.tp} |" for m, r in cm.iterrows()]
    lines += ["", "En sık seçilen ayarlar (seçilme sayısı):", ""]
    lines += [f"- {m}: {d}" for m, d in chosen_params(folds).items()]
    t = folds.groupby("method", sort=False)[["fit_time_s", "not_converged"]].agg(["mean", "sum"])
    lines += ["", "| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsamayan son model (adet) |", "|---|---|---|"]
    lines += [f"| {m} | {tr_num(r[('fit_time_s','mean')],1)} | {int(r[('not_converged','sum')])} / {len(folds) // folds.method.nunique()} |"
              for m, r in t.iterrows()]
    return lines + [""]


def section_ablation_inner(nf_new):
    """İlk denemede iç döngü yalnızca ROC-AUC ile seçim yapıyordu. O sonuçları results/ablation_inner_auc/
    altında sakladık; yeni kuralla yan yana koyuyoruz (yönergedeki 'ön işleme/seçim kararlarının etkisi')."""
    old = RESULTS / "ablation_inner_auc" / "golub_nested_folds.csv"
    if not old.exists():
        return []
    nf_old = pd.read_csv(old)
    cols = ["balanced_accuracy", "recall", "roc_auc"]
    lines = ["## 5. Ablasyon: iç döngü seçim ölçütü (nested CV, 25 dış kat)", "",
             "| Yöntem | İç ölçüt | BalAcc | Rec(Sens) | AUC |", "|---|---|---|---|---|"]
    for m in nf_new["method"].unique():
        for label, df in [("yalnız AUC", nf_old), ("BalAcc → AUC", nf_new)]:
            g = df[df.method == m]
            cells = [f"{tr_num(g[c].mean())} ± {tr_num(g[c].std(ddof=1))}" for c in cols]
            lines.append(f"| {m} | {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def cached_df(name, fn):
    """Tek tablo döndüren uzun deneyler için önbellek (results/<name>.csv)."""
    path = RESULTS / f"{name}.csv"
    if not FORCE and path.exists():
        print(f"{name}: kayıtlı sonuçlar okunuyor")
        return pd.read_csv(path)
    print(f"{name}: hesaplanıyor...")
    df = fn()
    df.to_csv(path, index=False)
    return df


def ms(s):
    return f"{tr_num(s.mean())} ± {tr_num(s.std(ddof=1))}"


def section_ablation(nf, ab, kc):
    lines = ["## 8. Ablasyon: ön işleme adımları (nested CV, 25 dış kat, aynı protokol)", "",
             "| Yöntem | Tam pipeline | " + " | ".join(VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
    for m in nf.method.unique():
        cells = [ms(nf[nf.method == m].balanced_accuracy)]
        cells += [ms(ab[(ab.method == m) & (ab.variant == v)].balanced_accuracy) for v in VARIANTS]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "Değerler dengeli doğruluk (ortalama ± std).", "",
              "## 9. Ablasyon: seçilen gen sayısı k (nested CV, diğer ayarlar iç döngüde aranıyor)", "",
              "| Yöntem | " + " | ".join(f"k={k}" for k in K_CURVE) + " |", "|---|" + "---|" * len(K_CURVE)]
    for m in kc.method.unique():
        g = kc[kc.method == m]
        lines.append(f"| {m} | " + " | ".join(tr_num(g[g.k == k].balanced_accuracy.mean()) for k in K_CURVE) + " |")
    lines += ["", "Değerler dengeli doğruluk ortalaması (25 dış kat). Şekil: `fig12_k_egrisi`.", ""]
    return lines


def section_selector(nf, sa):
    """Öznitelik seçimi türü: filtre (Welch, ana deney) / gömülü (L1) / boyut indirgeme (PCA)."""
    cols = ["Welch (filtre, ana)"] + list(SELECTORS)
    lines = ["## 9b. Ablasyon: öznitelik seçimi türü (nested CV, 25 dış kat, aynı protokol)", "",
             "Aynı k ızgarası [10, 50, 200] iç döngüde aranıyor. L1 en fazla eğitim hastası kadar gen seçebiliyor; "
             "PCA bileşen sayısı n−1 ile sınırlı (k=200 pratikte ~56).", "",
             "| Yöntem | Metrik | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for m in nf.method.unique():
        for met, lab in [("balanced_accuracy", "BalAcc"), ("roc_auc", "AUC")]:
            cells = [ms(nf[nf.method == m][met])]
            cells += [ms(sa[(sa.method == m) & (sa.selector == v)][met]) for v in SELECTORS]
            lines.append(f"| {m} | {lab} | " + " | ".join(cells) + " |")
    lines += ["", "Welch ile her alternatif arasında düzeltmeli eşleştirilmiş t-testi (BalAcc, aynı 25 kat):", "",
              "| Yöntem | Seçici | Ort. fark (alternatif − Welch) | p |", "|---|---|---|---|"]
    for m in nf.method.unique():
        a = nf[nf.method == m].sort_values(["seed", "fold"])
        for v in SELECTORS:
            b = sa[(sa.method == m) & (sa.selector == v)].sort_values(["seed", "fold"])
            t, pval = corrected_ttest(b.balanced_accuracy.values, a.balanced_accuracy.values,
                                      a.n_train.iloc[0], a.n_test.iloc[0])
            lines.append(f"| {m} | {v} | {tr_num((b.balanced_accuracy.values - a.balanced_accuracy.values).mean())} | {p_fmt(pval)} |")
    return lines + [""]


def section_search(nf, ra):
    """Arama yöntemi: Grid (ana deney) vs Randomized (aynı bütçe, sürekli uzay)."""
    lines = ["## 9c. Ablasyon: hiperparametre arama yöntemi (nested CV, 25 dış kat)", "",
             "Randomized Search, Grid ile aynı aday sayısını (LR 45, SVM 51, RF 12) sürekli dağılımlardan çekiyor "
             "(C ve gamma log-düzgün, l1_ratio ve max_features düzgün, k ∈ {5, 10, 20, 50, 100, 200, 500}).", "",
             "| Yöntem | Arama | BalAcc | AUC | Ort. süre (s) | En sık seçilen k |", "|---|---|---|---|---|---|"]
    for m in nf.method.unique():
        for lab, f in [("Grid", nf[nf.method == m]), ("Randomized", ra[ra.method == m])]:
            ks = f.best_params.str.extract(r"'select__k': (\d+)")[0].value_counts()
            lines.append(f"| {m} | {lab} | {ms(f.balanced_accuracy)} | {ms(f.roc_auc)} | "
                         f"{tr_num(f.fit_time_s.mean(), 1)} | {ks.index[0]} ({ks.iloc[0]}/{len(f)}) |")
    lines += ["", "| Yöntem | Ort. fark BalAcc (Randomized − Grid) | Düzeltmeli t p |", "|---|---|---|"]
    for m in nf.method.unique():
        a = nf[nf.method == m].sort_values(["seed", "fold"])
        b = ra[ra.method == m].sort_values(["seed", "fold"])
        _, pval = corrected_ttest(b.balanced_accuracy.values, a.balanced_accuracy.values,
                                  a.n_train.iloc[0], a.n_test.iloc[0])
        lines.append(f"| {m} | {tr_num((b.balanced_accuracy.values - a.balanced_accuracy.values).mean())} | {p_fmt(pval)} |")
    return lines + [""]


def section_errors():
    """Hata analizi (betimleyici): nested CV dış kat tahminleri, 5 yöntem × 5 seed = hasta başına 25 tahmin."""
    gp = load_preds("golub")
    ov, bm = patient_errors(gp)
    prof = golub_profile()
    d = prof.join(ov[["err_rate", "n_err"]])
    d.to_csv(RESULTS / "error_golub_patients.csv")
    cor = golub_correlations(prof, ov)
    sub, md_ = mile_subclass_errors(load_preds("mile"), select_all_aml(read_metadata()))
    sub.to_csv(RESULTS / "error_mile_subclass.csv", index=False)
    mo, _ = patient_errors(load_preds("mile"))
    hard = d[d.err_rate > 0].sort_values("err_rate", ascending=False)
    lines = ["## 17. Hata analizi (nested CV dış kat tahminleri; 3 ana + 2 bonus yöntem × 5 seed = hasta başına 25 tahmin)", "",
             f"Golub: {int((ov.n_err == 0).sum())} / {len(ov)} hasta hiçbir tahminde yanlış değil; "
             f"{int((ov.err_rate == 1).sum())} hasta 25 tahminin hepsinde yanlış; "
             f"{int((ov.err_rate > 0.5).sum())} hasta tahminlerin yarısından fazlasında yanlış.", "",
             "| Hasta | Set | Gerçek | Hata oranı | " + " | ".join(bm.columns) +
             " | Present oranı | Ham medyan | Marj | AML-yüksek gen z | ALL-yüksek gen z |",
             "|---|---|---|---|" + "---|" * len(bm.columns) + "---|---|---|---|---|"]
    for i, r in hard.iterrows():
        lines.append(f"| {i} | {r.split} | {'AML' if r.y else 'ALL'} | {tr_num(r.err_rate, 2)} | "
                     + " | ".join(tr_num(bm.loc[i, m], 1) for m in bm.columns)
                     + f" | {tr_num(r.present)} | {int(r.median_raw)} | {tr_num(r.margin, 2)} | "
                     f"{tr_num(r.aml_up_z, 2)} | {tr_num(r.all_up_z, 2)} |")
    for c in (0, 1):
        g = d[d.y == c]
        lines.append(f"| tüm {'AML' if c else 'ALL'} (medyan) | | | {tr_num(g.err_rate.median(), 2)} | "
                     + " | " * (len(bm.columns) - 1) + f" | {tr_num(g.present.median())} | {int(g.median_raw.median())} | "
                     f"{tr_num(g.margin.median(), 2)} | {tr_num(g.aml_up_z.median(), 2)} | {tr_num(g.all_up_z.median(), 2)} |")
    lines += ["", "Marj: EDA'da 38 eğitim hastasından seçilen en iyi 50 Welch geninde, hastanın kendi sınıf ortalamasına "
              "korelasyonu − öbür sınıfa korelasyonu (eğitim hastası kendi ortalamasından çıkarıldı). Negatif = öbür sınıfa "
              "daha benzer. z değerleri eğitim setinin ortalama/std'siyle.", "",
              f"AML hastaları içinde 66'nın marj yüzdelik sırası: {tr_num(d[d.y == 1].margin.rank(pct=True).get(66, float('nan')), 2)}; "
              f"marjı negatif hastalar: {', '.join(str(i) for i in d.index[d.margin < 0])}.", "",
              "Hata oranı ile göstergeler arasında Spearman korelasyonu (72 hasta):", "",
              "| Gösterge | ρ | p |", "|---|---|---|"]
    lab = {"present": "Present oranı", "scale_dev": "Ölçek sapması (log2 medyanın tipikten mutlak farkı)", "margin": "Marj"}
    lines += [f"| {lab[k]} | {tr_num(r, 3)} | {p_fmt(p)} |" for k, (r, p) in cor.items()]
    lines += ["", f"MILE: {int((mo.n_err == 0).sum())} / {len(mo)} hasta hiç yanlış değil; "
              f"{int((mo.err_rate > 0.5).sum())} hasta yarıdan fazla yanlış; {int((mo.err_rate == 1).sum())} hasta hep yanlış.", "",
              "| Alt sınıf | Sınıf | n | Ort. hata oranı | Yarıdan fazla yanlış (hasta) | Fisher p | p (Holm) |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.subclass} | {r.cancer} | {r.n} | {tr_num(r.err_rate)} | {r.n_hard} | {p_fmt(r.fisher_p)} | {p_fmt(r.p_holm)} |"
              for r in sub.itertuples()]
    ts = md_.groupby("tissue").err_rate.agg(["mean", "count"])
    lines += ["", "Doku türüne göre (MILE): " + "; ".join(f"{k} {tr_num(r['mean'])} (n={int(r['count'])})" for k, r in ts.iterrows()), ""]
    figs = [plot_errors(bm, ov, sub, "fig22_hata_analizi", lang) for lang in ("tr", "en")]
    lines += ["Üretilen dosyalar: " + ", ".join(f"`{f}`" for f in figs), ""]
    return lines


def section_baselines(Xv, yv, ids, is_train, nf):
    """Taban çizgileri: modüldeki karar ağacı, pipeline içindeki karar ağacı, Golub (1999) ağırlıklı oylama."""
    def both(fn_models, kw):
        f, p, _ = run_fixed_split(Xv, yv, is_train, ids, models_fn=fn_models, pipe_kwargs=kw)
        n, npr, _ = run_nested_cv(Xv, yv, ids, models_fn=fn_models, pipe_kwargs=kw, verbose=False)
        return f, p, n, npr
    parts = [both(get_module_baseline, MODULE_PIPE), both(get_baselines, None)]
    bf = pd.concat([x[0] for x in parts]); bfp = pd.concat([x[1] for x in parts])
    bn = pd.concat([x[2] for x in parts]); bnp = pd.concat([x[3] for x in parts])
    return bf, bfp, bn, bnp


def section_baselines_md(bf, bfp, bn, nf, Xv, yv, is_train):
    lines = ["## 18. Taban çizgileri (baseline)", "",
             "DT-modül: ders modülündeki gibi ham değerler + varsayılan karar ağacı (ön işleme, gen seçimi, ayar yok). "
             "DT-pipeline: aynı ağaç bizim pipeline'ımızda, iç döngüde k, max_depth ∈ {1, 2, 3, sınırsız}, "
             "min_samples_leaf ∈ {1, 3} aranıyor. Golub-WV: Golub ve ark. (1999) SNR ile 50 gen + ağırlıklı oylama "
             "(kırpma+log2+filtre+ölçekleme sonrası; genler eğitim katından seçiliyor).", ""]
    lines += section_results("### 18a. Golub 38/34", fixed_summary(bf, bfp), bf, "38'de seçim, 34'te tek ölçüm; 5 seed.")
    lines += section_results("### 18b. Golub nested CV", nested_summary(bn), bn, "25 dış kat; ana yöntemlerle aynı katlar.")
    lines += bonus_vs_main(nf, bn, "### 18c. Taban çizgileri vs ana yöntemler (aynı 25 kat)", label="Taban")
    # Golub'un "tahmin gücü" (PS) ölçütü: 38'de eğit, 34'te PS >= 0,3 olan tahminler "kesin"
    clf, _ = get_baselines(0)["Golub-WV"]
    pipe = build_pipeline(clf, k="all").fit(Xv[is_train], yv[is_train])
    Xte, yte = Xv[~is_train], yv[~is_train]
    ps = pipe.named_steps["clf"].prediction_strength(pipe[:-1].transform(Xte))
    pred = pipe.predict(Xte)
    conf = ps >= 0.3
    lines += ["### 18d. Golub-WV tahmin gücü (38/34, deterministik)", "",
              f"PS ≥ 0,3 (kesin) tahmin: {int(conf.sum())} / {len(ps)}; bunların doğru olanı: "
              f"{int((pred[conf] == yte[conf]).sum())}. Belirsiz (PS < 0,3) {int((~conf).sum())} hastanın doğru olanı: "
              f"{int((pred[~conf] == yte[~conf]).sum())}. Golub ve ark. (1999): 29 / 34 kesin, hepsi doğru.", ""]
    return lines


def gse7186_transfer(Xg, yg, Xm, ym, genes, models_fn=get_models, n_jobs=-1):
    """Golub → GSE7186 ve MILE → GSE7186: üç veri setinde ortak genlerde, veri seti içi z-skorla.
    GSE7186'daki eksik değerler hedefin KENDİ gen medyanıyla dolduruluyor (etiket kullanmıyor; z-skorla
    aynı sınırlılık: hedefin dağılımı biliniyor varsayılıyor)."""
    from src.eda_gse7186 import load_gene_matrix
    G, ya, _ = load_gene_matrix()
    common = [g for g in genes if g in G.columns]
    idx = [genes.index(g) for g in common]
    Xa = G[common].fillna(G[common].median()).values
    parts = [run_transfer(Xg[:, idx], yg, Xa, ya.values, G.index.values, "g2a", models_fn=models_fn, n_jobs=n_jobs),
             run_transfer(Xm[:, idx], ym, Xa, ya.values, G.index.values, "m2a", models_fn=models_fn, n_jobs=n_jobs)]
    return pd.concat([a for a, _ in parts]), pd.concat([b for _, b in parts]), len(common)


def section_interpret(lc, stab, n_folds, imp, desc):
    lines = ["## 10. Öğrenme eğrileri", "",
             "Model en sık seçilen ayarla sabit; 5 katlı CV × 5 seed, dengeli doğruluk (`src/interpret.py`).", "",
             "| Yöntem | Ayar | Eğitim (en büyük n) | Doğrulama (en küçük n) | Doğrulama (en büyük n) |",
             "|---|---|---|---|---|"]
    for m in lc.method.unique():
        g = lc[lc.method == m].groupby("n_train")[["train", "valid"]].mean()
        lines.append(f"| {m} | `{lc[lc.method == m].params.iloc[0]}` | {tr_num(g.train.iloc[-1])} | "
                     f"{tr_num(g.valid.iloc[0])} (n={g.index[0]}) | {tr_num(g.valid.iloc[-1])} (n={g.index[-1]}) |")
    welch = pd.read_csv(ROOT / "data" / "processed" / "golub_train_welch.csv")
    eda_top50 = set(welch.nsmallest(50, "p")["Gene Accession Number"])
    top = stab.sort_values(ascending=False)
    always = top[top == n_folds]
    lines += ["", f"## 11. Gen seçim kararlılığı ({n_folds} dış eğitim katı, k=50)", "",
              f"- Her katta seçilen gen sayısı: {len(always)}",
              f"- En az bir katta seçilen farklı gen sayısı: {int((stab > 0).sum())}",
              f"- {n_folds} katın hepsinde seçilen genlerden EDA'nın (yalnız 38 eğitim) Welch ilk 50'sinde olan: "
              f"{len(set(always.index) & eda_top50)} / {len(always)}", "",
              "| Prob | Seçildiği kat | Açıklama |", "|---|---|---|"]
    lines += [f"| {p} | {int(c)} / {n_folds} | {desc.get(p, '')} |" for p, c in top.head(15).items()]
    lines += ["", "## 12. Gen önemleri (38/34 son modeli, seed=42)", "",
              "Model önemi: LR/doğrusal SVM'de |katsayı|, RO'da Gini; seçilen genler üzerinde toplam 1. "
              "Permutation importance: 34 testte genin değerlerini karıştırınca AUC düşüşü (50 tekrar).", ""]
    for m in imp.method.unique():
        g = imp[imp.method == m]
        lines += [f"**{m}** — seçilen gen: {g.k.iloc[0]}, test AUC: {tr_num(g.base_auc.iloc[0])}, "
                  f"önemi > 0 olan gen: {int((g.importance > 0).sum())}", "",
                  "| Prob | Model önemi (pay) | AUC düşüşü (ort ± std) | 25 katta seçilme | Açıklama |",
                  "|---|---|---|---|---|"]
        key = "model_importance" if g.model_importance.notna().all() else "importance"
        lines += [f"| {r.probe} | {'—' if pd.isna(r.model_importance) else tr_num(r.model_importance, 3)} | "
                  f"{tr_num(r.importance, 4)} ± {tr_num(r.importance_std, 4)} | "
                  f"{int(stab.get(r.probe, 0))} | {desc.get(r.probe, '')} |"
                  for r in g.nlargest(8, key).itertuples()]
        lines.append("")
    return lines


def section_as1_threshold(nested_all, transfer_preds):
    """20. bölüm: AS1'in istatistiksel cevabı ve aktarımda etiketsiz eşik kalibrasyonu."""
    a = as1_test(nested_all)
    holm = multipletests(a.p_one_sided, method="holm")[1]
    lines = ["## 20. AS1 testi ve aktarımda etiketsiz eşik kalibrasyonu", "",
             "### 20a. Golub nested BalAcc %100'den anlamlı ölçüde düşük mü? (tek örneklem düzeltmeli t, H0: ort. = 1)", "",
             "| Yöntem | Ortalama | %95 Gİ (kırpılmamış) | Tek yönlü p | Holm p | 1,0 olan kat |", "|---|---|---|---|---|---|"]
    for (_, r), h in zip(a.iterrows(), holm):
        lines.append(f"| {r.method} | {tr_num(r['mean'])} | [{tr_num(r.lo)}–{tr_num(r.hi)}] | {p_fmt(r.p_one_sided)} | "
                     f"{p_fmt(h)} | {r.folds_at_1}/{r.n_folds} |")
    lines += ["", "Nadeau–Bengio düzeltmeli varyansla; `src/threshold_shift.py::as1_test`.", "",
              "### 20b. Etiketsiz eşik: hedef skorlarına 2 bileşenli GMM (yalnız z-skorlu aktarım, 5 seed ortalaması)", "",
              "Eşik hedefin kendi skorlarından etiket kullanmadan seçilir; etiketler yalnız ölçümde kullanılır. "
              "Yöntem sonuçlardan önce seçildi ve bütün yön ve yöntemlere aynen uygulandı.", "",
              "| Yön | Yöntem | Eşik | BalAcc | Recall | Specificity | Tahmini AML oranı | Gerçek AML oranı |",
              "|---|---|---|---|---|---|---|---|"]
    r = threshold_shift(transfer_preds)
    for _, x in threshold_summary(r).iterrows():
        lines.append(f"| {x.direction} | {x.method} | {x.threshold} | {tr_num(x.balanced_accuracy)} | {tr_num(x.recall)} | "
                     f"{tr_num(x.specificity)} | {tr_num(x.pred_aml_rate)} | {tr_num(x.true_aml_rate)} |")
    w = r.pivot_table(index=["direction", "method", "seed"], columns="threshold", values="balanced_accuracy")
    up = (w["GMM"] > w["varsayılan"] + 1e-12).groupby(level=[0, 1]).sum()
    lines += ["", "GMM eşiğinin varsayılandan iyi olduğu seed sayısı (5 üzerinden): "
              + ", ".join(f"{d}/{m}: {int(v)}" for (d, m), v in up.items()), ""]
    return lines


def section_stats_nested(nf, title):
    lines = [title, ""]
    for metric in ["balanced_accuracy", "roc_auc"]:
        df, fr = nested_tests(nf, metric)
        lines += [f"**{metric}** — Friedman χ² = {tr_num(fr['friedman_chi2'], 2)}, p = {p_fmt(fr['friedman_p'])}", "",
                  "| A | B | Ort. fark (A−B) | A iyi / B iyi / eşit (kat) | Düzeltmeli t | p (Holm) | Wilcoxon p (Holm) |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.A} | {r.B} | {tr_num(r.mean_diff)} | {r.wins_A} / {r.wins_B} / {r.ties} | "
                  f"{tr_num(r.t, 2)} | {p_fmt(r.p_t_holm)} | {p_fmt(r.p_wilcoxon_holm)} |" for r in df.itertuples()]
        lines.append("")
    return lines


def section_transfer(tf, tp):
    names = {"g2m": "Golub (72) → MILE (1.292)", "m2g": "MILE (1.292) → Golub (72)"}
    lines = ["## 15. Veri setleri arası aktarım (AS2)", "",
             "Model seçimi kaynak veri setinde (iç 5 katlı CV), ölçüm hedef veri setinin tamamında tek seferde. "
             "Ortak 4.975 gen. 'z' = her veri seti kendi içinde gen bazında z-skor (etiketsiz); 'ham' = z-skorsuz. "
             "5 seed ortalaması ± std; köşeli parantez: hedef hastalar üzerinde %95 bootstrap Gİ (seed ortalaması).", ""]
    for d in ["g2m", "m2g"]:
        for z in [True, False]:
            f = tf[(tf.direction == d) & (tf.within_z == z)]
            p = tp[(tp.direction == d) & (tp.within_z == z)]
            if f.empty:
                continue
            lines += [f"**{names[d]}, {'z' if z else 'ham'}**", "", md_table(fixed_summary(f, p)), ""]
    return lines


def bonus_vs_main(main, bonus, title, label="Bonus"):
    """Her bonus modeli her ana yöntemle aynı 25 dış katta karşılaştır (düzeltmeli t, Holm)."""
    rows = []
    for b in bonus.method.unique():
        for m in main.method.unique():
            A = bonus[bonus.method == b].sort_values(["seed", "fold"])
            B = main[main.method == m].sort_values(["seed", "fold"])
            assert (A[["seed", "fold"]].values == B[["seed", "fold"]].values).all()  # aynı katlar mı
            t, p = corrected_ttest(A.balanced_accuracy.values, B.balanced_accuracy.values,
                                   A.n_train.mean(), A.n_test.mean())
            rows.append((b, m, (A.balanced_accuracy.values - B.balanced_accuracy.values).mean(), t, p))
    df = pd.DataFrame(rows, columns=["A", "B", "diff", "t", "p"])
    df["p_holm"] = multipletests(df.p, method="holm")[1]
    lines = [title, "", f"| {label} (A) | Ana yöntem (B) | Ort. fark BalAcc (A−B) | Düzeltmeli t | p (Holm) |",
             "|---|---|---|---|---|"]
    lines += [f"| {r.A} | {r.B} | {tr_num(r.diff)} | {tr_num(r.t, 2)} | {p_fmt(r.p_holm)} |" for r in df.itertuples()]
    return lines + [""]


def p_fmt(p):
    return "<0,001" if p < 0.001 else tr_num(p)


def section_stats(nf, fpred):
    lines = ["## 6. İstatistiksel karşılaştırma", "",
             "Nested CV: aynı 25 dış katta eşleşik karşılaştırma. Ana test Nadeau–Bengio düzeltmeli t-testi "
             "(katlar bağımsız olmadığı için); destek olarak Wilcoxon işaretli sıra testi. Üç ikili karşılaştırma "
             "için Holm düzeltmesi (`src/stats_compare.py`).", ""]
    for metric in ["balanced_accuracy", "roc_auc"]:
        df, fr = nested_tests(nf, metric)
        lines += [f"**{metric}** — Friedman χ² = {tr_num(fr['friedman_chi2'], 2)}, p = {p_fmt(fr['friedman_p'])}", "",
                  "| A | B | Ort. fark (A−B) | A iyi / B iyi / eşit (kat) | Düzeltmeli t | p (Holm) | Wilcoxon p (Holm) |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.A} | {r.B} | {tr_num(r.mean_diff)} | {r.wins_A} / {r.wins_B} / {r.ties} | "
                  f"{tr_num(r.t, 2)} | {p_fmt(r.p_t_holm)} | {p_fmt(r.p_wilcoxon_holm)} |" for r in df.itertuples()]
        lines.append("")
    lines += ["38/34 bölmesi: 34 test hastasında ikili McNemar (kesin binom) testi, her seed ayrı; "
              "'yalnız A doğru' = A'nın doğru, B'nin yanlış bildiği hasta sayısı.", "",
              "| Seed | A | B | Yalnız A doğru | Yalnız B doğru | p (Holm) |", "|---|---|---|---|---|---|"]
    for seed in sorted(fpred.seed.unique()):
        for r in mcnemar_tests(fpred, seed).itertuples():
            lines.append(f"| {seed} | {r.A} | {r.B} | {r.only_A_correct} | {r.only_B_correct} | {p_fmt(r.p_holm)} |")
    return lines + [""]


def section_figures(nf, npred):
    figs = []
    for lang in ("tr", "en"):
        figs.append(plot_cv_box(nf, "fig09_cv_kutu", lang))
        figs.append(plot_roc_pr(npred, "fig10_roc_pr", lang))
        figs.append(plot_confusion(nf, "fig11_karisiklik", lang))
    return ["## 7. Şekiller", "",
            "- `fig09_cv_kutu`: nested CV dış kat skorları (dengeli doğruluk, ROC-AUC); elmas = ortalama.",
            "- `fig10_roc_pr`: nested CV, her seed'de 72 hastanın dış kat tahminlerinden ROC ve PR eğrisi; "
            "5 seed ortalaması ± std. Lejanttaki AUC: seed başına birleştirilmiş tahminlerin AUC ortalaması.",
            "- `fig11_karisiklik`: nested CV toplam karışıklık matrisi (5 seed × 72 = 360 tahmin), satır yüzdeleri.",
            "", "Üretilen dosyalar: " + ", ".join(f"`{f}`" for f in figs), ""]


def main():
    X, y, split = load_all()
    Xv, yv, ids = X.values, y.values, X.index.values
    is_train = (split == "train").values

    md = ["# Model Deneyleri — Sonuçlar (Final)", "",
          "Bu dosya `python scripts/run_models.py` ile her seferinde baştan yazılır; her sayı koddan gelir.", ""]
    # Yöntem bölümündeki pipeline diyagramı (fig01); veri gerektirmiyor, her çalıştırmada yeniden çiziliyor
    from src.pipeline_diagram import plot_pipeline
    md += ["Pipeline diyagramı: " + ", ".join(f"`{plot_pipeline(l)}`" for l in ("tr", "en")), ""]
    md += section_leakage()
    md += section_search_space()

    ff, fp, _ = cached("golub_fixed", lambda: run_fixed_split(Xv, yv, is_train, ids))
    md += section_results(
        "## 3. Golub sabit 38/34 bölme", fixed_summary(ff, fp), ff,
        f"Model seçimi 38 eğitim hastasında (iç CV), ölçüm 34 test hastasında tek seferde. "
        f"Değerler {len(SEEDS)} seed üzerinden ortalama ± std; köşeli parantez: "
        f"34 test hastası üzerinde %95 bootstrap Gİ (2.000 örnekleme, seed ortalaması).")

    nf, npred, _ = cached("golub_nested", lambda: run_nested_cv(Xv, yv, ids))
    md += section_results(
        "## 4. Golub nested CV (72 hasta)", nested_summary(nf), nf,
        f"Dış döngü 5 katlı tabakalı CV × {len(SEEDS)} seed = {len(nf) // len(get_models())} dış kat; "
        f"iç döngü 5 katlı CV ile ayar. Değerler dış katlar üzerinden ortalama ± std; köşeli parantez: "
        f"Nadeau–Bengio düzeltmeli %95 Gİ.")

    md += section_ablation_inner(nf)
    md += section_stats(nf, fp)
    md += section_figures(nf, npred)

    ab = cached_df("golub_ablation_preproc", lambda: run_preproc_ablation(Xv, yv, ids))
    kc = cached_df("golub_kcurve", lambda: run_k_curve(Xv, yv, ids))
    md += section_ablation(nf, ab, kc)
    sa = cached_df("golub_ablation_selector", lambda: run_selector_ablation(Xv, yv, ids))
    md += section_selector(nf, sa)
    ra = cached_df("golub_ablation_search", lambda: run_search_ablation(Xv, yv, ids))
    md += section_search(nf, ra)

    ni = pd.read_csv(RESULTS / "golub_nested_inner.csv")
    lc = cached_df("golub_learning_curves", lambda: run_learning_curves(Xv, yv, nf))
    stab, n_folds = selection_stability(Xv, yv, X.columns)
    imp = cached_df("golub_perm_importance", lambda: permutation_importance_fixed(Xv, yv, is_train, X.columns))
    desc = gene_descriptions()
    md += section_interpret(lc, stab, n_folds, imp, desc)
    figs = []
    for lang in ("tr", "en"):
        figs += [plot_k_curve(kc, "fig12_k_egrisi", lang), plot_hparam(ni, "fig13_hiperparametre", lang),
                 plot_learning(lc, "fig14_ogrenme_egrisi", lang),
                 plot_importance(imp, desc, "fig15_gen_onemi", lang)]
    md += ["Üretilen dosyalar: " + ", ".join(f"`{f}`" for f in figs), ""]

    # ---- MILE ----
    Xg, yg, gid, Xm, ym, mid, genes = load_common()
    mf, mp, _ = cached("mile_nested", lambda: run_nested_cv(Xm, ym, mid, dataset="mile"))
    md += section_results(
        "## 13. MILE nested CV (1.292 hasta, ortak 4.975 gen)", nested_summary(mf), mf,
        f"Golub ile aynı yöntemler, arama uzayı ve protokol (5 katlı dış CV × {len(SEEDS)} seed, iç 5 katlı CV). "
        f"Kırpma/log yok (veri yayımlandığı haliyle quantile normalize). Köşeli parantez: Nadeau–Bengio "
        f"düzeltmeli %95 Gİ.")
    md += section_stats_nested(mf, "## 14. MILE istatistiksel karşılaştırma (Nadeau–Bengio t, Friedman, Wilcoxon; Holm)")

    def transfer_all():
        parts = [run_transfer(Xg, yg, Xm, ym, mid, "g2m", within_z=z) for z in (True, False)]
        parts += [run_transfer(Xm, ym, Xg, yg, gid, "m2g", within_z=z) for z in (True, False)]
        return pd.concat([a for a, _ in parts]), pd.concat([b for _, b in parts])

    tpath = [RESULTS / "transfer_folds.csv", RESULTS / "transfer_preds.csv"]
    if FORCE or not all(p.exists() for p in tpath):
        print("transfer: hesaplanıyor...")
        tf, tp = transfer_all()
        tf.to_csv(tpath[0], index=False); tp.to_csv(tpath[1], index=False)
    else:
        tf, tp = pd.read_csv(tpath[0]), pd.read_csv(tpath[1])
    md += section_transfer(tf, tp)

    figs = []
    for lang in ("tr", "en"):
        figs += [plot_cv_box(mf, "fig16_mile_cv_kutu", lang), plot_roc_pr(mp, "fig17_mile_roc_pr", lang),
                 plot_confusion(mf, "fig18_mile_karisiklik", lang), plot_transfer(tf, "fig19_aktarim", lang)]
    md += ["Üretilen dosyalar: " + ", ".join(f"`{f}`" for f in figs), ""]

    # ---- Bonus modeller (B1 MLP, B2 TabPFN): aynı protokol, aynı dış katlar ----
    bf, bfp, bn, bnp, bm, bmp, btf, btp = ([] for _ in range(8))
    for name in BONUS_JOBS:
        fn, nj = bonus_models_fn(name), BONUS_JOBS[name]
        a, b, _ = cached(f"bonus_{name}_golub_fixed", lambda: run_fixed_split(Xv, yv, is_train, ids, models_fn=fn, n_jobs=nj))
        bf.append(a); bfp.append(b)
        a, b, _ = cached(f"bonus_{name}_golub_nested", lambda: run_nested_cv(Xv, yv, ids, models_fn=fn, n_jobs=nj))
        bn.append(a); bnp.append(b)
        a, b, _ = cached(f"bonus_{name}_mile_nested", lambda: run_nested_cv(Xm, ym, mid, dataset="mile", models_fn=fn, n_jobs=nj))
        bm.append(a); bmp.append(b)
        tp_ = [RESULTS / f"bonus_{name}_transfer_folds.csv", RESULTS / f"bonus_{name}_transfer_preds.csv"]
        if FORCE or not all(p.exists() for p in tp_):
            print(f"bonus {name} aktarım: hesaplanıyor...")
            r1 = run_transfer(Xg, yg, Xm, ym, mid, "g2m", models_fn=fn, n_jobs=nj)
            r2 = run_transfer(Xm, ym, Xg, yg, gid, "m2g", models_fn=fn, n_jobs=nj)
            pd.concat([r1[0], r2[0]]).to_csv(tp_[0], index=False); pd.concat([r1[1], r2[1]]).to_csv(tp_[1], index=False)
        btf.append(pd.read_csv(tp_[0])); btp.append(pd.read_csv(tp_[1]))
    bf, bfp, bn, bnp, bm, bmp, btf, btp = map(lambda l: pd.concat(l, ignore_index=True), (bf, bfp, bn, bnp, bm, bmp, btf, btp))

    md += ["## 16. Bonus modeller: B1 (MLP) ve B2 (TabPFN v2)", "",
           "Aynı Pipeline (filtre → z-skor → Welch k gen), aynı arama mantığı (iç CV, BalAcc → AUC), aynı dış katlar, "
           "aynı metrikler (`src/bonus_models.py`). MLP: 2 gizli katman, dropout, AdamW weight decay, eğitim katının "
           "içinden ayrılan %20 ile erken durdurma. TabPFN: önceden eğitilmiş tablo transformer'ı, yalnız k aranıyor.", ""]
    md += section_results("### 16a. Golub 38/34", fixed_summary(bf, bfp), bf, "38'de seçim, 34'te tek ölçüm; 5 seed.")
    md += section_results("### 16b. Golub nested CV", nested_summary(bn), bn, "25 dış kat; ana yöntemlerle aynı katlar.")
    md += bonus_vs_main(nf, bn, "### 16c. Golub: bonus modeller vs ana yöntemler (aynı 25 kat)")
    md += section_results("### 16d. MILE nested CV", nested_summary(bm), bm, "25 dış kat; ana yöntemlerle aynı katlar.")
    md += bonus_vs_main(mf, bm, "### 16e. MILE: bonus modeller vs ana yöntemler (aynı 25 kat)")
    md += ["### 16f. Aktarım (veri seti içi z-skor)", ""]
    for d, lab in [("g2m", "Golub → MILE"), ("m2g", "MILE → Golub")]:
        md += [f"**{lab}**", "", md_table(fixed_summary(btf[btf.direction == d], btp[btp.direction == d])), ""]

    mlp_g = most_chosen_params(bn, "MLP"); mlp_m = most_chosen_params(bm, "MLP")
    lcg = cached_df("bonus_mlp_loss_golub", lambda: mlp_loss_curves(Xv, yv, mlp_g, SEEDS))
    lcm = cached_df("bonus_mlp_loss_mile", lambda: mlp_loss_curves(Xm, ym, mlp_m, SEEDS, dataset="mile"))
    md += ["### 16g. MLP kayıp eğrileri", "",
           f"- Golub, ayar `{mlp_g}`: en iyi epoch medyanı {int(lcg.groupby(['seed','fold']).best_epoch.first().median())}",
           f"- MILE, ayar `{mlp_m}`: en iyi epoch medyanı {int(lcm.groupby(['seed','fold']).best_epoch.first().median())}", ""]
    old_dir = RESULTS / "ablation_mlp_300epoch"
    if (old_dir / "bonus_MLP_golub_nested_folds.csv").exists():
        md += ["### 16h. Ablasyon: MLP epoch sınırı (300 → 1000)", "",
               "| Veri | Sınır | BalAcc (ort ± std) | AUC | En iyi epoch medyanı (kayıp eğrisi) |", "|---|---|---|---|---|"]
        for ds, new_f, lc_new in [("golub", bn, lcg), ("mile", bm, lcm)]:
            o = pd.read_csv(old_dir / f"bonus_MLP_{ds}_nested_folds.csv")
            ol = pd.read_csv(old_dir / f"bonus_mlp_loss_{ds}.csv")
            nw = new_f[new_f.method == "MLP"]
            for lab, f, l in [("300", o, ol), ("1000", nw, lc_new)]:
                md.append(f"| {ds} | {lab} | {ms(f.balanced_accuracy)} | {tr_num(f.roc_auc.mean())} | "
                          f"{int(l.groupby(['seed','fold']).best_epoch.first().median())} |")
        md.append("")

    figs = []
    for lang in ("tr", "en"):
        figs += [plot_all_methods_box(pd.concat([nf, bn]), pd.concat([mf, bm]), "fig20_tum_yontemler", lang),
                 plot_loss_curves(lcg, lcm, "fig21_mlp_kayip", lang),
                 plot_k_and_loss(kc, lcg, "fig26_k_ve_kayip", lang)]  # final raporu için birleşik şekil
    md += ["Üretilen dosyalar: " + ", ".join(f"`{f}`" for f in figs), ""]

    md += section_errors()

    def _bl():
        out = section_baselines(Xv, yv, ids, is_train, nf)
        for df, nm in zip(out, ["baseline_golub_fixed_folds", "baseline_golub_fixed_preds",
                                "baseline_golub_nested_folds", "baseline_golub_nested_preds"]):
            df.to_csv(RESULTS / f"{nm}.csv", index=False)
        return out
    bl_paths = [RESULTS / f"baseline_golub_{x}.csv" for x in
                ["fixed_folds", "fixed_preds", "nested_folds", "nested_preds"]]
    if not FORCE and all(p.exists() for p in bl_paths):
        print("baseline: kayıtlı sonuçlar okunuyor")
        blf, blfp, bln, _ = [pd.read_csv(p) for p in bl_paths]
    else:
        print("baseline: hesaplanıyor...")
        blf, blfp, bln, _ = _bl()
    md += section_baselines_md(blf, blfp, bln, nf, Xv, yv, is_train)

    # ---- B4: üçüncü veri seti GSE7186 ----
    from src.eda_gse7186 import load_gene_matrix
    Ga, ya_s, _ = load_gene_matrix()
    Xa, ya, aid = Ga.values, ya_s.values, Ga.index.values
    af, ap, _ = cached("gse7186_nested", lambda: run_nested_cv(Xa, ya, aid, dataset="gse7186"))
    md += section_results(
        f"## 19. B4: GSE7186 nested CV ({len(ya)} hasta, {Xa.shape[1]} gen)", nested_summary(af), af,
        f"Aynı yöntemler, arama uzayı ve protokol (5 katlı dış CV × {len(SEEDS)} seed, iç 5 katlı CV). "
        "Pipeline: medyan imputasyon (eğitim katından) → sabit gen filtresi → ölçekleme → Welch k gen → model. "
        "Kırpma/log yok (veri log oranı). Köşeli parantez: Nadeau–Bengio düzeltmeli %95 Gİ.")
    md += section_stats_nested(af, "### 19a. GSE7186 istatistiksel karşılaştırma (Nadeau–Bengio t, Friedman, Wilcoxon; Holm)")
    ia = cached_df("gse7186_ablation_impute", lambda: run_impute_ablation(Xa, ya, aid))
    lines = ["### 19b. Ablasyon: eksik değer doldurma (nested CV, aynı 25 kat)", "",
             "| Yöntem | Medyan (ana) | " + " | ".join(IMPUTERS) + " |", "|---|---|" + "---|" * len(IMPUTERS)]
    for m in af.method.unique():
        cells = [ms(af[af.method == m].balanced_accuracy)]
        cells += [ms(ia[(ia.method == m) & (ia.imputer == v)].balanced_accuracy) for v in IMPUTERS]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "Değerler dengeli doğruluk (ortalama ± std). Düzeltmeli t (alternatif − medyan):", "",
              "| Yöntem | İmputasyon | Ort. fark | p |", "|---|---|---|---|"]
    for m in af.method.unique():
        a = af[af.method == m].sort_values(["seed", "fold"])
        for v in IMPUTERS:
            b = ia[(ia.method == m) & (ia.imputer == v)].sort_values(["seed", "fold"])
            _, pval = corrected_ttest(b.balanced_accuracy.values, a.balanced_accuracy.values,
                                      a.n_train.iloc[0], a.n_test.iloc[0])
            lines.append(f"| {m} | {v} | {tr_num((b.balanced_accuracy.values - a.balanced_accuracy.values).mean())} | {p_fmt(pval)} |")
    md += lines + [""]

    apath = [RESULTS / "gse7186_transfer_folds.csv", RESULTS / "gse7186_transfer_preds.csv"]
    if FORCE or not all(p.exists() for p in apath):
        print("gse7186 aktarım: hesaplanıyor...")
        atf, atp, _ = gse7186_transfer(Xg, yg, Xm, ym, genes)
        atf.to_csv(apath[0], index=False); atp.to_csv(apath[1], index=False)
    else:
        atf, atp = pd.read_csv(apath[0]), pd.read_csv(apath[1])
    n3 = len([g for g in genes if g in Ga.columns])
    md += [f"### 19c. Aktarım: Golub → GSE7186 ve MILE → GSE7186 (üç sette ortak {n3} gen, veri seti içi z-skor)", "",
           "Model seçimi kaynakta (iç 5 katlı CV), ölçüm GSE7186'nın 121 hastasında tek seferde; 5 seed. "
           "GSE7186 eksikleri kendi gen medyanıyla dolduruldu (etiketsiz).", ""]
    for d, lab in [("g2a", "Golub (72) → GSE7186 (121)"), ("m2a", "MILE (1.292) → GSE7186 (121)")]:
        md += [f"**{lab}**", "", md_table(fixed_summary(atf[atf.direction == d], atp[atp.direction == d])), ""]

    # Bonus modeller de aynı protokolle
    abn, abp = [], []
    for name in BONUS_JOBS:
        fn, nj = bonus_models_fn(name), BONUS_JOBS[name]
        a, b, _ = cached(f"bonus_{name}_gse7186_nested",
                         lambda: run_nested_cv(Xa, ya, aid, dataset="gse7186", models_fn=fn, n_jobs=nj))
        abn.append(a); abp.append(b)
    abn = pd.concat(abn)
    md += section_results("### 19d. GSE7186: bonus modeller (MLP, TabPFN v2) nested CV", nested_summary(abn), abn,
                          "25 dış kat; ana yöntemlerle aynı katlar.")
    md += bonus_vs_main(af, abn, "### 19e. GSE7186: bonus modeller vs ana yöntemler (aynı 25 kat)")
    figs = []
    for lang in ("tr", "en"):
        figs += [plot_cv_box(af, "fig23_gse7186_cv_kutu", lang), plot_roc_pr(ap, "fig24_gse7186_roc_pr", lang),
                 plot_confusion(af, "fig25_gse7186_karisiklik", lang)]
    md += ["Üretilen dosyalar: " + ", ".join(f"`{f}`" for f in figs), ""]

    gn_all = pd.concat([pd.read_csv(RESULTS / "golub_nested_folds.csv")]
                       + [pd.read_csv(RESULTS / f"bonus_{n}_golub_nested_folds.csv") for n in BONUS_JOBS])
    md += section_as1_threshold(gn_all, pd.concat([tp, atp]))
    REPORT.write_text("\n".join(md), encoding="utf-8")
    print(f"Yazıldı: {REPORT}")


if __name__ == "__main__":
    main()
