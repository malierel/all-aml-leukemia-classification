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
from src.experiments import run_fixed_split, run_nested_cv
from src.leakage_check import fit_only_on_train_test, random_label_test
from src.load_golub import load_all
from src.model_report import (chosen_params, confusion_totals, fixed_summary, md_table, nested_summary,
                              tr_num)
from src.model_plots import plot_confusion, plot_cv_box, plot_roc_pr
from src.models import get_models
from src.stats_compare import mcnemar_tests, nested_tests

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
    t = folds.groupby("method", sort=False)[["fit_time_s", "conv_warnings"]].agg(["mean", "sum"])
    lines += ["", "| Yöntem | Ort. arama+eğitim süresi (s) | Yakınsama uyarısı (toplam) |", "|---|---|---|"]
    lines += [f"| {m} | {tr_num(r[('fit_time_s','mean')],1)} | {int(r[('conv_warnings','sum')])} |"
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

    REPORT.write_text("\n".join(md), encoding="utf-8")
    print(f"Yazıldı: {REPORT}")


if __name__ == "__main__":
    main()
