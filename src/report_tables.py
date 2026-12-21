"""Final raporundaki sonuç tablolarını (LaTeX) doğrudan results/*.csv dosyalarından üretiyor.
Sayıları elle tabloya kopyalamak hem hata riski hem de "sayı uydurma" kuşkusu demek; bu yüzden rapor
tabloları \\input ile buradan geliyor. Aynı tablo Türkçe (ondalık virgül) ve İngilizce (nokta) yazılıyor.
Özetler model_sonuclari.md ile aynı fonksiyonlardan (nested_summary, fixed_summary) geçiyor."""
import pandas as pd

from src.config import RESULTS
from src.metrics import METRICS
from src.model_report import fixed_summary, nested_summary

# Tablodaki kısa adlar: Türkçe şekillerde rastgele orman "RO", İngilizcede "RF"
LABELS = {
    "tr": {"ElasticNet-LR": "EN-LR", "SVM": "SVM", "RandomForest": "RO", "MLP": "MLP (B1)",
           "TabPFN": "TabPFN (B2)", "Golub-WV": "Golub-WV", "DT-pipeline": "KA (taban)"},
    "en": {"ElasticNet-LR": "EN-LR", "SVM": "SVM", "RandomForest": "RF", "MLP": "MLP (B1)",
           "TabPFN": "TabPFN (B2)", "Golub-WV": "Golub-WV", "DT-pipeline": "DT (baseline)"},
}
MAIN = ["ElasticNet-LR", "SVM", "RandomForest"]
BONUS = ["MLP", "TabPFN"]
BASE = ["Golub-WV", "DT-pipeline"]
HEAD = {"tr": ["Yöntem", "Acc", "BalAcc", "Prec", "Rec", "Spec", "F1", "AUC", "TN/FP/FN/TP"],
        "en": ["Method", "Acc", "BalAcc", "Prec", "Rec", "Spec", "F1", "AUC", "TN/FP/FN/TP"]}


def num(x, lang, d=3):
    s = f"{x:.{d}f}"
    return s.replace(".", ",") if lang == "tr" else s


def _read(name):
    return pd.read_csv(RESULTS / name)


def _cat(*names):
    return pd.concat([_read(n) for n in names], ignore_index=True)


def _metric_rows(summary, folds, order, lang, ci=True):
    """Her yöntem için bir satır: metrik hücreleri (ort ± std, istenirse altında [Gİ]) + toplam karışıklık
    matrisi. Her metrikte en yüksek ortalama kalın; böylece okur tabloyu taramadan en iyiyi görüyor."""
    s = summary.set_index(["method", "metric"])
    best = {k: max(round(s.loc[(m, k), "mean"], 3) for m in order) for k in METRICS}
    cm = folds.groupby("method")[["tn", "fp", "fn", "tp"]].sum()
    rows = []
    for m in order:
        cells = []
        for k in METRICS:
            r = s.loc[(m, k)]
            mean = num(r["mean"], lang)
            if round(r["mean"], 3) == best[k]:
                mean = f"\\textbf{{{mean}}}"
            cell = f"{mean}$\\pm${num(r['std'], lang)}"
            if ci:
                # Gİ ikinci satırda ve küçük: tabloyu genişletmeden yönergenin istediği %95 Gİ'yi veriyor
                cell = (f"\\makecell{{{cell}\\\\{{\\tiny[{num(r['ci_lo'], lang, 2)}--"
                        f"{num(r['ci_hi'], lang, 2)}]}}}}")
            cells.append(cell)
        c = cm.loc[m]
        cells.append(f"{int(c.tn)}/{int(c.fp)}/{int(c.fn)}/{int(c.tp)}")
        rows.append(f"{LABELS[lang][m]} & " + " & ".join(cells) + " \\\\")
    return rows


def _block(title, rows, ncol):
    return [f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\", *rows]


def golub_table(lang):
    """Ana veri seti: 38/34 sabit bölme ve nested CV, beş yöntem. Taban çizgileri (Golub-WV, karar ağacı)
    6 sayfaya sığmadığı için tabloda yok; sayıları metinde ve model_sonuclari.md §18'de."""
    order = MAIN + BONUS
    ff = _cat("golub_fixed_folds.csv", "bonus_MLP_golub_fixed_folds.csv",
              "bonus_TabPFN_golub_fixed_folds.csv", "baseline_golub_fixed_folds.csv")
    fp = _cat("golub_fixed_preds.csv", "bonus_MLP_golub_fixed_preds.csv",
              "bonus_TabPFN_golub_fixed_preds.csv", "baseline_golub_fixed_preds.csv")
    nf = _cat("golub_nested_folds.csv", "bonus_MLP_golub_nested_folds.csv",
              "bonus_TabPFN_golub_nested_folds.csv", "baseline_golub_nested_folds.csv")
    ff, fp, nf = (d[d.method.isin(order)] for d in (ff, fp, nf))
    t = {"tr": ("(a) 38/34 sabit bölme: 34 test hastası, 5 seed; Gİ: bootstrap",
                "(b) Nested CV: 72 hasta, 5 kat $\\times$ 5 seed; Gİ: Nadeau--Bengio düzeltmeli"),
         "en": ("(a) Fixed 38/34 split: 34 test patients, 5 seeds; CI: bootstrap",
                "(b) Nested CV: 72 patients, 5 folds $\\times$ 5 seeds; CI: Nadeau--Bengio corrected")}[lang]
    lines = [" & ".join(HEAD[lang]) + " \\\\", "\\midrule"]
    lines += _block(t[0], _metric_rows(fixed_summary(ff, fp), ff, order, lang), 9)
    lines += ["\\midrule"]
    lines += _block(t[1], _metric_rows(nested_summary(nf), nf, order, lang), 9)
    return lines


def external_table(lang):
    """Benzer veri setleri: MILE ve GSE7186 nested CV, aynı beş yöntem ve aynı metrikler."""
    order = MAIN + BONUS
    lines = [" & ".join(HEAD[lang]) + " \\\\", "\\midrule"]
    titles = {"tr": {"mile": "MILE (1.292 hasta)", "gse7186": "GSE7186 (121 hasta)"},
              "en": {"mile": "MILE (1,292 patients)", "gse7186": "GSE7186 (121 patients)"}}[lang]
    for key, title in titles.items():
        f = _cat(f"{key}_nested_folds.csv", f"bonus_MLP_{key}_nested_folds.csv",
                 f"bonus_TabPFN_{key}_nested_folds.csv")
        lines += _block(title, _metric_rows(nested_summary(f), f, order, lang, ci=False), 9)
        lines += ["\\midrule"]
    return lines[:-1]


def transfer_table(lang):
    """Aktarım: kaynakta seç, hedefin tamamında bir kez ölç. Hücre: BalAcc (5 seed ortalaması)."""
    main = _cat("transfer_folds.csv", "gse7186_transfer_folds.csv")
    bonus = _cat("bonus_MLP_transfer_folds.csv", "bonus_TabPFN_transfer_folds.csv")
    allf = pd.concat([main, bonus], ignore_index=True)
    names = {"tr": {"g2m": "Golub$\\to$MILE", "m2g": "MILE$\\to$Golub", "g2a": "Golub$\\to$GSE7186",
                    "m2a": "MILE$\\to$GSE7186", "raw": " (ham)"},
             "en": {"g2m": "Golub$\\to$MILE", "m2g": "MILE$\\to$Golub", "g2a": "Golub$\\to$GSE7186",
                    "m2a": "MILE$\\to$GSE7186", "raw": " (raw)"}}[lang]
    order = MAIN + BONUS
    head = ["Yön" if lang == "tr" else "Direction"] + [LABELS[lang][m].split(" ")[0] for m in order]
    lines = [" & ".join(head) + " \\\\", "\\midrule"]
    for d, z in (("g2m", True), ("m2g", True), ("g2a", True), ("m2a", True), ("g2m", False), ("m2g", False)):
        sub = allf[(allf.direction == d) & (allf.within_z == z)]
        cells = []
        for m in order:
            g = sub[sub.method == m]
            cells.append(num(g.balanced_accuracy.mean(), lang) if len(g) else "--")
        lines.append(names[d] + ("" if z else names["raw"]) + " & " + " & ".join(cells) + " \\\\")
        if (d, z) == ("m2a", True):
            lines.append("\\midrule")
    return lines


def ablation_table(lang):
    """Golub nested CV ablasyonları: her satır tek bir değişiklik, hücre BalAcc ortalaması (25 kat)."""
    base = _read("golub_nested_folds.csv")
    pre = _read("golub_ablation_preproc.csv")
    sel = _read("golub_ablation_selector.csv")
    sea = _read("golub_ablation_search.csv")
    inner = _read("ablation_inner_auc/golub_nested_folds.csv")
    tr = lang == "tr"
    rows = [("Tam pipeline (ana)" if tr else "Full pipeline (main)", base),
            ("Kırpma+log$_2$ yok" if tr else "No clip+log$_2$", pre[pre.variant == "kırpma+log2 yok"]),
            ("İfade filtresi yok" if tr else "No expression filter", pre[pre.variant == "ifade filtresi yok"]),
            ("Ölçekleme yok" if tr else "No scaling", pre[pre.variant == "ölçekleme yok"]),
            ("Seçici: L1 (gömülü)" if tr else "Selector: L1 (embedded)", sel[sel.selector == "L1 (gömülü)"]),
            ("Seçici: PCA" if tr else "Selector: PCA", sel[sel.selector == "PCA"]),
            ("Randomized Search", sea[sea.search == "Randomized"]),
            ("İç ölçüt: yalnız AUC" if tr else "Inner criterion: AUC only", inner)]
    head = ["Varyant" if tr else "Variant"] + [LABELS[lang][m] for m in MAIN]
    lines = [" & ".join(head) + " \\\\", "\\midrule"]
    for name, f in rows:
        assert len(f) == 75, (name, len(f))  # 3 yöntem x 25 dış kat; eksik koşu varsa hemen fark edelim
        cells = [num(f[f.method == m].balanced_accuracy.mean(), lang) for m in MAIN]
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
        if name.startswith(("Tam", "Full")):
            lines.append("\\midrule")
    return lines


# Ad -> (üretici, sütun düzeni)
TABLES = {"golub": (golub_table, "@{}l*{7}{c}c@{}"), "dis": (external_table, "@{}l*{7}{c}c@{}"),
          "aktarim": (transfer_table, "@{}lccccc@{}"), "ablasyon": (ablation_table, "@{}lccc@{}")}


def write_all(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (fn, spec) in TABLES.items():
        for lang in ("tr", "en"):
            p = out_dir / f"{name}_{lang}.tex"
            # Bütün tabular ortamı dosyanın içinde: tabular içine \input konunca LaTeX onu bir hücrenin
            # başlangıcı sayıyor ve \toprule/\bottomrule "Misplaced \noalign" hatası veriyor.
            body = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *fn(lang), "\\bottomrule", "\\end{tabular}"]
            p.write_text("% Otomatik üretildi: scripts/make_report_tables.py. Elle düzenlemeyin.\n"
                         + "\n".join(body) + "\n", encoding="utf-8")
            paths.append(p)
    return paths
