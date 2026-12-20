"""Hata analizi: hangi hastalar yanlış sınıflanıyor ve neden?

Ortalama skorlar "model ne kadar iyi" sorusunu cevaplıyor ama "hangi hastada yanılıyor" sorusunu değil.
Burada nested CV'nin dış kat tahminlerini kullanıyoruz: her hasta her seed'de tam bir kez dış katta,
yani modelin hiç görmediği bir hasta olarak tahmin ediliyor. 5 yöntem × 5 seed = hasta başına 25 tahmin.

Bu analiz tamamen betimleyici: model seçimine geri dönmüyor, hiçbir pipeline kararını değiştirmiyor.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import RESULTS
from src.load_golub import load_split

FILES = {"golub": ["golub_nested_preds.csv", "bonus_MLP_golub_nested_preds.csv",
                   "bonus_TabPFN_golub_nested_preds.csv"],
         "mile": ["mile_nested_preds.csv", "bonus_MLP_mile_nested_preds.csv",
                  "bonus_TabPFN_mile_nested_preds.csv"]}


def load_preds(dataset):
    p = pd.concat([pd.read_csv(RESULTS / f) for f in FILES[dataset]], ignore_index=True)
    p["err"] = (p.y_true != p.y_pred).astype(int)
    return p


def patient_errors(preds):
    """Hasta başına hata oranı: genel (25 tahmin) ve yöntem bazında (5 seed)."""
    overall = preds.groupby(["id", "y_true"]).err.agg(err_rate="mean", n_err="sum", n="count").reset_index()
    by_method = preds.pivot_table(index="id", columns="method", values="err", aggfunc="mean")
    return overall.set_index("id"), by_method


def golub_profile():
    """Her Golub hastası için veri kalitesi ve "sınıfına ne kadar benziyor" göstergeleri.

    - present: P (Present) çağrısı alan prob oranı. Düşükse örnekte RNA kalitesi/hibridizasyon zayıf olabilir.
    - median_raw: ham ifadenin medyanı. Golub verisi yonga başına ölçeklendi ama örnekler arası fark
      kaldı (EDA, şekil 3b); çok düşük ya da çok yüksek medyan alışılmadık bir örneğe işaret ediyor.
    - margin: EDA'da yalnızca 38 eğitim hastasından seçilen en iyi 50 Welch geninde, hastanın kendi
      sınıfının ortalama profiline olan korelasyonu eksi öbür sınıfa olan korelasyonu. Negatifse hasta bu
      genlerde öbür sınıfa daha çok benziyor. Eğitim hastası kendi sınıf ortalamasından çıkarılıyor
      (birini-dışarıda-bırak), yoksa kendine benzediği için margin yapay olarak yükselirdi.
    """
    welch = pd.read_csv(RESULTS.parent / "data" / "processed" / "golub_train_welch.csv", index_col=0)
    top = welch.sort_values("p").index[:50]
    rows, expr = [], []
    for sp in ["train", "test"]:
        X, y, calls, _ = load_split(sp)
        pres = (calls == "P").mean(axis=1) if calls.shape[0] == X.shape[0] else (calls == "P").mean(axis=0)
        for i in X.index:
            rows.append({"id": i, "split": sp, "y": int(y[i]), "present": float(pres[i]),
                         "median_raw": float(np.median(X.loc[i]))})
        expr.append(np.log2(X[top].clip(20, 16000)))
    prof = pd.DataFrame(rows).set_index("id")
    E = pd.concat(expr)
    # Genleri eğitim setinin ortalama/std'siyle z-skora çeviriyoruz (test hastaları buna karışmıyor)
    tr = prof.index[prof.split == "train"]
    Z = (E - E.loc[tr].mean()) / E.loc[tr].std(ddof=1)
    margins = {}
    for i in Z.index:
        cent = {}
        for c in (0, 1):
            ids = [j for j in tr if prof.loc[j, "y"] == c and j != i]
            cent[c] = Z.loc[ids].mean()
        own, other = prof.loc[i, "y"], 1 - prof.loc[i, "y"]
        margins[i] = np.corrcoef(Z.loc[i], cent[own])[0, 1] - np.corrcoef(Z.loc[i], cent[other])[0, 1]
    prof["margin"] = pd.Series(margins)
    # Daha somut bir okuma: AML'de yüksek olan genlerin (t>0) ve ALL'de yüksek olanların (t<0) ortalama z'si.
    # Tipik bir AML hastası birincide yüksek, ikincide düşük çıkar; ALL tam tersi.
    t = welch.loc[top, "t"]
    prof["aml_up_z"] = Z[t.index[t > 0]].mean(axis=1)
    prof["all_up_z"] = Z[t.index[t < 0]].mean(axis=1)
    # Medyanın tipik değerden uzaklığı (log ölçekte): hem çok düşük hem çok yüksek uç örnekleri yakalıyor
    prof["scale_dev"] = np.abs(np.log2(prof.median_raw) - np.log2(prof.median_raw.median()))
    return prof


def golub_correlations(prof, overall):
    """Hata oranıyla göstergeler arasındaki Spearman korelasyonu (72 hasta)."""
    d = prof.join(overall.err_rate)
    out = {}
    for col in ["present", "scale_dev", "margin"]:
        r, p = stats.spearmanr(d[col], d.err_rate)
        out[col] = (r, p)
    return out


def mile_subclass_errors(preds, meta):
    """MILE'da hataların hangi tanı alt sınıflarından geldiği. Fisher testi: o alt sınıfta "çoğunlukla
    yanlış" (hata oranı > 0,5) hasta oranı geri kalan hastalardan farklı mı?"""
    overall, _ = patient_errors(preds)
    d = meta[["subclass", "cancer", "tissue"]].join(overall.err_rate)
    d["hard"] = d.err_rate > 0.5
    rows = []
    for sc, g in d.groupby("subclass"):
        rest = d[d.subclass != sc]
        table = [[g.hard.sum(), (~g.hard).sum()], [rest.hard.sum(), (~rest.hard).sum()]]
        rows.append({"subclass": sc, "cancer": g.cancer.iloc[0], "n": len(g),
                     "err_rate": g.err_rate.mean(), "n_hard": int(g.hard.sum()),
                     "fisher_p": stats.fisher_exact(table)[1]})
    out = pd.DataFrame(rows).sort_values("err_rate", ascending=False)
    from statsmodels.stats.multitest import multipletests
    out["p_holm"] = multipletests(out.fisher_p, method="holm")[1]
    return out, d
