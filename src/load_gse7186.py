"""Üçüncü veri seti (B4): GEO GSE7186, Andersson ve ark. (2007), Leukemia 21:1198-1203.

Lund Üniversitesi Hastanesi'nde 8 yılda tanı alan ardışık 121 çocuk lösemisi: 87 B-soy ALL, 11 T-ALL, 23 AML.
Ayrıca 6 sağlıklı kemik iliği var; problemimiz ALL/AML olduğu için onları dışarıda bırakıyoruz.

Golub ve MILE'dan en büyük farkı teknoloji: Affymetrix değil, iki kanallı 27K cDNA mikrodizi (GPL4861).
Her dizide hasta RNA'sı (Cy3) ortak bir referans RNA (Stratagene Universal Human Reference, Cy5) ile birlikte
hibridize ediliyor; değer "hasta / referans" log oranı. Yani mutlak ifade düzeyi değil, göreli bir ölçü.
Gönderenler veriyi lowess ile normalize etmiş, gen bazında merkezlemiş ve %40 varlık süzgecinden geçirmiş
(GEO "data_processing" alanı). Bu yüzden Golub'daki kırpma + log2 adımı burada yok; eksik değerler var.
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import GSE7186_DIR, LABEL_MAP

MATRIX = GSE7186_DIR / "GSE7186_series_matrix.txt.gz"
EXPECTED = {"B-lineage ALL": 87, "T-cell ALL": 11, "AML": 23, "Normal Bone Marrow": 6}


def read_metadata():
    """Örnek başlığı ("AML 3", "B-lineage ALL 12") tanıyı, characteristics alanı sitogenetiği veriyor."""
    fields = {}
    with gzip.open(MATRIX, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                key, *vals = line.rstrip("\n").split("\t")
                fields.setdefault(key, [v.strip('"') for v in vals])
    meta = pd.DataFrame({"gsm": fields["!Sample_geo_accession"], "title": fields["!Sample_title"],
                         "karyotype": fields["!Sample_characteristics_ch1"]}).set_index("gsm")
    meta["diagnosis"] = meta.title.str.replace(r" \d+$", "", regex=True)
    counts = meta.diagnosis.value_counts().to_dict()
    # Makalede ve GEO özetinde yazan sayılarla birebir tutmuyorsa etiket ayrıştırmada hata var demektir
    assert counts == EXPECTED, counts
    return meta


def load_gse7186():
    """Dönüş: X (hasta × prob, NaN içerir), y (ALL=0, AML=1), meta. Sağlıklı kemik iliği atılıyor."""
    meta = read_metadata()
    X = pd.read_csv(MATRIX, sep="\t", comment="!", index_col="ID_REF").T
    X.index = X.index.str.strip('"')
    meta = meta[meta.diagnosis != "Normal Bone Marrow"].copy()
    meta["cancer"] = np.where(meta.diagnosis == "AML", "AML", "ALL")
    # Etiketleri GSM kimliğiyle eşliyoruz, sütun sırasıyla değil
    X = X.loc[meta.index].astype(float)
    y = meta.cancer.map(LABEL_MAP)
    return X, y, meta


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    X, y, meta = load_gse7186()
    print(X.shape, y.value_counts().to_dict(), f"eksik oranı {X.isna().mean().mean():.4f}")
