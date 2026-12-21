"""Ek materyali üretiyor: reports/eda_sonuclari.md + reports/model_sonuclari.md -> reports/ek_materyal.tex
(ve LaTeX kuruluysa reports/ek_materyal.pdf).

Kullanım:
  python scripts/make_supplement.py

Önce run_eda.py ve run_models.py çalışmış olmalı; bu betik yalnızca onların md çıktılarını biçimlendiriyor,
hiçbir sayı hesaplamıyor.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from src.config import ROOT
from src.supplement import build

REPORTS = ROOT / "reports"


def main():
    tex = build((REPORTS / "eda_sonuclari.md").read_text(encoding="utf-8"),
                (REPORTS / "model_sonuclari.md").read_text(encoding="utf-8"), ROOT / "figures")
    out = REPORTS / "ek_materyal.tex"
    out.write_text(tex, encoding="utf-8")
    print(f"Yazıldı: {out}")

    # pdflatex varsa PDF'i de üretiyoruz. Ara dosyalar (aux, log, toc) depoyu kirletmesin diye geçici
    # klasörde derliyoruz; içindekiler tablosu için iki kez çalıştırmak gerekiyor.
    if shutil.which("pdflatex") is None:
        print("pdflatex bulunamadı; .tex dosyasını kendiniz derleyebilirsiniz.")
        return
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                                f"-output-directory={tmp}", str(out)], capture_output=True, cwd=REPORTS)
        if r.returncode != 0:
            print("Derleme hatası; günlüğün sonu:\n" + r.stdout.decode("utf-8", "replace")[-2000:])
            sys.exit(1)
        shutil.copy(Path(tmp) / "ek_materyal.pdf", REPORTS / "ek_materyal.pdf")
    print(f"Yazıldı: {REPORTS / 'ek_materyal.pdf'}")


if __name__ == "__main__":
    main()
