"""Final raporunun sonuç tablolarını results/*.csv dosyalarından üretiyor -> reports/tablolar/*_{tr,en}.tex.
Raporda bu dosyalar \\input ile çağrılıyor; böylece tablodaki her sayı koddan geliyor.

Kullanım:
  python scripts/make_report_tables.py

Önce run_models.py çalışmış olmalı (results/ klasörü dolu olmalı).
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from src.config import ROOT
from src.report_tables import write_all

if __name__ == "__main__":
    for p in write_all(ROOT / "reports" / "tablolar"):
        print(f"Yazıldı: {p.relative_to(ROOT)}")
