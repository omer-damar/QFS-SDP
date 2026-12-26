"""Measure the quality of Python, C/C++ or Java files and folders; rank functions by defect risk.

Usage (from the project folder):
    python experiments/measure_code.py path/to/file.py
    python experiments/measure_code.py path/to/file.c
    python experiments/measure_code.py path/to/File.java
    python experiments/measure_code.py path/to/folder --top 15 --out olcum.csv

Türkçe özet: Verilen her Python (.py), C/C++ (.c .h .cpp .cc .hpp) ve Java (.java) dosyasındaki
her fonksiyon için NASA verisindeki ölçüler (satır sayıları, McCabe karmaşıklığı, Halstead)
hesaplanır: Python için radon, C/C++ ve Java için lizard. 4 NASA projesiyle eğitilen model
fonksiyonları hata riskine göre sıralar. NASA projeleri C/C++ olduğu için C/C++ kodunda model aynı
dilde çalışır; Java ve Python'da sonuç "dikkat edilecek fonksiyonlar" listesidir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from qfs_sdp.code_metrics import (
    file_maintainability,
    measure_tree,
    nasa_training_data,
    score_functions,
)

ROOT = Path(__file__).resolve().parents[1]
RANK_TEXT = {"A": "basit", "B": "orta", "C": "karmaşık", "D": "çok karmaşık",
             "E": "aşırı karmaşık", "F": "bakımı çok zor"}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Python, C/C++ ve Java kodunun kalite ölçümü ve hata riski"
    )
    ap.add_argument("paths", nargs="+", help="Python, C/C++ veya Java dosyaları ya da klasörler")
    ap.add_argument("--top", type=int, default=10, help="Listelenecek riskli fonksiyon sayısı")
    ap.add_argument("--out", help="Tüm fonksiyonların ölçümlerini bu CSV dosyasına yaz")
    args = ap.parse_args(argv)

    for p in args.paths:
        if not Path(p).exists():
            print(f"Bulunamadı: {p}")
            return 1
    funcs = measure_tree(args.paths, root=Path.cwd())
    for name, reason in funcs.attrs.get("skipped", []):
        print(f"Atlandı (ayrıştırılamadı): {name} — {reason}")
    if funcs.empty:
        print("Ölçülecek fonksiyon bulunamadı (.py, .c/.cpp/.h veya .java dosyası ve içinde "
              "fonksiyon gerekli).")  # fmt: skip
        return 1
    mi = file_maintainability(args.paths, root=Path.cwd())
    nasa = nasa_training_data(ROOT / "data" / "raw")
    scored = score_functions(funcs, nasa)

    pd.set_option("display.width", 160)
    print(f"\n=== KALİTE ÖZETİ: {funcs.file.nunique()} dosya, {len(funcs)} fonksiyon ===")
    counts = funcs.cc_rank.value_counts().reindex(list("ABCDEF"), fill_value=0)
    for r, n in counts.items():
        if n:
            print(f"  McCabe {r} ({RANK_TEXT[r]}): {n} fonksiyon")
    print(f"  Ortanca fonksiyon: {funcs['loc'].median():.0f} satır, karmaşıklık "
          f"{funcs['v(g)'].median():.0f}  (NASA modülleri: {nasa['loc'].median():.0f} satır, "
          f"{nasa['v(g)'].median():.0f})")  # fmt: skip
    print(f"  Karmaşıklığı 10'dan büyük: %{100 * (funcs['v(g)'] > 10).mean():.0f} "
          f"(NASA: %{100 * (nasa['v(g)'] > 10).mean():.0f})")  # fmt: skip

    print("\n=== DOSYA BAKIM KOLAYLIĞI (Maintainability Index, 0–100; 20 üstü iyi) ===")
    if not (mi.note != "").any():
        mi = mi.drop(columns=["note"])
    print(mi.sort_values("maintainability_index").round(1).to_string(index=False))

    print(f"\n=== EN RİSKLİ {args.top} FONKSİYON (NASA modeline göre, 0–1) ===")
    cols = ["file", "function", "line", "loc", "v(g)", "cc_rank", "risk"]
    print(scored[cols].head(args.top).round(2).to_string(index=False))
    langs = set(funcs.language)
    if "C/C++" in langs:
        print("\nNot (C/C++): Model NASA'nın C/C++ projelerinden öğrendi; aynı dil olduğu için "
              "doğrudan uygulanabilir (görmediği NASA projelerinde AUC 0.69–0.79).")  # fmt: skip
    if "Java" in langs:
        print("Not (Java): Model C/C++ kodundan öğrendi; Java'nın satır ve dallanma yapısı C "
              "ile aynı olduğu için ölçüler karşılaştırılabilir, ama sonuç 'dikkat edilecek "
              "fonksiyonlar' listesidir, kesin hata tahmini değildir.")  # fmt: skip
    if "Python" in langs:
        print("Not (Python): Model C/C++ kodundan öğrendi; Python için sonuç 'dikkat edilecek "
              "fonksiyonlar' listesidir, kesin hata tahmini değildir.")  # fmt: skip
    if args.out:
        scored.round(4).to_csv(args.out, index=False)
        print(f"Tüm ölçümler: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
