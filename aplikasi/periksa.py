"""Menjalankan ke-23 langkah aplikasi dengan Python biasa dan mencocokkan setiap angka dengan kolom Naskah di langkah.json.
Pemakaian (dari folder repo):  python aplikasi/periksa.py"""
import io, json, contextlib
from pathlib import Path

A = Path(__file__).resolve().parent
L = json.load(open(A / "langkah.json", encoding="utf-8"))
ns = {"NASKAH_LAMPIRAN": L["naskah_lampiran"]}
exec(L["prelude"], ns)
cocok = total = 0
for i, s in enumerate(L["langkah"], 1):
    kode = s["kode"].replace('Path("/data")', f'Path(r"{A.parent / "data"}")')
    with contextlib.redirect_stdout(io.StringIO()):
        exec(kode, ns)
    beda = []
    for c in s["cek"]:
        v = str(eval(c["ekspr"], ns)); total += 1
        if v == c["skripsi"]: cocok += 1
        else: beda.append(f"{c['label']}: hitung {v}, naskah {c['skripsi']}")
    print(f"{i:>2}. {s['judul']:<48} {len(s['cek']) - len(beda):>3}/{len(s['cek'])}")
    for b in beda: print("    beda:", b)
print(f"\nTotal: {cocok} dari {total} angka cocok dengan naskah")
