"""Menyusun data harian BBCA 2020-2026 dari berkas mentah (BEI dan Yahoo Finance).
Mentah: data/raw/bbca_c1..c3.txt  baris = selisih_hari,previous,close,volume_lot,foreign_buy_lot,foreign_sell_lot (mulai 2020-01-01)
        data/raw/jk.txt, fx.txt     baris = selisih_hari,nilai (IHSG x100; kurs Rp) (mulai 2019-12-26)
Kurs utama: JISDOR Bank Indonesia (data/raw/jisdor.txt); kurs Yahoo IDR=X hanya pembanding.
Keluaran: data/bbca_harian.csv"""
import pandas as pd, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "data"     # folder data penelitian


def dec(text, start, cols):
    """Membaca berkas mentah: setiap baris diawali selisih hari dari baris sebelumnya, lalu nilai-nilai kolom."""
    d = pd.Timestamp(start); out = []
    for row in text.strip().split(";"):
        v = [int(x) for x in row.split(",")]
        d = d + pd.Timedelta(days=v[0]); out.append([d] + v[1:])
    return pd.DataFrame(out, columns=["date"] + cols)


# jumlah kontrol per kolom yang dihitung di sisi sumber (peramban) saat pengunduhan; dicocokkan ulang di sini
CEK = {"bbca_c1.txt": (560, [833, 14504225, 14509075, 182104158, 117035597, 110649263]),
       "bbca_c2.txt": (560, [856, 4966675, 4969200, 472321151, 325917249, 323969863]),
       "bbca_c3.txt": (532, [815, 4287305, 4282305, 808811778, 465933876, 561459654]),
       "jk.txt": (1653, [2510, 1104881971]), "jisdor.txt": (1657, [2510, 25676978]), "fx.txt": (1788, [2511, 27679090])}
for fn, (n, cs) in CEK.items():
    rows = [[int(x) for x in r.split(",")] for r in (R / "raw" / fn).read_text().strip().split(";")]
    assert len(rows) == n and [sum(c) for c in zip(*rows)] == cs, f"jumlah kontrol tidak cocok: {fn}"
print("jumlah kontrol data mentah: cocok")

# 1) Data harian BBCA dari BEI: harga sebelumnya, harga penutupan, volume, beli asing, jual asing (satuan lot)
b = dec(";".join((R / f"raw/bbca_c{i}.txt").read_text().strip() for i in (1, 2, 3)), "2020-01-01",
        ["previous", "close", "vol_lot", "fb_lot", "fs_lot"])
for c in ["vol_lot", "fb_lot", "fs_lot"]:                 # 1 lot = 100 lembar saham
    b[c.replace("_lot", "")] = b[c] * 100
# 2) IHSG harian dari Yahoo Finance (disimpan dikali 100 agar bulat)
jk = dec((R / "raw/jk.txt").read_text(), "2019-12-26", ["ihsg100"]); jk["ihsg"] = jk.ihsg100 / 100
# 3) Kurs USD/IDR Yahoo Finance, hanya sebagai pembanding JISDOR
fx = dec((R / "raw/fx.txt").read_text(), "2019-12-26", ["kurs_raw"])
# pembersihan lonjakan satu hari pada IDR=X Yahoo: titik yang menyimpang >1% dari kedua tetangga dengan arah berlawanan
lf = np.log(fx.kurs_raw)
d1, d2 = lf - lf.shift(1), lf.shift(-1) - lf
spike = (d1.abs() > 0.01) & (d2.abs() > 0.01) & (np.sign(d1) != np.sign(d2))
fx["spike"] = spike.fillna(False)
fx["kurs"] = fx.kurs_raw.where(~fx.spike, (fx.kurs_raw.shift(1) + fx.kurs_raw.shift(-1)) / 2)
# 4) Penggabungan: setiap hari bursa BBCA dipasangkan dengan IHSG pada tanggal yang sama
df = b.merge(jk[["date", "ihsg"]], on="date", how="left")
# 5) Kurs JISDOR Bank Indonesia; jika suatu hari bursa tidak punya JISDOR, dipakai JISDOR terakhir sebelumnya
jis = dec((R / "raw/jisdor.txt").read_text(), "2019-12-26", ["jisdor"])
df = pd.merge_asof(df.sort_values("date"), jis.sort_values("date"), on="date", direction="backward")
df = pd.merge_asof(df.sort_values("date"), fx[["date", "kurs", "kurs_raw", "spike"]].rename(columns={"kurs": "kurs_yahoo_bersih", "kurs_raw": "kurs_yahoo"}).sort_values("date"), on="date", direction="backward")
# 6) Simpan data gabungan dan laporkan pemeriksaan kelengkapan
df.to_csv(R / "bbca_harian.csv", index=False)
print(len(df), df.date.min().date(), df.date.max().date(), "ihsg NA", df.ihsg.isna().sum(), "kurs spikes", int(fx.spike.sum()))
df["jisdor_hari_sama"] = df.date.isin(jis.date)
print("hari tanpa JISDOR pada tanggal sama:", int((~df.jisdor_hari_sama).sum()))
