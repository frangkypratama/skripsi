"""Sumber langkah-langkah aplikasi hitung. Setiap langkah: judul, letak di skripsi, penjelasan awam, kode Python,
dan daftar cek (label, ekspresi Python yang menghasilkan teks angka gaya Indonesia).
bangun.py menjalankan kode ini di Python biasa untuk mengambil angka pembanding, lalu mencocokkannya dengan teks PDF skripsi."""

PRELUDE = r'''
# ---- kode bantu (dijalankan sekali sebelum langkah pertama) ----
import io, base64, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BIRU, MERAH, ABU = "#0b4f8a", "#c1121f", "#8a8f98"
GAMBAR = []

def f(x, d=2):
    """Format angka gaya Indonesia, contoh 1.234,56 (sama dengan tabel skripsi)."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")

def fp(p):
    """Format nilai signifikansi seperti di skripsi."""
    return "<0,0001" if p < 0.0001 else f(p, 4)

BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
def tgl(t):
    return f"{t.day} {BULAN[t.month - 1]} {t.year}"

def tampil(fig):
    """Simpan grafik matplotlib supaya muncul di halaman."""
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130, bbox_inches="tight"); plt.close(fig)
    GAMBAR.append(base64.b64encode(buf.getvalue()).decode())
'''

STEPS = []


def step(id, judul, letak, awam, kode, cek, lama=False):
    STEPS.append(dict(id=id, judul=judul, letak=letak, awam=awam, kode=kode.strip("\n"), cek=cek, lama=lama))


# ---------------------------------------------------------------------------------------------------------------
step("mentah", "Data mentah menjadi data harian", "Subbab 3.4 dan 3.7.1",
     "Membaca berkas mentah dari BEI (harga, volume, beli dan jual asing), Yahoo Finance (IHSG), dan Bank Indonesia (JISDOR). Jumlah setiap kolom dicocokkan dengan jumlah kontrol saat pengunduhan, lalu data digabung per tanggal.",
     r'''
R = Path("/data")

def baca(teks, mulai, kolom):
    """Setiap baris berkas mentah: selisih hari dari baris sebelumnya, lalu nilai-nilai kolom."""
    t = pd.Timestamp(mulai); isi = []
    for baris in teks.strip().split(";"):
        v = [int(x) for x in baris.split(",")]
        t = t + pd.Timedelta(days=v[0]); isi.append([t] + v[1:])
    return pd.DataFrame(isi, columns=["date"] + kolom)

# 1) jumlah kontrol: total setiap kolom harus sama dengan yang dicatat saat pengunduhan
CEK_MENTAH = {"bbca_c1.txt": (560, [833, 14504225, 14509075, 182104158, 117035597, 110649263]),
              "bbca_c2.txt": (560, [856, 4966675, 4969200, 472321151, 325917249, 323969863]),
              "bbca_c3.txt": (532, [815, 4287305, 4282305, 808811778, 465933876, 561459654]),
              "jk.txt": (1653, [2510, 1104881971]), "jisdor.txt": (1657, [2510, 25676978]), "fx.txt": (1788, [2511, 27679090])}
semua_cocok = True
for nama, (n, total) in CEK_MENTAH.items():
    baris = [[int(x) for x in r.split(",")] for r in (R / "raw" / nama).read_text().strip().split(";")]
    cocok = len(baris) == n and [sum(c) for c in zip(*baris)] == total
    semua_cocok &= cocok
    print(f"{nama:<12} {len(baris):>5} baris   jumlah kontrol {'cocok' if cocok else 'TIDAK COCOK'}")

# 2) BBCA dari BEI (satuan lot; 1 lot = 100 lembar)
b = baca(";".join((R / f"raw/bbca_c{i}.txt").read_text().strip() for i in (1, 2, 3)), "2020-01-01",
         ["previous", "close", "vol_lot", "fb_lot", "fs_lot"])
for c in ["vol_lot", "fb_lot", "fs_lot"]:
    b[c.replace("_lot", "")] = b[c] * 100
# 3) IHSG (disimpan dikali 100) dan kurs JISDOR
jk = baca((R / "raw/jk.txt").read_text(), "2019-12-26", ["ihsg100"]); jk["ihsg"] = jk.ihsg100 / 100
jis = baca((R / "raw/jisdor.txt").read_text(), "2019-12-26", ["jisdor"])
# 4) gabung per tanggal; hari tanpa JISDOR memakai JISDOR terakhir sebelumnya
harian = b.merge(jk[["date", "ihsg"]], on="date", how="left")
harian = pd.merge_asof(harian.sort_values("date"), jis.sort_values("date"), on="date", direction="backward")
print("\nData harian:", len(harian), "baris,", tgl(harian.date.min()), "sampai", tgl(harian.date.max()))
print(harian[["date", "previous", "close", "vol", "fb", "fs", "ihsg", "jisdor"]].tail(5).to_string(index=False))
''',
     [("Jumlah kontrol data mentah", "Lampiran 5 (susun_data.py)", '"cocok" if semua_cocok else "tidak cocok"'),
      ("Tanggal data terakhir", "Subbab 3.4", "tgl(harian.date.max())")])

step("variabel", "Menghitung variabel Y, X1, X2, RM, KURS", "Tabel 3.1, persamaan 2.1–2.4",
     "Membentuk lima variabel penelitian dari data harian. Sebagai contoh, hitungan untuk hari terakhir ditampilkan lengkap dengan angkanya.",
     r'''
d = harian[harian.date.dt.dayofweek < 5].copy()           # buang 1 rekaman hari Sabtu 22-05-2021 (anomali)
d["Y"] = 100 * np.log(d.close / d.previous)                # return harian BBCA (%)
d["X1"] = (d.fb - d.fs) / (d.fb + d.fs)                    # beli bersih asing
d["X2"] = (d.fb + d.fs) / (2 * d.vol)                      # partisipasi asing
d["RM"] = 100 * np.log(d.ihsg / d.ihsg.shift(1))           # return IHSG (%)
d["KURS"] = 100 * np.log(d.jisdor / d.jisdor.shift(1))     # perubahan kurs JISDOR (%)
d["nilai"] = d.vol * d.close
d["net_rp"] = (d.fb - d.fs) * d.close
d["X1_l1"] = d.X1.shift(1)
d = d.dropna(subset=["Y", "X1", "X2", "RM", "KURS"]).reset_index(drop=True)
print("Jumlah observasi:", f(len(d), 0), "hari bursa,", tgl(d.date.min()), "sampai", tgl(d.date.max()))

# hitungan manual untuk hari terakhir
h = d.iloc[-1]; k = d.iloc[-2]
print(f"\nContoh hitungan {tgl(h.date)}:")
print(f"  Y    = 100 × ln({h.close:.0f} / {h.previous:.0f})                 = {h.Y:.4f} %")
print(f"  X1   = ({h.fb:.0f} − {h.fs:.0f}) / ({h.fb:.0f} + {h.fs:.0f}) = {h.X1:.4f}")
print(f"  X2   = ({h.fb:.0f} + {h.fs:.0f}) / (2 × {h.vol:.0f})       = {h.X2:.4f}")
print(f"  RM   = 100 × ln({h.ihsg:.2f} / {k.ihsg:.2f})             = {h.RM:.4f} %")
print(f"  KURS = 100 × ln({h.jisdor:.0f} / {k.jisdor:.0f})                   = {h.KURS:.4f} %")
''',
     [("Jumlah observasi (n)", "Subbab 3.5 dan Tabel 4.3", "f(len(d), 0)")])

step("tahunan", "Ringkasan tahunan dan grafik harga", "Tabel 1.1, Gambar 1.1",
     "Harga akhir tahun (disetarakan dengan harga sesudah pemecahan saham 1:5 pada 13 Oktober 2021), return tahunan, nilai beli dan jual asing (volume × harga penutupan), partisipasi asing, dan return IHSG. Grafik menampilkan harga dan beli bersih asing kumulatif.",
     r'''
H = harian[harian.date.dt.dayofweek < 5].reset_index(drop=True)
SPLIT = pd.Timestamp("2021-10-13")
H["adj"] = np.where(H.date < SPLIT, H.close / 5, H.close)
H["prev_adj"] = np.where(H.date < SPLIT, H.previous / 5, H.previous)
ihsg_2019 = jk[jk.date < "2020-01-01"].ihsg.iloc[-1]          # penutupan IHSG 30 Desember 2019
print("IHSG akhir 2019:", ihsg_2019)
baris, prev, pi = [], H.prev_adj.iloc[0], ihsg_2019
for th, g in H.groupby(H.date.dt.year):
    fb, fs = (g.fb * g.close).sum() / 1e12, (g.fs * g.close).sum() / 1e12
    baris.append(dict(tahun=th, harga=g.adj.iloc[-1], ret=100 * (g.adj.iloc[-1] / prev - 1), beli=fb, jual=fs, bersih=fb - fs,
                      partisipasi=100 * (g.fb.sum() + g.fs.sum()) / (2 * g.vol.sum()), ret_ihsg=100 * (g.ihsg.iloc[-1] / pi - 1)))
    prev, pi = g.adj.iloc[-1], g.ihsg.iloc[-1]
tab11 = pd.DataFrame(baris).set_index("tahun")
print(tab11.round(2).to_string())
# Gambar 1.1
H["net_rp"] = (H.fb - H.fs) * H.close
kum = H.net_rp.cumsum() / 1e12
puncak = kum.idxmax()
print(f"\nBeli bersih kumulatif tertinggi: {kum.max():.2f} triliun pada {tgl(H.date[puncak])}; harga hari itu {H.adj[puncak]:,.0f}")
print(f"Harga tertinggi periode: {H.adj.max():,.0f} pada {tgl(H.date[H.adj.idxmax()])}")
print(f"Kumulatif pada {tgl(H.date.iloc[-1])}: {kum.iloc[-1]:.2f} triliun")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
a1.plot(H.date, H.adj, color=BIRU, lw=1); a1.set_ylabel("harga (Rp)")
a2.fill_between(H.date, 0, kum, where=kum >= 0, color=BIRU, alpha=0.7, lw=0)
a2.fill_between(H.date, 0, kum, where=kum < 0, color=MERAH, alpha=0.7, lw=0); a2.set_ylabel("beli bersih kumulatif\n(Rp triliun)")
a1.set_title("Harga BBCA dan beli bersih investor asing kumulatif"); tampil(fig)
''',
     [(f"Harga akhir {t}", "Tabel 1.1", f'f(tab11.loc[{t}, "harga"], 0)') for t in range(2020, 2027)] +
     [(f"Return harga {t} (%)", "Tabel 1.1", f'f(tab11.loc[{t}, "ret"], 2)') for t in range(2020, 2027)] +
     [(f"Beli bersih asing {t} (Rp triliun)", "Tabel 1.1", f'f(tab11.loc[{t}, "bersih"], 2)') for t in range(2020, 2027)] +
     [(f"Partisipasi asing {t} (%)", "Tabel 1.1", f'f(tab11.loc[{t}, "partisipasi"], 2)') for t in range(2020, 2027)] +
     [(f"Return IHSG {t} (%)", "Tabel 1.1", f'f(tab11.loc[{t}, "ret_ihsg"], 2)') for t in range(2020, 2027)] +
     [("Puncak beli bersih kumulatif (Rp triliun)", "Subbab 1.1", "f(kum.max(), 1)"),
      ("Tanggal puncak", "Subbab 1.1", "tgl(H.date[puncak])"),
      ("Harga tertinggi (Rp)", "Subbab 1.1", "f(H.adj.max(), 0)"),
      ("Jual bersih kumulatif akhir (Rp triliun)", "Subbab 1.1", "f(-kum.iloc[-1], 2)")])

step("lampiran3", "Data penelitian (Lampiran 3)", "Lampiran 3",
     "Ringkasan bulanan setiap variabel dan data harian 100 hari pertama dan terakhir. Setiap sel dibandingkan dengan tabel di lampiran naskah; hasilnya diringkas menjadi jumlah sel yang sama.",
     r'''
BL = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
M = d.set_index("date").groupby(pd.Grouper(freq="ME")).agg(n=("Y", "size"), Y=("Y", "sum"), X1=("X1", "mean"), X2=("X2", "mean"),
                                                          RM=("RM", "sum"), KURS=("KURS", "sum"), net=("net_rp", "sum"))
tabel_bulanan = [[f"{BL[t.month - 1]} {t.year}", f(q.n, 0), f(q.Y, 2), f(q.X1, 3), f(q.X2, 3), f(q.RM, 2), f(q.KURS, 2), f(q.net / 1e9, 1)]
                 for t, q in M.iterrows()]
tabel_harian = [[q.date.strftime("%d/%m/%Y"), f(q.close, 0), f(q.vol / 100, 0), f(q.fb / 100, 0), f(q.fs / 100, 0), f(q.ihsg, 2),
                 f(q.jisdor, 0), f(q.Y, 3), f(q.X1, 3), f(q.X2, 3)] for _, q in pd.concat([d.head(100), d.tail(100)]).iterrows()]
def sama(tabel, naskah):
    return sum(a == b for r1, r2 in zip(tabel, naskah) for a, b in zip(r1, r2))
print("Bulan | Hari | ΣY | X1 | X2 | ΣRM | ΣKURS | beli bersih (Rp miliar)")
for r in tabel_bulanan[:3] + [["…"]] + tabel_bulanan[-3:]:
    print(" | ".join(r))
cocok_bln = sama(tabel_bulanan, NASKAH_LAMPIRAN["bulanan"]); cocok_hr = sama(tabel_harian, NASKAH_LAMPIRAN["harian"])
print(f"\nTabel bulanan: {cocok_bln} dari {sum(map(len, NASKAH_LAMPIRAN['bulanan']))} sel sama dengan lampiran naskah")
print(f"Tabel harian : {cocok_hr} dari {sum(map(len, NASKAH_LAMPIRAN['harian']))} sel sama dengan lampiran naskah")
''',
     [("Sel tabel bulanan yang sama", "Lampiran 3", 'f(cocok_bln, 0)'), ("Sel tabel harian yang sama", "Lampiran 3", 'f(cocok_hr, 0)')])

VARS = [("Y", "Return BBCA"), ("X1", "Beli bersih asing"), ("X2", "Partisipasi asing"), ("RM", "Return IHSG"), ("KURS", "Perubahan kurs")]
step("deskriptif", "Statistik deskriptif", "Tabel 4.3",
     "Rata-rata, deviasi standar, minimum, median, dan maksimum setiap variabel.",
     r'''
V = ["Y", "X1", "X2", "RM", "KURS"]
desk = pd.DataFrame({"N": d[V].count(), "Rata-rata": d[V].mean(), "Deviasi standar": d[V].std(),
                     "Minimum": d[V].min(), "Median": d[V].median(), "Maksimum": d[V].max()})
print(desk.round(4).to_string())
''',
     [(f"{lab}: {s}", "Tabel 4.3", f'f(d["{v}"].{m}(), 4)') for v, lab in VARS for s, m in
      [("rata-rata", "mean"), ("deviasi standar", "std"), ("minimum", "min"), ("median", "median"), ("maksimum", "max")]])

step("kuintil", "Kuintil, korelasi, dan grafik bulanan", "Tabel 4.4, Gambar 4.1, Gambar 4.2",
     "Hari bursa dibagi lima kelompok sama besar menurut X1, lalu menurut X2. Jika X1 berpengaruh positif, rata-rata return naik dari K1 ke K5. Langkah ini juga menghitung korelasi sederhana dan menggambar rata-rata bulanan serta diagram pencar.",
     r'''
d["aY"] = d.Y.abs()
q1 = pd.qcut(d.X1, 5, labels=["K1", "K2", "K3", "K4", "K5"])
q2 = pd.qcut(d.X2, 5, labels=["K1", "K2", "K3", "K4", "K5"])
kx1 = d.groupby(q1, observed=True).agg(n=("Y", "size"), Y_rata=("Y", "mean"), hari_naik=("Y", lambda s: 100 * (s > 0).mean()))
kx2 = d.groupby(q2, observed=True).agg(n=("Y", "size"), Y_rata=("Y", "mean"), absY_rata=("aY", "mean"))
print("Menurut X1:\n", kx1.round(3).to_string(), "\n\nMenurut X2:\n", kx2.round(3).to_string())
r_x1, r_x2 = d.X1.corr(d.Y), d.X2.corr(d.Y)
print(f"\nKorelasi X1 dan Y = {r_x1:.3f}; korelasi X2 dan Y = {r_x2:.3f}; rata-rata X2 = {100 * d.X2.mean():.1f}%")
m = d.set_index("date").resample("ME").agg(X1=("X1", "mean"), X2=("X2", "mean"))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.2), sharex=True)
a1.bar(m.index, m.X1, width=22, color=[BIRU if v >= 0 else MERAH for v in m.X1]); a1.axhline(0, color=ABU, lw=0.6); a1.set_ylabel("rata-rata X1")
a2.plot(m.index, 100 * m.X2, color=BIRU, marker="o", ms=2); a2.set_ylabel("rata-rata X2 (%)")
a1.set_title("Rata-rata bulanan X1 dan X2 (Gambar 4.1)"); tampil(fig)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for a, v, r in [(ax[0], "X1", r_x1), (ax[1], "X2", r_x2)]:
    a.scatter(d[v], d.Y, s=4, color=BIRU, alpha=0.35, lw=0); b = np.polyfit(d[v], d.Y, 1); xx = np.linspace(d[v].min(), d[v].max(), 50)
    a.plot(xx, np.polyval(b, xx), color=MERAH); a.set_xlabel(v); a.set_title(f"r = {r:.3f}")
ax[0].set_ylabel("Y (%)"); tampil(fig)
''',
     [(f"Rata-rata Y, X1 kelompok K{i}", "Tabel 4.4", f'f(kx1.Y_rata.iloc[{i-1}], 3)') for i in range(1, 6)] +
     [(f"Rata-rata Y, X2 kelompok K{i}", "Tabel 4.4", f'f(kx2.Y_rata.iloc[{i-1}], 3)') for i in range(1, 6)] +
     [(f"Hari naik, X1 kelompok K{i} (%)", "Tabel 4.4", f'f(kx1.hari_naik.iloc[{i-1}], 1)') for i in range(1, 6)] +
     [(f"Rata-rata |Y|, X2 kelompok K{i}", "Tabel 4.4", f'f(kx2.absY_rata.iloc[{i-1}], 3)') for i in range(1, 6)] +
     [("Korelasi X1 dan Y", "Subbab 4.2", "f(r_x1, 3)"), ("Korelasi X2 dan Y", "Subbab 4.2", "f(r_x2, 3)")])

step("adf", "Uji stasioneritas (Augmented Dickey-Fuller)", "Tabel 4.5, subbab 4.3.1",
     "Menguji apakah data stasioner. Sig. < 0,05 berarti stasioner. Log harga, log IHSG, dan log kurs tidak stasioner di level, tetapi stasioner setelah diselisihkan sekali, sehingga model memakai bentuk return.",
     r'''
from statsmodels.tsa.stattools import adfuller
print(f"{'Variabel':<10}{'Statistik ADF':>15}{'Sig.':>11}{'Kritis 5%':>11}")
adf = {}
for v in ["Y", "X1", "X2", "RM", "KURS"]:
    a = adfuller(d[v], autolag="AIC"); adf[v] = a
    print(f"{v:<10}{a[0]:>15.3f}{fp(a[1]):>11}{a[4]['5%']:>11.3f}")
# data level asal: log harga BBCA (disesuaikan stock split lewat kumulatif return), log IHSG, log kurs
lv = pd.DataFrame(dict(lbbca=np.log(d.close.iloc[0]) + np.cumsum(d.Y / 100), lihsg=np.log(d.ihsg), lkurs=np.log(d.jisdor)))
adf_lv = {}
print("\nData level dan selisih pertamanya:")
for v in lv:
    a, b = adfuller(lv[v], autolag="AIC"), adfuller(lv[v].diff().dropna(), autolag="AIC"); adf_lv[v] = (a, b)
    print(f"{v:<8} level: {a[0]:>8.3f} (Sig. {fp(a[1])})   selisih pertama: {b[0]:>8.3f} (Sig. {fp(b[1])})")
''',
     [(f"ADF {v}", "Tabel 4.5", f'f(adf["{v}"][0], 3)') for v, _ in VARS] +
     [("ADF log harga BBCA (level)", "Tabel 4.5", 'f(adf_lv["lbbca"][0][0], 3)'),
      ("Sig. log harga BBCA (level)", "Tabel 4.5", 'fp(adf_lv["lbbca"][0][1])'),
      ("ADF log harga BBCA (selisih)", "Tabel 4.5", 'f(adf_lv["lbbca"][1][0], 3)'),
      ("ADF log IHSG (level)", "Tabel 4.5", 'f(adf_lv["lihsg"][0][0], 3)'),
      ("Sig. log IHSG (level)", "Tabel 4.5", 'fp(adf_lv["lihsg"][0][1])'),
      ("ADF log kurs (level)", "Tabel 4.5", 'f(adf_lv["lkurs"][0][0], 3)'),
      ("Sig. log kurs (level)", "Tabel 4.5", 'fp(adf_lv["lkurs"][0][1])')])

step("johansen", "Uji kointegrasi Johansen", "Subbab 4.3.1",
     "Menguji apakah log harga BBCA, log IHSG, dan log kurs memiliki hubungan jangka panjang. Trace di bawah nilai kritis berarti tidak ada kointegrasi, sehingga ECM tidak diperlukan.",
     r'''
from statsmodels.tsa.vector_ar.vecm import coint_johansen
jl = coint_johansen(lv, 0, 3)          # data level, konstanta, 3 lag selisih
print("Data level (log harga BBCA, log IHSG, log kurs):")
for r in range(3):
    print(f"  r <= {r}: trace {jl.lr1[r]:7.2f} (kritis {jl.cvt[r, 1]:.2f})   max-eigen {jl.lr2[r]:7.2f} (kritis {jl.cvm[r, 1]:.2f})")
jm = coint_johansen(d[["Y", "X1", "X2", "RM", "KURS"]], 0, 5)   # variabel model, 5 lag (sama dengan VAR)
print(f"\nVariabel model: trace r <= 4 = {jm.lr1[-1]:.2f} (kritis {jm.cvt[-1, 1]:.2f}) -> rank penuh, semua stasioner")
''',
     [("Trace, r = 0 (data level)", "Subbab 4.3.1", "f(jl.lr1[0], 2)"),
      ("Nilai kritis trace 5%", "Subbab 4.3.1", "f(jl.cvt[0, 1], 2)"),
      ("Max-eigen, r = 0", "Subbab 4.3.1", "f(jl.lr2[0], 2)"),
      ("Nilai kritis max-eigen 5%", "Subbab 4.3.1", "f(jl.cvm[0, 1], 2)"),
      ("Trace r ≤ 4 (variabel model)", "Subbab 4.3.1", "f(jm.lr1[-1], 2)")])

step("ols", "Regresi linear berganda (OLS)", "Persamaan 4.1, Tabel 4.7",
     "Estimasi model Y = β0 + β1X1 + β2X2 + β3RM + β4KURS. Koefisien dihitung dengan rumus b = (XᵀX)⁻¹Xᵀy dan dibandingkan dengan hasil statsmodels. R² juga dihitung dari jumlah kuadrat residual dan jumlah kuadrat total.",
     r'''
f_model = "Y ~ X1 + X2 + RM + KURS"
ols = smf.ols(f_model, data=d).fit()
X = sm.add_constant(d[["X1", "X2", "RM", "KURS"]]); y = d.Y.values
b_manual = np.linalg.inv(X.T.values @ X.values) @ X.T.values @ y        # b = (X'X)^-1 X'y
print(pd.DataFrame({"b manual": b_manual, "b statsmodels": ols.params.values, "galat baku": ols.bse.values,
                    "t": ols.tvalues.values, "Sig.": [fp(p) for p in ols.pvalues]}, index=X.columns).round(4).to_string())
# R kuadrat manual: 1 - jumlah kuadrat residual / jumlah kuadrat total
SSR = np.sum(ols.resid ** 2); SST = np.sum((y - y.mean()) ** 2)
n, k = len(y), 4
print(f"\nR²  = 1 − {SSR:.2f} / {SST:.2f} = {1 - SSR / SST:.4f}")
print(f"R² disesuaikan = 1 − (1 − R²)(n − 1)/(n − k − 1) = {1 - (1 - ols.rsquared) * (n - 1) / (n - k - 1):.4f}")
print(f"F = {ols.fvalue:.2f} (Sig. {fp(ols.f_pvalue)})")
print(f"\nŶ = {ols.params['Intercept']:.3f} + {ols.params['X1']:.3f} X1 − {-ols.params['X2']:.3f} X2 + {ols.params['RM']:.3f} RM + {ols.params['KURS']:.3f} KURS")
''',
     [(f"Koefisien {k}", "Tabel 4.7", f'f(ols.params["{k}"], 4)') for k in ["Intercept", "X1", "X2", "RM", "KURS"]] +
     [(f"Galat baku biasa {k}", "Tabel 4.7", f'f(ols.bse["{k}"], 4)') for k in ["X1", "X2"]] +
     [("R²", "Tabel 4.7", "f(ols.rsquared, 4)"), ("R² disesuaikan", "Tabel 4.7", "f(ols.rsquared_adj, 4)"),
      ("F (OLS)", "Tabel 4.7", "f(ols.fvalue, 2)")])

step("normalitas", "Uji normalitas residual", "Tabel 4.6, subbab 4.3.2",
     "Menguji apakah residual berdistribusi normal dengan Jarque-Bera dan Kolmogorov-Smirnov. Sig. < 0,05 berarti tidak normal.",
     r'''
from statsmodels.stats.stattools import jarque_bera
e = ols.resid
jb, jb_p, skew, kurt = jarque_bera(e)
z = (e - e.mean()) / e.std()
ks, ks_p = stats.kstest(z, "norm")
n = len(e)
print(f"JB manual = (n/6) × [S² + (K − 3)²/4] = ({n}/6) × [{skew:.4f}² + ({kurt:.4f} − 3)²/4] = {(n / 6) * (skew**2 + (kurt - 3)**2 / 4):.2f}")
print(f"Jarque-Bera = {jb:.2f}  Sig. {fp(jb_p)}")
print(f"Kolmogorov-Smirnov = {ks:.4f}  Sig. {fp(ks_p)}")
print(f"Kemencengan = {skew:.3f}, keruncingan = {kurt:.2f} (normal: 0 dan 3)")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].hist(e, bins=70, density=True, color=BIRU, alpha=0.75, edgecolor="white", lw=0.3)
xs = np.linspace(e.min(), e.max(), 300); ax[0].plot(xs, stats.norm.pdf(xs, 0, e.std()), color=MERAH, lw=1.6, label="kurva normal")
ax[0].set_title("Histogram residual dan kurva lonceng"); ax[0].set_yticks([]); ax[0].legend(frameon=False)
(osm, osr), (sl, ic, _) = stats.probplot(e, dist="norm")
ax[1].scatter(osm, osr, s=4, color=BIRU, alpha=0.6); ax[1].plot(osm, sl * osm + ic, color=MERAH, lw=1.3)
ax[1].set_title("Q-Q plot residual"); ax[1].set_xlabel("kuantil normal"); ax[1].set_ylabel("kuantil residual")
tampil(fig)
''',
     [("Jarque-Bera", "Tabel 4.6", "f(jb, 2)"), ("Kolmogorov-Smirnov", "Tabel 4.6", "f(ks, 4)"),
      ("Sig. Kolmogorov-Smirnov", "Tabel 4.6", "fp(ks_p)"), ("Keruncingan residual", "Subbab 4.3.2", "f(kurt, 2)")])

step("vif", "Uji multikolinearitas (VIF)", "Tabel 4.6",
     "VIF = 1/(1 − R²ⱼ), dengan R²ⱼ dari regresi satu variabel bebas terhadap variabel bebas lainnya. VIF < 10 berarti tidak ada multikolinearitas.",
     r'''
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif = {c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns) if c != "const"}
for c in ["X1", "X2", "RM", "KURS"]:
    lain = [v for v in ["X1", "X2", "RM", "KURS"] if v != c]
    r2j = smf.ols(f"{c} ~ {' + '.join(lain)}", data=d).fit().rsquared
    print(f"VIF {c:<5} = 1 / (1 − {r2j:.4f}) = {1 / (1 - r2j):.3f}   (statsmodels: {vif[c]:.3f})")
kor = d[["X1", "X2"]].corr().iloc[0, 1]
print(f"\nKorelasi X1 dan X2 = {kor:.3f}")
''',
     [(f"VIF {k}", "Tabel 4.6", f'f(vif["{k}"], 3)') for k in ["X1", "X2", "RM", "KURS"]] +
     [("Korelasi X1–X2", "Subbab 4.3.2", "f(kor, 3)")])

step("hetero", "Uji heteroskedastisitas", "Tabel 4.6",
     "Menguji apakah varians residual konstan. Sig. < 0,05 berarti terdapat heteroskedastisitas.",
     r'''
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
bp = het_breuschpagan(ols.resid, X, robust=True)
wh = het_white(ols.resid, X)
print(f"Breusch-Pagan (Koenker) = {bp[0]:.2f}  Sig. {fp(bp[1])}")
print(f"White                   = {wh[0]:.2f}  Sig. {fp(wh[1])}")
''',
     [("Breusch-Pagan", "Tabel 4.6", "f(bp[0], 2)"), ("White", "Tabel 4.6", "f(wh[0], 2)")])

step("autokorelasi", "Uji autokorelasi", "Tabel 4.6",
     "Durbin-Watson menguji autokorelasi lag 1 (ideal mendekati 2). Breusch-Godfrey menguji sampai 5 lag; Sig. < 0,05 berarti terdapat autokorelasi.",
     r'''
from statsmodels.stats.stattools import durbin_watson
e = ols.resid.values
dw = durbin_watson(e)
print(f"Durbin-Watson manual = Σ(eₜ − eₜ₋₁)² / Σeₜ² = {np.sum(np.diff(e)**2):.2f} / {np.sum(e**2):.2f} = {dw:.3f}")
# Breusch-Godfrey: residual diregresikan pada variabel bebas dan 5 residual sebelumnya; LM = n × R² regresi bantu
lag5 = np.column_stack([np.r_[np.zeros(j), e[:-j]] for j in range(1, 6)])
bantu = sm.OLS(e, np.column_stack([X.values, lag5])).fit()
bg = (len(e) * bantu.rsquared, stats.chi2.sf(len(e) * bantu.rsquared, 5))
print(f"Breusch-Godfrey (5 lag) = {len(e)} × {bantu.rsquared:.5f} = {bg[0]:.2f}  Sig. {fp(bg[1])}")
# catatan: fungsi acorr_breusch_godfrey di statsmodels 0.14 (versi peramban) menambahkan konstanta dua kali
# sehingga hasilnya sedikit berbeda (22,49); skripsi memakai statsmodels 0.15 yang sudah memperbaikinya.
''',
     [("Durbin-Watson", "Tabel 4.6", "f(dw, 3)"), ("Breusch-Godfrey", "Tabel 4.6", "f(bg[0], 2)")])

step("neweywest", "Galat baku Newey-West", "Persamaan 3.5, Tabel 4.7",
     "Galat baku dikoreksi untuk heteroskedastisitas dan autokorelasi. Koefisien tidak berubah. Lag L = ⌊4(n/100)^(2/9)⌋. Matriks kovarians juga dihitung manual dengan bobot Bartlett.",
     r'''
L = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
print(f"L = ⌊4 × ({len(d)}/100)^(2/9)⌋ = ⌊{4 * (len(d) / 100) ** (2 / 9):.3f}⌋ = {L}")
hac = smf.ols(f_model, data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
# hitungan manual: V = (X'X)^-1 S (X'X)^-1, S = Σ uₜuₜ' + Σ bobot Bartlett × (Γ + Γ')
Xv = X.values; u = Xv * ols.resid.values[:, None]
S = u.T @ u
for j in range(1, L + 1):
    G = u[j:].T @ u[:-j]; S += (1 - j / (L + 1)) * (G + G.T)
Bi = np.linalg.inv(Xv.T @ Xv); se_manual = np.sqrt(np.diag(Bi @ S @ Bi))
tk = stats.t.ppf(0.975, hac.df_resid)
ci = pd.DataFrame({"b": hac.params, "SE manual": se_manual, "SE Newey-West": hac.bse, "t": hac.tvalues,
                   "CI 95% bawah": hac.params - tk * hac.bse, "CI 95% atas": hac.params + tk * hac.bse})
print(ci.round(4).to_string())
''',
     [("Lag Newey-West", "Tabel 4.7", "str(L)")] +
     [(f"Galat baku Newey-West {k}", "Tabel 4.7", f'f(hac.bse["{k}"], 4)') for k in ["X1", "X2", "RM", "KURS"]] +
     [(f"t Newey-West {k}", "Tabel 4.7", f'f(hac.tvalues["{k}"], 3)') for k in ["X1", "X2", "RM", "KURS"]] +
     [("CI 95% X1 bawah", "Tabel 4.7", 'f(ci.loc["X1", "CI 95% bawah"], 3)'), ("CI 95% X1 atas", "Tabel 4.7", 'f(ci.loc["X1", "CI 95% atas"], 3)'),
      ("CI 95% X2 bawah", "Tabel 4.7", 'f(ci.loc["X2", "CI 95% bawah"], 3)'), ("CI 95% X2 atas", "Tabel 4.7", 'f(ci.loc["X2", "CI 95% atas"], 3)')])

step("ujit", "Uji t: H1 dan H2", "Tabel 4.8",
     "H1 dan H2 berarah positif sehingga diuji satu sisi kanan dengan galat baku Newey-West. Hipotesis diterima jika t hitung > t kritis.",
     r'''
df_r = hac.df_resid
t_kritis = stats.t.ppf(0.95, df_r)
p1 = {k: stats.t.sf(hac.tvalues[k], df_r) for k in ["X1", "X2"]}          # Ha: beta > 0
for k, h in [("X1", "H1"), ("X2", "H2")]:
    t = hac.tvalues[k]
    print(f"{h}: t = {t:.3f}, t kritis = {t_kritis:.3f}, Sig. satu sisi = {fp(p1[k])} -> {'diterima' if t > t_kritis else 'ditolak'}")
p2_x2 = 2 * stats.t.sf(abs(hac.tvalues["X2"]), df_r)
print(f"\nX2 diuji dua sisi: Sig. = {p2_x2:.4f} (juga tidak signifikan)")
fig, ax = plt.subplots(figsize=(8, 2.8))
xs = np.linspace(-4, 21, 800); ax.plot(xs, stats.t.pdf(xs, df_r), color=ABU)
ax.fill_between(xs[xs >= t_kritis], stats.t.pdf(xs[xs >= t_kritis], df_r), color=MERAH, alpha=0.3, label="daerah tolak H0 (5%)")
for k, c in [("X1", BIRU), ("X2", MERAH)]:
    ax.axvline(hac.tvalues[k], color=c, lw=1.5); ax.text(hac.tvalues[k], 0.36, f" t {k} = {hac.tvalues[k]:.2f}", color=c, fontsize=8)
ax.axvline(t_kritis, color="k", ls="--", lw=0.8); ax.set_yticks([]); ax.legend(frameon=False, loc="upper center")
ax.set_title(f"Kurva t (df = {df_r:.0f}) dan posisi t hitung"); tampil(fig)
''',
     [("t hitung X1 (H1)", "Tabel 4.8", 'f(hac.tvalues["X1"], 3)'), ("t hitung X2 (H2)", "Tabel 4.8", 'f(hac.tvalues["X2"], 3)'),
      ("t kritis satu sisi", "Tabel 4.8", "f(t_kritis, 3)"), ("Sig. satu sisi X1", "Tabel 4.8", 'fp(p1["X1"])'),
      ("Sig. satu sisi X2", "Tabel 4.8", 'fp(p1["X2"])'), ("Sig. dua sisi X2", "Subbab 4.3.3", "f(p2_x2, 4)")])

step("ujif", "Uji F: H3 dan kelayakan model", "Tabel 4.7 dan 4.8",
     "H3 menguji X1 dan X2 secara bersama dengan uji Wald (galat baku Newey-West). Uji F kelayakan model menguji keempat variabel bebas.",
     r'''
wald = hac.wald_test("X1 = 0, X2 = 0", scalar=True, use_f=True)
F_h3, p_h3 = float(wald.statistic), float(wald.pvalue)
F_kritis = stats.f.ppf(0.95, 2, hac.df_resid)
print(f"H3 (Wald, Newey-West): F = {F_h3:.2f}, F kritis = {F_kritis:.2f}, Sig. {fp(p_h3)}")
print(f"Kelayakan model (Newey-West): F = {hac.fvalue:.2f}, Sig. {fp(hac.f_pvalue)}")
fig, ax = plt.subplots(figsize=(8, 2.6))
xs = np.linspace(0, 8, 400); ax.plot(xs, stats.f.pdf(xs, 2, hac.df_resid), color=ABU)
ax.fill_between(xs[xs >= F_kritis], stats.f.pdf(xs[xs >= F_kritis], 2, hac.df_resid), color=MERAH, alpha=0.3)
ax.axvline(F_kritis, color="k", ls="--", lw=0.8); ax.text(F_kritis, 0.8, f" F kritis {F_kritis:.2f}", fontsize=8)
ax.annotate(f"F hitung H3 = {F_h3:.1f} (jauh di kanan →)", xy=(7.9, 0.15), ha="right", color=BIRU)
ax.set_yticks([]); ax.set_title("Kurva F(2; 1.645)"); tampil(fig)
''',
     [("F H3 (Wald)", "Tabel 4.8", "f(F_h3, 2)"), ("F kritis", "Tabel 4.8", "f(F_kritis, 2)"),
      ("F kelayakan (Newey-West)", "Tabel 4.7", "f(hac.fvalue, 2)")])

step("r2", "Koefisien determinasi dan sumbangan X1, X2", "Subbab 4.3.4",
     "R² disesuaikan dan sumbangan X1 dan X2, yaitu selisih R² model lengkap dengan model yang hanya memuat RM dan KURS.",
     r'''
r2_kontrol = smf.ols("Y ~ RM + KURS", data=d).fit().rsquared
z = d[["Y", "X1", "X2", "RM", "KURS"]].apply(lambda s: (s - s.mean()) / s.std())
beta_std = smf.ols(f_model, data=z).fit().params.drop("Intercept")
print(f"R² model lengkap      = {ols.rsquared:.4f}")
print(f"R² disesuaikan        = {ols.rsquared_adj:.4f}  ({100 * ols.rsquared_adj:.1f} persen)")
print(f"R² hanya RM dan KURS  = {r2_kontrol:.4f}")
print(f"Tambahan R² dari X1 dan X2 = {ols.rsquared - r2_kontrol:.4f}")
print("\nKoefisien terstandar (beta):\n", beta_std.round(3).to_string())
''',
     [("R² disesuaikan (persen)", "Subbab 4.3.4", "f(100 * ols.rsquared_adj, 1)"),
      ("R² hanya RM dan KURS", "Tabel 4.11", "f(r2_kontrol, 3)"),
      ("Tambahan R² dari X1, X2", "Tabel 4.11", "f(ols.rsquared - r2_kontrol, 3)")])

step("ketahanan", "Analisis ketahanan", "Tabel 4.9",
     "Model utama diestimasi ulang dengan spesifikasi lain: per subperiode, tanpa hari ekstrem, data mingguan, tanpa salah satu variabel, beli dan jual dipisah, interaksi periode, dan X1 hari sebelumnya.",
     r'''
def nw(rumus, data, lag=L):
    return smf.ols(rumus, data=data).fit(cov_type="HAC", cov_kwds=dict(maxlags=lag), use_t=True)
hasil = {}
per = {"sub1": (None, "2022-06-27"), "sub2": ("2022-06-27", "2025-08-25"), "sub3": ("2025-08-25", None)}
for nm, (a, b) in per.items():
    s = d.copy()
    if a: s = s[s.date >= a]
    if b: s = s[s.date < b]
    hasil[nm] = nw(f_model, s)
hasil["apr2021"] = nw(f_model, d[d.date >= "2021-04-05"])
hasil["ekstrem"] = nw(f_model, d[d.Y.abs() <= 5])
w = d.set_index("date").groupby(pd.Grouper(freq="W-FRI")).agg(Y=("Y", "sum"), fb=("fb", "sum"), fs=("fs", "sum"), vol=("vol", "sum"),
                                                              RM=("RM", "sum"), KURS=("KURS", "sum")).dropna()
w = w[w.vol > 0]; w["X1"] = (w.fb - w.fs) / (w.fb + w.fs); w["X2"] = (w.fb + w.fs) / (2 * w.vol)
hasil["mingguan"] = nw(f_model, w, 4)
hasil["hanyaX1"] = nw("Y ~ X1 + RM + KURS", d); hasil["hanyaX2"] = nw("Y ~ X2 + RM + KURS", d)
d["X1_pos"] = d.X1.clip(lower=0); d["X1_neg"] = d.X1.clip(upper=0)
hasil["asimetri"] = nw("Y ~ X1_pos + X1_neg + X2 + RM + KURS", d)
d["D_tutup"] = ((d.date >= "2022-06-27") & (d.date < "2025-08-25")).astype(int); d["D_buka"] = (d.date >= "2025-08-25").astype(int)
hasil["rezim"] = nw("Y ~ X1 + X1:D_tutup + X1:D_buka + X2 + X2:D_tutup + X2:D_buka + D_tutup + D_buka + RM + KURS", d)
for nm, tg in [("msci1", "2026-01-28"), ("msci2", "2026-10-16")]:
    d["D_msci"] = (d.date >= tg).astype(int)
    hasil[nm] = nw("Y ~ X1 + X1:D_msci + X2 + X2:D_msci + D_msci + RM + KURS", d)
dl = d.dropna(subset=["X1_l1"])
hasil["lag1"] = nw("Y ~ X1_l1", dl)
for nm, m in hasil.items():
    x1 = [k for k in m.params.index if k.startswith("X1")][:2]
    print(f"{nm:<9} n={int(m.nobs):>5}  " + "  ".join(f"{k}={m.params[k]:.3f} (Sig. {fp(m.pvalues[k])})" for k in x1) + f"  R²={m.rsquared:.3f}")
from statsmodels.tsa.api import VAR
v2 = VAR(d[["Y", "X1"]]); lag_g = max(1, int(v2.select_order(10).aic)); fv = v2.fit(lag_g)
g1, g2 = fv.test_causality("Y", ["X1"], kind="f"), fv.test_causality("X1", ["Y"], kind="f")
print(f"\nGranger ({lag_g} lag): X1 → Y F = {g1.test_statistic:.3f} Sig. {fp(g1.pvalue)};  Y → X1 F = {g2.test_statistic:.3f} Sig. {fp(g2.pvalue)}")
''',
     [("X1 subperiode 1 (2020–Jun 2022)", "Tabel 4.9", 'f(hasil["sub1"].params["X1"], 3)'),
      ("X1 subperiode 2 (Jun 2022–Agu 2025)", "Tabel 4.9", 'f(hasil["sub2"].params["X1"], 3)'),
      ("X1 subperiode 3 (sejak Agu 2025)", "Tabel 4.9", 'f(hasil["sub3"].params["X1"], 3)'),
      ("X1 sejak 5 Apr 2021", "Tabel 4.9", 'f(hasil["apr2021"].params["X1"], 3)'),
      ("X1 tanpa hari ekstrem", "Tabel 4.9", 'f(hasil["ekstrem"].params["X1"], 3)'),
      ("n data mingguan", "Tabel 4.9", 'f(hasil["mingguan"].nobs, 0)'),
      ("X1 data mingguan", "Tabel 4.9", 'f(hasil["mingguan"].params["X1"], 3)'),
      ("X1 tanpa X2", "Tabel 4.9", 'f(hasil["hanyaX1"].params["X1"], 3)'),
      ("X2 tanpa X1", "Tabel 4.9", 'f(hasil["hanyaX2"].params["X2"], 3)'),
      ("X1 positif (asimetri)", "Tabel 4.9", 'f(hasil["asimetri"].params["X1_pos"], 3)'),
      ("X1 negatif (asimetri)", "Tabel 4.9", 'f(hasil["asimetri"].params["X1_neg"], 3)'),
      ("X1 × domisili ditutup", "Tabel 4.9", 'f(hasil["rezim"].params["X1:D_tutup"], 3)'),
      ("X1 × sejak 25 Agu 2025", "Tabel 4.9", 'f(hasil["rezim"].params["X1:D_buka"], 3)'),
      ("X1 × sejak 28 Jan 2026 (MSCI)", "Tabel 4.9", 'f(hasil["msci1"].params["X1:D_msci"], 3)'),
      ("X1 × sejak 16 Okt 2026 (MSCI)", "Tabel 4.9", 'f(hasil["msci2"].params["X1:D_msci"], 3)'),
      ("X1 hari sebelumnya (prediktif)", "Tabel 4.9", 'f(hasil["lag1"].params["X1_l1"], 3)'),
      ("Granger X1 → Y: F", "Tabel 4.9", "f(g1.test_statistic, 3)"),
      ("Granger X1 → Y: Sig.", "Tabel 4.9", "fp(g1.pvalue)"),
      ("Granger Y → X1: F", "Tabel 4.9", "f(g2.test_statistic, 3)"),
      ("Granger Y → X1: Sig.", "Tabel 4.9", "fp(g2.pvalue)")] +
     [(f"X2, {lab}", "Tabel 4.9", f'f(hasil["{k}"].params["X2"], 3)') for k, lab in
      [("sub1", "subperiode 1"), ("sub2", "subperiode 2"), ("sub3", "subperiode 3"), ("apr2021", "sejak 5 Apr 2021"), ("ekstrem", "tanpa hari ekstrem"),
       ("mingguan", "data mingguan"), ("asimetri", "asimetri")]] +
     [(f"Sig. X2, {lab}", "Tabel 4.9", f'fp(hasil["{k}"].pvalues["X2"])') for k, lab in
      [("sub1", "subperiode 1"), ("sub2", "subperiode 2"), ("sub3", "subperiode 3"), ("mingguan", "data mingguan")]] +
     [(f"R², {lab}", "Tabel 4.9", f'f(hasil["{k}"].rsquared, 3)') for k, lab in
      [("sub1", "subperiode 1"), ("sub2", "subperiode 2"), ("sub3", "subperiode 3"), ("apr2021", "sejak 5 Apr 2021"), ("ekstrem", "tanpa hari ekstrem"),
       ("mingguan", "data mingguan"), ("hanyaX1", "tanpa X2"), ("hanyaX2", "tanpa X1"), ("rezim", "interaksi domisili"), ("msci1", "MSCI Jan 2026"), ("msci2", "MSCI Okt 2026")]] +
     [("X2 × domisili ditutup", "Tabel 4.9", 'f(hasil["rezim"].params["X2:D_tutup"], 3)'),
      ("Sig. X1 × sejak 25 Agu 2025", "Tabel 4.9", 'fp(hasil["rezim"].pvalues["X1:D_buka"])'),
      ("Sig. beda X1 positif dan negatif", "Tabel 4.9", 'fp(float(hasil["asimetri"].wald_test("X1_pos = X1_neg", scalar=True, use_f=True).pvalue))')])

step("pertahun", "Koefisien per tahun", "Tabel 4.10",
     "Model yang sama diestimasi terpisah untuk setiap tahun.",
     r'''
tahunan = {}
for th, s in d.groupby(d.date.dt.year):
    tahunan[int(th)] = nw(f_model, s)
    m = tahunan[int(th)]
    print(f"{th}: n={int(m.nobs):>3}  X1={m.params['X1']:.3f} (Sig. {fp(m.pvalues['X1'])})  X2={m.params['X2']:.3f} (Sig. {fp(m.pvalues['X2'])})  R²={m.rsquared:.3f}")
fig, ax = plt.subplots(figsize=(8, 2.8))
th = list(tahunan); b1 = [tahunan[t].params["X1"] for t in th]; se1 = [tahunan[t].bse["X1"] for t in th]
ax.bar([str(t) for t in th], b1, color=BIRU, width=0.6, yerr=[1.96 * s for s in se1], capsize=3, ecolor=ABU)
for i, v in enumerate(b1): ax.text(i, v / 2, f"{v:.2f}", ha="center", color="white", fontsize=8)
ax.set_title("Koefisien X1 per tahun (garis = selang kepercayaan 95%)"); tampil(fig)
''',
     [(f"X1 tahun {t}", "Tabel 4.10", f'f(tahunan[{t}].params["X1"], 3)') for t in range(2020, 2027)])

step("bergulir", "Koefisien bergulir 250 hari", "Gambar 4.3",
     "Model diestimasi berulang pada jendela 250 hari bursa yang digeser lima hari setiap kali. Grafik menunjukkan perubahan koefisien X1 dan X2 dari waktu ke waktu.",
     r'''
W, isi = 250, []
for i in range(W, len(d) + 1, 5):
    s = d.iloc[i - W:i]
    mm = smf.ols(f_model, data=s).fit(cov_type="HAC", cov_kwds=dict(maxlags=7))
    isi.append(dict(date=s.date.iloc[-1], b1=mm.params.X1, s1=mm.bse.X1, b2=mm.params.X2, s2=mm.bse.X2))
rr = pd.DataFrame(isi)
s2124 = rr[rr.date.dt.year.between(2021, 2024)]
print(f"Jumlah jendela: {len(rr)}")
print(f"Koefisien X1 2021–2024: terendah {s2124.b1.min():.2f} ({tgl(s2124.date[s2124.b1.idxmin()])}), tertinggi {s2124.b1.max():.2f} ({tgl(s2124.date[s2124.b1.idxmax()])})")
print(f"Koefisien X1 jendela terakhir ({tgl(rr.date.iloc[-1])}): {rr.b1.iloc[-1]:.2f}")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.2), sharex=True)
for a, b, se, nm in [(a1, "b1", "s1", "koefisien X1"), (a2, "b2", "s2", "koefisien X2")]:
    a.fill_between(rr.date, rr[b] - 1.96 * rr[se], rr[b] + 1.96 * rr[se], color=BIRU, alpha=0.18, lw=0)
    a.plot(rr.date, rr[b], color=BIRU); a.axhline(0, color=ABU, lw=0.6); a.set_ylabel(nm)
a1.set_title("Koefisien dalam jendela bergulir 250 hari (Gambar 4.3)"); tampil(fig)
''',
     [("Koefisien X1 terendah 2021–2024 (naskah: sekitar)", "Subbab 4.3.5", "f(s2124.b1.min(), 1)"),
      ("Koefisien X1 tertinggi 2021–2024 (dibulatkan ke bawah)", "Subbab 4.3.5", "f(np.floor(s2124.b1.max() * 10) / 10, 1)"),
      ("Koefisien X1 jendela terakhir (naskah: sekitar)", "Subbab 4.3.5", "f(rr.b1.iloc[-1], 0)")])

step("ihsgex", "Uji ketahanan: IHSG tanpa BBCA", "Tabel 4.11",
     "Return BBCA dikeluarkan dari return IHSG: r_ex = (r_IHSG − w·r_BBCA)/(1 − w), dengan w = 9,53%, serta 5% dan 12% sebagai pembanding.",
     r'''
ihsg_ex = {}
for w_ in (0.05, 0.0953, 0.12):
    rb, rm = np.exp(d.Y / 100) - 1, np.exp(d.RM / 100) - 1
    dx = d.assign(RMx=100 * np.log1p((rm - w_ * rb) / (1 - w_)))
    m = nw("Y ~ X1 + X2 + RMx + KURS", dx); k = smf.ols("Y ~ RMx + KURS", data=dx).fit()
    ihsg_ex[w_] = (m, k)
    print(f"bobot {100 * w_:5.2f}%: X1={m.params['X1']:.3f}  X2={m.params['X2']:.3f}  R²={m.rsquared:.3f}  R² kontrol={k.rsquared:.3f}  tambahan={m.rsquared - k.rsquared:.3f}")
''',
     [(f"X1, bobot {lab}", "Tabel 4.11", f'f(ihsg_ex[{w}][0].params["X1"], 3)') for w, lab in [(0.05, "5%"), (0.0953, "9,53%"), (0.12, "12%")]] +
     [(f"R² kontrol, bobot {lab}", "Tabel 4.11", f'f(ihsg_ex[{w}][1].rsquared, 3)') for w, lab in [(0.05, "5%"), (0.0953, "9,53%"), (0.12, "12%")]])

step("var", "Vector Autoregression dan kausalitas Granger", "Tabel 4.12, subbab 3.8.9",
     "VAR dengan X1, X2, dan Y sebagai variabel endogen serta RM dan KURS sebagai eksogen. Diuji kausalitas Granger, korelasi residual hari yang sama, respons impuls, dan dekomposisi varians.",
     r'''
en, ex = d[["X1", "X2", "Y"]].reset_index(drop=True), d[["RM", "KURS"]].reset_index(drop=True)
sel = VAR(en, exog=ex).select_order(10); p_var = int(sel.aic)
rv = VAR(en, exog=ex).fit(p_var)
print(f"Lag VAR dipilih AIC = {p_var} (BIC memilih {int(sel.bic)}), n = {int(rv.nobs)}")
gr = {}
for c, e_, nm in [(["X1"], "Y", "X1 → Y"), (["X2"], "Y", "X2 → Y"), (["X1", "X2"], "Y", "X1 dan X2 → Y"), (["Y"], "X1", "Y → X1"), (["Y"], "X2", "Y → X2")]:
    t = rv.test_causality(e_, c, kind="f"); gr[nm] = t
    print(f"  Granger {nm:<14} F = {t.test_statistic:.3f}  Sig. {fp(t.pvalue)}")
kor_res = rv.resid_corr[0, 2]
print(f"Korelasi residual X1 dan Y pada hari yang sama = {kor_res:.3f}")
ir = rv.irf(10); fe = rv.fevd(10).decomp[2][9]
print(f"Respons Y terhadap guncangan X1: hari 0 = {ir.orth_irfs[0, 2, 0]:.3f}, hari 1 = {ir.orth_irfs[1, 2, 0]:.3f}, kumulatif 10 hari = {ir.orth_cum_effects[10, 2, 0]:.3f}")
print(f"Porsi X1 dalam varians Y (horizon 10) = {100 * fe[0]:.1f}%")
rv2 = VAR(d[["Y", "X1", "X2"]].reset_index(drop=True), exog=ex).fit(p_var)       # urutan lain: return lebih dulu
ir2 = rv2.irf(10); fe2 = rv2.fevd(10).decomp[0][9]
print(f"Urutan Y, X1, X2: respons hari 0 = {ir2.orth_irfs[0, 0, 1]:.3f}, kumulatif 10 hari = {ir2.orth_cum_effects[10, 0, 1]:.3f}, porsi X1 = {100 * fe2[1]:.1f}%")
fig, ax = plt.subplots(figsize=(8, 2.6))
ax.bar(range(11), ir.orth_irfs[:, 2, 0], color=BIRU, width=0.6); ax.axhline(0, color=ABU, lw=0.8)
ax.set_xlabel("hari setelah guncangan X1"); ax.set_title("Respons return BBCA (poin persen) terhadap guncangan beli bersih asing"); tampil(fig)
''',
     [("Lag VAR (AIC)", "Tabel 4.12", "str(p_var)")] +
     [(f"Granger {nm}: F", "Tabel 4.12", f'f(gr["{nm}"].test_statistic, 3)') for nm in ["X1 → Y", "X2 → Y", "X1 dan X2 → Y", "Y → X1", "Y → X2"]] +
     [("Granger X1 → Y: Sig.", "Tabel 4.12", 'fp(gr["X1 → Y"].pvalue)'),
      ("Korelasi residual X1–Y", "Tabel 4.12", "f(kor_res, 3)"),
      ("Respons Y hari ke-0", "Tabel 4.12", "f(ir.orth_irfs[0, 2, 0], 3)"),
      ("Respons Y kumulatif 10 hari", "Tabel 4.12", "f(ir.orth_cum_effects[10, 2, 0], 3)"),
      ("Porsi X1 dalam varians Y (%)", "Tabel 4.12", "f(100 * fe[0], 1)"),
      ("Respons Y hari ke-1", "Tabel 4.12", "f(ir.orth_irfs[1, 2, 0], 3)"),
      ("Respons Y hari ke-2", "Tabel 4.12", "f(ir.orth_irfs[2, 2, 0], 3)"),
      ("Porsi X2 dalam varians Y (%)", "Tabel 4.12", "f(100 * fe[1], 1)"),
      ("Korelasi residual X2–Y", "Tabel 4.12", "f(rv.resid_corr[1, 2], 3)"),
      ("Urutan Y, X1, X2: respons hari ke-0", "Tabel 4.12", "f(ir2.orth_irfs[0, 0, 1], 3)"),
      ("Urutan Y, X1, X2: respons hari ke-1", "Tabel 4.12", "f(ir2.orth_irfs[1, 0, 1], 3)"),
      ("Urutan Y, X1, X2: kumulatif 10 hari", "Tabel 4.12", "f(ir2.orth_cum_effects[10, 0, 1], 3)"),
      ("Urutan Y, X1, X2: porsi X1 (%)", "Tabel 4.12", "f(100 * fe2[1], 1)")] +
     [(f"Granger {nm}: Sig.", "Tabel 4.12", f'fp(gr["{nm}"].pvalue)') for nm in ["X2 → Y", "X1 dan X2 → Y", "Y → X1", "Y → X2"]])

step("bootstrap", "Tambahan: hitungan tanpa asumsi normal", "Di luar naskah (bahan sidang)",
     "Tidak ada di naskah. Koefisien X1 diestimasi dengan metode yang tidak memerlukan asumsi normal: moving block bootstrap (blok 7 dan 20 hari, 2.000 ulangan) dan regresi Huber. Waktu proses sekitar 30 detik.",
     r'''
y = d.Y.values; Xa = X.values; n = len(y)
ci_boot = {}
for blok in (7, 20):
    g = np.random.default_rng(20261113); nb = -(-n // blok); hasil_b = []
    for _ in range(2000):
        awal = g.integers(0, n - blok + 1, size=nb)
        ix = (awal[:, None] + np.arange(blok)).ravel()[:n]
        hasil_b.append(np.linalg.lstsq(Xa[ix], y[ix], rcond=None)[0])
    hasil_b = np.array(hasil_b)
    ci_boot[blok] = np.percentile(hasil_b[:, 1], [2.5, 97.5])
    print(f"Block bootstrap {blok:>2} hari: CI 95% X1 = {ci_boot[blok][0]:.3f} sampai {ci_boot[blok][1]:.3f}")
huber = sm.RLM(y, Xa, M=sm.robust.norms.HuberT()).fit()
print(f"Regresi Huber: koefisien X1 = {huber.params[1]:.3f}, X2 = {huber.params[2]:.3f}")
''',
     [("Bootstrap 7 hari, CI bawah", "Laporan perhitungan", "f(ci_boot[7][0], 3)"), ("Bootstrap 7 hari, CI atas", "Laporan perhitungan", "f(ci_boot[7][1], 3)"),
      ("Bootstrap 20 hari, CI bawah", "Laporan perhitungan", "f(ci_boot[20][0], 3)"), ("Bootstrap 20 hari, CI atas", "Laporan perhitungan", "f(ci_boot[20][1], 3)"),
      ("Koefisien X1 regresi Huber", "Laporan perhitungan", "f(huber.params[1], 3)")], lama=True)
