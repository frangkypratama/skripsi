"""Laporan perhitungan lengkap (satu PDF): variabel, rasio, statistik deskriptif, grafik lonceng,
uji stasioneritas, uji asumsi klasik, regresi, Newey-West, uji t, uji F, R², ketahanan, Granger/VAR,
dan metode pembanding. Angka inti dihitung ulang dengan rumus manual lalu dicocokkan dengan out/hasil.json.
    python3 code/laporan_hitungan.py .        -> final/Laporan_Perhitungan_BBCA.pdf
Butuh: pandas, numpy, scipy, statsmodels, matplotlib, playwright (Chromium).
"""
import sys, json, base64, io, html
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, acorr_breusch_godfrey
from statsmodels.tsa.stattools import adfuller, acf

P = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
H = json.load(open(P / "out/hasil.json")); A = json.load(open(P / "out/alternatif_nw.json"))
raw = pd.read_csv(P / "data/bbca_harian.csv", parse_dates=["date"])
d = pd.read_csv(P / "out/data_analisis.csv", parse_dates=["date"])
n = len(d); VARS = ["X1", "X2", "RM", "KURS"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
INK, INK2, BLUE, RED, GRN = "#1f2328", "#57606a", "#2f6fb0", "#b42318", "#1a7f37"


def f(x, k=3):
    """format angka Indonesia: titik ribuan, koma desimal"""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:,.{k}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def pv(p):
    if p < 0.0001:
        return "&lt; 0,0001"
    return f(p, 4)


def img(fig, w=100):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=170, bbox_inches="tight"); plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}" style="width:{w}%">'


def tabel(rows, head=True, cls=""):
    out = [f'<table class="{cls}">']
    for i, r in enumerate(rows):
        tag = "th" if (head and i == 0) else "td"
        out.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in r) + "</tr>")
    return "\n".join(out) + "</table>"


cek = []   # (nama, manual, hasil.json)


def cocok(nama, a, b, tol=1e-6):
    cek.append((nama, a, b, abs(a - b) <= tol * max(1, abs(b))))


S = []     # potongan HTML
def sec(judul): S.append(f"<h2>{judul}</h2>")
def p(t): S.append(f"<p>{t}</p>")
def rumus(t): S.append(f'<div class="rumus">{t}</div>')

# ============ 1. DATA DAN VARIABEL
sec("1. Data dan Perhitungan Variabel")
p(f"Data harian saham BBCA dari BEI, IHSG dari Yahoo Finance, dan kurs JISDOR dari Bank Indonesia. "
  f"Data mentah berisi {f(len(raw),0)} rekaman, termasuk satu rekaman hari Sabtu (22 Mei 2021) yang dikeluarkan, "
  f"sehingga terdapat {f(len(raw)-1,0)} hari bursa. Hari pertama (2 Januari 2020) tidak punya nilai IHSG dan kurs hari sebelumnya, "
  f"sehingga jumlah observasi analisis adalah n = {f(n,0)} hari ({d.date.min():%d-%m-%Y} sampai {d.date.max():%d-%m-%Y}).")
rumus("Y = 100 × ln(P<sub>t</sub> / P<sub>t−1</sub>) &nbsp;&nbsp;·&nbsp;&nbsp; X1 = (FB − FS) / (FB + FS) &nbsp;&nbsp;·&nbsp;&nbsp; "
      "X2 = (FB + FS) / (2 × V) &nbsp;&nbsp;·&nbsp;&nbsp; RM = 100 × ln(IHSG<sub>t</sub> / IHSG<sub>t−1</sub>) &nbsp;&nbsp;·&nbsp;&nbsp; "
      "KURS = 100 × ln(JISDOR<sub>t</sub> / JISDOR<sub>t−1</sub>)")
p("P = harga penutupan, P<sub>t−1</sub> = harga penutupan hari sebelumnya (kolom previous BEI, sudah disesuaikan pemecahan saham), "
  "FB = volume beli asing, FS = volume jual asing, V = volume total (lot).")
r0, r1 = raw.iloc[0], raw.iloc[1]
y = 100 * np.log(r1.close / r1.previous); x1 = (r1.fb_lot - r1.fs_lot) / (r1.fb_lot + r1.fs_lot)
x2 = (r1.fb_lot + r1.fs_lot) / (2 * r1.vol_lot); rm = 100 * np.log(r1.ihsg / r0.ihsg); ku = 100 * np.log(r1.jisdor / r0.jisdor)
S.append("<h3>Contoh hitung satu hari: 3 Januari 2020</h3>")
S.append(tabel([["Variabel", "Perhitungan", "Hasil"],
                ["Y", f"100 × ln({f(r1.close,0)} / {f(r1.previous,0)})", f(y, 4)],
                ["X1", f"({f(r1.fb_lot,0)} − {f(r1.fs_lot,0)}) / ({f(r1.fb_lot,0)} + {f(r1.fs_lot,0)})", f(x1, 4)],
                ["X2", f"({f(r1.fb_lot,0)} + {f(r1.fs_lot,0)}) / (2 × {f(r1.vol_lot,0)})", f(x2, 4)],
                ["RM", f"100 × ln({f(r1.ihsg,2)} / {f(r0.ihsg,2)})", f(rm, 4)],
                ["KURS", f"100 × ln({f(r1.jisdor,0)} / {f(r0.jisdor,0)})", f(ku, 4)]]))
for nm, v in [("Y", y), ("X1", x1), ("X2", x2), ("RM", rm), ("KURS", ku)]:
    cocok(f"{nm} 3 Jan 2020", v, float(d.loc[0, nm]))
S.append("<h3>Lima hari pertama data analisis</h3>")
rows = [["Tanggal", "Close", "Previous", "FB (lot)", "FS (lot)", "V (lot)", "Y", "X1", "X2", "RM", "KURS"]]
for _, r in d.head(5).iterrows():
    rows.append([f"{r.date:%d-%m-%Y}", f(r.close, 0), f(r.previous, 0), f(r.fb / 100, 0), f(r.fs / 100, 0), f(r.vol / 100, 0),
                 f(r.Y, 4), f(r.X1, 4), f(r.X2, 4), f(r.RM, 4), f(r.KURS, 4)])
S.append(tabel(rows, cls="kecil"))

# ============ 2. DESKRIPTIF + LONCENG
sec("2. Statistik Deskriptif dan Sebaran Data")
rows = [["Variabel", "n", "Rata-rata", "Deviasi standar", "Minimum", "Median", "Maksimum", "Kemencengan", "Kurtosis berlebih"]]
for v in ["Y"] + VARS:
    s = d[v]
    rows.append([v, f(len(s), 0), f(s.mean(), 4), f(s.std(), 4), f(s.min(), 4), f(s.median(), 4), f(s.max(), 4), f(s.skew(), 3), f(s.kurt(), 3)])
S.append(tabel(rows))
p("Rata-rata = Σx / n; deviasi standar = √[Σ(x − x̄)² / (n − 1)]. Kurtosis berlebih 0 berarti setebal kurva normal; nilai positif berarti ekor lebih tebal.")
fig, ax = plt.subplots(2, 3, figsize=(10, 5.6)); ax = ax.ravel()
for i, v in enumerate(["Y"] + VARS):
    s = d[v]; a = ax[i]
    a.hist(s, bins=60, density=True, color=BLUE, alpha=0.75, edgecolor="white", lw=0.3)
    xs = np.linspace(s.min(), s.max(), 300)
    a.plot(xs, stats.norm.pdf(xs, s.mean(), s.std()), color=RED, lw=1.4)
    a.set_title({"Y": "Y: return BBCA (%)", "X1": "X1: beli bersih asing", "X2": "X2: partisipasi asing",
                 "RM": "RM: return IHSG (%)", "KURS": "KURS: perubahan JISDOR (%)"}[v], fontsize=9, color=INK)
    a.set_yticks([])
ax[5].axis("off")
ax[5].text(0.02, 0.6, "Batang biru: sebaran data\nGaris merah: kurva normal (lonceng)\ndengan rata-rata dan deviasi\nstandar yang sama", fontsize=9, color=INK2)
S.append(img(fig))
S.append("<h3>Matriks korelasi</h3>")
c = d[["Y"] + VARS].corr()
S.append(tabel([[""] + list(c.columns)] + [[i] + [f(x, 3) for x in c.loc[i]] for i in c.index]))
cocok("korelasi Y–X1 (hasil.json dibulatkan 4 desimal)", round(c.loc["Y", "X1"], 4), H["korelasi"]["Y"]["X1"])

# ============ 3. ADF
sec("3. Uji Stasioneritas (Augmented Dickey-Fuller)")
rumus("ΔZ<sub>t</sub> = α + γ Z<sub>t−1</sub> + Σ δ<sub>i</sub> ΔZ<sub>t−i</sub> + u<sub>t</sub> &nbsp;&nbsp; H0: γ = 0 (tidak stasioner)")
rows = [["Variabel", "Statistik ADF", "Lag (AIC)", "Nilai kritis 5%", "Sig.", "Keputusan"]]
for v in ["Y"] + VARS:
    r = adfuller(d[v], autolag="AIC")
    rows.append([v, f(r[0], 3), str(r[2]), f(r[4]["5%"], 3), pv(r[1]), "Stasioner" if r[1] < 0.05 else "Tidak stasioner"])
    cocok(f"ADF {v}", r[0], H["ADF"][v]["stat"])
S.append(tabel(rows))

# ============ 4. REGRESI (dihitung manual)
y_ = d.Y.to_numpy(); X = np.column_stack([np.ones(n), d[VARS].to_numpy()]); k = X.shape[1]
XtX_inv = np.linalg.inv(X.T @ X); b = XtX_inv @ X.T @ y_
yhat = X @ b; e = y_ - yhat
SST = np.sum((y_ - y_.mean()) ** 2); SSE = np.sum(e ** 2); SSR = SST - SSE
s2 = SSE / (n - k); se_ols = np.sqrt(np.diag(s2 * XtX_inv))
L = int(np.floor(4 * (n / 100) ** (2 / 9)))
g = X * e[:, None]; Sm = g.T @ g
for l in range(1, L + 1):
    w = 1 - l / (L + 1); G = g[l:].T @ g[:-l]; Sm += w * (G + G.T)
V_nw = XtX_inv @ Sm @ XtX_inv                           # sama dengan statsmodels cov_type="HAC" (tanpa koreksi derajat bebas)
se_nw = np.sqrt(np.diag(V_nw))
nama = ["Intercept"] + VARS

sec("4. Uji Asumsi Klasik")
S.append("<h3>4.1 Normalitas residual</h3>")
sk = stats.skew(e); ku_ = stats.kurtosis(e, fisher=False); JB = n / 6 * (sk ** 2 + (ku_ - 3) ** 2 / 4)
rumus(f"JB = (n/6) × [S² + (K − 3)² / 4] = ({f(n,0)}/6) × [{f(sk,4)}² + ({f(ku_,4)} − 3)² / 4] = {f(JB,2)}")
z = (e - e.mean()) / e.std(ddof=1); KS = stats.kstest(z, "norm")
S.append(tabel([["Uji", "Statistik", "Sig.", "Keputusan"],
                ["Jarque-Bera", f(JB, 2), pv(stats.chi2.sf(JB, 2)), "Residual tidak normal" if stats.chi2.sf(JB, 2) < 0.05 else "Normal"],
                ["Kolmogorov-Smirnov", f(KS.statistic, 4), pv(KS.pvalue), "Residual tidak normal" if KS.pvalue < 0.05 else "Normal"]]))
cocok("Jarque-Bera", JB, H["asumsi"]["JB"]["stat"], 1e-4)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].hist(e, bins=70, density=True, color=BLUE, alpha=0.75, edgecolor="white", lw=0.3)
xs = np.linspace(e.min(), e.max(), 300); ax[0].plot(xs, stats.norm.pdf(xs, 0, e.std()), color=RED, lw=1.5)
ax[0].set_title("Histogram residual dan kurva normal", fontsize=9.5); ax[0].set_yticks([])
(osm, osr), (sl, ic, _) = stats.probplot(e, dist="norm")
ax[1].scatter(osm, osr, s=4, color=BLUE, alpha=0.6); ax[1].plot(osm, sl * osm + ic, color=RED, lw=1.3)
ax[1].set_title("Q-Q plot residual", fontsize=9.5); ax[1].set_xlabel("Kuantil normal teoretis"); ax[1].set_ylabel("Kuantil residual")
S.append(img(fig))
p(f"Puncak residual lebih tinggi dan ekornya lebih panjang daripada kurva normal (kurtosis {f(ku_,2)}). "
  "Dengan n besar, koefisien OLS tetap tidak bias dan uji t/F berlaku secara asimtotik (teorema limit pusat).")

S.append("<h3>4.2 Multikolinearitas (VIF)</h3>")
rumus("VIF<sub>j</sub> = 1 / (1 − R²<sub>j</sub>), R²<sub>j</sub> dari regresi variabel bebas ke-j terhadap variabel bebas lainnya")
rows = [["Variabel", "R²ⱼ", "VIF", "Keputusan"]]
for j, v in enumerate(VARS, 1):
    oth = np.delete(X, j, axis=1); bj = np.linalg.lstsq(oth, X[:, j], rcond=None)[0]
    r2j = 1 - np.sum((X[:, j] - oth @ bj) ** 2) / np.sum((X[:, j] - X[:, j].mean()) ** 2); vif = 1 / (1 - r2j)
    rows.append([v, f(r2j, 4), f(vif, 3), "Tidak ada multikolinearitas" if vif < 10 else "Multikolinearitas"])
    cocok(f"VIF {v}", vif, H["asumsi"]["VIF"][v])
S.append(tabel(rows))

S.append("<h3>4.3 Heteroskedastisitas</h3>")
Xs = sm.add_constant(d[VARS]); bp = het_breuschpagan(e, Xs, robust=True); wh = het_white(e, Xs)
S.append(tabel([["Uji", "Statistik LM", "Sig.", "Keputusan"],
                ["Breusch-Pagan (Koenker)", f(bp[0], 3), pv(bp[1]), "Ada heteroskedastisitas" if bp[1] < 0.05 else "Homoskedastis"],
                ["White", f(wh[0], 3), pv(wh[1]), "Ada heteroskedastisitas" if wh[1] < 0.05 else "Homoskedastis"]]))
cocok("Breusch-Pagan", bp[0], H["asumsi"]["BP"]["stat"])
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.scatter(yhat, e, s=4, color=BLUE, alpha=0.5); ax.axhline(0, color=RED, lw=1)
ax.set_xlabel("Nilai prediksi Ŷ"); ax.set_ylabel("Residual"); ax.set_title("Residual terhadap nilai prediksi (sebaran tidak merata = heteroskedastis)", fontsize=9.5)
S.append(img(fig))

S.append("<h3>4.4 Autokorelasi</h3>")
DW = np.sum(np.diff(e) ** 2) / SSE
rumus(f"DW = Σ(e<sub>t</sub> − e<sub>t−1</sub>)² / Σe<sub>t</sub>² = {f(np.sum(np.diff(e)**2),4)} / {f(SSE,4)} = {f(DW,4)}")
import statsmodels.formula.api as smf
ols = smf.ols("Y ~ X1 + X2 + RM + KURS", data=d).fit(); bg = acorr_breusch_godfrey(ols, nlags=5)
S.append(tabel([["Uji", "Statistik", "Sig.", "Keputusan"],
                ["Durbin-Watson", f(DW, 4), "–", "Mendekati 2: tidak ada autokorelasi lag 1"],
                ["Breusch-Godfrey (5 lag)", f(bg[0], 3), pv(bg[1]), "Ada autokorelasi" if bg[1] < 0.05 else "Tidak ada autokorelasi"]]))
cocok("Durbin-Watson", DW, H["asumsi"]["DW"])
ac = acf(e, nlags=20); fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(range(1, 21), ac[1:], color=BLUE, width=0.6); ax.axhline(0, color=INK, lw=0.8)
bt = 1.96 / np.sqrt(n); ax.axhline(bt, color=RED, ls="--", lw=1); ax.axhline(-bt, color=RED, ls="--", lw=1)
ax.set_xlabel("Lag (hari)"); ax.set_title("Autokorelasi residual; garis merah = batas ±1,96/√n", fontsize=9.5); ax.set_xticks(range(1, 21))
S.append(img(fig))
p("Karena ada heteroskedastisitas dan autokorelasi, galat baku regresi dihitung dengan metode Newey-West.")

# ============ 5. REGRESI
sec("5. Regresi Linear Berganda dengan Galat Baku Newey-West")
rumus("Y<sub>t</sub> = β<sub>0</sub> + β<sub>1</sub>X1<sub>t</sub> + β<sub>2</sub>X2<sub>t</sub> + β<sub>3</sub>RM<sub>t</sub> + β<sub>4</sub>KURS<sub>t</sub> + ε<sub>t</sub>"
      " &nbsp;&nbsp;·&nbsp;&nbsp; b = (X′X)<sup>−1</sup>X′y")
rumus(f"Lag Newey-West: L = ⌊4 × (n/100)<sup>2/9</sup>⌋ = ⌊4 × ({f(n,0)}/100)<sup>2/9</sup>⌋ = ⌊{f(4*(n/100)**(2/9),4)}⌋ = {L}")
rumus("V<sub>NW</sub> = (X′X)<sup>−1</sup> [Σ g<sub>t</sub>g<sub>t</sub>′ + Σ<sub>l=1..L</sub> (1 − l/(L+1)) (Γ<sub>l</sub> + Γ<sub>l</sub>′)] (X′X)<sup>−1</sup>, "
      "g<sub>t</sub> = x<sub>t</sub>e<sub>t</sub>")
rows = [["Variabel", "Koefisien b", "Galat baku biasa", "t biasa", "Galat baku Newey-West", "t Newey-West", "Sig. (dua sisi)", "Interval kepercayaan 95%"]]
tc2 = stats.t.ppf(0.975, n - k)
for i, v in enumerate(nama):
    t_nw = b[i] / se_nw[i]
    rows.append([{"Intercept": "Konstanta"}.get(v, v), f(b[i], 4), f(se_ols[i], 4), f(b[i] / se_ols[i], 3), f(se_nw[i], 4), f(t_nw, 3),
                 pv(2 * stats.t.sf(abs(t_nw), n - k)), f"{f(b[i] - tc2 * se_nw[i], 3)} s.d. {f(b[i] + tc2 * se_nw[i], 3)}"])
    cocok(f"koefisien {v}", b[i], H["OLS"]["koef"][v]["b"]); cocok(f"galat baku NW {v}", se_nw[i], H["HAC"]["koef"][v]["se"])
S.append(tabel(rows))
rumus(f"Interval kepercayaan 95% = b ± t<sub>0,975; {f(n-k,0)}</sub> × SE<sub>NW</sub> = b ± {f(tc2,4)} × SE<sub>NW</sub>")
p(f"Persamaan regresi: Ŷ = {f(b[0],4)} + {f(b[1],4)} X1 {f(b[2],4).replace('−','− ')} X2 + {f(b[3],4)} RM + {f(b[4],4)} KURS")
r = d.iloc[0]
p(f"Contoh prediksi 3 Januari 2020: Ŷ = {f(b[0],4)} + {f(b[1],4)}×{f(r.X1,4)} + ({f(b[2],4)})×{f(r.X2,4)} + {f(b[3],4)}×{f(r.RM,4)} + "
  f"{f(b[4],4)}×{f(r.KURS,4)} = {f(yhat[0],4)}; residual = {f(r.Y,4)} − {f(yhat[0],4)} = {f(e[0],4)}.")

# ============ 6. UJI HIPOTESIS
sec("6. Uji Hipotesis")
df_ = n - k; tk = stats.t.ppf(0.95, df_)
S.append("<h3>6.1 Uji t satu sisi kanan (H1 dan H2)</h3>")
rumus(f"t = b / SE<sub>NW</sub>(b) &nbsp;&nbsp; H0: β ≤ 0, Ha: β &gt; 0 &nbsp;&nbsp; t tabel (α = 0,05; df = {f(df_,0)}) = {f(tk,3)}")
rows = [["Hipotesis", "b", "SE Newey-West", "t hitung", "t tabel", "Sig. satu sisi", "Keputusan"]]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
for j, (hip, i) in enumerate([("H1 (X1)", 1), ("H2 (X2)", 2)]):
    t = b[i] / se_nw[i]; ps = stats.t.sf(t, df_)
    rows.append([hip, f(b[i], 4), f(se_nw[i], 4), f(t, 3), f(tk, 3), pv(ps), "H0 ditolak, hipotesis diterima" if t > tk else "H0 tidak ditolak, hipotesis ditolak"])
    cocok(f"Sig. satu sisi {hip}", ps, H["satu_sisi"][["X1", "X2"][j]], 1e-6)
    a = ax[j]; lo, hi = (-4.5, max(4.5, t + 1.5)) if t > 0 else (min(-4.5, t - 1), 4.5)
    xs = np.linspace(-4.5, 4.5, 400); a.plot(xs, stats.t.pdf(xs, df_), color=INK, lw=1.3)
    xr = np.linspace(tk, 4.5, 100); a.fill_between(xr, stats.t.pdf(xr, df_), color=RED, alpha=0.35)
    a.axvline(tk, color=RED, ls="--", lw=1); a.text(tk + 0.1, 0.33, f"t tabel\n{f(tk,3)}", color=RED, fontsize=8)
    a.set_yticks([]); a.set_xlim(-4.6, 4.6)
    if abs(t) <= 4.5:
        a.axvline(t, color=BLUE, lw=2); a.text(t + (0.1 if t > -3.5 else 0.15), 0.2, f"t hitung\n{f(t,3)}", color=BLUE, fontsize=8)
    else:
        a.annotate(f"t hitung = {f(t,3)}\n(jauh di kanan)", xy=(4.5, 0.02), xytext=(1.9, 0.22), color=BLUE, fontsize=8,
                   arrowprops=dict(arrowstyle="-|>", color=BLUE))
    a.set_title(f"{hip}: daerah merah = daerah penolakan H0 (5%)", fontsize=9)
S.append(tabel(rows)); S.append(img(fig))

S.append("<h3>6.2 Uji F (H3 dan kelayakan model)</h3>")
R = np.zeros((2, k)); R[0, 1] = R[1, 2] = 1
W = float((R @ b) @ np.linalg.inv(R @ V_nw @ R.T) @ (R @ b)) / 2
R4 = np.eye(k)[1:]; W4 = float((R4 @ b) @ np.linalg.inv(R4 @ V_nw @ R4.T) @ (R4 @ b)) / 4
ft2, ft4 = stats.f.ppf(0.95, 2, df_), stats.f.ppf(0.95, 4, df_)
rumus("F = (Rb)′ [R V<sub>NW</sub> R′]<sup>−1</sup> (Rb) / q &nbsp;&nbsp; (uji Wald dengan kovarians Newey-West; q = jumlah koefisien yang diuji)")
S.append(tabel([["Uji", "H0", "F hitung", "F tabel (5%)", "Sig.", "Keputusan"],
                ["H3 (simultan)", "β1 = β2 = 0", f(W, 3), f(ft2, 3), pv(stats.f.sf(W, 2, df_)), "H0 ditolak, H3 diterima" if W > ft2 else "H3 ditolak"],
                ["Kelayakan model", "β1 = β2 = β3 = β4 = 0", f(W4, 3), f(ft4, 3), pv(stats.f.sf(W4, 4, df_)), "Model layak" if W4 > ft4 else "Tidak layak"]]))
cocok("F H3 Newey-West", W, H["HAC"]["F_X1X2"], 1e-6); cocok("F kelayakan Newey-West", W4, H["HAC"]["F_all"], 1e-6)
fig, ax = plt.subplots(figsize=(10, 3))
xs = np.linspace(0.01, 8, 400); ax.plot(xs, stats.f.pdf(xs, 2, df_), color=INK, lw=1.3)
xr = np.linspace(ft2, 8, 100); ax.fill_between(xr, stats.f.pdf(xr, 2, df_), color=RED, alpha=0.35)
ax.axvline(ft2, color=RED, ls="--", lw=1); ax.text(ft2 + 0.1, 0.6, f"F tabel = {f(ft2,3)}", color=RED, fontsize=8)
ax.annotate(f"F hitung H3 = {f(W,2)}\n(jauh di kanan)", xy=(8, 0.02), xytext=(5.2, 0.45), color=BLUE, fontsize=8.5,
            arrowprops=dict(arrowstyle="-|>", color=BLUE))
ax.set_yticks([]); ax.set_title("Distribusi F(2; 1.645): daerah merah = daerah penolakan H0 (5%)", fontsize=9)
S.append(img(fig))

S.append("<h3>6.3 Koefisien determinasi (R²)</h3>")
Xk = X[:, [0, 3, 4]]; bk = np.linalg.lstsq(Xk, y_, rcond=None)[0]; R2k = 1 - np.sum((y_ - Xk @ bk) ** 2) / SST
R2 = 1 - SSE / SST; R2a = 1 - (SSE / (n - k)) / (SST / (n - 1))
S.append(tabel([["Komponen", "Rumus", "Nilai"],
                ["SST (total variasi)", "Σ(Y − Ȳ)²", f(SST, 4)], ["SSR (variasi dijelaskan)", "Σ(Ŷ − Ȳ)²", f(SSR, 4)],
                ["SSE (residual)", "Σe²", f(SSE, 4)], ["R²", f"1 − {f(SSE,4)} / {f(SST,4)}", f(R2, 4)],
                ["R² disesuaikan", "1 − [SSE/(n−k)] / [SST/(n−1)]", f(R2a, 4)],
                ["R² model kontrol saja (RM, KURS)", "–", f(R2k, 4)], ["Tambahan R² dari X1 dan X2", f"{f(R2,4)} − {f(R2k,4)}", f(R2 - R2k, 4)]]))
cocok("R²", R2, H["OLS"]["r2"]); cocok("R² disesuaikan", R2a, H["OLS"]["adj_r2"]); cocok("tambahan R²", R2 - R2k, H["R2_tambahan_X1X2"])
p("Galat baku Newey-West tidak mengubah koefisien maupun residual, sehingga R² sama untuk OLS biasa dan Newey-West.")

# ============ 7. KUINTIL
sec("7. Return BBCA menurut Kelompok Kuintil X1 dan X2")
for v, key, lab in [("X1", "kuintil_X1", "Beli bersih asing (X1)"), ("X2", "kuintil_X2", "Partisipasi asing (X2)")]:
    rows = [["Kuintil", f"Rentang {v}", "n", "Rata-rata return (%)", "Hari harga naik (%)"]]
    for i, q in enumerate(H[key], 1):
        rows.append([str(i), f"{f(q[v.lower()+'min'],3)} s.d. {f(q[v.lower()+'max'],3)}", f(q["n"], 0), f(q["Y"], 3), f(q["naik"] * 100, 1)])
    S.append(f"<h3>{lab}</h3>"); S.append(tabel(rows))
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
for a, key, lab in [(ax[0], "kuintil_X1", "X1"), (ax[1], "kuintil_X2", "X2")]:
    vals = [q["Y"] for q in H[key]]; a.bar(range(1, 6), vals, color=[RED if v < 0 else BLUE for v in vals], width=0.6)
    a.axhline(0, color=INK, lw=0.8); a.set_xticks(range(1, 6)); a.set_xlabel(f"Kuintil {lab} (1 = terendah)"); a.set_title(f"Rata-rata return per kuintil {lab} (%)", fontsize=9)
S.append(img(fig))

# ============ 8. KETAHANAN
sec("8. Analisis Ketahanan")
rows = [["Spesifikasi", "n", "Koef. X1", "Sig. X1", "Koef. X2", "Sig. X2", "R²"]]
hc = H["HAC"]["koef"]
rows.append(["Model utama (Newey-West)", f(n, 0), f(hc["X1"]["b"], 3), pv(hc["X1"]["p"]), f(hc["X2"]["b"], 3), pv(hc["X2"]["p"]), f(H["OLS"]["r2"], 3)])
for nm, r_ in H["subperiode"].items():
    rows.append([f"Subperiode {nm}", f(r_["n"], 0), f(r_["X1"], 3), pv(r_["X1_p"]), f(r_["X2"], 3), pv(r_["X2_p"]), f(r_["r2"], 3)])
for y0, r_ in H["tahunan_koef"].items():
    rows.append([f"Tahun {y0}", f(r_["n"], 0), f(r_["X1"], 3), pv(r_["X1_p"]), f(r_["X2"], 3), pv(r_["X2_p"]), f(r_["r2"], 3)])
r_ = H["tanpa_ekstrem"]; rows.append(["Tanpa hari ekstrem (|Y| > 5%)", f(r_["n"], 0), f(r_["X1"], 3), pv(r_["X1_p"]), f(r_["X2"], 3), pv(r_["X2_p"]), f(r_["r2"], 3)])
for nm, key in [("Data mingguan", "mingguan"), ("Sejak 5 April 2021 (metode JISDOR baru)", "sejak_apr2021")]:
    r_ = H[key]; kf = r_["koef"]
    rows.append([nm, f(r_["n"], 0), f(kf["X1"]["b"], 3), pv(kf["X1"]["p"]), f(kf["X2"]["b"], 3), pv(kf["X2"]["p"]), f(r_["r2"], 3)])
for wk, lab in [("0.0953", "Kontrol IHSG tanpa BBCA (bobot 9,53%)"), ("0.0500", "Kontrol IHSG tanpa BBCA (bobot 5%)"), ("0.1200", "Kontrol IHSG tanpa BBCA (bobot 12%)")]:
    r_ = H["ihsg_ex_bbca"][wk]; kf = r_["koef"]
    rows.append([lab, f(n, 0), f(kf["X1"]["b"], 3), pv(kf["X1"]["p"]), f(kf["X2"]["b"], 3), pv(kf["X2"]["p"]), f(r_["r2"], 3)])
S.append(tabel(rows, cls="kecil"))
rumus("IHSG tanpa BBCA: r<sub>ex</sub> = (r<sub>IHSG</sub> − w × r<sub>BBCA</sub>) / (1 − w), r = return sederhana, w = bobot BBCA di IHSG")
a_ = H["asimetri"]
p(f"Asimetri: koefisien hari beli bersih = {f(a_['koef']['X1_pos']['b'],3)}, hari jual bersih = {f(a_['koef']['X1_neg']['b'],3)}; "
  f"uji beda F = {f(a_['beda_F'],3)} (Sig. {pv(a_['beda_p'])}), artinya pengaruh beli dan jual tidak berbeda nyata.")
lp = H["lag1"]["prediktif"]["koef"]["X1_l1"]
p(f"Daya prediksi: X1 hari kemarin terhadap return hari ini, koefisien {f(lp['b'],3)} (Sig. {pv(lp['p'])}), tidak signifikan.")
rows = [["Peristiwa MSCI", "Hari sesudah", "Interaksi X1 × D", "Sig.", "Interaksi X2 × D", "Sig."]]
for nm, r_ in H["interaksi_msci"].items():
    kf = r_["koef"]; rows.append([r_["tanggal"], f(r_["n_sesudah"], 0), f(kf["X1:D_msci"]["b"], 3), pv(kf["X1:D_msci"]["p"]),
                                  f(kf["X2:D_msci"]["b"], 3), pv(kf["X2:D_msci"]["p"])])
S.append(tabel(rows))

# ============ 9. GRANGER DAN VAR
sec("9. Uji Kausalitas Granger dan Vector Autoregression")
G = H["Granger"]
p(f"Granger bivariat Y–X1 (lag {G['lag']} dipilih AIC): X1 → Y F = {f(G['F_X1_ke_Y'],3)} (Sig. {pv(G['X1_ke_Y'])}); "
  f"Y → X1 F = {f(G['F_Y_ke_X1'],3)} (Sig. {pv(G['Y_ke_X1'])}).")
Vv = H["VAR"]
p(f"VAR tiga variabel (X1, X2, Y) dengan RM dan KURS eksogen, lag {Vv['lag']} (AIC), n = {f(Vv['n'],0)}.")
rows = [["Arah", "F", "Sig.", "Keputusan"]]
for key, lab in [("X1_ke_Y", "X1 → Y"), ("X2_ke_Y", "X2 → Y"), ("X1X2_ke_Y", "X1 dan X2 → Y"), ("Y_ke_X1", "Y → X1"), ("Y_ke_X2", "Y → X2")]:
    r_ = Vv["granger"][key]; rows.append([lab, f(r_["F"], 3), pv(r_["p"]), "Ada kausalitas Granger" if r_["p"] < 0.05 else "Tidak ada kausalitas Granger"])
S.append(tabel(rows))
p(f"Korelasi residual VAR: X1–Y = {f(Vv['korelasi_residual_X1_Y'],3)}, X2–Y = {f(Vv['korelasi_residual_X2_Y'],3)}. "
  "Hubungan X1 dan Y terjadi pada hari yang sama, bukan lewat nilai lampau.")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.1))
for a, key, lab in [(ax[0], "asing_dulu", "Urutan transaksi asing lebih dulu"), (ax[1], "return_dulu", "Urutan return lebih dulu")]:
    ir = Vv["irf"][key]; a.plot(range(6), ir["Y_X1"], marker="o", color=BLUE, label="respons Y terhadap X1")
    a.plot(range(6), ir["Y_X2"], marker="s", color=GRN, label="respons Y terhadap X2"); a.axhline(0, color=INK, lw=0.8)
    a.set_xlabel("Hari ke-"); a.set_title(lab, fontsize=9); a.set_ylim(-0.15, 0.95)
ax[0].legend(frameon=False, fontsize=8)
S.append(img(fig))
rows = [["Urutan", "Respons hari 0", "Respons kumulatif 10 hari", "Porsi FEVD Y oleh X1", "oleh X2", "oleh Y sendiri"]]
for key, lab in [("asing_dulu", "Asing lebih dulu (X1, X2, Y)"), ("return_dulu", "Return lebih dulu (Y, X1, X2)")]:
    ir = Vv["irf"][key]; fe = ir["fevd_Y"]
    rows.append([lab, f(ir["Y_X1"][0], 3), f(ir["Y_X1_kum10"], 3), f(fe["X1"] * 100, 1) + "%", f(fe["X2"] * 100, 1) + "%", f(fe["Y"] * 100, 1) + "%"])
S.append(tabel(rows))

# ============ 10. ALTERNATIF
sec("10. Metode Pembanding Galat Baku")
rows = [["Metode", "Koef. X1", "t X1", "Koef. X2", "t X2", "Sig. dua sisi X2", "F (X1, X2)"]]
items = [(A["0_newey_west"]), A["1_white_hc3"], A["2_fgls_ar5"], A["3_garch11_t"], A["4_block_bootstrap"]["7"], A["4_block_bootstrap"]["20"], A["5_huber_hac"]]
for r_ in items:
    k1, k2 = r_["koef"]["X1"], r_["koef"]["X2"]
    rows.append([r_["nama"], f(k1["b"], 3), f(k1["t"], 2), f(k2["b"], 3), f(k2["t"], 2), pv(k2["p2"]), f(r_["wald"]["F"], 2)])
S.append(tabel(rows, cls="kecil"))
p("Pada semua metode, X1 positif signifikan (H1 diterima), X2 tidak positif (H2 ditolak), dan X1–X2 bersama signifikan (H3 diterima).")

# ============ 11. PENCOCOKAN
sec("11. Pencocokan Perhitungan Manual dengan Hasil Analisis")
p("Angka di laporan ini dihitung ulang dengan rumus di atas, lalu dibandingkan dengan keluaran code/analisis.py (out/hasil.json) yang dipakai di naskah.")
rows = [["Besaran", "Hitung manual", "hasil.json", "Status"]]
for nm, a_, b_, ok in cek:
    rows.append([nm, f(a_, 6), f(b_, 6), "Cocok" if ok else "<b>BEDA</b>"])
S.append(tabel(rows, cls="kecil"))
semua = all(c[3] for c in cek)
p(f"<b>{sum(c[3] for c in cek)} dari {len(cek)} besaran cocok.</b>")

css = """
@page{size:A4;margin:18mm 16mm 18mm 16mm}
body{font-family:'DejaVu Serif',serif;font-size:10.2pt;color:#1f2328;line-height:1.45}
h1{font-size:17pt;margin:0 0 4pt} h2{font-size:13pt;margin:18pt 0 6pt;border-bottom:1.2px solid #2f6fb0;padding-bottom:3pt;break-after:avoid}
h3{font-size:10.8pt;margin:11pt 0 4pt;break-after:avoid}
p{margin:4pt 0 6pt;text-align:justify}
table{border-collapse:collapse;width:100%;margin:5pt 0 8pt;font-size:8.8pt;break-inside:avoid}
th,td{border:0.6px solid #b9c0c8;padding:3pt 5pt;text-align:center} th{background:#eef3f9} td:first-child{text-align:left}
table.kecil{font-size:7.9pt}
.rumus{font-family:'DejaVu Sans Mono',monospace;font-size:8.8pt;background:#f6f8fa;border-left:3px solid #2f6fb0;padding:5pt 8pt;margin:5pt 0 7pt}
img{display:block;margin:4pt auto 8pt;break-inside:avoid}
.sampul{height:240mm;display:flex;flex-direction:column;justify-content:center;text-align:center}
.sampul p{text-align:center}
"""
sampul = (f'<div class="sampul"><h1>Laporan Perhitungan Statistik</h1>'
          f'<p style="font-size:12pt">Pengaruh Beli Bersih Investor Asing dan Partisipasi Investor Asing<br>terhadap Return Saham PT Bank Central Asia Tbk (BBCA) Periode 2020–2026</p>'
          f'<p style="margin-top:30pt">Frangky Pratama Sinurat · 250201021176<br>S1 PJJ Manajemen, Universitas Siber Asia</p>'
          f'<p style="margin-top:30pt;font-size:9.5pt;color:#57606a">Seluruh angka dihasilkan oleh code/laporan_hitungan.py dari data di paket replikasi.<br>'
          f'Data: {d.date.min():%d-%m-%Y} sampai {d.date.max():%d-%m-%Y}, n = {f(n,0)} hari bursa.</p></div>'
          '<div style="break-after:page"></div>')
doc = f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{sampul}{''.join(S)}</body></html>"
out_html = P / "out" / "laporan_hitungan.html"; out_html.write_text(doc, encoding="utf-8")
out_pdf = P / "final" / "Laporan_Perhitungan_BBCA.pdf"; out_pdf.parent.mkdir(exist_ok=True)
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    br = pw.chromium.launch(); pg = br.new_page(); pg.goto(out_html.resolve().as_uri())
    pg.pdf(path=str(out_pdf), format="A4", print_background=True, display_header_footer=True,
           header_template="<span></span>",
           footer_template='<div style="font-size:8px;width:100%;text-align:center;color:#57606a"><span class="pageNumber"></span></div>',
           margin=dict(top="18mm", bottom="18mm", left="16mm", right="16mm"))
    br.close()
out_html.unlink()
print(f"{out_pdf}  |  pencocokan: {sum(c[3] for c in cek)}/{len(cek)} cocok")
for c in cek:
    if not c[3]:
        print("BEDA:", c)
