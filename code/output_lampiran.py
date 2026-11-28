# Output mentah statsmodels untuk Lampiran "Output Pengolahan Data".
# Pemanggilan fungsi sama dengan code/analisis.py, sehingga angka di sini sama dengan angka di Bab IV.
#     python3 code/output_lampiran.py .        -> out/output_statistik.txt
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.stattools import jarque_bera, durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, acorr_breusch_godfrey
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from scipy import stats

P = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
d = pd.read_csv(P / "out" / "data_analisis.csv", parse_dates=["date"])   # data hasil code/susun_data.py
buf = io.StringIO()
def judul(t):                                    # pemisah antarbagian output
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, file=buf)

# 1. Uji stasioneritas Augmented Dickey-Fuller (konstanta, lag dipilih AIC)
judul("1. UJI STASIONERITAS AUGMENTED DICKEY-FULLER (H0: data tidak stasioner)")
print(f"{'Variabel':<8}{'Statistik ADF':>15}{'p-value':>12}{'Lag':>6}{'n':>7}{'Kritis 1%':>11}{'Kritis 5%':>11}", file=buf)
for v in ["Y", "X1", "X2", "RM", "KURS"]:
    a = adfuller(d[v], autolag="AIC")
    print(f"{v:<8}{a[0]:>15.4f}{a[1]:>12.3e}{a[2]:>6}{a[3]:>7}{a[4]['1%']:>11.4f}{a[4]['5%']:>11.4f}", file=buf)
print("\nData level asal (log harga BBCA disesuaikan stock split, log IHSG, log JISDOR):", file=buf)
lv = pd.DataFrame(dict(lbbca=np.log(d.close.iloc[0]) + np.cumsum(d.Y / 100), lihsg=np.log(d.ihsg), lkurs=np.log(d.jisdor)))
for v in lv:
    for nama, z in [(v, lv[v]), ("d." + v, lv[v].diff().dropna())]:
        a = adfuller(z, autolag="AIC")
        print(f"{nama:<8}{a[0]:>15.4f}{a[1]:>12.3e}{a[2]:>6}{a[3]:>7}{a[4]['1%']:>11.4f}{a[4]['5%']:>11.4f}", file=buf)

# 1b. Uji kointegrasi Johansen
judul("1b. UJI KOINTEGRASI JOHANSEN (konstanta)")
def cetak_johansen(j, label):
    print(label, file=buf)
    print(f"{'H0':<10}{'Trace':>10}{'Kritis 5%':>11}{'Max-eigen':>11}{'Kritis 5%':>11}", file=buf)
    for r in range(len(j.lr1)):
        print(f"{'r <= ' + str(r):<10}{j.lr1[r]:>10.2f}{j.cvt[r, 1]:>11.4f}{j.lr2[r]:>11.2f}{j.cvm[r, 1]:>11.4f}", file=buf)
cetak_johansen(coint_johansen(lv, 0, 3), "Data level lbbca, lihsg, lkurs (3 lag selisih):")
cetak_johansen(coint_johansen(d[["Y", "X1", "X2", "RM", "KURS"]], 0, 5), "\nVariabel model Y, X1, X2, RM, KURS (5 lag selisih):")

# 2. Regresi OLS dengan galat baku biasa (dipakai untuk uji asumsi klasik)
f = "Y ~ X1 + X2 + RM + KURS"
ols = smf.ols(f, data=d).fit()
judul("2. REGRESI OLS, GALAT BAKU BIASA")
print(ols.summary(), file=buf)
ar = adfuller(ols.resid, autolag="AIC")
print(f"\nADF residual OLS: statistik = {ar[0]:.4f}   p = {ar[1]:.3e}", file=buf)

# 3. Uji asumsi klasik pada residual OLS
X = sm.add_constant(d[["X1", "X2", "RM", "KURS"]])
judul("3. UJI ASUMSI KLASIK")
jb = jarque_bera(ols.resid)
z = (ols.resid - ols.resid.mean()) / ols.resid.std()
ks = stats.kstest(z, "norm")
print(f"Normalitas   Jarque-Bera        stat = {jb[0]:.4f}   p = {jb[1]:.3e}", file=buf)
print(f"             skewness = {jb[2]:.4f}   kurtosis = {jb[3]:.4f}", file=buf)
print(f"             Kolmogorov-Smirnov stat = {ks.statistic:.4f}   p = {ks.pvalue:.3e}", file=buf)
print("Multikolinearitas (VIF):", file=buf)
for i, c in enumerate(X.columns):
    if c != "const":
        print(f"             {c:<6} VIF = {variance_inflation_factor(X.values, i):.4f}", file=buf)
bp = het_breuschpagan(ols.resid, X, robust=True); wh = het_white(ols.resid, X)
print(f"Heteroskedastisitas  Breusch-Pagan (Koenker) LM = {bp[0]:.4f}  p = {bp[1]:.3e}", file=buf)
print(f"                     White                   LM = {wh[0]:.4f}  p = {wh[1]:.3e}", file=buf)
bg = acorr_breusch_godfrey(ols, nlags=5)
print(f"Autokorelasi Durbin-Watson = {durbin_watson(ols.resid):.4f}", file=buf)
print(f"             Breusch-Godfrey (5 lag) LM = {bg[0]:.4f}  p = {bg[1]:.3e}", file=buf)

# 4. Regresi utama: OLS dengan galat baku Newey-West (HAC), lag = floor(4 (n/100)^(2/9))
L = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
hac = smf.ols(f, data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
judul(f"4. REGRESI UTAMA: OLS DENGAN GALAT BAKU NEWEY-WEST (lag {L})")
print(hac.summary(), file=buf)
w = hac.wald_test("X1 = 0, X2 = 0", scalar=True, use_f=True)
print("\nUji Wald H3 (X1 = X2 = 0), kovarians Newey-West:", file=buf)
print(f"   F = {float(w.statistic):.4f}   df = ({int(w.df_num)}, {int(w.df_denom)})   p = {float(w.pvalue):.3e}", file=buf)
df_ = hac.df_resid
print(f"\nUji t satu sisi kanan (Ha: beta > 0), df = {df_:.0f}, t kritis 5% = {stats.t.ppf(0.95, df_):.4f}", file=buf)
for k in ["X1", "X2"]:
    print(f"   {k}: t = {hac.tvalues[k]:.4f}   p satu sisi = {stats.t.sf(hac.tvalues[k], df_):.4e}", file=buf)

# 5. Uji kausalitas Granger bivariat Y-X1 dan VAR tiga variabel dengan RM, KURS eksogen
judul("5. UJI KAUSALITAS GRANGER DAN VECTOR AUTOREGRESSION")
v = VAR(d[["Y", "X1"]]); sel = v.select_order(10); lag = max(1, int(sel.aic)); fv = v.fit(lag)
print(f"Granger bivariat Y-X1, lag = {lag} (AIC). H0: variabel kiri tidak menyebabkan variabel kanan.", file=buf)
def granger(t, sebab, akibat):                   # ringkas hasil test_causality agar muat satu baris
    print(f"   {sebab:>5} -> {akibat:<3} F = {t.test_statistic:.4f}   F kritis 5% = {t.crit_value:.3f}   "
          f"p = {t.pvalue:.4f}   df = {t.df}", file=buf)
granger(fv.test_causality("Y", ["X1"], kind="f"), "X1", "Y")
granger(fv.test_causality("X1", ["Y"], kind="f"), "Y", "X1")
en, ex = d[["X1", "X2", "Y"]].reset_index(drop=True), d[["RM", "KURS"]].reset_index(drop=True)
sel3 = VAR(en, exog=ex).select_order(10)
print("\nPemilihan lag VAR (X1, X2, Y; eksogen RM, KURS):", file=buf)
print(sel3.summary(), file=buf)
r = VAR(en, exog=ex).fit(int(sel3.aic))
print(f"\nUji kausalitas Granger dalam VAR, lag = {int(sel3.aic)} (AIC):", file=buf)
for c, e in [(["X1"], "Y"), (["X2"], "Y"), (["X1", "X2"], "Y"), (["Y"], "X1"), (["Y"], "X2")]:
    granger(r.test_causality(e, c, kind="f"), "+".join(c), e)
print("\nKorelasi residual VAR:", file=buf)
print(pd.DataFrame(r.resid_corr, index=en.columns, columns=en.columns).round(4).to_string(), file=buf)

import textwrap                                   # baris yang terlalu lebar untuk halaman dipotong rapi
teks = "\n".join(textwrap.fill(b, 86, subsequent_indent="    ") if len(b) > 86 else b for b in buf.getvalue().splitlines())
(P / "out" / "output_statistik.txt").write_text(teks + "\n")
print(f"out/output_statistik.txt: {len(teks.splitlines())} baris")
