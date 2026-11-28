"""Analisis utama: pengaruh beli bersih asing (X1) dan partisipasi asing (X2) terhadap return BBCA (Y), 2020-2026.
Pemakaian: python3 -I analisis.py <dir_proyek>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from scipy import stats

P = Path(sys.argv[1]); O = P / "out"; O.mkdir(exist_ok=True)
d = pd.read_csv(P / "data/bbca_harian.csv", parse_dates=["date"])
d = d[d.date.dt.dayofweek < 5].copy()                      # buang rekaman hari Sabtu 22-05-2021 (anomali)
d["Y"] = 100 * np.log(d.close / d.previous)                 # return harian (%), previous BEI sudah disesuaikan stock split
d["X1"] = (d.fb - d.fs) / (d.fb + d.fs)                      # rasio beli bersih asing
d["X2"] = (d.fb + d.fs) / (2 * d.vol)                        # partisipasi asing
d["RM"] = 100 * np.log(d.ihsg / d.ihsg.shift(1))             # return IHSG (%)
d["KURS"] = 100 * np.log(d.jisdor / d.jisdor.shift(1))       # perubahan JISDOR (%)
d["nilai"] = d.vol * d.close
d["net_rp"] = (d.fb - d.fs) * d.close
d["X1_l1"] = d.X1.shift(1)
d = d.dropna(subset=["Y", "X1", "X2", "RM", "KURS"]).reset_index(drop=True)
d.to_csv(O / "data_analisis.csv", index=False)
res = {"n": int(len(d)), "mulai": str(d.date.min().date()), "selesai": str(d.date.max().date())}

# ---------------- deskriptif
desc = d[["Y", "X1", "X2", "RM", "KURS"]].describe().T
desc["skew"] = d[["Y", "X1", "X2", "RM", "KURS"]].skew(); desc["kurt"] = d[["Y", "X1", "X2", "RM", "KURS"]].kurt()
desc.to_csv(O / "deskriptif.csv")
yr = d.groupby(d.date.dt.year).agg(hari=("Y", "size"), close_akhir=("close", "last"), ret_tahun=("Y", "sum"),
                                   X1_rata=("X1", "mean"), X2_rata=("X2", "mean"),
                                   net_asing_triliun=("net_rp", lambda s: s.sum() / 1e12),
                                   nilai_rata_miliar=("nilai", lambda s: s.mean() / 1e9))
yr["ret_tahun"] = np.exp(yr.ret_tahun / 100) - 1
yr.to_csv(O / "tahunan.csv")

# ---------------- ADF
res["ADF"] = {v: dict(stat=float(adfuller(d[v], autolag="AIC")[0]), p=float(adfuller(d[v], autolag="AIC")[1])) for v in ["Y", "X1", "X2", "RM", "KURS"]}
# data level asal: log harga BBCA (disesuaikan stock split lewat kumulatif return), log IHSG, log JISDOR
lv = pd.DataFrame(dict(lbbca=np.log(d.close.iloc[0]) + np.cumsum(d.Y / 100), lihsg=np.log(d.ihsg), lkurs=np.log(d.jisdor)))
res["ADF_level"] = {}
for v in lv:
    a, b = adfuller(lv[v], autolag="AIC"), adfuller(lv[v].diff().dropna(), autolag="AIC")
    res["ADF_level"][v] = dict(stat=float(a[0]), p=float(a[1]), kritis5=float(a[4]["5%"]), stat_d=float(b[0]), p_d=float(b[1]))
# kointegrasi Johansen pada data level (konstanta, 3 lag selisih) dan pada variabel model (5 lag, sama dengan VAR)
jl = coint_johansen(lv, 0, 3)
res["johansen_level"] = dict(trace=jl.lr1.tolist(), trace_kritis5=jl.cvt[:, 1].tolist(), maxeig=jl.lr2.tolist(), maxeig_kritis5=jl.cvm[:, 1].tolist())
jm = coint_johansen(d[["Y", "X1", "X2", "RM", "KURS"]], 0, 5)
res["johansen_model"] = dict(trace=jm.lr1.tolist(), trace_kritis5=jm.cvt[:, 1].tolist())

# ---------------- regresi OLS
f = "Y ~ X1 + X2 + RM + KURS"
ols = smf.ols(f, data=d).fit()
L = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
hac = smf.ols(f, data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
X = sm.add_constant(d[["X1", "X2", "RM", "KURS"]])
res["asumsi"] = dict(
    JB=dict(stat=float(jarque_bera(ols.resid)[0]), p=float(jarque_bera(ols.resid)[1]), skew=float(jarque_bera(ols.resid)[2]), kurt=float(jarque_bera(ols.resid)[3])),
    KS=dict(stat=float(stats.kstest((ols.resid - ols.resid.mean()) / ols.resid.std(), "norm")[0]), p=float(stats.kstest((ols.resid - ols.resid.mean()) / ols.resid.std(), "norm")[1])),
    VIF={c: float(variance_inflation_factor(X.values, i)) for i, c in enumerate(X.columns) if c != "const"},
    BP=dict(stat=float(het_breuschpagan(ols.resid, X, robust=True)[0]), p=float(het_breuschpagan(ols.resid, X, robust=True)[1])),
    White=dict(stat=float(het_white(ols.resid, X)[0]), p=float(het_white(ols.resid, X)[1])),
    DW=float(durbin_watson(ols.resid)),
    BG=dict(stat=float(acorr_breusch_godfrey(ols, nlags=5)[0]), p=float(acorr_breusch_godfrey(ols, nlags=5)[1])))
def tab(m):
    return {k: dict(b=float(m.params[k]), se=float(m.bse[k]), t=float(m.tvalues[k]), p=float(m.pvalues[k])) for k in m.params.index}
res["OLS"] = dict(koef=tab(ols), r2=float(ols.rsquared), adj_r2=float(ols.rsquared_adj), F=float(ols.fvalue), F_p=float(ols.f_pvalue))
ar = adfuller(ols.resid, autolag="AIC")
res["ADF_resid"] = dict(stat=float(ar[0]), p=float(ar[1]))
wald = hac.wald_test("X1 = 0, X2 = 0", scalar=True, use_f=True)
res["HAC"] = dict(lag=L, koef=tab(hac), F_all=float(hac.fvalue), F_all_p=float(hac.f_pvalue),
                  F_X1X2=float(wald.statistic), F_X1X2_p=float(wald.pvalue))
# standardized coefficients
z = d[["Y", "X1", "X2", "RM", "KURS"]].apply(lambda s: (s - s.mean()) / s.std())
res["beta_std"] = {k: float(v) for k, v in smf.ols(f, data=z).fit().params.items() if k != "Intercept"}
# kontribusi R2 parsial
r2_tanpa = smf.ols("Y ~ RM + KURS", data=d).fit().rsquared
res["R2_tambahan_X1X2"] = float(ols.rsquared - r2_tanpa)

# ---------------- analisis tambahan
# (a) daya prediksi: X1 hari sebelumnya
dl = d.dropna(subset=["X1_l1"])
res["lag1"] = {}
for nm, ff in [("prediktif", "Y ~ X1_l1"), ("kontrol", "Y ~ X1_l1 + X2 + RM + KURS"), ("dengan_X1", "Y ~ X1 + X1_l1 + X2 + RM + KURS")]:
    m1 = smf.ols(ff, data=dl).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
    res["lag1"][nm] = dict(n=int(len(dl)), koef=tab(m1), r2=float(m1.rsquared))
res["autokorelasi_X1"] = float(d.X1.autocorr())
# (b) Granger X1 <-> Y (VAR)
v = VAR(d[["Y", "X1"]]); sel = v.select_order(10); lag = max(1, int(sel.aic)); fv = v.fit(lag)
res["Granger"] = dict(lag=lag, bic=int(sel.bic), X1_ke_Y=float(fv.test_causality("Y", ["X1"], kind="f").pvalue),
                      Y_ke_X1=float(fv.test_causality("X1", ["Y"], kind="f").pvalue),
                      F_X1_ke_Y=float(fv.test_causality("Y", ["X1"], kind="f").test_statistic),
                      F_Y_ke_X1=float(fv.test_causality("X1", ["Y"], kind="f").test_statistic))
# (c) subperiode
per = {"Jan 2020 – 24 Jun 2022 (domisili tampil)": (None, "2022-06-27"),
       "27 Jun 2022 – 22 Agu 2025 (domisili ditutup)": ("2022-06-27", "2025-08-25"),
       "25 Agu 2025 – 9 Nov 2026 (domisili dibuka sesi I)": ("2025-08-25", None)}
res["subperiode"] = {}
for nm, (a, b) in per.items():
    s = d.copy()
    if a: s = s[s.date >= a]
    if b: s = s[s.date < b]
    m = smf.ols(f, data=s).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
    res["subperiode"][nm] = dict(n=int(len(s)), X1=float(m.params.X1), X1_p=float(m.pvalues.X1), X2=float(m.params.X2), X2_p=float(m.pvalues.X2), r2=float(m.rsquared))
# (d) per tahun
res["tahunan_koef"] = {}
for y, s in d.groupby(d.date.dt.year):
    m = smf.ols(f, data=s).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
    res["tahunan_koef"][int(y)] = dict(n=int(len(s)), X1=float(m.params.X1), X1_p=float(m.pvalues.X1), X2=float(m.params.X2), X2_p=float(m.pvalues.X2), r2=float(m.rsquared))
# (e) tanpa hari ekstrem (|Y| > 5%)
s = d[d.Y.abs() <= 5]
m = smf.ols(f, data=s).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
res["tanpa_ekstrem"] = dict(n=int(len(s)), X1=float(m.params.X1), X1_p=float(m.pvalues.X1), X2=float(m.params.X2), X2_p=float(m.pvalues.X2), r2=float(m.rsquared))
# (f) mingguan
w = d.set_index("date").groupby(pd.Grouper(freq="W-FRI")).agg(Y=("Y", "sum"), fb=("fb", "sum"), fs=("fs", "sum"), vol=("vol", "sum"), RM=("RM", "sum"), KURS=("KURS", "sum")).dropna()
w = w[w.vol > 0]; w["X1"] = (w.fb - w.fs) / (w.fb + w.fs); w["X2"] = (w.fb + w.fs) / (2 * w.vol)
m = smf.ols(f, data=w).fit(cov_type="HAC", cov_kwds=dict(maxlags=4), use_t=True)
res["mingguan"] = dict(n=int(len(w)), koef=tab(m), r2=float(m.rsquared))
# (g) asimetri beli bersih vs jual bersih
d["X1_pos"] = d.X1.clip(lower=0); d["X1_neg"] = d.X1.clip(upper=0)
m = smf.ols("Y ~ X1_pos + X1_neg + X2 + RM + KURS", data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
wt = m.wald_test("X1_pos = X1_neg", scalar=True, use_f=True)
res["asimetri"] = dict(koef=tab(m), r2=float(m.rsquared), beda_F=float(wt.statistic), beda_p=float(wt.pvalue),
                       hari_beli=int((d.X1 > 0).sum()), hari_jual=int((d.X1 < 0).sum()))
# (h) model parsial: hanya X1 atau hanya X2 (dengan kontrol)
res["parsial"] = {}
for nm, ff in [("hanya_X1", "Y ~ X1 + RM + KURS"), ("hanya_X2", "Y ~ X2 + RM + KURS"), ("tanpa_kontrol", "Y ~ X1 + X2")]:
    m = smf.ols(ff, data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
    res["parsial"][nm] = dict(koef=tab(m), r2=float(m.rsquared))
# (i) interaksi rezim informasi kode domisili (pembanding: Jan 2020 - 24 Jun 2022)
d["D_tutup"] = ((d.date >= "2022-06-27") & (d.date < "2025-08-25")).astype(int)
d["D_buka"] = (d.date >= "2025-08-25").astype(int)
m = smf.ols("Y ~ X1 + X1:D_tutup + X1:D_buka + X2 + X2:D_tutup + X2:D_buka + D_tutup + D_buka + RM + KURS", data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
res["interaksi_rezim"] = dict(koef=tab(m), r2=float(m.rsquared))
# (j) sejak JISDOR dihitung sepanjang hari (5 Apr 2021)
s = d[d.date >= "2021-04-05"]
m = smf.ols(f, data=s).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
res["sejak_apr2021"] = dict(n=int(len(s)), koef=tab(m), r2=float(m.rsquared))
# (l) partisipasi asing terhadap besaran return (|Y|), dikendalikan |X1|, |RM|, |KURS|
d["aY"], d["aX1"], d["aRM"], d["aK"] = d.Y.abs(), d.X1.abs(), d.RM.abs(), d.KURS.abs()
m = smf.ols("aY ~ X2 + aX1 + aRM + aK", data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
res["x2_besaran"] = dict(koef=tab(m), r2=float(m.rsquared))
q = pd.qcut(d.X1, 5, labels=False)
res["kuintil_X1"] = d.groupby(q).agg(n=("Y", "size"), x1min=("X1", "min"), x1max=("X1", "max"), Y=("Y", "mean"), Ymed=("Y", "median"),
                                     naik=("Y", lambda s: float((s > 0).mean())), RM=("RM", "mean")).reset_index(drop=True).to_dict("records")
q = pd.qcut(d.X2, 5, labels=False)
res["kuintil_X2"] = d.groupby(q).agg(n=("Y", "size"), x2min=("X2", "min"), x2max=("X2", "max"), Y=("Y", "mean"), absY=("aY", "mean"),
                                     naik=("Y", lambda s: float((s > 0).mean())), RM=("RM", "mean")).reset_index(drop=True).to_dict("records")
# (k) korelasi antarvariabel
res["korelasi"] = d[["Y", "X1", "X2", "RM", "KURS"]].corr().round(4).to_dict()

# Sebelum dan sesudah peristiwa MSCI: pembekuan akhir Januari 2026 (mulai 28 Jan 2026) dan usulan standalone market (16 Okt 2026)
res["interaksi_msci"] = {}
for nm, tg in [("jan2026", "2026-01-28"), ("okt2026", "2026-10-16")]:
    d["D_msci"] = (d.date >= tg).astype(int)
    m = smf.ols("Y ~ X1 + X1:D_msci + X2 + X2:D_msci + D_msci + RM + KURS", data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
    res["interaksi_msci"][nm] = dict(tanggal=tg, n_sesudah=int(d.D_msci.sum()), koef=tab(m), r2=float(m.rsquared))

# Uji satu sisi sesuai arah hipotesis (H1 dan H2 berarah positif): Ha: beta > 0
from scipy import stats as _st
_df = float(hac.df_resid)
res["satu_sisi"] = dict(df=_df, t_kritis=float(_st.t.ppf(0.95, _df)),
                        **{k: float(_st.t.sf(hac.tvalues[k], _df)) for k in ["X1", "X2"]})

# VAR tiga variabel (X1, X2, Y) dengan RM dan KURS sebagai variabel eksogen: Granger, IRF ortogonal, FEVD
from statsmodels.tsa.api import VAR as _VAR
_en, _ex = d[["X1", "X2", "Y"]].reset_index(drop=True), d[["RM", "KURS"]].reset_index(drop=True)
_sel = _VAR(_en, exog=_ex).select_order(10)
_p = int(_sel.aic)
_r = _VAR(_en, exog=_ex).fit(_p)
_g = {}
for _c, _e, _nm in [(["X1"], "Y", "X1_ke_Y"), (["X2"], "Y", "X2_ke_Y"), (["X1", "X2"], "Y", "X1X2_ke_Y"),
                    (["Y"], "X1", "Y_ke_X1"), (["Y"], "X2", "Y_ke_X2")]:
    _t = _r.test_causality(_e, _c, kind="f")
    _g[_nm] = dict(F=float(_t.test_statistic), p=float(_t.pvalue))
_irf = {}
for _nm, _ord in [("asing_dulu", ["X1", "X2", "Y"]), ("return_dulu", ["Y", "X1", "X2"])]:
    _rr = _VAR(d[_ord].reset_index(drop=True), exog=_ex).fit(_p)
    _ir = _rr.irf(10); _j, _k, _l = _ord.index("Y"), _ord.index("X1"), _ord.index("X2")
    _fe = _rr.fevd(10).decomp[_j][9]
    _irf[_nm] = dict(urutan=_ord, Y_X1=[float(v) for v in _ir.orth_irfs[:6, _j, _k]],
                     Y_X1_kum10=float(_ir.orth_cum_effects[10, _j, _k]),
                     Y_X2=[float(v) for v in _ir.orth_irfs[:6, _j, _l]],
                     fevd_Y={v: float(_fe[i]) for i, v in enumerate(_ord)})
res["VAR"] = dict(lag=_p, lag_bic=int(_sel.bic), n=int(_r.nobs), granger=_g, irf=_irf,
                  korelasi_residual_X1_Y=float(_r.resid_corr[0, 2]), korelasi_residual_X2_Y=float(_r.resid_corr[1, 2]))
# IHSG tanpa BBCA: IHSG memuat return BBCA (bobot 9,53% sebelum batas bobot 9% BEI, Juli 2026), sehingga return pasar
# dikeluarkan bagian BBCA-nya: r_ex = (r_IHSG - w r_BBCA) / (1 - w), dengan return sederhana; bobot w dianggap tetap
_ex = {}
for _w in (0.0953, 0.05, 0.12):
    _rb = np.exp(d.Y / 100) - 1; _rm = np.exp(d.RM / 100) - 1
    _dx = d.assign(RMx=100 * np.log1p((_rm - _w * _rb) / (1 - _w)))
    _m = smf.ols("Y ~ X1 + X2 + RMx + KURS", data=_dx).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
    _k = smf.ols("Y ~ RMx + KURS", data=_dx).fit()
    _ex[f"{_w:.4f}"] = dict(bobot=_w, koef=tab(_m), r2=float(_m.rsquared), r2_kontrol=float(_k.rsquared),
                            korelasi_RM_RMx=float(np.corrcoef(d.RM, _dx.RMx)[0, 1]))
res["ihsg_ex_bbca"] = _ex
json.dump(res, open(O / "hasil.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: res[k] for k in ["n", "OLS", "HAC", "asumsi", "beta_std", "R2_tambahan_X1X2"]}, indent=1, ensure_ascii=False))
print(json.dumps({k: res[k] for k in ["asimetri", "parsial", "interaksi_rezim", "sejak_apr2021", "interaksi_msci", "satu_sisi"]}, indent=1, ensure_ascii=False))
print(json.dumps({k: res[k] for k in ["lag1", "Granger", "subperiode", "tahunan_koef", "tanpa_ekstrem", "mingguan"]}, indent=1, ensure_ascii=False))
print(desc.round(4).to_string()); print(yr.round(4).to_string())
