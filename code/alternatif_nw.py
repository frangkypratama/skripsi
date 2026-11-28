"""Pembanding galat baku Newey-West: lima metode lain untuk model Y ~ X1 + X2 + RM + KURS.
    python3 -I code/alternatif_nw.py .        -> out/alternatif_nw.json
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox, het_arch
from scipy import stats
from arch import arch_model
from arch.bootstrap import MovingBlockBootstrap

P = Path(sys.argv[1]); O = P / "out"
d = pd.read_csv(O / "data_analisis.csv", parse_dates=["date"])
f = "Y ~ X1 + X2 + RM + KURS"
y = d["Y"].values
X = sm.add_constant(d[["X1", "X2", "RM", "KURS"]])
n, k = X.shape
VAR = ["X1", "X2", "RM", "KURS"]
hasil = {}


def ringkas(b, se, df=None, nama="", catatan=""):
    out = {}
    for v in ["const"] + VAR:
        t = b[v] / se[v]
        dist = stats.t(df) if df else stats.norm()
        out[v] = dict(b=float(b[v]), se=float(se[v]), t=float(t),
                      p2=float(2 * dist.sf(abs(t))), p1_pos=float(dist.sf(t)))   # p1_pos: Ha beta > 0
    return dict(koef=out, nama=nama, catatan=catatan)


def wald_x1x2(b, V, df=None):
    R = np.zeros((2, len(b))); idx = list(b.index)
    R[0, idx.index("X1")] = 1; R[1, idx.index("X2")] = 1
    rb = R @ b.values
    W = float(rb @ np.linalg.inv(R @ V @ R.T) @ rb)
    F = W / 2
    p = float(stats.f.sf(F, 2, df)) if df else float(stats.chi2.sf(W, 2))
    return dict(F=F, p=p)


# 0) Pembanding: OLS + Newey-West (lag 7), sama dengan naskah
L = int(np.floor(4 * (n / 100) ** (2 / 9)))
nw = smf.ols(f, data=d).fit(cov_type="HAC", cov_kwds=dict(maxlags=L), use_t=True)
b_ols = nw.params.rename({"Intercept": "const"})
hasil["0_newey_west"] = ringkas(b_ols, nw.bse.rename({"Intercept": "const"}), nw.df_resid, "OLS + galat baku Newey-West (lag 7)")
hasil["0_newey_west"]["wald"] = wald_x1x2(b_ols, nw.cov_params().values, nw.df_resid)

# 1) OLS + galat baku White HC3 (hanya tahan heteroskedastisitas)
hc = smf.ols(f, data=d).fit(cov_type="HC3", use_t=True)
b = hc.params.rename({"Intercept": "const"})
hasil["1_white_hc3"] = ringkas(b, hc.bse.rename({"Intercept": "const"}), hc.df_resid, "OLS + galat baku White HC3",
                               "Tahan heteroskedastisitas, tidak tahan autokorelasi.")
hasil["1_white_hc3"]["wald"] = wald_x1x2(b, hc.cov_params().values, hc.df_resid)

# 2) FGLS dengan galat AR(p) (Cochrane-Orcutt iteratif / GLSAR), p dipilih dari uji Breusch-Godfrey lag 5
gl = sm.GLSAR(y, X, rho=5).iterative_fit(maxiter=50)
# galat baku HC3 dihitung pada persamaan yang sudah ditransformasi (whitened), agar juga tahan heteroskedastisitas
wy, wX = gl.model.wendog, gl.model.wexog
glh = sm.OLS(wy, wX).fit(cov_type="HC3", use_t=True)
b = pd.Series(glh.params, index=X.columns); se = pd.Series(glh.bse, index=X.columns)
res_tr = gl.wresid
lb = acorr_ljungbox(res_tr, lags=[5, 10], return_df=True)
hasil["2_fgls_ar5"] = ringkas(b, se, gl.df_resid, "FGLS dengan galat AR(5) (Cochrane-Orcutt iteratif, GLSAR) + galat baku HC3",
                              "Memodelkan autokorelasi galat secara eksplisit; koefisien ikut berubah.")
hasil["2_fgls_ar5"]["rho"] = [float(r) for r in gl.model.rho]
hasil["2_fgls_ar5"]["ljungbox_resid_tertransformasi"] = {str(i): float(v) for i, v in zip(lb.index, lb.lb_pvalue)}
hasil["2_fgls_ar5"]["wald"] = wald_x1x2(b, glh.cov_params(), glh.df_resid)
hasil["2_fgls_ar5"]["se_klasik"] = {v: float(x) for v, x in zip(X.columns, gl.bse)}

# 3) Regresi dengan galat GARCH(1,1) berdistribusi t (volatilitas berkelompok dan ekor tebal)
am = arch_model(d["Y"], x=d[VAR], mean="LS", vol="GARCH", p=1, q=1, dist="t", rescale=False)
ga = am.fit(disp="off", cov_type="robust")
nm = {"Const": "const"}
b = ga.params.rename(nm)[["const"] + VAR]; se = ga.std_err.rename(nm)[["const"] + VAR]
hasil["3_garch11_t"] = ringkas(b, se, None, "Regresi dengan galat GARCH(1,1), distribusi t (kovarians robust Bollerslev-Wooldridge)",
                               "Memodelkan varians galat yang berubah dari waktu ke waktu; inferensi asimtotik (normal).")
hasil["3_garch11_t"]["param_volatilitas"] = {k: float(v) for k, v in ga.params.items() if k in ("omega", "alpha[1]", "beta[1]", "nu")}
hasil["3_garch11_t"]["loglik"] = float(ga.loglikelihood)
std_res = ga.std_resid.dropna()
hasil["3_garch11_t"]["arch_lm_resid_standar_p"] = float(het_arch(std_res, nlags=5)[1])
hasil["3_garch11_t"]["arch_lm_resid_ols_p"] = float(het_arch(nw.resid, nlags=5)[1])
idx = ["const"] + VAR
Vg = ga.param_cov.rename(index=nm, columns=nm).loc[idx, idx].values
hasil["3_garch11_t"]["wald"] = wald_x1x2(b, Vg, None)

# 4) Moving block bootstrap (blok 7 dan 20 hari, 2.000 ulangan)
def ols_beta(yy, XX):
    return np.linalg.lstsq(XX, yy, rcond=None)[0]

Xa = X.values
hasil["4_block_bootstrap"] = {}
for blok in (7, 20):
    bs = MovingBlockBootstrap(blok, y, Xa, seed=20261113)
    draws = np.array([ols_beta(yy, XX) for (yy, XX), _ in bs.bootstrap(2000)])
    b = pd.Series(ols_beta(y, Xa), index=X.columns)
    se = pd.Series(draws.std(axis=0, ddof=1), index=X.columns)
    r = ringkas(b, se, None, f"OLS + galat baku moving block bootstrap (blok {blok} hari, 2.000 ulangan)",
                "Tidak mengandalkan rumus; struktur heteroskedastisitas dan autokorelasi dipertahankan di dalam blok.")
    for j, v in enumerate(X.columns):
        r["koef"][v]["ci95"] = [float(np.percentile(draws[:, j], 2.5)), float(np.percentile(draws[:, j], 97.5))]
    Vb = np.cov(draws.T)
    r["wald"] = wald_x1x2(b, Vb, None)
    hasil["4_block_bootstrap"][str(blok)] = r

# 5) Regresi robust Huber (M-estimator) untuk ekor tebal, dengan galat baku Newey-West pada skor
rl = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
b = pd.Series(rl.params, index=X.columns)
# galat baku sandwich HAC untuk M-estimator: psi(e/s) * x, kernel Bartlett lag L
s = rl.scale; e = (y - Xa @ b.values) / s
psi = sm.robust.norms.HuberT().psi(e); dpsi = sm.robust.norms.HuberT().psi_deriv(e)
A = (Xa * dpsi[:, None]).T @ Xa / n
g = Xa * psi[:, None]
S = g.T @ g / n
for lag in range(1, L + 1):
    w = 1 - lag / (L + 1)
    G = g[lag:].T @ g[:-lag] / n
    S += w * (G + G.T)
Ai = np.linalg.inv(A)
Vr = s ** 2 * Ai @ S @ Ai / n
se = pd.Series(np.sqrt(np.diag(Vr)), index=X.columns)
hasil["5_huber_hac"] = ringkas(b, se, n - k, "Regresi robust Huber (M-estimator) + galat baku sandwich Newey-West (lag 7)",
                               "Mengurangi bobot hari-hari ekstrem (ekor tebal); galat baku tetap tahan heteroskedastisitas dan autokorelasi.")
hasil["5_huber_hac"]["porsi_hari_dibobot_turun"] = float(np.mean(rl.weights < 1))
hasil["5_huber_hac"]["wald"] = wald_x1x2(b, Vr, n - k)

hasil["info"] = dict(n=n, lag_nw=L, df=float(nw.df_resid), t_kritis_1sisi=float(stats.t.ppf(0.95, nw.df_resid)))
json.dump(hasil, open(O / "alternatif_nw.json", "w"), indent=1)

# ringkasan cepat
def baris(nm, r):
    k1, k2 = r["koef"]["X1"], r["koef"]["X2"]
    print(f"{nm:<26} X1 b={k1['b']:.3f} se={k1['se']:.3f} t={k1['t']:.2f} p1={k1['p1_pos']:.2g} | "
          f"X2 b={k2['b']:.3f} se={k2['se']:.3f} t={k2['t']:.2f} p2={k2['p2']:.4f} p1={k2['p1_pos']:.4f} | W={r['wald']['F']:.1f}")
for kk, r in hasil.items():
    if kk == "info":
        continue
    if kk == "4_block_bootstrap":
        for bl, rr in r.items():
            baris(f"block bootstrap {bl}", rr)
    else:
        baris(kk, r)
print("rho AR5:", np.round(hasil["2_fgls_ar5"]["rho"], 3), "LB p:", hasil["2_fgls_ar5"]["ljungbox_resid_tertransformasi"])
print("GARCH:", hasil["3_garch11_t"]["param_volatilitas"], "ARCH-LM p OLS:", hasil["3_garch11_t"]["arch_lm_resid_ols_p"], "std:", hasil["3_garch11_t"]["arch_lm_resid_standar_p"])
print("Huber dibobot turun:", hasil["5_huber_hac"]["porsi_hari_dibobot_turun"])
