"""Hitung R² secara manual, langkah demi langkah, lalu cocokkan dengan statsmodels.
    python3 code/hitung_r2.py .
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

P = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
d = pd.read_csv(P / "out" / "data_analisis.csv", parse_dates=["date"])

# 1) Data: Y dan variabel bebas (dengan kolom 1 untuk konstanta)
y = d["Y"].to_numpy()
X = np.column_stack([np.ones(len(d)), d[["X1", "X2", "RM", "KURS"]].to_numpy()])
n, k = X.shape                      # n = 1.650 hari, k = 5 koefisien (konstanta + 4 variabel)

# 2) Koefisien OLS: b = (X'X)^-1 X'y
b = np.linalg.solve(X.T @ X, X.T @ y)

# 3) Nilai prediksi dan residual
y_hat = X @ b
e = y - y_hat

# 4) Tiga jumlah kuadrat
y_bar = y.mean()
SST = np.sum((y - y_bar) ** 2)       # total variasi return di sekitar rata-ratanya
SSR = np.sum((y_hat - y_bar) ** 2)   # variasi yang dijelaskan model
SSE = np.sum(e ** 2)                 # variasi yang tidak dijelaskan (residual)

# 5) R² dan R² yang disesuaikan
R2 = 1 - SSE / SST
R2_adj = 1 - (SSE / (n - k)) / (SST / (n - 1))

print(f"n = {n}, k = {k}")
print("koefisien b (konstanta, X1, X2, RM, KURS):", np.round(b, 4))
print(f"rata-rata Y      = {y_bar:.6f}")
print(f"SST (total)      = {SST:,.4f}")
print(f"SSR (dijelaskan) = {SSR:,.4f}")
print(f"SSE (residual)   = {SSE:,.4f}")
print(f"cek SSR + SSE    = {SSR + SSE:,.4f}  (harus sama dengan SST)")
print(f"R²       = 1 - SSE/SST                       = 1 - {SSE:,.4f}/{SST:,.4f} = {R2:.6f}")
print(f"R² adj   = 1 - [SSE/(n-k)] / [SST/(n-1)]     = {R2_adj:.6f}")

# 6) Tambahan R² dari X1 dan X2: bandingkan dengan model yang hanya berisi variabel kontrol
Xk = X[:, [0, 3, 4]]                                   # konstanta, RM, KURS
bk = np.linalg.solve(Xk.T @ Xk, Xk.T @ y)
SSE_k = np.sum((y - Xk @ bk) ** 2)
R2_k = 1 - SSE_k / SST
print(f"R² model kontrol saja (RM, KURS)  = {R2_k:.6f}")
print(f"tambahan R² dari X1 dan X2        = {R2 - R2_k:.6f}")

# 7) Contoh tiga hari pertama: dari mana SST dan SSE berasal
t = pd.DataFrame({"tanggal": d["date"].dt.date, "Y": y, "Y_hat": y_hat, "e = Y - Y_hat": e,
                  "(Y - Y_bar)^2": (y - y_bar) ** 2, "e^2": e ** 2}).head(3)
print(t.round(4).to_string(index=False))

# 8) Pencocokan dengan statsmodels (yang dipakai di analisis.py)
m = smf.ols("Y ~ X1 + X2 + RM + KURS", data=d).fit()
m0 = smf.ols("Y ~ RM + KURS", data=d).fit()
print(f"statsmodels: R² = {m.rsquared:.6f}, R² adj = {m.rsquared_adj:.6f}, tambahan = {m.rsquared - m0.rsquared:.6f}")
print("selisih manual vs statsmodels:", abs(R2 - m.rsquared))
