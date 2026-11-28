"""Gambar naskah BBCA: harga & net asing kumulatif, net asing tahunan, X1/X2 bulanan, sebaran, koefisien bergulir, diagram.
Pemakaian: python3 -I gambar.py <dir_proyek>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = Path(sys.argv[1]); O = R / "out"; F = O / "fig"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": "#52514e",
                     "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"

h = pd.read_csv(R / "data/bbca_harian.csv", parse_dates=["date"])
h = h[h.date.dt.dayofweek < 5].reset_index(drop=True)
split = h.date[(h.close / h.close.shift(1)) < 0.3].iloc[0]          # stock split 1:5
h["adj"] = np.where(h.date < split, h.close / 5, h.close)
h["net_rp"] = (h.fb - h.fs) * h.close
d = pd.read_csv(O / "data_analisis.csv", parse_dates=["date"])
EV = [("2022-06-27", "kode domisili\nditutup"), ("2025-08-25", "domisili dibuka\nakhir sesi I"), ("2026-01-28", "pembekuan\nMSCI")]


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def events(ax, ytxt=None):
    for k, (dt, lab) in enumerate(EV):
        ax.axvline(pd.Timestamp(dt), color=INK2, ls=(0, (3, 2)), lw=0.7)
        if ytxt is not None:
            kanan = k != 1                                  # label ke-2 di kiri garis agar tidak bertumpuk
            ax.text(pd.Timestamp(dt), ytxt, (" " + lab) if kanan else (lab + " "), color=INK2, fontsize=6.5,
                    va="top", ha="left" if kanan else "right", multialignment="left" if kanan else "right")


# 1. harga & net asing kumulatif (dua panel, satu sumbu y per panel)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 4.8), dpi=220, sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1]))
a1.plot(h.date, h.adj, color=BLUE, lw=1.1)
a1.set_ylabel("Harga penutupan (Rp,\nsetara pasca-split)")
clean(a1); events(a1, h.adj.max() * 1.02)
cum = h.net_rp.cumsum() / 1e12
a2.fill_between(h.date, 0, cum, where=cum >= 0, color=BLUE, alpha=0.75, lw=0)
a2.fill_between(h.date, 0, cum, where=cum < 0, color=ORANGE, alpha=0.75, lw=0)
a2.axhline(0, color=INK2, lw=0.6)
a2.set_ylabel("Beli bersih asing\nkumulatif (Rp triliun)")
clean(a2); events(a2)
a2.annotate(f"{cum.iloc[-1]:,.1f}".replace(".", ",").replace("-", "−"), (h.date.iloc[-1], cum.iloc[-1]), xytext=(-4, 4),
            textcoords="offset points", ha="right", fontsize=7, color=INK)
fig.tight_layout(); fig.savefig(F / "harga_asing.png"); plt.close(fig)

# 2. net asing tahunan
y = h.groupby(h.date.dt.year).net_rp.sum() / 1e12
fig, ax = plt.subplots(figsize=(7.0, 3.0), dpi=220)
lab = [str(k) if k < 2026 else "2026*" for k in y.index]
bars = ax.bar(lab, y.values, color=[BLUE if v >= 0 else ORANGE for v in y.values], width=0.62)
for b, v in zip(bars, y.values):
    ax.text(b.get_x() + b.get_width() / 2, v + (0.8 if v >= 0 else -0.8), f"{v:,.2f}".replace(".", ",").replace("-", "−"),
            ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK)
ax.axhline(0, color=INK2, lw=0.6); ax.set_ylabel("Rp triliun"); clean(ax)
ax.set_ylim(min(y) * 1.22, max(y) * 1.6)
fig.tight_layout(); fig.savefig(F / "asing_tahunan.png"); plt.close(fig)

# 3. X1 dan X2 bulanan
m = d.set_index("date").resample("ME").agg(X1=("X1", "mean"), X2=("X2", "mean"))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 4.4), dpi=220, sharex=True)
a1.bar(m.index, m.X1, width=22, color=[BLUE if v >= 0 else ORANGE for v in m.X1])
a1.axhline(0, color=INK2, lw=0.6); a1.set_ylabel("Rata-rata X1\n(beli bersih asing)"); clean(a1); events(a1, m.X1.max() * 1.05)
a2.plot(m.index, m.X2 * 100, color=BLUE, lw=1.3, marker="o", ms=2.2)
a2.axhline(d.X2.mean() * 100, color=INK2, lw=0.7, ls=(0, (1, 1.5)))
a2.text(0.01, 0.97, f"garis titik: rata-rata periode {d.X2.mean()*100:.1f}%".replace(".", ","), fontsize=6.8, color=INK2, transform=a2.transAxes, va="top")
a2.set_ylabel("Rata-rata X2\n(partisipasi asing, %)"); clean(a2); events(a2)
fig.tight_layout(); fig.savefig(F / "bulanan_x1x2.png"); plt.close(fig)

# 4. sebaran X1-Y dan X2-Y
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), dpi=220, sharey=True)
for ax, v, nm in zip(axs, ["X1", "X2"], ["X1 (rasio beli bersih asing)", "X2 (partisipasi asing)"]):
    ax.scatter(d[v], d.Y, s=5, color=BLUE, alpha=0.35, lw=0)
    b = np.polyfit(d[v], d.Y, 1); xx = np.linspace(d[v].min(), d[v].max(), 50)
    ax.plot(xx, np.polyval(b, xx), color=ORANGE, lw=1.6)
    r = np.corrcoef(d[v], d.Y)[0, 1]
    ax.text(0.03, 0.95, f"r = {r:.3f}".replace(".", ","), transform=ax.transAxes, fontsize=7.5, va="top", color=INK)
    ax.set_xlabel(nm); clean(ax)
axs[0].set_ylabel("Y (return harian BBCA, %)")
fig.tight_layout(); fig.savefig(F / "sebaran.png"); plt.close(fig)

# 5. koefisien bergulir 250 hari (model lengkap)
W = 250; rows = []
for i in range(W, len(d) + 1, 5):
    s = d.iloc[i - W:i]
    mm = smf.ols("Y ~ X1 + X2 + RM + KURS", data=s).fit(cov_type="HAC", cov_kwds=dict(maxlags=7))
    rows.append(dict(date=s.date.iloc[-1], b1=mm.params.X1, s1=mm.bse.X1, b2=mm.params.X2, s2=mm.bse.X2))
rr = pd.DataFrame(rows); rr.to_csv(O / "koef_bergulir.csv", index=False)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 4.4), dpi=220, sharex=True)
for ax, b, s, nm in [(a1, "b1", "s1", "Koefisien X1"), (a2, "b2", "s2", "Koefisien X2")]:
    ax.fill_between(rr.date, rr[b] - 1.96 * rr[s], rr[b] + 1.96 * rr[s], color=BLUE, alpha=0.18, lw=0)
    ax.plot(rr.date, rr[b], color=BLUE, lw=1.3)
    ax.axhline(0, color=INK2, lw=0.6); ax.set_ylabel(nm); clean(ax); events(ax)
a1.set_ylim(bottom=0)
fig.tight_layout(); fig.savefig(F / "koef_bergulir.png"); plt.close(fig)


# 6. diagram
def box(ax, x, y, w, hh, txt, fc="#eef4fc", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0.02", fc=fc, ec=INK2, lw=0.8))
    ax.text(x + w / 2, y + hh / 2, txt, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, x1, y1, x2, y2, txt=None, ls="-", dx=0, dy=0.025):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK2, ls=ls))
    if txt: ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, txt, ha="center", fontsize=8, fontweight="bold", color=INK)


Y1, Y2 = "#fdf3e6", "#e8f6ef"
fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=220); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
box(ax, 0.01, 0.72, 0.29, 0.22, "Teori price pressure dan\npermintaan miring\n(Harris–Gurel; Shleifer)", Y1)
box(ax, 0.01, 0.44, 0.29, 0.22, "Informasi asimetris\n(Kyle; Glosten–Milgrom;\nkeunggulan informasi asing)", Y1)
box(ax, 0.01, 0.16, 0.29, 0.22, "Perilaku investor asing\n(feedback trading, herding)\ndan pengakuan investor (Merton)", Y1)
box(ax, 0.39, 0.60, 0.24, 0.24, "Beli bersih\ninvestor asing (X1)")
box(ax, 0.39, 0.22, 0.24, 0.24, "Partisipasi\ninvestor asing (X2)")
box(ax, 0.73, 0.41, 0.25, 0.24, "Return saham\nBBCA (Y)", Y2)
box(ax, 0.73, 0.06, 0.25, 0.20, "Kontrol: return IHSG\ndan perubahan kurs", "#f0efec", fs=7.5)
arrow(ax, 0.30, 0.83, 0.39, 0.74)
arrow(ax, 0.30, 0.57, 0.39, 0.68); arrow(ax, 0.30, 0.53, 0.39, 0.38)
arrow(ax, 0.30, 0.27, 0.39, 0.32)
arrow(ax, 0.63, 0.72, 0.73, 0.58, "H1 (+)\nKyle (1985)", dx=0.05, dy=0.06)
arrow(ax, 0.63, 0.34, 0.73, 0.48, "H2 (+)\nMerton (1987)", dx=0.075, dy=-0.115)
arrow(ax, 0.855, 0.26, 0.855, 0.41, ls="--")
ax.annotate("", (0.73, 0.53), (0.66, 0.53), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=BLUE))
ax.text(0.665, 0.545, "H3", fontsize=8, fontweight="bold", color=BLUE)
ax.plot([0.645, 0.645], [0.34, 0.72], color=BLUE, lw=1.2)
ax.plot([0.63, 0.645], [0.72, 0.72], color=BLUE, lw=1.2); ax.plot([0.63, 0.645], [0.34, 0.34], color=BLUE, lw=1.2)
fig.tight_layout(); fig.savefig(F / "kerangka_konseptual.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 6.8), dpi=220); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
steps = ["Fenomena: arus jual asing besar pada BBCA 2025–2026,\nkajian arus asing khusus BBCA masih terbatas",
         "Kajian teori dan penelitian terdahulu\n→ hipotesis H1, H2, H3",
         "Data harian BEI (harga, volume, beli & jual asing),\nIHSG, dan JISDOR Bank Indonesia, Jan 2020–Nov 2026",
         "Pembentukan variabel X1, X2, Y, dan kontrol\n(1.650 hari bursa)",
         "Statistik deskriptif, uji stasioneritas, uji asumsi klasik\n(normalitas, multikolinearitas, heteroskedastisitas, autokorelasi)",
         "Regresi linear berganda (galat baku Newey-West): uji t satu sisi\n(H1, H2), uji F (H3), R², dan analisis ketahanan",
         "Pembahasan, implikasi teoretis & manajerial,\nsimpulan dan saran"]
for i, s in enumerate(steps):
    yy = 0.885 - i * 0.137
    box(ax, 0.06, yy, 0.88, 0.075, s, "#eef4fc" if i not in (4, 5) else Y2, fs=8)
    if i: arrow(ax, 0.5, yy + 0.137 - 0.02, 0.5, yy + 0.075 + 0.02)
fig.tight_layout(); fig.savefig(F / "kerangka_penelitian.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=240); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
# kelompok X1 dan X2 (untuk H3, pengaruh simultan)
ax.add_patch(FancyBboxPatch((0.012, 0.29), 0.355, 0.67, boxstyle="round,pad=0.01", fc="none", ec=BLUE, lw=1.0, ls=(0, (4, 3))))
box(ax, 0.04, 0.68, 0.30, 0.23, "Beli bersih investor\nasing (X1)\n(FB − FS) / (FB + FS)", fs=9)
box(ax, 0.04, 0.34, 0.30, 0.23, "Partisipasi investor\nasing (X2)\n(FB + FS) / (2 × Volume)", fs=9)
box(ax, 0.66, 0.50, 0.32, 0.24, "Return saham\nBBCA (Y)\n100 × ln(Pₜ / Pₜ₋₁)", Y2, fs=9)
ax.annotate("", (0.66, 0.70), (0.36, 0.80), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK2))
ax.text(0.50, 0.785, "H1 (+)", ha="center", fontsize=9.5, fontweight="bold", color=INK)
ax.annotate("", (0.66, 0.54), (0.36, 0.45), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK2))
ax.text(0.50, 0.415, "H2 (+)", ha="center", fontsize=9.5, fontweight="bold", color=INK)
ax.annotate("", (0.66, 0.62), (0.367, 0.62), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=BLUE))
ax.text(0.51, 0.637, "H3 (simultan)", ha="center", fontsize=9.5, fontweight="bold", color=BLUE)
# variabel kontrol
ax.add_patch(FancyBboxPatch((0.66, 0.05), 0.32, 0.23, boxstyle="round,pad=0.02", fc="#f4f3f0", ec=INK2, lw=0.9, ls=(0, (4, 3))))
ax.text(0.82, 0.165, "Variabel kontrol\nRM: return IHSG\nKURS: perubahan\nkurs JISDOR", ha="center", va="center", fontsize=8.5, color=INK)
ax.annotate("", (0.82, 0.48), (0.82, 0.30), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK2, ls=(0, (4, 3))))
ax.text(0.015, 0.14, "Garis utuh: hubungan yang diuji (H1–H3)\nGaris putus-putus: variabel kontrol\ndan kelompok variabel bebas\nuntuk uji simultan", fontsize=8, color=INK2, va="center")
fig.tight_layout(); fig.savefig(F / "model_penelitian.png"); plt.close(fig)
print("split:", split.date(), "| bergulir:", len(rr), "| X1 min/maks:", round(rr.b1.min(), 2), round(rr.b1.max(), 2))
