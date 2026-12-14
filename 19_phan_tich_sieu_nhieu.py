# ================================================================================================
# HanoiQ-Intent | 19_phan_tich_sieu_nhieu.py
# TỔNG HỢP kết quả của 18_it_du_lieu_va_sieu_nhieu.py
# Cách chạy (trong thư mục này):
#   python 19_phan_tich_sieu_nhieu.py
# ================================================================================================
import thiet_lap
import json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8980", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "grid.color": "#e6e5df", "grid.linewidth": 0.6, "axes.grid": True, "axes.axisbelow": True})
N_TRAIN, N_TEST = 317, 80
COL = {"HQCNN": "#2a78d6", "HQCNN-R": "#1f4e8c", "OLS": "#eb6834", "SVR": "#1baf7a", "RF": "#eda100", "GB": "#e87ba4", "MLP": "#008300",
       "Huber": "#6250d6", "TanhNet": "#52514e", "TanhNet-R": "#a8a79e"}
MK = {"HQCNN": "o", "HQCNN-R": "o", "OLS": "s", "SVR": "^", "RF": "D", "GB": "v", "MLP": "P", "Huber": "X", "TanhNet": "s", "TanhNet-R": "D"}
LAB = {"GB": "Gradient Boosting", "RF": "Rừng ngẫu nhiên", "Huber": "Huber tuyến tính", "TanhNet": "TanhNet (bỏ mạch lượng tử)", "TanhNet-R": "TanhNet-R (bỏ mạch lượng tử)"}
def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return m, m - h, m + h
def ct(diff, ntr=N_TRAIN):
    diff = np.asarray(diff, float); J = len(diff); v = diff.var(ddof=1) * (1 / J + N_TEST / ntr); t = diff.mean() / np.sqrt(v)
    h = stats.t.ppf(0.975, J - 1) * np.sqrt(v); return dict(diff=diff.mean(), lo=diff.mean() - h, hi=diff.mean() + h, p=2 * stats.t.sf(abs(t), J - 1))
d = pd.read_csv("ket_qua_bo_sung.csv"); out = {}
for e, g in d.groupby("exp"):
    P = g.pivot_table(index=["model", "rep"], columns="level", values="R2"); lv = list(P.columns)
    out[e] = dict(models={m: {str(l): ci(P.loc[m][l]) for l in lv} for m in P.index.get_level_values(0).unique()}, vs={})
    out[e]["median"] = {m: {str(l): float(P.loc[m][l].median()) for l in lv} for m in out[e]["models"]}
    for ref in ("HQCNN", "HQCNN-R"):
        if ref not in out[e]["models"]: continue
        out[e]["vs"][ref] = {m: {str(l): ct(P.loc[ref][l] - P.loc[m][l], ntr=(l if e == "small" else N_TRAIN)) for l in lv} for m in out[e]["models"] if m != ref}
json.dump(out, open("tong_hop_bo_sung.json", "w"), indent=1, default=float)
fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
def draw(ax, e, models, title, xlabel, logx=False, ylim=None):
    for m in models[::-1]:
        A = out[e]["models"][m]; x = [float(l) for l in A]; main = m.startswith("HQCNN")
        ax.fill_between(x, [A[l][1] for l in A], [A[l][2] for l in A], color=COL[m], alpha=0.08, lw=0)
        ax.plot(x, [A[l][0] for l in A], color=COL[m], lw=2.6 if main else 1.5, ls="--" if m.startswith("TanhNet") else "-", marker=MK[m], ms=5, mec="white", mew=0.8, label=LAB.get(m, m), zorder=6 if main else 3)
    ax.set_title(title, loc="left", fontsize=10, color="#0b0b0b"); ax.set_xlabel(xlabel); ax.grid(axis="x", visible=False)
    if logx: ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(int(v)) for v in x]); ax.minorticks_off()
    else: ax.set_xticks(x)
    if ylim: ax.set_ylim(*ylim)
draw(axs[0], "small", ["HQCNN", "TanhNet", "OLS", "SVR", "RF", "GB", "MLP"], "Ít dữ liệu: R² theo số phiếu huấn luyện", "Số phiếu dùng để huấn luyện (thang log)", logx=True, ylim=(-0.2, 0.7))
allm = ["HQCNN-R", "HQCNN", "TanhNet-R", "TanhNet", "SVR", "Huber", "OLS", "RF", "GB", "MLP"]
draw(axs[1], "S1", allm, "Siêu nhiễu S1: phiếu cực đoan mâu thuẫn", "Số phiếu siêu nhiễu được cấy (k)", ylim=(-1.2, 0.7))
draw(axs[2], "S2", allm, "Siêu nhiễu S2: lỗi nhập liệu (×10)", "Số phiếu siêu nhiễu được cấy (k)", ylim=(-0.2, 0.7))
axs[0].set_ylabel("R² trên tập kiểm tra sạch")
h, l = axs[1].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.10))
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig("../hinh/hinh_3_10_it_du_lieu_va_sieu_nhieu.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
for e in out:
    print("==", e)
    for m, A in out[e]["models"].items(): print(f"{m:10s} " + " ".join(f"{l}:{A[l][0]:+.3f}" for l in A))
    for ref, V in out[e]["vs"].items():
        for m, C in V.items(): print(f"  {ref} - {m:10s} " + " ".join(f"{l}:{C[l]['diff']:+.3f}(p={C[l]['p']:.3f})" for l in C))
