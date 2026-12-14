# ================================================================================================
# HanoiQ-Intent | 17_phan_tich_D.py
# TỔNG HỢP KỊCH BẢN D (đọc kết quả của 16_nhieu_phan_cung_D.py)
# Cách chạy (trong thư mục này):
#   python 17_phan_tich_D.py                 -> ket_qua/tong_hop_nhieu_luong_tu.json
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
ORDER = ["HQCNN (IsingZZ)", "IsingZZ + ma hoa lap", "CNOT-vong", "HQCNN ban xuat phat", "Khong vuong viu"]
LAB = {"HQCNN (IsingZZ)": "HQCNN đề xuất (IsingZZ có tham số)", "IsingZZ + ma hoa lap": "IsingZZ + mã hóa lặp",
       "CNOT-vong": "Vòng CNOT (cùng quy trình huấn luyện)", "HQCNN ban xuat phat": "HQCNN bản xuất phát (CNOT, MSE)",
       "Khong vuong viu": "Không vướng víu (đối chứng)"}
COL = {"HQCNN (IsingZZ)": "#2a78d6", "IsingZZ + ma hoa lap": "#1baf7a", "CNOT-vong": "#eb6834", "HQCNN ban xuat phat": "#e87ba4", "Khong vuong viu": "#8a8980"}
MK = {"HQCNN (IsingZZ)": "o", "IsingZZ + ma hoa lap": "^", "CNOT-vong": "s", "HQCNN ban xuat phat": "v", "Khong vuong viu": "D"}
def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return m, m - h, m + h
def corrected_t(diff):
    diff = np.asarray(diff, float); J = len(diff); v = diff.var(ddof=1) * (1 / J + N_TEST / N_TRAIN); t = diff.mean() / np.sqrt(v)
    h = stats.t.ppf(0.975, J - 1) * np.sqrt(v); return dict(diff=diff.mean(), lo=diff.mean() - h, hi=diff.mean() + h, p=2 * stats.t.sf(abs(t), J - 1))
d = pd.read_csv("ket_qua_nhieu_luong_tu.csv"); out = {"n_rep": int(d.rep.nunique()), "arch": {}, "vs": {}}
ps = sorted(d.p.unique())
for a, g in d.groupby("arch"):
    out["arch"][a] = dict(n_gates=int(g.n_gates.iloc[0]), n_2q=int(g.n_2q.iloc[0]),
                          **{c: {str(p): ci(g[g.p == p][c]) for p in ps} for c in ("R2_raw", "R2_cal", "R2_cal_shots", "R2_raw_shots", "q_abs", "RMSE_raw")})
H = d[d.arch == "HQCNN (IsingZZ)"].set_index(["rep", "p"])
for a in ORDER[1:]:
    B = d[d.arch == a].set_index(["rep", "p"]); out["vs"][a] = {}
    for c in ("R2_raw", "R2_cal_shots"):
        out["vs"][a][c] = {str(p): corrected_t((H[c] - B[c]).xs(p, level="p")) for p in ps}
        drop = lambda T: T[c].xs(0.09, level="p") - T[c].xs(0, level="p")
        out["vs"][a][c]["drop_0.09"] = corrected_t(drop(H) - drop(B))
json.dump(out, open("tong_hop_nhieu_luong_tu.json", "w"), indent=1, default=float)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, c, t in zip(axs, ("R2_raw", "R2_cal_shots"), ("Không giảm thiểu lỗi (kỳ vọng chính xác)", "Hiệu chuẩn lại lớp đầu ra, 1.000 lần đo mỗi kỳ vọng")):
    for a in ORDER[::-1]:
        A = out["arch"][a][c]; x = [float(p) for p in A]; main = a == ORDER[0]
        ax.fill_between(x, [A[p][1] for p in A], [A[p][2] for p in A], color=COL[a], alpha=0.10, lw=0)
        ax.plot(x, [A[p][0] for p in A], color=COL[a], lw=2.6 if main else 1.6, ls="--" if a == "Khong vuong viu" else "-", marker=MK[a], ms=5, mec="white", mew=0.8, label=LAB[a], zorder=6 if main else 3)
    ax.set_title(t, loc="left", fontsize=10, color="#0b0b0b"); ax.set_xlabel("Xác suất khử cực p sau mỗi cổng"); ax.grid(axis="x", visible=False)
    ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09])
axs[0].set_ylabel("R² trên tập kiểm tra")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.10))
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("../hinh/hinh_3_9_nhieu_luong_tu.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
for a in ORDER:
    A = out["arch"][a]; print(f"{a:22s} 2q={A['n_2q']} raw: " + " ".join(f"{A['R2_raw'][str(p)][0]:.3f}" for p in ps) + " | cal+shots: " + " ".join(f"{A['R2_cal_shots'][str(p)][0]:.3f}" for p in (0.0, 0.03, 0.05, 0.09)) + " | q_abs " + " ".join(f"{A['q_abs'][str(p)][0]:.2f}" for p in (0.0, 0.05, 0.09)))
for a, v in out["vs"].items():
    print(a, {c: {k: (round(v[c][k]['diff'], 3), round(v[c][k]['lo'], 3), round(v[c][k]['hi'], 3), round(v[c][k]['p'], 4)) for k in ('0.0', '0.03', '0.05', '0.09', 'drop_0.09')} for c in v})
