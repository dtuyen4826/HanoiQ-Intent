# ============================================================
# HanoiQ-Intent | hinh_peerj.py  –  Hình 2 và Hình 4 của bài PeerJ CS, vẽ lại từ kết quả đã lưu
#   Hình 2: HQCNN − TanhNet theo kịch bản (từ ket_qua/chay_lai/ket_qua_chay_lai.csv, tạo bởi chay_lai.py)
#   Hình 4: ba kiến trúc dưới nhiễu khử cực (từ ket_qua/ket_qua_nhieu_luong_tu.csv, tạo bởi 16_nhieu_phan_cung_D.py)
# (Hình 1: hinh_1.py; Hình 3: tuong_tac.py; Bảng 1: bang_1.py)
#   python hinh_peerj.py   ->  hinh/Hinh_2.png, hinh/Hinh_4.png
# ============================================================
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import thiet_lap
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from chay_lai import nb

f = lambda v, nd=3: f"{v:.{nd}f}".replace("-", "−").replace(".", ",")
FMT = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−").replace(".", ","))
BLUE, GREEN, ORANGE = "#2A7FDE", "#10B090", "#F07030"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(thiet_lap.FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("Da luu", thiet_lap.FIG / f"{name}.png")


def hinh_2():
    r = pd.read_csv(thiet_lap.OUT / "chay_lai" / "ket_qua_chay_lai.csv"); r = r[r.ban == "huan_luyen_xac_thuc"]
    cells = [("Dữ liệu sạch", "A", 0), ("Phiếu ngẫu nhiên, k = 100", "A", 100), ("Phiếu mâu thuẫn, k = 100", "B", 100),
             ("Lỗi nhập liệu, k = 50*", "S2", 50), ("Phiếu cực đoan, k = 50*", "S1", 50), ("Nhiễu đầu vào kiểm tra, σ = 0,8", "C", 0.2)]
    fig, ax = plt.subplots(figsize=(9, 3.9)); rows = []
    for i, (lab, kb, k) in enumerate(cells):
        w = r[(r.kich_ban == kb) & np.isclose(r.muc, k)].pivot_table(index="lan_chia", columns="mo_hinh", values="R2")
        m, lo, hi, p = nb(w.HQCNN - w.TanhNet); y = len(cells) - 1 - i
        rows.append(dict(kich_ban=kb, muc=k, HQCNN=w.HQCNN.mean(), TanhNet=w.TanhNet.mean(), chenh=m, KTC_duoi=lo, KTC_tren=hi, p=p))
        ax.plot([lo, hi], [y, y], color=BLUE, lw=3, solid_capstyle="round"); ax.plot(m, y, "o", color=BLUE, ms=9, mec="white")
        ax.text(-0.25, y, f"{lab}\nHQCNN {f(w.HQCNN.mean())} · TanhNet {f(w.TanhNet.mean())}", ha="right", va="center", fontsize=10)
        ax.text(0.53, y, f"{f(m)} [{f(lo)}; {f(hi)}]   p = {f(p)}", ha="left", va="center", fontsize=10)
    ax.axvline(0, color="grey", ls="--", lw=0.8)
    for x in (0.2, 0.4): ax.axvline(x, color="#e6e6e6", lw=1, zorder=0)
    ax.set_xlim(-0.2, 0.52); ax.set_ylim(-0.6, len(cells) - 0.4); ax.set_yticks([])
    ax.xaxis.set_major_formatter(FMT); ax.set_xlabel("HQCNN − TanhNet (chênh lệch R², KTC 95%)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    pd.DataFrame(rows).to_csv(thiet_lap.OUT / "chay_lai" / "hinh_2_HQCNN_vs_TanhNet.csv", index=False, encoding="utf-8-sig")
    save(fig, "Hinh_2")


def hinh_4():
    q = pd.read_csv(thiet_lap.OUT / "ket_qua_nhieu_luong_tu.csv")
    arch = [("HQCNN (IsingZZ)", "IsingZZ (HQCNN)", BLUE, "o"), ("Khong vuong viu", "Không vướng víu", GREEN, "^"), ("CNOT-vong", "Vòng CNOT", ORANGE, "s")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for key, lab, col, mk in arch:
        g = q[q.arch == key].groupby("p")[["R2_raw", "R2_cal", "R2_cal_shots"]].mean()
        a1.plot(g.index, g.R2_raw, marker=mk, color=col, lw=2.5, mec="white", label=lab)
        a2.plot(g.index, g.R2_cal_shots, marker=mk, color=col, lw=2.5, mec="white")
        a2.plot(g.index, g.R2_cal, ls="--", color=col, lw=2)
    a1.set_title("(a) Không hiệu chuẩn", loc="left"); a2.set_title("(b) Hiệu chuẩn lại lớp đầu ra", loc="left")
    from matplotlib.lines import Line2D
    a2.legend([Line2D([], [], color="#555", lw=2.5), Line2D([], [], color="#555", ls="--", lw=2)], ["1.000 lần đo", "kỳ vọng chính xác"], frameon=False, loc="lower left")
    a1.legend(frameon=False, loc="lower left"); a1.set_ylabel("R² trên tập kiểm tra")
    for ax in (a1, a2):
        ax.set_xlabel("Xác suất lỗi khử cực λ"); ax.grid(color="#e6e6e6"); ax.xaxis.set_major_formatter(FMT); ax.yaxis.set_major_formatter(FMT)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); save(fig, "Hinh_4")


if __name__ == "__main__":
    hinh_2(); hinh_4()
