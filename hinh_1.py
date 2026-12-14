# ================================================================================================
# HanoiQ-Intent | hinh_1.py
# HÌNH 1: R² theo số phiếu mâu thuẫn (đọc ket_qua/chay_lai/ket_qua_chay_lai.csv)
# Cách chạy (trong thư mục này):
#   python hinh_1.py                          -> hinh/Hinh_1.png
# ================================================================================================
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import thiet_lap
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

TEN = {"HQCNN": "HQCNN", "TanhNet": "TanhNet", "OLS": "Hồi quy tuyến tính", "Huber": "Hồi quy Huber", "SVR": "SVR",
       "RF": "Rừng ngẫu nhiên", "GB": "Gradient Boosting", "MLP": "MLP"}
KIEU = {"HQCNN": ("k", "-", "o"), "TanhNet": ("0.45", "--", "s"), "OLS": ("#1f77b4", "-", "^"), "Huber": ("#1f77b4", ":", "v"),
        "SVR": ("#d62728", "-", "D"), "RF": ("#2ca02c", "-", "P"), "GB": ("#2ca02c", "--", "X"), "MLP": ("#9467bd", "-.", "*")}

def main():
    r = pd.read_csv(thiet_lap.OUT / "chay_lai" / "ket_qua_chay_lai.csv")
    r = r[r.ban == "huan_luyen_xac_thuc"]
    t = pd.concat([r[(r.kich_ban == "A") & (r.muc == 0)], r[r.kich_ban == "B"]])
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    for m in TEN:
        g = t[t.mo_hinh == m].groupby("muc").R2; mu, sd, n = g.mean(), g.std(), g.count()
        c, ls, mk = KIEU[m]; lw = 2.2 if m == "HQCNN" else 1.4
        ax.plot(mu.index, mu.values, color=c, ls=ls, marker=mk, ms=4.5, lw=lw, label=TEN[m])
        if m == "HQCNN":
            ax.fill_between(mu.index, mu - sd, mu + sd, color="k", alpha=0.12, lw=0)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("Số phiếu mâu thuẫn được cấy vào tập phát triển (k)"); ax.set_ylabel("R² trên tập kiểm tra sạch")
    ax.set_xticks(range(0, 101, 10)); ax.legend(ncol=2, fontsize=8.5, frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(thiet_lap.FIG / f"Hinh_1.{ext}", facecolor="white", **kw)

if __name__ == "__main__":
    main()
