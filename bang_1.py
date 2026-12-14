# ============================================================
# HanoiQ-Intent | bang_1.py  –  Bảng 1 (mục 2.1 bài PeerJ CS)
# Cho từng thang đo: số phát biểu, trung bình (ĐLC), alpha của Cronbach, omega một nhân tố (McDonald),
# độ tin cậy tổng hợp CR và AVE (từ CFA tám nhân tố của cfa.py), khoảng tương quan biến–tổng hiệu chỉnh,
# hệ số hồi quy chuẩn hóa β và p của hồi quy YDMS theo bảy điểm nhóm trên toàn mẫu.
#   python bang_1.py   ->  ket_qua/bo_sung/bang_1.csv, hinh/Bang_1.png
# ============================================================
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import thiet_lap, common
import numpy as np, pandas as pd
from scipy import stats
from cfa import fit_cfa

KEYS = list(common.N_ITEMS)
TEN = {"GC": "Mức độ quan tâm đến giá", "CL": "Chất lượng cảm nhận", "DG": "Chất lượng đánh giá trực tuyến",
       "KM": "Nhạy cảm với khuyến mãi", "NT": "Niềm tin vào người bán", "TC": "Cảm nhận ổn định tài chính",
       "XH": "Ảnh hưởng xã hội", "YDMS": "Ý định mua sắm trực tuyến"}


def cronbach_alpha(A):
    k = A.shape[1]
    return k / (k - 1) * (1 - A.var(0, ddof=1).sum() / A.sum(1).var(ddof=1))


def omega_1f(A):
    """Omega một nhân tố = (Σλ)² / [(Σλ)² + Σ(1 − λ²)], λ: tải chuẩn hóa của CFA một nhân tố (ML, cùng hàm fit_cfa)."""
    R = np.corrcoef(A.T); m = fit_cfa(R, np.zeros(A.shape[1], int), len(A)); lam = np.abs(m["lam"])
    return float(lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum()))


def citc(A):
    return np.array([np.corrcoef(A[:, j], np.delete(A, j, 1).sum(1))[0, 1] for j in range(A.shape[1])])


def main():
    it = common.load_items(str(pathlib.Path(thiet_lap.DATA) / "khao_sat.xlsx")); sc = common.construct_scores(it)
    cols = list(it.columns); groups = np.array([KEYS.index(next(k for k in KEYS if c.startswith(k) and c[len(k):].isdigit())) for c in cols])
    m8 = fit_cfa(np.corrcoef(it.values.T), groups, len(it)); lam8 = np.abs(m8["lam"])
    # hồi quy chuẩn hóa YDMS ~ 7 điểm nhóm (β, p)
    Z = (sc - sc.mean()) / sc.std(ddof=1); Xd = np.column_stack([np.ones(len(Z)), Z[common.FEATS].values]); yv = Z[common.TARGET].values
    b = np.linalg.lstsq(Xd, yv, rcond=None)[0]; res = yv - Xd @ b; dof = len(yv) - Xd.shape[1]
    se = np.sqrt(res @ res / dof * np.diag(np.linalg.inv(Xd.T @ Xd))); p = 2 * stats.t.sf(np.abs(b / se), dof)
    r2 = 1 - res @ res / ((yv - yv.mean()) @ (yv - yv.mean()))
    rows = []
    for g, k in enumerate(KEYS):
        A = it[[f"{k}{i}" for i in range(1, common.N_ITEMS[k] + 1)]].values; l = lam8[groups == g]; c = citc(A)
        j = common.FEATS.index(k) + 1 if k in common.FEATS else None
        rows.append(dict(thang=k, ten=TEN[k], so_phat_bieu=A.shape[1], trung_binh=sc[k].mean(), do_lech_chuan=sc[k].std(ddof=1),
                         alpha=cronbach_alpha(A), omega=omega_1f(A), CR=l.sum() ** 2 / (l.sum() ** 2 + (1 - l ** 2).sum()),
                         AVE=(l ** 2).mean(), r_bien_tong_min=c.min(), r_bien_tong_max=c.max(),
                         beta=b[j] if j else np.nan, p=p[j] if j else np.nan))
    T = pd.DataFrame(rows); o = thiet_lap.OUT / "bo_sung"; o.mkdir(parents=True, exist_ok=True)
    T.to_csv(o / "bang_1.csv", index=False, encoding="utf-8-sig"); print(T.round(3).to_string()); print("R2 trong mau =", round(r2, 3))
    # ảnh Bảng 1
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f = lambda v, nd=2: "–" if pd.isna(v) else f"{v:.{nd}f}".replace("-", "−").replace(".", ",")
    fp = lambda v: "–" if pd.isna(v) else ("< 0,001" if v < 0.001 else f(v, 3))
    hdr = ["Nhóm", "Số PB", "TB (ĐLC)", "α", "ω", "CR", "AVE", "r biến–tổng", "β", "p"]
    cells = [[f"{r.thang} – {r.ten}", r.so_phat_bieu, f"{f(r.trung_binh)} ({f(r.do_lech_chuan)})", f(r.alpha), f(r.omega), f(r.CR), f(r.AVE),
              f"{f(r.r_bien_tong_min)}–{f(r.r_bien_tong_max)}", f(r.beta), fp(r.p)] for r in T.itertuples()]
    fig, ax = plt.subplots(figsize=(13, 3.2)); ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=hdr, loc="center", cellLoc="center",
                  colWidths=[0.33, 0.06, 0.11, 0.06, 0.06, 0.06, 0.06, 0.11, 0.06, 0.09])
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.4)
    for j in range(len(hdr)): tb[0, j].set_text_props(weight="bold"); tb[0, j].set_facecolor("#e8e8e8")
    for i in range(1, len(cells) + 1): tb[i, 0]._loc = "left"
    ax.set_title(f"Bảng 1. Thang đo, độ tin cậy và hệ số chuẩn hóa của hồi quy tuyến tính trên toàn mẫu (n = {len(sc)}; R² = {f(r2, 3)} trong mẫu)\n"
                 "PB: phát biểu; α: Cronbach; ω: omega một nhân tố; CR: độ tin cậy tổng hợp; AVE: phương sai trích; "
                 "r biến–tổng: tương quan biến–tổng hiệu chỉnh; β: hệ số chuẩn hóa", fontsize=9, loc="left")
    fig.savefig(thiet_lap.FIG / "Bang_1.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    main()
