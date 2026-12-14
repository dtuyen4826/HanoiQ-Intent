# ============================================================
# HanoiQ-Intent | tuong_tac.py  –  Hình 3 (mục 3.3 bài PeerJ CS)
# Biến đích giả lập có cài tương tác NT × DG:
#     YDMS* = YDMS + c · SD(YDMS) · z(NT) · z(DG),   c ∈ {0; 0,3; 0,6}
# trên 20 lần chia chung và giao thức chính của chay_lai.py (khớp lại trên huấn luyện + xác thực với E*).
# Mô hình: hồi quy tuyến tính, Ridge có số hạng tương tác, Gradient Boosting (biến đích thật: siêu tham số
# của chay_lai.py; biến đích giả lập: chọn lại bằng CV 5 lớp trên tập phát triển), TanhNet, HQCNN không vướng víu, HQCNN (IsingZZ).
#
#   python tuong_tac.py chay --so-loi 4     # huấn luyện (tự bỏ qua phần đã xong) -> ket_qua/tuong_tac/ket_qua_tuong_tac.csv
#   python tuong_tac.py hinh                # Hình 3 + bảng so sánh -> hinh/Hinh_3.png, ket_qua/tuong_tac/so_sanh.csv
# ============================================================
import sys, pathlib, argparse
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import thiet_lap
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
import statsmodels.api as sm
import chay_lai as C
from common import metrics

CS = [0.0, 0.3, 0.6]
OUT = thiet_lap.OUT / "tuong_tac"; OUT.mkdir(parents=True, exist_ok=True)
F_RES = OUT / "ket_qua_tuong_tac.csv"
NETS = {"HQCNN": {}, "Khong_vuong_viu": {"entangler": "none"}, "TanhNet": None}


def targets():
    d = C.data(); X, y = d["X"], d["y"]
    z = lambda v: (v - v.mean()) / v.std(ddof=1)
    inter = z(X[:, C.FEATS.index("NT")]) * z(X[:, C.FEATS.index("DG")])
    T = {}
    for c in CS:
        yc = y + c * y.std(ddof=1) * inter
        t = sm.OLS(yc, sm.add_constant(np.column_stack([X, inter]))).fit().tvalues[-1]
        T[c] = (yc, abs(float(t)))
    return T


def fit_net(name, seed, Xtr, ytr, Xva, yva, Xte):
    """Giống chay_lai.fit_neural (bản 'huan_luyen_xac_thuc'), thêm lựa chọn mạch không vướng víu."""
    from model_hqcnn import HQCNN, CONFIG
    cfg = dict(CONFIG)
    if NETS[name] is None: cfg["quantum"] = False
    else: cfg.update(NETS[name])
    sc = StandardScaler().fit(Xtr)
    m1 = HQCNN(seed=seed, **cfg).fit(sc.transform(Xtr), ytr, sc.transform(Xva), yva); E = int(m1.best_epoch)
    Xa, ya = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]); sc2 = StandardScaler().fit(Xa)
    m2 = HQCNN(seed=seed, **{**cfg, "epochs": E, "patience": E + 1, "min_delta": -1e18}).fit(sc2.transform(Xa), ya, sc2.transform(Xa[:2]), ya[:2])
    g = float(np.abs(m2.p["cw"][:, :, 2]).mean()) if cfg.get("quantum", True) and cfg["entangler"] == "zz" else np.nan
    return m2.predict(sc2.transform(Xte)), E, g


def job(a):
    name, seed, c = a
    d = C.data(); X = d["X"]; y, t = targets()[c]; tr, va, te = C.get_split(seed)
    p, E, g = fit_net(name, seed, X[tr], y[tr], X[va], y[va], X[te])
    return dict(c=c, abs_t=t, lan_chia=seed, mo_hinh=name, epoch=E, gamma_TB=g, **metrics(y[te], p))


def classical():
    d = C.data(); X = d["X"]; P = C.load_params(); rows = []
    for c, (y, t) in targets().items():
        for seed in C.SEEDS:
            tr, va, te = C.get_split(seed); dev = np.concatenate([tr, va])
            ms = {"OLS": make_pipeline(StandardScaler(), LinearRegression()),
                  "Ridge_tuong_tac": make_pipeline(StandardScaler(), PolynomialFeatures(2, interaction_only=True, include_bias=False),
                                                   StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30)))}
            for n, m in ms.items():
                rows.append(dict(c=c, abs_t=t, lan_chia=seed, mo_hinh=n, **metrics(y[te], m.fit(X[dev], y[dev]).predict(X[te]))))
            if c == 0:      # biến đích thật: dùng đúng siêu tham số đã chọn ở chay_lai.py
                prm = P.get(("GB", seed), {})
            else:           # biến đích giả lập: chọn lại bằng CV 5 lớp trên tập phát triển (cùng lưới với chay_lai.py)
                mk, grid = C.GRIDS["GB"]
                prm = GridSearchCV(mk(seed), grid, cv=KFold(5, shuffle=True, random_state=seed), scoring="r2",
                                   n_jobs=-1).fit(X[dev], y[dev]).best_params_
            p = C.fit_classical("GB", seed, X[dev], y[dev], [X[te]], prm)[0]
            rows.append(dict(c=c, abs_t=t, lan_chia=seed, mo_hinh="GB", **metrics(y[te], p)))
    return pd.DataFrame(rows)


def chay(n, seeds):
    done = pd.read_csv(F_RES) if F_RES.exists() else pd.DataFrame(columns=["c", "lan_chia", "mo_hinh"])
    if not done.mo_hinh.isin(["OLS"]).any():
        done = pd.concat([done, classical()]); done.to_csv(F_RES, index=False)
    jobs = [(m, s, c) for c in CS for s in seeds for m in NETS
            if not ((done.mo_hinh == m) & (done.lan_chia == s) & np.isclose(done.c.astype(float), c)).any()]
    with Pool(n) as P:
        for i, r in enumerate(P.imap_unordered(job, jobs)):
            done = pd.concat([done, pd.DataFrame([r])]); done.to_csv(F_RES, index=False)
            print(f"[{i + 1}/{len(jobs)}] {r['mo_hinh']} | c = {r['c']} | lan chia {r['lan_chia']}", flush=True)


def hinh():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    r = pd.read_csv(F_RES); f = lambda v, nd=3: f"{v:.{nd}f}".replace("-", "−").replace(".", ",")
    rows = []
    for c in CS:
        w = r[np.isclose(r.c, c)].pivot_table(index="lan_chia", columns="mo_hinh", values="R2")
        for a, b in [("HQCNN", "Khong_vuong_viu"), ("HQCNN", "TanhNet"), ("Ridge_tuong_tac", "OLS"), ("HQCNN", "OLS")]:
            m, lo, hi, p = C.nb(w[a] - w[b]); rows.append(dict(c=c, A=a, B=b, chenh=m, KTC_duoi=lo, KTC_tren=hi, p=p))
        rows.append(dict(c=c, A="HQCNN", B="|gamma| TB (rad)", chenh=r[np.isclose(r.c, c) & (r.mo_hinh == "HQCNN")].gamma_TB.mean()))
        rows.append(dict(c=c, A="|t| NT x DG", B="", chenh=r[np.isclose(r.c, c)].abs_t.iloc[0]))
    S = pd.DataFrame(rows); S.to_csv(OUT / "so_sanh.csv", index=False, encoding="utf-8-sig"); print(S.round(3).to_string())
    ms = [("OLS", "Hồi quy tuyến tính", "o", "#888888"), ("Ridge_tuong_tac", "Ridge + tương tác", "s", "#888888"),
          ("GB", "Gradient Boosting", "D", "#888888"), ("TanhNet", "TanhNet", "v", "#F07030"),
          ("Khong_vuong_viu", "Mạch không vướng víu", "^", "#10A080"), ("HQCNN", "HQCNN (IsingZZ)", "o", "#2A7FDE")]
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.6), sharey=True)
    for ax, c in zip(axs, CS):
        mu = r[np.isclose(r.c, c)].groupby("mo_hinh").R2.mean()
        d = S[(S.c == c) & (S.A == "HQCNN") & (S.B == "Khong_vuong_viu")].iloc[0]
        for i, (m, lab, mk, col) in enumerate(ms):
            yy = len(ms) - 1 - i
            ax.axhline(yy, color="#e6e6e6", lw=1.5, zorder=0)
            ax.plot(mu[m], yy, mk, color=col, ms=7); ax.text(mu[m] + .015, yy, f(mu[m]), va="center", fontsize=8)
        ax.set_yticks(range(len(ms))); ax.set_yticklabels([lab for _, lab, _, _ in ms][::-1])
        ax.set_xlim(.35, .82); ax.set_xlabel("R² trên tập kiểm tra")
        ax.set_title(("Biến đích thật" if c == 0 else f"Giả lập, c = {f(c, 1)}") + f"\nΔ = {'+' if d.chenh > 0 else ''}{f(d.chenh)}; p = {f(d.p, 2)}",
                     loc="left", fontsize=9)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f(v, 1)))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(thiet_lap.FIG / f"Hinh_3.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("Da luu", thiet_lap.FIG / "Hinh_3.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["chay", "hinh"])
    ap.add_argument("--so-loi", type=int, default=2); ap.add_argument("--nhanh", action="store_true")
    a = ap.parse_args()
    if a.buoc == "chay": chay(a.so_loi, [42] if a.nhanh else C.SEEDS)
    else: hinh()
