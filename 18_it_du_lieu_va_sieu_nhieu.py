# ================================================================================================
# HanoiQ-Intent | 18_it_du_lieu_va_sieu_nhieu.py
# ÍT DỮ LIỆU (20–317 phiếu) và phiếu cực đoan/lỗi nhập liệu (mục 4)
# Cách chạy (trong thư mục này):
#   python 18_it_du_lieu_va_sieu_nhieu.py
# ================================================================================================
import thiet_lap
import time
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.model_selection import train_test_split
from common import load_xy, split, contaminate, metrics, TEST_SIZE
import model_ols, model_svr, model_rf, model_gb, model_mlp, model_huber, model_hqcnn, model_tanhnet
import model_hqcnn_robust, model_tanhnet_robust

SEEDS = list(range(40, 60)); SIZES = [20, 30, 50, 80, 120, 200, 317]; LEVELS = [0, 10, 20, 30, 40, 50]
ALL = {"OLS": model_ols.fit_predict, "SVR": model_svr.fit_predict, "RF": model_rf.fit_predict, "GB": model_gb.fit_predict,
       "MLP": model_mlp.fit_predict, "Huber": model_huber.fit_predict, "HQCNN": model_hqcnn.fit_predict,
       "TanhNet": model_tanhnet.fit_predict, "HQCNN-R": model_hqcnn_robust.fit_predict, "TanhNet-R": model_tanhnet_robust.fit_predict}
SMALL = ["OLS", "SVR", "RF", "GB", "MLP", "HQCNN", "TanhNet"]

def super_noise(kind, n, rng, Xp, yp):
    if kind == "S1":
        hi = rng.random(n) < 0.5
        return np.where(hi[:, None], 5.0, 1.0) * np.ones((n, 7)), np.where(hi, 1.0, 5.0)
    idx = rng.integers(0, len(Xp), n); X = Xp[idx].copy()
    for i in range(n): X[i, rng.choice(7, 2, replace=False)] *= 10
    return X, yp[idx].copy()

def job(a):
    exp, model, seed = a; fp = ALL[model]; rows = []
    X, y = load_xy(); Xd, Xte, yd, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed)
    rng = np.random.default_rng(20_000 + seed)
    if exp == "small":
        perm = rng.permutation(len(yd))
        for n in SIZES:
            Xs, ys = Xd[perm[:n]], yd[perm[:n]]; nv = max(4, int(round(0.2 * n)))
            p = fp(Xs[nv:], ys[nv:], Xs[:nv], ys[:nv], Xte, seed=seed)
            rows.append(dict(exp=exp, model=model, rep=seed, level=n, **metrics(yte, p)))
        return rows
    Xtr, Xva, _, ytr, yva, _ = split(X, y, seed)
    Xn, yn = super_noise(exp, max(LEVELS), rng, np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    for k in LEVELS:
        a_, b_, c_, d_ = contaminate(Xtr, ytr, Xva, yva, Xn, yn, k)
        rows.append(dict(exp=exp, model=model, rep=seed, level=k, **metrics(yte, fp(a_, b_, c_, d_, Xte, seed=seed))))
    return rows

if __name__ == "__main__":
    jobs = [("small", m, s) for m in SMALL for s in SEEDS] + [(e, m, s) for e in ("S1", "S2") for m in ALL for s in SEEDS]
    jobs.sort(key=lambda j: j[1] in ("HQCNN", "HQCNN-R")); out = []
    with Pool(2) as P:
        for i, rows in enumerate(P.imap_unordered(job, jobs, chunksize=1)):
            out += rows
            if i % 20 == 0 or i == len(jobs) - 1: pd.DataFrame(out).to_csv("ket_qua_bo_sung.csv", index=False); print(f"{i+1}/{len(jobs)}", flush=True)
    print("XONG")
