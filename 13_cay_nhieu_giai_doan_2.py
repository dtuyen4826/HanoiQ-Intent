# ================================================================================================
# HanoiQ-Intent | 13_cay_nhieu_giai_doan_2.py
# Cấy phiếu mâu thuẫn/ngẫu nhiên trên 20 lần chia; tạo ket_qua_cay_nhieu_gd2.csv cho 23_doi_chieu_ly_thuyet.py (mục 3.4)
# Cách chạy (trong thư mục này):
#   python 13_cay_nhieu_giai_doan_2.py
# ================================================================================================
import thiet_lap
import time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_xy, split, make_noise_rows, contaminate, metrics
import model_ols, model_svr, model_rf, model_gb, model_mlp, model_huber
import model_hqcnn, model_hqcnn_robust, model_tanhnet_robust, model_relunet_robust

LEVELS = list(range(0, 101, 10))
SPLIT_SEEDS = list(range(20, 40))
ALL = {"OLS": model_ols.fit_predict, "SVR": model_svr.fit_predict, "RF": model_rf.fit_predict,
       "GB": model_gb.fit_predict, "MLP": model_mlp.fit_predict, "Huber": model_huber.fit_predict,
       "HQCNN-R": model_hqcnn_robust.fit_predict, "TanhNet-R": model_tanhnet_robust.fit_predict,
       "ReLUNet-R": model_relunet_robust.fit_predict, "HQCNN": model_hqcnn.fit_predict}
N_REP = {"HQCNN": 10}


def job(a):
    model, kind, r = a
    seed = SPLIT_SEEDS[r]
    X, y = load_xy(); Xtr, Xva, Xte, ytr, yva, yte = split(X, y, seed)
    rng = np.random.default_rng(10_000 + seed)
    Xn, yn = make_noise_rows(kind, max(LEVELS), rng, np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    xi = np.random.default_rng(777 + seed).normal(0, 0.1, Xte.shape)
    fp = ALL[model]; rows = []
    for k in LEVELS:
        a_, b_, c_, d_ = contaminate(Xtr, ytr, Xva, yva, Xn, yn, k)
        ntr_noise = len(a_) - len(Xtr)
        big = np.vstack([Xte, Xte + xi, a_]); t = time.time()
        p = fp(a_, b_, c_, d_, big, seed=seed); sec = time.time() - t
        nt = len(yte); pt, pp, ptr = p[:nt], p[nt:2 * nt], p[2 * nt:]
        e_tr = np.abs(ptr - b_)
        rows.append(dict(model=model, kind=kind, rep=seed, level=k, sec=sec, **metrics(yte, pt),
                         sens=float(np.abs(pp - pt).mean() / np.linalg.norm(xi, axis=1).mean()),
                         mae_clean_train=float(e_tr[:len(Xtr)].mean()),
                         mae_noise_train=float(e_tr[len(Xtr):].mean()) if ntr_noise else np.nan))
    return rows


if __name__ == "__main__":
    jobs = [(m, k, r) for k in ("contra", "random") for m in ALL for r in range(N_REP.get(m, len(SPLIT_SEEDS)))]
    jobs.sort(key=lambda j: (j[0] == "HQCNN", j[1] != "contra"))
    out = []
    with Pool(2) as P:
        for i, rows in enumerate(P.imap_unordered(job, jobs, chunksize=1)):
            out += rows
            if i % 20 == 0 or i == len(jobs) - 1:
                pd.DataFrame(out).to_csv("ket_qua_cay_nhieu_gd2.csv", index=False); print(f"{i + 1}/{len(jobs)}", flush=True)
    print("XONG")
