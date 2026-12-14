# ================================================================================================
# HanoiQ-Intent | 23_doi_chieu_ly_thuyet.py
# ĐỐI CHIẾU MỆNH ĐỀ 1, 3, 4 với thực nghiệm (mục 3.4)
# Cách chạy (trong thư mục này):
#   python 23_doi_chieu_ly_thuyet.py
# ================================================================================================
import thiet_lap
import json, numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from common import load_xy, split, make_noise_rows, contaminate, metrics
from model_hqcnn import HQCNN, CONFIG, make_fit_predict

X, Y = load_xy(); SEEDS = list(range(20, 40)); LEVELS = list(range(0, 101, 10))

def r2(y, p): return metrics(y, p)["R2"]

def job_A(seed):
    Xtr, Xva, Xte, ytr, yva, yte = split(X, Y, seed); sc = StandardScaler().fit(Xtr)
    rng = np.random.default_rng(seed); Xc = Xte.copy()
    for i in range(len(Xc)): Xc[i, rng.choice(7, 2, replace=False)] *= 10
    out = {}
    for name, q in (("HQCNN", True), ("TanhNet", False)):
        m = HQCNN(seed=seed, **{**CONFIG, "quantum": q}).fit(sc.transform(Xtr), ytr, sc.transform(Xva), yva)
        d = np.abs(m.predict(sc.transform(Xc)) - m.predict(sc.transform(Xte)))
        out[name] = dict(bound=float(2 * np.abs(m.p["wo"]).sum() * m.sd), max=float(d.max()), mean=float(d.mean()))
        if q: out["gamma_abs"] = float(np.abs(m.p["cw"][:, :, 2]).mean())
    o = LinearRegression().fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    d = np.abs(o.predict(Xc) - o.predict(Xte)); out["OLS"] = dict(max=float(d.max()), mean=float(d.mean()))
    return out

def huber_fit(A, y, delta, it=200):
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(it):
        r = y - A @ b; w = np.minimum(1, delta / np.maximum(np.abs(r), 1e-12))
        b = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y))
    return b

def job_BC(seed):
    Xtr, Xva, Xte, ytr, yva, yte = split(X, Y, seed)
    Xd, yd = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    rng = np.random.default_rng(10_000 + seed); Xn, yn = make_noise_rows("contra", 100, rng, Xd, yd)
    ols = LinearRegression().fit(Xd, yd); f = ols.predict(Xte); res = yd - ols.predict(Xd)
    A1 = lambda M: np.c_[np.ones(len(M)), M]
    delta = 1.345 * res.std(); b0 = huber_fit(A1(Xd), yd, delta); rows = []
    for k in LEVELS:
        eps = k / (len(yd) + k)
        pred_mse = r2(yte, (1 - 2 * eps) * f + 6 * eps)
        Xc, yc = np.vstack([Xd, Xn[:k]]), np.concatenate([yd, yn[:k]])
        bh = huber_fit(A1(Xc), yc, delta); shift_obs = float((A1(Xte) @ b0 - A1(Xte) @ bh).mean())
        lo, hi = 0.0, 5.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if (1 - eps) * np.clip(res + mid, -delta, delta).mean() < eps * delta: lo = mid
            else: hi = mid
        rows.append(dict(seed=seed, k=k, eps=eps, R2_pred_mse=pred_mse, shift_mse_theory=2 * eps * (f.mean() - 3),
                         shift_ols_obs=float((f - LinearRegression().fit(Xc, yc).predict(Xte)).mean()),
                         shift_huber_theory=lo, shift_huber_obs=shift_obs, delta=delta,
                         R2_huber_fixed=r2(yte, A1(Xte) @ bh)))
    return rows

def job_D(a):
    r, seed = a
    Xtr, Xva, Xte, ytr, yva, yte = split(X, Y, seed); sc = StandardScaler().fit(Xtr)
    m = HQCNN(seed=r, **{**CONFIG, "entangler": "none"}).fit(sc.transform(Xtr), ytr, sc.transform(Xva), yva)
    z = (m.predict(sc.transform(Xte)) - m.mu) / m.sd; b0 = m.p["bo"][0]; G = 2 + 2 * m.n_layers
    return [dict(seed=seed, p=p, R2_pred=r2(yte, (b0 + (1 - p) ** G * (z - b0)) * m.sd + m.mu)) for p in (0, 0.01, 0.03, 0.05, 0.07, 0.09)]

def job_E(a):
    name, rd, rv, seed = a
    Xtr, Xva, Xte, ytr, yva, yte = split(X, Y, seed)
    rng = np.random.default_rng(10_000 + seed)
    Xn, yn = make_noise_rows("contra", 100, rng, np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    fp = make_fit_predict(robust_delta=rd, robust_val=rv); rows = []
    for k in (0, 50, 100):
        a_, b_, c_, d_ = contaminate(Xtr, ytr, Xva, yva, Xn, yn, k)
        rows.append(dict(variant=name, seed=seed, k=k, R2=r2(yte, fp(a_, b_, c_, d_, Xte, seed=seed))))
    return rows

if __name__ == "__main__":
    res = {}
    with Pool(2) as P:
        A = P.map(job_A, SEEDS); BC = [r for rr in P.map(job_BC, SEEDS) for r in rr]
        D = [r for rr in P.map(job_D, list(enumerate([42] + list(range(1, 20))))) for r in rr]
        V = [("delta co dinh + dung som MSE", False, False), ("delta thich nghi + dung som MSE", True, False),
             ("delta co dinh + dung som cat tia", False, True), ("delta thich nghi + dung som cat tia", True, True)]
        E = [r for rr in P.map(job_E, [(n, a, b, s) for n, a, b in V for s in SEEDS[:10]], chunksize=1) for r in rr]
    res["A"] = {m: {k: float(np.mean([a[m][k] for a in A])) for k in A[0][m]} for m in ("HQCNN", "TanhNet", "OLS")}
    res["A"]["HQCNN"]["max_over_all"] = float(max(a["HQCNN"]["max"] for a in A)); res["A"]["OLS"]["max_over_all"] = float(max(a["OLS"]["max"] for a in A))
    res["A"]["so_lan_vi_pham_can"] = int(sum(a[m]["max"] > a[m]["bound"] for a in A for m in ("HQCNN", "TanhNet")))
    res["gamma_abs_mean"] = float(np.mean([a["gamma_abs"] for a in A]))
    bc = pd.DataFrame(BC).groupby("k").mean().drop(columns="seed")
    g2 = pd.read_csv("ket_qua_cay_nhieu_gd2.csv"); g2 = g2[g2.kind == "contra"]
    for m in ("OLS", "Huber", "SVR", "HQCNN-R", "TanhNet-R", "MLP"): bc["R2_obs_" + m] = g2[g2.model == m].groupby("level").R2.mean()
    res["BC"] = bc.reset_index().to_dict("records")
    d = pd.DataFrame(D).groupby("p").R2_pred.mean(); hw = pd.read_csv("ket_qua_nhieu_luong_tu.csv")
    obs = hw.pivot_table(index="p", columns="arch", values="R2_raw")
    res["D"] = [dict(p=p, R2_pred_khong_vuong_viu=float(d[p]), **{a: float(obs.loc[p, a]) for a in obs.columns}) for p in d.index]
    e = pd.DataFrame(E); res["E"] = e.pivot_table(index="variant", columns="k", values="R2").round(4).reset_index().to_dict("records")
    json.dump(res, open("tong_hop_ly_thuyet.json", "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
