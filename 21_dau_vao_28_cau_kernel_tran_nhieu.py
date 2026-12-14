# ================================================================================================
# HanoiQ-Intent | 21_dau_vao_28_cau_kernel_tran_nhieu.py
# 28 PHÁT BIỂU làm đầu vào và KERNEL LƯỢNG TỬ so với kernel RBF (mục 4)
# Cách chạy (trong thư mục này):
#   python 21_dau_vao_28_cau_kernel_tran_nhieu.py
# ================================================================================================
import thiet_lap
import sys, json, copy, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from common import load_items, construct_scores, split, metrics, FEATS, TARGET, N_ITEMS
from qsim import circuit_ops, backward, ry, rz, zzdiag, zsign, had
import model_hqcnn

SEEDS = list(range(60, 80))
IT = load_items()
ITEM_COLS = [f"{c}{i}" for c in FEATS for i in range(1, N_ITEMS[c] + 1)]
X28 = IT[ITEM_COLS].values.astype(float)
SC = construct_scores(IT)
X7, Y = SC[FEATS].values.astype(float), SC[TARGET].values.astype(float)


class AmpQNN:
    def __init__(self, L=2, c=1.0, lr=0.01, epochs=600, patience=100, batch=32, delta=1.0, seed=0):
        self.__dict__.update(locals()); del self.__dict__["self"]
        self.n = 5
        self.ops = [o for o in circuit_ops(5, L, False, "zz", True) if o[0] not in ("H", "E")]

    def _enc(self, X):
        v = np.hstack([X, np.full((len(X), 4), self.c)])
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(complex)

    def _fwd(self, psi, cw):
        n = self.n
        for op in self.ops:
            if op[0] == "Y": psi = ry(psi, op[1], cw[op[2], op[1], 0], n)
            elif op[0] == "Z": psi = rz(psi, op[1], cw[op[2], op[1], 1], n)
            else: psi = psi * np.exp(-0.5j * cw[op[3], op[1], 2] * zzdiag(op[1], op[2], n))
        return psi, (np.abs(psi) ** 2) @ zsign(n).T

    def fit(self, X, y, Xv, yv):
        r = np.random.default_rng(self.seed)
        self.mu, self.sd = y.mean(), y.std(); z, zv = (y - self.mu) / self.sd, (yv - self.mu) / self.sd
        P0, Pv = self._enc(X), self._enc(Xv)
        cw = r.normal(0, 0.1, (max(self.L, 1), 5, 3)); cw[:, :, 2] = 0
        p = {"cw": cw, "wo": r.normal(0, 0.1, 5), "bo": np.zeros(1)}
        m = {k: np.zeros_like(v) for k, v in p.items()}; v2 = copy.deepcopy(m)
        best, bp, wait, t = np.inf, copy.deepcopy(p), 0, 0
        for ep in range(self.epochs):
            idx = r.permutation(len(X))
            for s0 in range(0, len(X), self.batch):
                b = idx[s0:s0 + self.batch]
                psi, q = self._fwd(P0[b], p["cw"]); res = q @ p["wo"] + p["bo"][0] - z[b]
                dr = np.clip(res, -self.delta, self.delta) / len(b)
                g = {"wo": q.T @ dr, "bo": np.array([dr.sum()])}
                if self.L:
                    _, g["cw"] = backward(self.ops, np.zeros((len(b), 1, 5)), p["cw"], 5, psi, np.outer(dr, p["wo"]))
                else: g["cw"] = np.zeros_like(p["cw"])
                t += 1
                for k in p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]; v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    p[k] = p[k] - self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            lv = float(((self._fwd(Pv, p["cw"])[1] @ p["wo"] + p["bo"][0] - zv) ** 2).mean())
            if lv < best - 1e-5: best, bp, wait = lv, copy.deepcopy(p), 0
            else:
                wait += 1
                if wait >= self.patience: break
        self.p = bp; return self

    def predict(self, X):
        return (self._fwd(self._enc(X), self.p["cw"])[1] @ self.p["wo"] + self.p["bo"][0]) * self.sd + self.mu


def amp_fp(L, c):
    def f(Xtr, ytr, Xva, yva, Xte, seed=0):
        s = StandardScaler().fit(Xtr)
        return AmpQNN(L=L, c=c, seed=seed).fit(s.transform(Xtr), ytr, s.transform(Xva), yva).predict(s.transform(Xte))
    return f

def sk(model):
    def f(Xtr, ytr, Xva, yva, Xte, seed=0):
        return make_pipeline(StandardScaler(), model(seed)).fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])).predict(Xte)
    return f

AMP_GRID = [(L, c) for L in (1, 2, 3, 4) for c in (1.0, 3.0, 6.0)]
M28 = {
    "OLS-28": sk(lambda s: LinearRegression()),
    "Ridge-28": sk(lambda s: RidgeCV(alphas=np.logspace(-1, 3, 20))),
    "MLP-28": sk(lambda s: MLPRegressor(hidden_layer_sizes=(16, 8), solver="lbfgs", alpha=3.0, max_iter=2000, random_state=s)),
    "SVR-28": sk(lambda s: SVR(C=1.0, epsilon=0.2, gamma="scale")),
    "PCA5+OLS-28": sk(lambda s: make_pipeline(PCA(5), LinearRegression())),
    "Tiny1-28": sk(lambda s: MLPRegressor(hidden_layer_sizes=(1,), activation="tanh", solver="lbfgs", alpha=1.0, max_iter=2000, random_state=s)),
    "Tiny2-28": sk(lambda s: MLPRegressor(hidden_layer_sizes=(2,), activation="tanh", solver="lbfgs", alpha=1.0, max_iter=2000, random_state=s)),
    "AmpQNN-L0": amp_fp(0, 1.0),
    "HQCNN-28": model_hqcnn.make_fit_predict(),
    "TanhNet-28": model_hqcnn.make_fit_predict(quantum=False),
}
M7 = {"OLS-7": sk(lambda s: LinearRegression()), "HQCNN-7": model_hqcnn.make_fit_predict(),
      "TanhNet-7": model_hqcnn.make_fit_predict(quantum=False)}


def select_amp(dev_X, dev_y):
    out = []
    for L, c in AMP_GRID:
        r2 = []
        for s in range(3):
            a, b, e, ya, yb, ye = split(dev_X, dev_y, seed=100 + s)
            r2.append(metrics(ye, amp_fp(L, c)(a, ya, b, yb, e, seed=s))["R2"])
        out.append((float(np.mean(r2)), L, c))
    return sorted(out, reverse=True)


def job_h1(a):
    name, seed, cfg = a
    X = X7 if name.endswith("-7") else X28
    Xtr, Xva, Xte, ytr, yva, yte = split(X, Y, seed)
    f = amp_fp(*cfg) if name == "AmpQNN" else (M7.get(name) or M28[name])
    return dict(exp="H1", model=name, seed=seed, **metrics(yte, f(Xtr, ytr, Xva, yva, Xte, seed=seed)))


def zz_states(X, scale, reps=2, n=7):
    B = len(X); psi = np.zeros((B, 2 ** n), complex); psi[:, 0] = 1
    Z = zsign(n); x = scale * X
    ph = x @ Z
    for k in range(n):
        j = (k + 1) % n
        ph = ph + ((np.pi - x[:, k]) * (np.pi - x[:, j]))[:, None] * (Z[k] * Z[j])[None]
    for _ in range(reps):
        for k in range(n): psi = had(psi, k, n)
        psi = psi * np.exp(1j * ph)
    return psi

def rdm_feats(psi, n=7):
    out = []
    for k in range(n):
        v = psi.reshape(len(psi), 2 ** k, 2, 2 ** (n - 1 - k))
        r01 = (v[:, :, 0] * np.conj(v[:, :, 1])).sum(axis=(1, 2))
        p0 = (np.abs(v[:, :, 0]) ** 2).sum(axis=(1, 2))
        out += [2 * r01.real, -2 * r01.imag, 2 * p0 - 1]
    return np.stack(out, 1)

def sqd(A, B): return ((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T).clip(0)

def kern(kind, par, A, B):
    if kind == "RBF": return np.exp(-par * sqd(A, B))
    pa, pb = zz_states(A, par), zz_states(B, par)
    if kind == "QK": return np.abs(pa @ np.conj(pb).T) ** 2
    fa, fb = rdm_feats(pa), rdm_feats(pb)
    return np.exp(-sqd(fa, fb) / np.median(sqd(fa, fa)[np.triu_indices(len(fa), 1)]))

KPAR = {"RBF": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3], "QK": [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8], "PQK": [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]}
ALPHAS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]

def krr(K, y, Ks, a):
    mu = y.mean(); return Ks @ np.linalg.solve(K + a * np.eye(len(K)), y - mu) + mu

def job_h2(a):
    kind, seed = a
    Xtr, Xva, Xte, ytr, yva, yte = split(X7, Y, seed)
    s = StandardScaler().fit(Xtr); Xd, yd, Xt = s.transform(np.vstack([Xtr, Xva])), np.concatenate([ytr, yva]), s.transform(Xte)
    best = (np.inf, None, None)
    for par in KPAR[kind]:
        Kd = kern(kind, par, Xd, Xd); err = np.zeros(len(ALPHAS))
        for tr, va in KFold(5, shuffle=True, random_state=seed).split(Xd):
            for i, al in enumerate(ALPHAS):
                err[i] += ((krr(Kd[np.ix_(tr, tr)], yd[tr], Kd[np.ix_(va, tr)], al) - yd[va]) ** 2).sum()
        i = int(err.argmin())
        if err[i] < best[0]: best = (err[i], par, ALPHAS[i])
    _, par, al = best
    p = krr(kern(kind, par, Xd, Xd), yd, kern(kind, par, Xt, Xd), al)
    return dict(exp="H2", model="KRR-" + kind, seed=seed, par=par, alpha=al, **metrics(yte, p))

def geometry():
    Xs = StandardScaler().fit_transform(X7); N = len(Xs); z = (Y - Y.mean()) / Y.std(); out = {"N": N, "sqrtN": float(np.sqrt(N))}
    def norm(K): return K * N / np.trace(K)
    def msqrt(K):
        w, V = np.linalg.eigh(K); return (V * np.sqrt(w.clip(0))) @ V.T
    Ks = {f"RBF({g})": norm(kern("RBF", g, Xs, Xs)) for g in (0.03, 0.1)}
    for kind in ("QK", "PQK"):
        for par in (0.1, 0.2, 0.4, 0.8): Ks[f"{kind}({par})"] = norm(kern(kind, par, Xs, Xs))
    lam = 1e-3 * N / N
    for k, K in Ks.items():
        out[f"s_K {k}"] = float(z @ np.linalg.solve(K + 0.1 * np.eye(N), z))
    KC = Ks["RBF(0.03)"]; KCi = np.linalg.inv(KC + lam * np.eye(N))
    for k, K in Ks.items():
        if k.startswith("RBF(0.03"): continue
        S = msqrt(K); out[f"g(RBF||{k})"] = float(np.sqrt(np.linalg.eigvalsh(S @ KCi @ S).max()))
    return out


def alpha_cr(M):
    k = M.shape[1]; return k / (k - 1) * (1 - M.var(axis=0, ddof=1).sum() / M.sum(axis=1).var(ddof=1))

def job_h3(seed):
    Xtr, Xva, Xte, ytr, yva, yte = split(X7, Y, seed)
    Xd, yd = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]); rows = []
    ols = make_pipeline(StandardScaler(), LinearRegression()).fit(Xd, yd); p = ols.predict(Xte)
    rows.append(("OLS", metrics(yte, p)["R2"]))
    q = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                      RidgeCV(alphas=np.logspace(-1, 4, 30))).fit(Xd, yd)
    rows.append(("Bac2+tuong tac (Ridge)", metrics(yte, q.predict(Xte))["R2"]))
    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.03, max_depth=2, subsample=0.8,
                                   random_state=seed).fit(Xd, yd - ols.predict(Xd))
    rows.append(("OLS + GB hoc phan du", metrics(yte, p + gb.predict(Xte))["R2"]))
    return [dict(exp="H3", model=m, seed=seed, R2=r) for m, r in rows]

def ceiling():
    o = {}
    yi = IT[[f"YDMS{i}" for i in range(1, 5)]].values
    o["alpha_YDMS"] = float(alpha_cr(yi))
    o["alpha_X"] = {c: float(alpha_cr(IT[[f"{c}{i}" for i in range(1, N_ITEMS[c] + 1)]].values)) for c in FEATS}
    sb = []
    for a, b in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        r = np.corrcoef(yi[:, a].mean(1), yi[:, b].mean(1))[0, 1]; sb.append(2 * r / (1 + r))
    o["split_half_SB_YDMS"] = float(np.mean(sb))
    Xs = StandardScaler().fit_transform(X7); n = len(Y)
    A = np.column_stack([np.ones(n), Xs]); b = np.linalg.lstsq(A, Y, rcond=None)[0]; f = A @ b; rss0 = ((Y - f) ** 2).sum()
    o["R2_in_sample_OLS"] = float(1 - rss0 / ((Y - Y.mean()) ** 2).sum())
    def ftest(extra, name):
        A1 = np.column_stack([A, extra]); r1 = ((Y - A1 @ np.linalg.lstsq(A1, Y, rcond=None)[0]) ** 2).sum()
        q, df = extra.shape[1], n - A1.shape[1]; F = ((rss0 - r1) / q) / (r1 / df)
        o[name] = dict(F=float(F), df1=q, df2=int(df), p=float(stats.f.sf(F, q, df)),
                       R2=float(1 - r1 / ((Y - Y.mean()) ** 2).sum()))
    ftest(np.column_stack([f ** 2, f ** 3]), "RESET (y^2, y^3)")
    P = PolynomialFeatures(2, include_bias=False).fit_transform(Xs)[:, 7:]
    ftest(P, "28 so hang bac hai va tuong tac")
    return o


def ctt(d, ntr=317, nte=80):
    d = np.asarray(d); J = len(d); se = np.sqrt((1 / J + nte / ntr) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else 0.0
    return float(d.mean()), float(2 * stats.t.sf(abs(t), J - 1))


if __name__ == "__main__":
    t0 = time.time(); res = {}
    res["H3_ceiling"] = ceiling(); print(json.dumps(res["H3_ceiling"], indent=1, ensure_ascii=False), flush=True)
    res["H2_geometry"] = geometry(); print(json.dumps(res["H2_geometry"], indent=1), flush=True)
    Xtr, Xva, Xte, ytr, yva, yte = split(X28, Y, 42)
    sel = select_amp(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    res["H1_amp_selection"] = sel; cfg = (sel[0][1], sel[0][2]); print("AmpQNN chon", sel, flush=True)
    jobs1 = [(m, s, cfg) for s in SEEDS for m in list(M7) + list(M28) + ["AmpQNN"]]
    with Pool(2) as pool:
        rows = pool.map(job_h1, jobs1, chunksize=1)
        rows += pool.map(job_h2, [(k, s) for s in SEEDS for k in KPAR], chunksize=1)
        for r in pool.map(job_h3, SEEDS): rows += r
    df = pd.DataFrame(rows); df.to_csv("ket_qua_huong_moi.csv", index=False, encoding="utf-8-sig")
    piv = df.pivot_table(index="seed", columns="model", values="R2")
    res["mean_R2"] = {m: [float(piv[m].mean()), float(piv[m].std(ddof=1))] for m in piv.columns}
    cmp = {}
    for a, others in (("AmpQNN", ["AmpQNN-L0", "OLS-28", "Ridge-28", "MLP-28", "Tiny1-28", "Tiny2-28", "PCA5+OLS-28", "OLS-7", "HQCNN-7"]),
                      ("HQCNN-28", ["TanhNet-28", "Ridge-28", "HQCNN-7"]), ("HQCNN-7", ["TanhNet-7", "OLS-7"]),
                      ("KRR-QK", ["KRR-RBF"]), ("KRR-PQK", ["KRR-RBF"]),
                      ("Bac2+tuong tac (Ridge)", ["OLS"]), ("OLS + GB hoc phan du", ["OLS"])):
        for b in others: cmp[f"{a} - {b}"] = ctt(piv[a] - piv[b])
    res["paired"] = cmp
    res["kernel_choices"] = df[df.exp == "H2"].groupby("model")[["par", "alpha"]].agg(lambda s: s.value_counts().index[0]).to_dict()
    json.dump(res, open("tong_hop_huong_moi.json", "w"), indent=1, ensure_ascii=False)
    for m, (a, s) in sorted(res["mean_R2"].items(), key=lambda kv: -kv[1][0]): print(f"{m:26s} {a:+.3f} ± {s:.3f}")
    for k, (d, p) in cmp.items(): print(f"  {k:40s} {d:+.3f} p={p:.3f}")
    print("XONG", round(time.time() - t0), "s")
