# ================================================================================================
# HanoiQ-Intent | 22_vuong_viu.py
# (PHỤ, không dùng trong bài PeerJ) vướng víu và thông tin tương hỗ của báo cáo đề tài; Hình 3 của bài dùng tuong_tac.py
# Cách chạy (trong thư mục này):
#   python 22_vuong_viu.py
# ================================================================================================
import thiet_lap
import copy, json, time, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from common import load_xy, split, metrics, FEATS
from qsim import ry, rz, had, zzdiag, zsign, dry, drz

N, L = 7, 2
PAIRS = list(itertools.combinations(range(N), 2))
SEEDS = list(range(80, 100))
X, Y = load_xy()
I_NT, I_DG = FEATS.index("NT"), FEATS.index("DG")


def make_targets():
    Z = StandardScaler().fit_transform(X); ols = LinearRegression().fit(Z, Y); lin = ols.predict(Z)
    sd_res = (Y - lin).std(); inter = Z[:, I_NT] * Z[:, I_DG]; inter = (inter - inter.mean()) / inter.std()
    rng = np.random.default_rng(2026); eps = rng.normal(0, sd_res, len(Y)); T = {"THAT": Y}
    for name, share in (("CAY-YEU", 0.05), ("CAY-MANH", 0.20)):
        base = lin.var() + sd_res ** 2; beta = np.sqrt(share * base / (1 - share))
        T[name] = lin + beta * inter + eps
    return T
TARGETS = make_targets()


class QInter:
    def __init__(self, entangle=True, lr=0.01, epochs=600, patience=100, batch=32, delta=1.0, seed=0):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _fwd(self, Xs, p, keep=False):
        ang = (np.pi / 2) * np.tanh(Xs * p["w"] + p["b"]); B = len(Xs)
        psi = np.zeros((B, 2 ** N), complex); psi[:, 0] = 1
        for k in range(N): psi = had(psi, k, N)
        for k in range(N): psi = ry(psi, k, ang[:, k], N)
        for l in range(L):
            if self.entangle:
                ph = sum(p["g"][l, i] * zzdiag(a, b, N) for i, (a, b) in enumerate(PAIRS))
                psi = psi * np.exp(-0.5j * ph)
            for k in range(N): psi = rz(psi, k, p["z"][l, k], N)
            for k in range(N): psi = ry(psi, k, p["y"][l, k], N)
        q = (np.abs(psi) ** 2) @ zsign(N).T
        return q @ p["wo"] + p["bo"][0], (psi, q, ang)

    def _grad(self, Xs, z, p):
        out, (psi, q, ang) = self._fwd(Xs, p); r = out - z
        dr = np.clip(r, -self.delta, self.delta) / len(z)
        g = {"wo": q.T @ dr, "bo": np.array([dr.sum()]), "g": np.zeros_like(p["g"]),
             "z": np.zeros_like(p["z"]), "y": np.zeros_like(p["y"])}
        G = (np.outer(dr, p["wo"]) @ zsign(N)) * psi
        for l in reversed(range(L)):
            for k in reversed(range(N)):
                g["y"][l, k] = dry(G, psi, k, N).sum(); psi = ry(psi, k, -p["y"][l, k], N); G = ry(G, k, -p["y"][l, k], N)
            for k in reversed(range(N)):
                g["z"][l, k] = drz(G, psi, k, N).sum(); psi = rz(psi, k, -p["z"][l, k], N); G = rz(G, k, -p["z"][l, k], N)
            if self.entangle:
                for i, (a, b) in enumerate(PAIRS):
                    g["g"][l, i] = np.imag(np.conj(G) * zzdiag(a, b, N) * psi).sum()
                ph = np.exp(0.5j * sum(p["g"][l, i] * zzdiag(a, b, N) for i, (a, b) in enumerate(PAIRS)))
                psi = psi * ph; G = G * ph
        dang = np.zeros_like(ang)
        for k in reversed(range(N)):
            dang[:, k] = dry(G, psi, k, N); psi = ry(psi, k, -ang[:, k], N); G = ry(G, k, -ang[:, k], N)
        da = dang * (np.pi / 2) * (1 - np.tanh(Xs * p["w"] + p["b"]) ** 2)
        g["w"] = (da * Xs).sum(0); g["b"] = da.sum(0)
        return g

    def fit(self, Xs, y, Xv, yv):
        r = np.random.default_rng(self.seed); self.mu, self.sd = y.mean(), y.std()
        z, zv = (y - self.mu) / self.sd, (yv - self.mu) / self.sd
        p = {"w": r.normal(1, 0.1, N), "b": np.zeros(N), "g": np.zeros((L, len(PAIRS))),
             "z": r.normal(0, 0.1, (L, N)), "y": r.normal(0, 0.1, (L, N)), "wo": r.normal(0, 0.1, N), "bo": np.zeros(1)}
        m = {k: np.zeros_like(v) for k, v in p.items()}; v2 = copy.deepcopy(m)
        best, bp, wait, t = np.inf, copy.deepcopy(p), 0, 0
        for ep in range(self.epochs):
            idx = r.permutation(len(Xs))
            for s0 in range(0, len(Xs), self.batch):
                b = idx[s0:s0 + self.batch]; g = self._grad(Xs[b], z[b], p); t += 1
                for k in p:
                    if k == "g" and not self.entangle: continue
                    m[k] = 0.9 * m[k] + 0.1 * g[k]; v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    p[k] = p[k] - self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            lv = float(((self._fwd(Xv, p)[0] - zv) ** 2).mean())
            if lv < best - 1e-5: best, bp, wait = lv, copy.deepcopy(p), 0
            else:
                wait += 1
                if wait >= self.patience: break
        self.p = bp; return self

    def predict(self, Xs): return self._fwd(Xs, self.p)[0] * self.sd + self.mu

    def mutual_info(self, Xs):
        psi = self._fwd(Xs, self.p)[1][0].reshape((len(Xs),) + (2,) * N)
        def ent(axes):
            A = np.moveaxis(psi, [a + 1 for a in axes], range(1, len(axes) + 1)).reshape(len(Xs), 2 ** len(axes), -1)
            w = np.linalg.eigvalsh(A @ np.conj(A.transpose(0, 2, 1))).clip(1e-12, 1)
            return -(w * np.log2(w)).sum(1)
        S1 = [ent([k]) for k in range(N)]; M = np.zeros((N, N))
        for a, b in PAIRS: M[a, b] = M[b, a] = (S1[a] + S1[b] - ent([a, b])).mean()
        return M


def job(a):
    tname, seed, init = a
    y = TARGETS[tname]; Xtr, Xva, Xte, ytr, yva, yte = split(X, y, seed)
    sc = StandardScaler().fit(Xtr); A, B, C = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    rows, mi, gam = [], None, None
    for name, ent in (("Q-vuong-viu", True), ("Q-cong-tinh", False)):
        if init != seed and not ent: continue
        m = QInter(entangle=ent, seed=init).fit(A, ytr, B, yva)
        rows.append(dict(target=tname, seed=seed, init=init, model=name, R2=metrics(yte, m.predict(C))["R2"]))
        if ent:
            mi = m.mutual_info(C); gam = np.abs(m.p["g"]).sum(0)
    if init == seed:
        Xd, yd = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
        cl = {"OLS": make_pipeline(StandardScaler(), LinearRegression()),
              "OLS+tuong tac (Ridge)": make_pipeline(StandardScaler(), PolynomialFeatures(2, interaction_only=True, include_bias=False),
                                                     StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30))),
              "GradientBoosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.03, max_depth=2, subsample=0.8, random_state=seed)}
        for n, mdl in cl.items():
            rows.append(dict(target=tname, seed=seed, init=init, model=n, R2=metrics(yte, mdl.fit(Xd, yd).predict(Xte))["R2"]))
    return rows, (tname, seed, init), mi, gam


def classical_inter(y):
    Z = StandardScaler().fit_transform(X); P = np.column_stack([Z[:, a] * Z[:, b] for a, b in PAIRS])
    A = np.column_stack([np.ones(len(y)), Z, P]); b = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ b; s2 = res @ res / (len(y) - A.shape[1]); se = np.sqrt(s2 * np.diag(np.linalg.inv(A.T @ A)))
    return np.abs(b / se)[8:]

def ctt(d, ntr=317, nte=80):
    d = np.asarray(d); se = np.sqrt((1 / len(d) + nte / ntr) * d.var(ddof=1))
    return float(d.mean()), float(2 * stats.t.sf(abs(d.mean() / se), len(d) - 1))

def vec(M): return np.array([M[a, b] for a, b in PAIRS])


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(t, s, s) for t in TARGETS for s in SEEDS]
    jobs += [(t, 80, 1000 + i) for t in TARGETS for i in range(10)]
    with Pool(2) as pool: out = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame([r for o in out for r in o[0]]); df.to_csv("ket_qua_vuong_viu.csv", index=False, encoding="utf-8-sig")
    res, save = {}, {}
    iNTDG = PAIRS.index((min(I_NT, I_DG), max(I_NT, I_DG)))
    for t in TARGETS:
        main = df[(df.target == t) & (df.seed == df.init)].pivot_table(index="seed", columns="model", values="R2")
        r = {"R2": {m: [float(main[m].mean()), float(main[m].std(ddof=1))] for m in main.columns}}
        r["paired"] = {f"Q-vuong-viu - {o}": ctt(main["Q-vuong-viu"] - main[o]) for o in main.columns if o != "Q-vuong-viu"}
        r["paired"]["OLS+tuong tac (Ridge) - OLS"] = ctt(main["OLS+tuong tac (Ridge)"] - main["OLS"])
        MIs = [o[2] for o in out if o[1][0] == t and o[1][1] == o[1][2]]
        MIi = [o[2] for o in out if o[1][0] == t and o[1][2] >= 1000]
        Gs = [o[3] for o in out if o[1][0] == t and o[1][1] == o[1][2]]
        def stab(Ms):
            c = [stats.spearmanr(vec(a), vec(b))[0] for a, b in itertools.combinations(Ms, 2)]; return float(np.nanmean(c))
        mean = np.mean(MIs, 0); save[t] = mean; save[t + "_gamma"] = np.mean(Gs, 0)
        r["MI_trung_binh_moi_cap"] = float(vec(mean).mean()); r["MI_max"] = float(vec(mean).max())
        r["on_dinh_giua_cac_lan_chia"] = stab(MIs); r["on_dinh_giua_cac_khoi_tao"] = stab(MIi)
        r["hang_cap_NT_DG_trung_binh"] = float(np.mean([(vec(M) > vec(M)[iNTDG]).sum() + 1 for M in MIs]))
        r["so_lan_NT_DG_dung_dau"] = int(sum(vec(M).argmax() == iNTDG for M in MIs))
        r["hang_NT_DG_theo_gamma"] = float(np.mean([(g > g[iNTDG]).sum() + 1 for g in Gs]))
        tc = classical_inter(TARGETS[t]); save[t + "_t"] = tc
        r["spearman_MI_vs_|t|_co_dien"] = [float(v) for v in stats.spearmanr(vec(mean), tc)]
        r["|t|_co_dien_NT_DG"] = float(tc[iNTDG]); r["so_cap_|t|>1.96"] = int((tc > 1.96).sum())
        res[t] = r
    np.savez("vuong_viu_mi.npz", **save)
    json.dump(res, open("tong_hop_vuong_viu.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False)); print("XONG", round(time.time() - t0), "s")
