# ================================================================================================
# HanoiQ-Intent | model_hqcnn.py
# MÔ HÌNH HQCNN (và TanhNet khi quantum=False): mã hóa tanh, mạch 7 qubit, huấn luyện Adam + Huber, dừng sớm
# ================================================================================================
import thiet_lap
import copy
import numpy as np
from sklearn.preprocessing import StandardScaler
from qsim import circuit_ops, forward, backward
from common import run_clean

NAME = "HQCNN"
LTS_FACTOR = 0.6072
CONFIG = dict(n_qubits=7, n_layers=2, entangler="zz", reupload=False, loss="huber", delta=1.0,
              lr=0.003, epochs=600, patience=100, batch=32)


class HQCNN:
    def __init__(self, n_qubits=7, n_layers=2, entangler="zz", reupload=False, use_rz=True,
                 loss="huber", delta=1.0, l2=0.0, lr=0.003, epochs=600, patience=100, batch=32,
                 min_delta=1e-5, quantum=True, act="tanh", robust=False, c_huber=1.345, trim=0.75, seed=0,
                 robust_delta=None, robust_val=None, val_huber=False):
        self.__dict__.update(locals()); del self.__dict__["self"]
        if robust_delta is None: self.robust_delta = robust
        if robust_val is None: self.robust_val = robust
        self.ops = circuit_ops(n_qubits, n_layers, reupload, entangler, use_rz)

    def _init(self, d):
        r = np.random.default_rng(self.seed); n, L = self.n_qubits, self.n_layers
        p = {"W": r.normal(0, 0.1, (n, d)), "b": np.zeros(n)}
        if self.quantum:
            p["cw"] = r.normal(0, 0.1, (L, n, 3))
            self.mask = np.ones((L, n, 3))
            self.mask[:, :, 1] = float(self.use_rz)
            self.mask[:, :, 2] = float(self.entangler == "zz")
            if self.entangler == "zz":
                p["cw"][:, :, 2] = 0.0
            p["cw"] *= self.mask
            if self.reupload:
                p["s"] = np.ones((L, n))
        p["wo"] = r.normal(0, 0.1, n); p["bo"] = np.zeros(1)
        self.p = p

    def n_params(self):
        k = sum(v.size for name, v in self.p.items() if name != "cw")
        return int(k + (self.mask.sum() if self.quantum else 0))

    def _fwd(self, X, p):
        a = X @ p["W"].T + p["b"]
        c = {"a": a, "t": np.tanh(a) if (self.quantum or self.act == "tanh") else np.maximum(a, 0)}
        if self.quantum:
            s = p["s"] if "s" in p else np.ones((self.n_layers, self.n_qubits))
            c["ang"] = (np.pi / 2) * c["t"][:, None, :] * s[None]
            c["psi"], c["q"] = forward(self.ops, c["ang"], p["cw"], self.n_qubits)
        else:
            c["q"] = c["t"]
        return c["q"] @ p["wo"] + p["bo"][0], c

    def _lossgrad(self, X, z, p):
        out, c = self._fwd(X, p); r = out - z; B = len(z)
        if self.loss == "huber":
            a, d = np.abs(r), self.delta_t
            L = np.where(a <= d, 0.5 * r * r, d * (a - 0.5 * d)).mean(); dr = np.clip(r, -d, d) / B
        else:
            L = (r * r).mean(); dr = 2 * r / B
        g = {"wo": c["q"].T @ dr, "bo": np.array([dr.sum()])}
        dq = np.outer(dr, p["wo"])
        if self.quantum:
            dang, g["cw"] = backward(self.ops, c["ang"], p["cw"], self.n_qubits, c["psi"], dq)
            s = p["s"] if "s" in p else np.ones((self.n_layers, self.n_qubits))
            if "s" in p: g["s"] = (np.pi / 2) * (dang * c["t"][:, None, :]).sum(0)
            dt = (np.pi / 2) * (dang * s[None]).sum(1)
        else:
            dt = dq
        da = dt * ((1 - c["t"] ** 2) if (self.quantum or self.act == "tanh") else (c["a"] > 0))
        g["W"] = da.T @ X; g["b"] = da.sum(0)
        if self.l2:
            for k in ("W", "cw", "wo"):
                if k in p: L += self.l2 * (p[k] ** 2).sum(); g[k] = g[k] + 2 * self.l2 * p[k]
        return L, g

    def fit(self, X, y, Xv, yv):
        self.mu, self.sd = y.mean(), y.std()
        z, zv = (y - self.mu) / self.sd, (yv - self.mu) / self.sd
        self.delta_t = self.delta
        self._init(X.shape[1]); p = self.p
        m = {k: np.zeros_like(v) for k, v in p.items()}; v2 = copy.deepcopy(m)
        r = np.random.default_rng(self.seed + 1000)
        best, bp, wait, t = np.inf, copy.deepcopy(p), 0, 0
        bs = self.batch or len(X); self.history = []
        for ep in range(self.epochs):
            if self.robust_delta:
                r2 = np.sort((self._fwd(X, p)[0] - z) ** 2)[: int(np.ceil(self.trim * len(z)))]
                self.delta_t = max(self.c_huber * np.sqrt(r2.mean()) / LTS_FACTOR, 1e-3)
            idx = r.permutation(len(X))
            for s0 in range(0, len(X), bs):
                b = idx[s0:s0 + bs]; _, g = self._lossgrad(X[b], z[b], p); t += 1
                for k in p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]; v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    p[k] = p[k] - self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            rv = self._fwd(Xv, p)[0] - zv
            if self.val_huber:
                a = np.abs(rv); lv = float(np.where(a <= self.delta, 0.5 * rv ** 2, self.delta * (a - 0.5 * self.delta)).mean())
            else:
                lv = (float(np.sort(rv ** 2)[: int(np.ceil(self.trim * len(rv)))].mean()) if self.robust_val
                      else float((rv ** 2).mean()))
            self.history.append(lv)
            if lv < best - self.min_delta:
                best, bp, wait, self.best_epoch = lv, copy.deepcopy(p), 0, ep + 1
            else:
                wait += 1
                if wait >= self.patience: break
        self.p, self.epochs_run = bp, ep + 1
        return self

    def predict(self, X):
        return self._fwd(X, self.p)[0] * self.sd + self.mu


def make_fit_predict(**override):
    cfg = {**CONFIG, **override}
    def fit_predict(Xtr, ytr, Xva, yva, Xte, seed=0, return_model=False):
        sc = StandardScaler().fit(Xtr)
        m = HQCNN(seed=seed, **cfg).fit(sc.transform(Xtr), ytr, sc.transform(Xva), yva)
        p = m.predict(sc.transform(Xte))
        return (p, m) if return_model else p
    return fit_predict

fit_predict = make_fit_predict()

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
