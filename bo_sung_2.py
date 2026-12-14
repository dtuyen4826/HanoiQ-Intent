# ================================================================================================
# HanoiQ-Intent | bo_sung_2.py
# PHÂN TÍCH BỔ SUNG 2: cắt bỏ trên 20 lần chia, dừng sớm theo mất mát Huber, IsingZZ phân rã CNOT–RZ–CNOT (mục 3.5, 4)
# Cách chạy (trong thư mục này):
#   python bo_sung_2.py cat-bo --so-loi 4
#   python bo_sung_2.py dung-som-huber --so-loi 4
#   python bo_sung_2.py D-phan-ra --so-loi 4
# ================================================================================================
import sys, pathlib, argparse
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
import chay_lai as C
import bo_sung as B
from model_hqcnn import HQCNN, CONFIG
from qsim import ry, rz, had, cnot, zzdiag, zsign
from qsim_noisy import depol, forward_noisy
OUT = B.OUT; SEEDS = C.SEEDS

ABL = {"HQCNN MSE": dict(loss="mse"), "HQCNN khong vuong viu": dict(entangler="none"),
       "HQCNN ban xuat phat": dict(entangler="cnot", loss="mse", batch=0, lr=0.005, epochs=300, patience=40)}

def mk(extra):
    return lambda s, **o: HQCNN(seed=s, **{**CONFIG, **extra, **o})

def job_cat_bo(a):
    name, seed = a; d = C.data(); X, y = d["X"], d["y"]; tr, va, te = C.get_split(seed)
    ps, E = B.fit_net(mk(ABL[name]), seed, X[tr], y[tr], X[va], y[va], [X[te]])
    return [dict(mo_hinh=name, lan_chia=seed, epoch=E, **C.metrics(y[te], ps[0]))]

def job_dung_som(a):
    seed, kb = a
    return B.scenario_runs("HQCNN dung som Huber", mk(dict(val_huber=True)), seed, [kb], {kb: [0, 30, 40, 100]} if kb == "B" else {kb: [0, 100]})

def forward_noisy_phan_ra(ops, ang, cw, n, p):
    B_ = ang.shape[0]; N = 2 * n; v = np.zeros((B_, 4 ** n), np.complex64); v[:, 0] = 1
    def noise(v, qs):
        v = v.astype(np.complex64)
        for k in qs: v = depol(v, k, p, n)
        return v
    for op in ops:
        g = op[0]
        if g == 'H': k = op[1]; v = noise(had(had(v, k, N), k + n, N), [k])
        elif g in ('E', 'Y'):
            k = op[1]; th = ang[:, op[2], k] if g == 'E' else cw[op[2], k, 0]
            v = noise(ry(ry(v, k, th, N), k + n, th, N), [k])
        elif g == 'Z': k = op[1]; th = cw[op[2], k, 1]; v = noise(rz(rz(v, k, th, N), k + n, -th, N), [k])
        elif g == 'P':
            a, b, th = op[1], op[2], cw[op[3], op[1], 2]
            v = noise(cnot(cnot(v, a, b, N), a + n, b + n, N), [a, b])
            v = noise(rz(rz(v, b, th, N), b + n, -th, N), [b])
            v = noise(cnot(cnot(v, a, b, N), a + n, b + n, N), [a, b])
        else: c, t = op[1], op[2]; v = noise(cnot(cnot(v, c, t, N), c + n, t + n, N), [c, t])
    diag = v.reshape(B_, 2 ** n, 2 ** n)[:, np.arange(2 ** n), np.arange(2 ** n)].real
    return diag @ zsign(n).T

LAM = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.09]
def job_phan_ra(r):
    from common import load_xy, split, metrics
    seed = ([42] + list(range(1, 20)))[r]
    X, y = load_xy(); Xtr, Xva, Xte, ytr, yva, yte = split(X, y, seed)
    sc = StandardScaler().fit(Xtr); m = HQCNN(seed=r, **CONFIG).fit(sc.transform(Xtr), ytr, sc.transform(Xva), yva)
    Xall = sc.transform(np.vstack([Xte, Xva])); nt = len(yte)
    t = np.tanh(Xall @ m.p["W"].T + m.p["b"]); s = m.p["s"] if "s" in m.p else np.ones((m.n_layers, 7))
    ang = (np.pi / 2) * t[:, None, :] * s[None]; zva = (yva - m.mu) / m.sd; rows = []
    rng = np.random.default_rng(7000 + seed)
    for cach, f in (("IsingZZ goc", forward_noisy), ("IsingZZ phan ra CNOT-RZ-CNOT", forward_noisy_phan_ra)):
        for p in LAM:
            q = f(m.ops, ang, m.p["cw"], 7, p)
            qs = 1 - 2 * rng.binomial(1000, np.clip((1 - q) / 2, 0, 1)) / 1000
            raw = (q[:nt] @ m.p["wo"] + m.p["bo"][0]) * m.sd + m.mu
            cf = np.linalg.lstsq(np.c_[q[nt:], np.ones(len(yva))], zva, rcond=None)[0]
            cal = (np.c_[q[:nt], np.ones(nt)] @ cf) * m.sd + m.mu
            cfs = np.linalg.lstsq(np.c_[qs[nt:], np.ones(len(yva))], zva, rcond=None)[0]
            cals = (np.c_[qs[:nt], np.ones(nt)] @ cfs) * m.sd + m.mu
            n2q = sum((2 if o[0] == 'P' and "phan ra" in cach else 1) for o in m.ops if o[0] in ("C", "P"))
            rows.append(dict(cach=cach, rep=seed, p=p, n_cong_2q=n2q, q_abs=float(np.abs(q[:nt]).mean()),
                             R2_raw=metrics(yte, raw)["R2"], R2_cal=metrics(yte, cal)["R2"], R2_cal_shots=metrics(yte, cals)["R2"]))
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc"); ap.add_argument("--so-loi", "-n", dest="n", type=int, default=2); a = ap.parse_args()
    if a.buoc == "cat-bo":
        f = OUT / "cat_bo_20_lan_chia.csv"; jobs = [(k, s) for k in ABL for s in SEEDS]
        jobs = B.pending(f, jobs, lambda j: j, ["mo_hinh", "lan_chia"]); B.run_pool(job_cat_bo, jobs, a.n, f, "cat-bo")
    elif a.buoc == "dung-som-huber":
        f = OUT / "dung_som_huber.csv"; jobs = [(s, kb) for s in SEEDS for kb in ("B", "A")]
        jobs = B.pending(f, jobs, lambda j: j, ["lan_chia", "kich_ban"]); B.run_pool(job_dung_som, jobs, a.n, f, "dung-som")
    elif a.buoc == "D-phan-ra":
        f = OUT / "nhieu_D_phan_ra.csv"; B.run_pool(job_phan_ra, list(range(20)), a.n, f, "phan-ra")
