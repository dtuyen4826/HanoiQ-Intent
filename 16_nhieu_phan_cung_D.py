# ================================================================================================
# HanoiQ-Intent | 16_nhieu_phan_cung_D.py
# KỊCH BẢN D – NHIỄU KHỬ CỰC: IsingZZ, vòng CNOT, không vướng víu; hiệu chuẩn; 1.000 lần đo (mục 3.4–3.5, Hình 4)
# Cách chạy (trong thư mục này):
#   python 16_nhieu_phan_cung_D.py           -> ket_qua/ket_qua_nhieu_luong_tu.csv
# ================================================================================================
import thiet_lap
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.preprocessing import StandardScaler
from common import load_xy, split, metrics
from model_hqcnn import HQCNN, CONFIG
from qsim_noisy import forward_noisy

P_LEVELS = [0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]
SPLIT_SEEDS = [42] + list(range(1, 20))
SHOTS = 1000
ARCH = {"HQCNN (IsingZZ)": {}, "CNOT-vong": dict(entangler="cnot"),
        "HQCNN ban xuat phat": dict(entangler="cnot", loss="mse", batch=0, lr=0.005, epochs=300, patience=40),
        "IsingZZ + ma hoa lap": dict(reupload=True), "Khong vuong viu": dict(entangler="none")}

def job(a):
    name, r = a; seed = SPLIT_SEEDS[r]
    X, y = load_xy(); Xtr, Xva, Xte, ytr, yva, yte = split(X, y, seed)
    sc = StandardScaler().fit(Xtr); m = HQCNN(seed=r, **{**CONFIG, **ARCH[name]}).fit(sc.transform(Xtr), ytr, sc.transform(Xva), yva)
    Xall = sc.transform(np.vstack([Xte, Xva])); nt = len(yte)
    t = np.tanh(Xall @ m.p["W"].T + m.p["b"]); s = m.p["s"] if "s" in m.p else np.ones((m.n_layers, 7))
    ang = (np.pi / 2) * t[:, None, :] * s[None]; zva = (yva - m.mu) / m.sd; rows = []
    n2q = sum(1 for o in m.ops if o[0] in ("C", "P"))
    rng = np.random.default_rng(5000 + seed)
    for p in P_LEVELS:
        q = forward_noisy(m.ops, ang, m.p["cw"], 7, p)
        qs = 1 - 2 * rng.binomial(SHOTS, np.clip((1 - q) / 2, 0, 1)) / SHOTS
        As = np.c_[qs[nt:], np.ones(len(yva))]; cs = np.linalg.lstsq(As, zva, rcond=None)[0]
        cal_s = (np.c_[qs[:nt], np.ones(nt)] @ cs) * m.sd + m.mu; raw_s = (qs[:nt] @ m.p["wo"] + m.p["bo"][0]) * m.sd + m.mu
        raw = (q[:nt] @ m.p["wo"] + m.p["bo"][0]) * m.sd + m.mu
        A = np.c_[q[nt:], np.ones(len(yva))]; coef = np.linalg.lstsq(A, zva, rcond=None)[0]
        cal = (np.c_[q[:nt], np.ones(nt)] @ coef) * m.sd + m.mu
        rows.append(dict(arch=name, rep=seed, p=p, n_gates=len(m.ops), n_2q=n2q, q_abs=float(np.abs(q[:nt]).mean()),
                         **{k + "_raw": v for k, v in metrics(yte, raw).items()}, **{k + "_cal": v for k, v in metrics(yte, cal).items()},
                         R2_raw_shots=metrics(yte, raw_s)["R2"], R2_cal_shots=metrics(yte, cal_s)["R2"]))
    return rows

if __name__ == "__main__":
    jobs = [(n, r) for r in range(len(SPLIT_SEEDS)) for n in ARCH]; out = []
    with Pool(2) as P:
        for i, rows in enumerate(P.imap_unordered(job, jobs, chunksize=1)):
            out += rows
            if i % 10 == 0 or i == len(jobs) - 1: pd.DataFrame(out).to_csv("ket_qua_nhieu_luong_tu.csv", index=False); print(f"{i+1}/{len(jobs)}", flush=True)
    print("XONG")
