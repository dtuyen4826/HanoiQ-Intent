# ================================================================================================
# HanoiQ-Intent | 01_chon_cau_hinh_hqcnn.py
# CHỌN CẤU HÌNH MẠCH: 13 ứng viên, CV 5 lớp lặp 2 lần trên tập phát triển của lần chia 42 (mục 2.2)
# Cách chạy (trong thư mục này):
#   python 01_chon_cau_hinh_hqcnn.py 4        (4 = số lõi CPU)  -> ket_qua/chon_cau_hinh_hqcnn*.csv
# ================================================================================================
import thiet_lap
import sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.preprocessing import StandardScaler
from common import load_xy, TEST_SIZE, VAL_SIZE, SPLIT_SEED
from model_hqcnn import HQCNN

X, y = load_xy()
Xdev, _, ydev, _ = train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED)
base = dict(loss="huber", lr=0.003, patience=100, batch=32, epochs=600)
CAND = {}
for ent in ("cnot", "zz", "none"):
    for L in (1, 2, 3):
        for re in (False, True):
            if ent == "none" and re: continue
            if L == 1 and re: continue
            CAND[f"{ent}|L={L}|lap={'co' if re else 'khong'}"] = dict(entangler=ent, n_layers=L, reupload=re, **base)
CAND["zz|L=2|lap=khong|MSE (tham chieu)"] = dict(entangler="zz", n_layers=2, reupload=False, **{**base, "loss": "mse"})
CAND["TanhNet (tham chieu)"] = dict(quantum=False, **base)

def job(a):
    name, i, tr, va = a
    Xa, Xb, ya, yb = train_test_split(Xdev[tr], ydev[tr], test_size=VAL_SIZE, random_state=SPLIT_SEED)
    sc = StandardScaler().fit(Xa); t = time.time()
    m = HQCNN(seed=i, **CAND[name]).fit(sc.transform(Xa), ya, sc.transform(Xb), yb)
    p = m.predict(sc.transform(Xdev[va])); e = ydev[va] - p
    return dict(cau_hinh=name, fold=i, R2=1 - (e ** 2).sum() / ((ydev[va] - ya.mean()) ** 2).sum(),
                MAE=np.abs(e).mean(), so_tham_so=m.n_params(), epoch=m.epochs_run, giay=time.time() - t)

if __name__ == "__main__":
    sp = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=7).split(Xdev))
    jobs = [(n, i, tr, va) for n in CAND for i, (tr, va) in enumerate(sp)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as P: res = P.map(job, jobs, chunksize=1)
    r = pd.DataFrame(res); r.to_csv("chon_cau_hinh_hqcnn_chi_tiet.csv", index=False)
    g = r.groupby("cau_hinh").agg(R2_tb=("R2", "mean"), R2_dlc=("R2", "std"), MAE=("MAE", "mean"),
                                  so_tham_so=("so_tham_so", "first"), epoch_tb=("epoch", "mean"), giay_tb=("giay", "mean"))
    g["R2_sai_so_chuan"] = g.R2_dlc / np.sqrt(len(sp)); g = g.sort_values("R2_tb", ascending=False)
    g.to_csv("chon_cau_hinh_hqcnn.csv"); print(g.round(4).to_string())
