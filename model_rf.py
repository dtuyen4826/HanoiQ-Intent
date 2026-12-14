# ================================================================================================
# HanoiQ-Intent | model_rf.py
# MÔ HÌNH: rừng ngẫu nhiên. Được chay_lai.py/bo_sung.py gọi; chạy riêng thì đánh giá trên lần chia 42
# Cách chạy (trong thư mục này):
#   python model_rf.py
# ================================================================================================
import thiet_lap
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from common import run_clean

NAME = "RandomForest"

def fit_predict(Xtr, ytr, Xva, yva, Xte, seed=0):
    X, y = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    m = RandomForestRegressor(n_estimators=300, max_depth=None, min_samples_leaf=3,
                              max_features=0.33, random_state=seed, n_jobs=1)
    return m.fit(X, y).predict(Xte)

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
