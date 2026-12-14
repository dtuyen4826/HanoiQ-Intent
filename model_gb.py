# ================================================================================================
# HanoiQ-Intent | model_gb.py
# MÔ HÌNH: Gradient Boosting. Được chay_lai.py/bo_sung.py gọi; chạy riêng thì đánh giá trên lần chia 42
# Cách chạy (trong thư mục này):
#   python model_gb.py
# ================================================================================================
import thiet_lap
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from common import run_clean

NAME = "GradientBoosting"

def fit_predict(Xtr, ytr, Xva, yva, Xte, seed=0):
    X, y = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    m = GradientBoostingRegressor(n_estimators=200, learning_rate=0.03, max_depth=2,
                                  subsample=0.8, random_state=seed)
    return m.fit(X, y).predict(Xte)

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
