# ================================================================================================
# HanoiQ-Intent | model_huber.py
# MÔ HÌNH: hồi quy Huber. Được chay_lai.py/bo_sung.py gọi; chạy riêng thì đánh giá trên lần chia 42
# Cách chạy (trong thư mục này):
#   python model_huber.py
# ================================================================================================
import thiet_lap
import numpy as np
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import run_clean

NAME = "HuberLinear"

def fit_predict(Xtr, ytr, Xva, yva, Xte, seed=0):
    X, y = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    return make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, alpha=0.01, max_iter=1000)).fit(X, y).predict(Xte)

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
