# ================================================================================================
# HanoiQ-Intent | model_ols.py
# MÔ HÌNH: hồi quy tuyến tính. Được chay_lai.py/bo_sung.py gọi; chạy riêng thì đánh giá trên lần chia 42
# Cách chạy (trong thư mục này):
#   python model_ols.py
# ================================================================================================
import thiet_lap
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import run_clean

NAME = "OLS"

def fit_predict(Xtr, ytr, Xva, yva, Xte, seed=0):
    X, y = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    return make_pipeline(StandardScaler(), LinearRegression()).fit(X, y).predict(Xte)

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
