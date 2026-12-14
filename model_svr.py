# ================================================================================================
# HanoiQ-Intent | model_svr.py
# MÔ HÌNH: SVR nhân RBF. Được chay_lai.py/bo_sung.py gọi; chạy riêng thì đánh giá trên lần chia 42
# Cách chạy (trong thư mục này):
#   python model_svr.py
# ================================================================================================
import thiet_lap
import numpy as np
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import run_clean

NAME = "SVR_RBF"

def fit_predict(Xtr, ytr, Xva, yva, Xte, seed=0):
    X, y = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, gamma=0.03, epsilon=0.2)).fit(X, y).predict(Xte)

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
