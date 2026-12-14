# ================================================================================================
# HanoiQ-Intent | model_mlp.py
# MÔ HÌNH: MLP. Được chay_lai.py/bo_sung.py gọi; chạy riêng thì đánh giá trên lần chia 42
# Cách chạy (trong thư mục này):
#   python model_mlp.py
# ================================================================================================
import thiet_lap
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import run_clean

NAME = "MLP"

def fit_predict(Xtr, ytr, Xva, yva, Xte, seed=0):
    X, y = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    m = MLPRegressor(hidden_layer_sizes=(16, 8), activation="relu", solver="lbfgs",
                     alpha=3.0, max_iter=3000, random_state=seed)
    return make_pipeline(StandardScaler(), m).fit(X, y).predict(Xte)

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
