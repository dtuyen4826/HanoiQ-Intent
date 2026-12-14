# ================================================================================================
# HanoiQ-Intent | model_hqcnn_robust.py
# MÔ HÌNH: HQCNN bản bền vững. Được chay_lai.py/bo_sung.py gọi; chạy riêng thì đánh giá trên lần chia 42
# Cách chạy (trong thư mục này):
#   python model_hqcnn_robust.py
# ================================================================================================
import thiet_lap
from model_hqcnn import make_fit_predict
from common import run_clean

NAME = "HQCNN_R"
fit_predict = make_fit_predict(robust=True)

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
