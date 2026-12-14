# ================================================================================================
# HanoiQ-Intent | model_tanhnet.py
# MÔ HÌNH: TanhNet (HQCNN bỏ mạch lượng tử). Được chay_lai.py/bo_sung.py gọi; chạy riêng thì đánh giá trên lần chia 42
# Cách chạy (trong thư mục này):
#   python model_tanhnet.py
# ================================================================================================
import thiet_lap
from model_hqcnn import make_fit_predict
from common import run_clean

NAME = "TanhNet"
fit_predict = make_fit_predict(quantum=False)

if __name__ == "__main__":
    run_clean(NAME, fit_predict)
