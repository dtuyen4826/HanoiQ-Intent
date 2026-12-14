# ================================================================================================
# HanoiQ-Intent | common.py
# DÙNG CHUNG: đọc khao_sat.xlsx, tính điểm nhóm, chia dữ liệu, chỉ số R²/RMSE (không chạy trực tiếp)
# ================================================================================================
import unicodedata
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import thiet_lap
DATA_FILE = str(thiet_lap.DATA / "khao_sat.xlsx")
TEST_SIZE, VAL_SIZE, SPLIT_SEED = 0.20, 0.20, 42
KEYS = {"GC": "Price Consciousness (GC)", "CL": "Perceived Quality (CL)",
        "DG": "Online Review Quality (DG)", "KM": "Sale Proneness (KM)",
        "NT": "Trust in E-vendor (NT)", "TC": "Perceived Financial Well-being (TC)",
        "XH": "Interpersonal Influence (XH)", "YDMS": "Purchase Intention (YDMS)"}
N_ITEMS = {"GC": 4, "CL": 4, "DG": 4, "KM": 3, "NT": 4, "TC": 5, "XH": 4, "YDMS": 4}
FEATS = ["GC", "CL", "DG", "KM", "NT", "TC", "XH"]
TARGET = "YDMS"


def likert_to_number(text):
    s = unicodedata.normalize("NFD", str(text).strip().lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")
    if "trung" in s: return 3
    hoan, khong = "hoan toan" in s, "khong" in s
    if hoan and khong: return 1
    if hoan: return 5
    if khong: return 2
    if "dong y" in s: return 4
    return np.nan


def load_items(path=DATA_FILE):
    raw = pd.read_excel(path, engine="openpyxl")
    items = pd.DataFrame(index=raw.index)
    for c, kw in KEYS.items():
        cols = [x for x in raw.columns if kw in str(x)]
        if len(cols) != N_ITEMS[c]:
            raise ValueError(f"{c}: tim thay {len(cols)} cot, can {N_ITEMS[c]}")
        for i, col in enumerate(cols, 1):
            items[f"{c}{i}"] = raw[col].map(likert_to_number).astype(float)
    if items.isna().any().any():
        raise ValueError("Co gia tri Likert khong nhan dien duoc")
    return items


def construct_scores(items):
    return pd.DataFrame({c: items[[f"{c}{i}" for i in range(1, N_ITEMS[c] + 1)]].mean(axis=1)
                         for c in KEYS})


def load_xy(path=DATA_FILE):
    sc = construct_scores(load_items(path))
    return sc[FEATS].values.astype(float), sc[TARGET].values.astype(float)


def split(X, y, seed=SPLIT_SEED):
    Xd, Xte, yd, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed)
    Xtr, Xva, ytr, yva = train_test_split(Xd, yd, test_size=VAL_SIZE, random_state=seed)
    return Xtr, Xva, Xte, ytr, yva, yte


def make_noise_rows(kind, n, rng, X_pool=None, y_pool=None):
    if kind == "random":
        cols = [f"{c}{i}" for c in KEYS for i in range(1, N_ITEMS[c] + 1)]
        it = pd.DataFrame(rng.integers(1, 6, size=(n, 32)).astype(float), columns=cols)
        sc = construct_scores(it)
        return sc[FEATS].values, sc[TARGET].values
    if kind == "contra":
        idx = rng.integers(0, len(X_pool), size=n)
        return X_pool[idx].copy(), 6.0 - y_pool[idx]
    raise ValueError(kind)


def contaminate(Xtr, ytr, Xva, yva, Xn, yn, k):
    tr_idx = [i for i in range(k) if i % 10 < 8]
    va_idx = [i for i in range(k) if i % 10 >= 8]
    return (np.vstack([Xtr, Xn[tr_idx]]), np.concatenate([ytr, yn[tr_idx]]),
            np.vstack([Xva, Xn[va_idx]]), np.concatenate([yva, yn[va_idx]]))


def metrics(y, p):
    e = y - p
    return {"R2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(np.abs(e).mean())}


def run_clean(name, fit_predict):
    X, y = load_xy()
    Xtr, Xva, Xte, ytr, yva, yte = split(X, y)
    p = fit_predict(Xtr, ytr, Xva, yva, Xte, seed=0)
    m = metrics(yte, p)
    print(f"{name:28s} | n_train={len(ytr)} n_val={len(yva)} n_test={len(yte)} | "
          f"R2={m['R2']:.4f} RMSE={m['RMSE']:.4f} MAE={m['MAE']:.4f}")
    pd.DataFrame({"YDMS_thuc_te": yte, "YDMS_du_doan": p}).to_csv(
        f"du_doan_{name}.csv", index=False, encoding="utf-8-sig")
    return m
