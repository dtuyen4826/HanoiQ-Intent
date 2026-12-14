# ================================================================================================
# HanoiQ-Intent | thiet_lap.py
# DÙNG CHUNG: đường dẫn thư mục dữ liệu, ket_qua/, hinh/ (không chạy trực tiếp)
# ================================================================================================
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent
DATA, OUT, FIG = ROOT, ROOT / "ket_qua", ROOT / "hinh"
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
os.chdir(OUT)
