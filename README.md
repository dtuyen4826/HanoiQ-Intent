# HanoiQ-Intent

Mã nguồn và dữ liệu đã ẩn danh của bài báo về **mạng nơ-ron lai lượng tử – cổ điển (HQCNN) trên dữ liệu khảo sát ý định mua sắm trực tuyến của sinh viên Hà Nội** (PeerJ Computer Science).

## Chạy trong 3 bước

**1. Cài thư viện** (một lần):

    pip install -r requirements.txt

**2. Mở Terminal tại thư mục này** (thư mục chứa `chay_lai.py`).

**3. Chạy:**

    python chay_lai.py

Khoảng 20 giây sau sẽ có:

| Trong bài | File được tạo ra |
|---|---|
| Bảng 1 (α, ω, CR, AVE, β) | `hinh/Bang_1.png`, `ket_qua/bo_sung/bang_1.csv` |
| Bảng 2 | `ket_qua/chay_lai/bang_du_lieu_sach.csv` |
| Bảng 3 | `ket_qua/chay_lai/bang_kich_ban_nhieu.csv` |
| Hình 1 | `hinh/Hinh_1.png` |
| Hình 2 | `hinh/Hinh_2.png` |
| Hình 3 | `hinh/Hinh_3.png` |
| Hình 4 | `hinh/Hinh_4.png` |

Lệnh này vẽ bảng và hình từ kết quả huấn luyện đã lưu sẵn trong `ket_qua/`, không huấn luyện lại.

## Chạy lại toàn bộ thí nghiệm từ đầu

    python chay_lai.py tat-ca --so-loi 4

`--so-loi` là số lõi CPU muốn dùng. Lệnh này huấn luyện lại mọi mô hình trên dữ liệu khảo sát rồi tạo bảng và hình như trên. Thời gian khoảng 10–12 giờ trên máy 4 lõi. Nếu bị ngắt giữa chừng, chạy lại đúng lệnh đó: các phần đã xong sẽ được bỏ qua.

Chỉ kiểm tra cài đặt và dữ liệu (vài giây):

    python chay_lai.py kiem-tra

## Dữ liệu

| File | Nội dung |
|---|---|
| `khao_sat.xlsx` | 397 phiếu, 32 phát biểu Likert 5 mức (8 thang đo: GC, CL, DG, KM, NT, TC, XH, YDMS), giới tính, năm học, mã cơ sở đào tạo. Đã ẩn danh: không có họ tên, liên hệ, dấu thời gian; tên trường thay bằng mã ngẫu nhiên |
| `du_lieu_chay_lai.xlsx` | 20 lần chia 64/16/20 dùng chung cho mọi mô hình, các chuỗi phiếu nhiễu A, B, S1, S2 và nhiễu kịch bản C |

## Các file mã nguồn

Chỉ cần chạy `chay_lai.py`; nó gọi các file còn lại theo đúng thứ tự. Mỗi file có ghi chú ở đầu nói nó làm gì và cách chạy riêng.

| Nhóm | File | Vai trò |
|---|---|---|
| Chạy chính | `chay_lai.py` | File chạy chính: thí nghiệm chính (9 mô hình × 5 kịch bản nhiễu × 20 lần chia), Bảng 2, Bảng 3, và gọi các bước bên dưới |
| Mô hình | `model_hqcnn.py` | HQCNN và TanhNet |
| | `model_ols.py`, `model_huber.py`, `model_svr.py`, `model_rf.py`, `model_gb.py`, `model_mlp.py` | 6 mô hình cổ điển |
| | `qsim.py`, `qsim_noisy.py` | Bộ mô phỏng mạch lượng tử (NumPy), có và không có nhiễu |
| Thí nghiệm | `01_chon_cau_hinh_hqcnn.py` | Chọn cấu hình mạch (mục 2.2) |
| | `bo_sung.py`, `bo_sung_2.py` | Phân tích bổ sung: chọn lồng nhau, TanhMLP, giao thức đối xứng, loại phiếu nghi ngờ, cắt bỏ, dừng sớm, IsingZZ phân rã |
| | `tuong_tac.py` | Biến đích có cài tương tác (Hình 3) |
| | `16_nhieu_phan_cung_D.py`, `17_phan_tich_D.py` | Nhiễu khử cực (Hình 4) |
| | `13_cay_nhieu_giai_doan_2.py`, `23_doi_chieu_ly_thuyet.py` | Đối chiếu Mệnh đề 1, 3, 4 (file 13 tạo dữ liệu cho file 23; dùng thêm `model_*_robust.py`) |
| | `18_it_du_lieu_va_sieu_nhieu.py`, `19_phan_tich_sieu_nhieu.py`, `21_dau_vao_28_cau_kernel_tran_nhieu.py` | Ít dữ liệu, 28 phát biểu, kernel lượng tử (mục 4) |
| Bảng và hình | `cfa.py`, `bang_1.py` | CFA, HTMT, Bảng 1 |
| | `hinh_1.py`, `hinh_peerj.py` | Hình 1, Hình 2, Hình 4 |
| Dùng chung | `common.py`, `thiet_lap.py` | Đọc dữ liệu, đường dẫn |
| Phụ (không dùng trong bài) | `22_vuong_viu.py` | Phân tích của báo cáo đề tài |
