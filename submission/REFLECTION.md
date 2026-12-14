# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity (trợ lý AI lập trình).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Phân tích yêu cầu tài liệu bài lab, rà soát các ca biên của hàm NumPy (`box_area`, `cosine_sim_matrix`, `estimate_real_gap`, `expected_calibration_error`), đối chiếu công thức thống kê (Kish ESS, ECE có trọng số, Targeted DR) và kiểm tra thiết kế hàm thử thách mở `build_v2_recipe`.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  1. **Kiểm chứng độc lập 4 lỗi cài sẵn (`B1–B4`) và toàn bộ 15 hàm cốt lõi:** Chạy đầy đủ bộ `pytest` theo từng checkpoint (`python run.py check CP0` đến `CP5`) và chạy bộ chấm công khai `python evaluate.py` trên hai bộ fixture độc lập `P1`, `P2` (đạt **70.0/70.0** điểm, gồm 100 % trên cả `P1` và `P2` cho `build_v2_recipe`).
  2. **Kiểm chứng môi trường phiên bản ghim:** Ban đầu chạy `python run.py preflight` trên Python hệ thống phát hiện lệch phiên bản `numpy==2.3.3` và `matplotlib==3.10.8` so với lockfile; đã tạo môi trường ảo `.venv` và cài đúng `requirements.lock` có kiểm tra hash (`numpy==2.4.6`, `matplotlib==3.11.2`, `pytest==8.4.2`) để `preflight` đạt 100 % và kết quả khớp tính tất định.
  3. **Kiểm chứng chéo số liệu `REPORT.md`:** Đối chiếu trực tiếp từng con số từ 6 tệp JSON trong `results/` (`cp1_audit.json` đến `cp5_mixing.json`, `candidate_v2.json`) và xác nhận toàn vẹn chữ ký tệp đóng băng bằng `python run.py submit-check`.
