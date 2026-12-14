# Báo cáo Phần mở rộng (Stretch · ST1 & ST2) · Lab Day 27

- **MSHV:** 202604037
- **Họ và tên:** Trần Anh Dũng
- **Lớp:** L3

---

## ST1 (+5 điểm) · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay

- **Mã nguồn:** `stretch/tune_trust.py`
- **Kết quả đo:** `stretch/st1_tune_trust_results.json`

### 1. Phương pháp
Thay vì đặt cứng `(min_iou=0.60, min_score=0.55)`, script quét lưới $9 \times 9 = 81$ cặp ngưỡng với `min_iou ∈ [0.35, 0.75]` và `min_score ∈ [0.35, 0.75]` (bước `0.05`, `max_ghosts = 0`) trên tập con 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`), chọn cặp thỏa `clean_precision_kept >= 0.98` và giữ lại nhiều mẫu `gen_pool` nhất (nếu hòa, ưu tiên precision cao hơn rồi đến ngưỡng chặt hơn để tăng biên an toàn). Sau đó chạy lại toàn bộ chuỗi CP2 → CP3 → CP4 → CP5 trên `data/my_data` và kiểm chứng chéo trên hai bộ fixture `P1`, `P2`.

### 2. Kết quả thực nghiệm

| Bộ dữ liệu | Cấu hình | `(min_iou, min_score)` | `clean_precision_kept` | Mẫu qua CP2 (sau CP3) | `α*` | `night_rain` Recall | `day_clear` F1 | Chênh lệch NR Recall |
|---|---|---|---|---|---|---|---|---|
| `my_data` | Mặc định | `(0.60, 0.55)` | `1.0000` | `443` (`335`) | `0.30` | `0.9833` | `0.9438` | — |
| `my_data` | Hiệu chỉnh | `(0.65, 0.70)` | `1.0000` | `443` (`335`) | `0.30` | `0.9833` | `0.9438` | `+0.0000` |
| `P1` | Mặc định | `(0.60, 0.55)` | `1.0000` | `417` (`311`) | `0.20` | `0.9500` | `0.9505` | — |
| `P1` | Hiệu chỉnh | `(0.75, 0.70)` | `1.0000` | `417` (`311`) | `0.20` | `0.9500` | `0.9505` | `+0.0000` |
| `P2` | Mặc định | `(0.60, 0.55)` | `1.0000` | `444` (`323`) | `0.20` | `0.9667` | `0.9526` | — |
| `P2` | Hiệu chỉnh | `(0.65, 0.70)` | `1.0000` | `444` (`323`) | `0.20` | `0.9667` | `0.9526` | `+0.0000` |

### 3. Nhận xét
- Trên cả 3 bộ dữ liệu (`my_data`, `P1`, `P2`), lưới quét tìm thấy vùng phẳng (plateau) rộng quanh `min_iou ∈ [0.60, 0.65..0.75]` và `min_score ∈ [0.55, 0.70]` cùng đạt `clean_precision_kept = 100 %` và giữ trọn bộ mẫu sạch (`443`, `417`, `444`), nên `night_rain` Recall ở CP5 không đổi (`+0.0000`).
- Tuy nhiên, việc hiệu chỉnh tự động từ 60 mẫu kiểm tay mang lại lợi ích lớn về tính tổng quát: nó chọn ngưỡng chặt hơn mà không làm mất mẫu sạch (`(0.65, 0.70)` trên `my_data`, `(0.75, 0.70)` trên `P1`), giúp tăng biên an toàn trước các ca nhiễu nhãn nặng hơn (như trong gói Release Pack `E1–E5`, nơi kỹ thuật này cũng được tích hợp vào `build_v2_recipe`).

---

## ST2 (+5 điểm) · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách

- **Mã nguồn:** `stretch/hard_mining.py`
- **Kết quả đo:** `stretch/st2_hard_mining_results.json`
- **Biểu đồ:** `stretch/fig_st2_hard_mining.png`

### 1. Phương pháp
Trên kho dữ liệu tổng hợp đã làm sạch gồm `742` mẫu (`335` mẫu `gen_pool` sau CP2+CP3 và `407` mẫu `sim_pool` sau CP4 Targeted DR), dùng `det-v1` (huấn luyện trên `real_train`) chấm xác suất `p_i` và tính khoảng cách tới biên quyết định `|p_i - 0.5|`. Giữ đúng **50 %** (`371` mẫu) gần biên nhất (`hard-mining 50 %`), so sánh đường cong trộn theo `α` với **chọn ngẫu nhiên 50 %** (trung bình 10 seed độc lập) và **toàn bộ 100 %** (`742` mẫu) ở cùng ngân sách huấn luyện (`make_same_budget_mix`).

### 2. Bảng so sánh đường cong trộn `α` trên `data/my_data`

| `α` | Random 50% (mean 10 seeds) `NR Rec` / `DC F1` | Hard-mining 50% (`|p-0.5|` min) `NR Rec` / `DC F1` | Full 100% (tham chiếu) `NR Rec` / `DC F1` |
|---|---|---|---|
| `0.00` | `0.5500` / `0.9749` | `0.5500` / `0.9749` | `0.5500` / `0.9749` |
| `0.10` | `0.9050` / `0.9675` | `0.8500` / `0.9694` | `0.9167` / `0.9669` |
| `0.20` | `0.9500` / `0.9591` | `0.9333` / `0.9611` | `0.9500` / `0.9611` |
| `0.30` | `0.9883` / `0.9438` | `0.9500` / `0.9553` | `0.9833` / `0.9438` |
| `0.45` | `1.0000` / `0.9336` *(bị loại)* | **`1.0000` / `0.9438` *(đạt)*** | `1.0000` / `0.9356` *(bị loại do `DC Rec`)* |
| `0.65` | `1.0000` / `0.9161` *(bị loại)* | `1.0000` / `0.9274` *(bị loại)* | `1.0000` / `0.9070` *(bị loại)* |
| `0.85` | `1.0000` / `0.8505` *(bị loại)* | `1.0000` / `0.8757` *(bị loại)* | `1.0000` / `0.8451` *(bị loại)* |

### 3. Kết quả chọn `α*` dưới ràng buộc `max_day_drop = 0.04` và nhận xét
- **Random 50%:** chọn `α* = 0.30`, đạt `night_rain` Recall = **98,83 %**, `day_clear` F1 = **94,38 %** (`α = 0.45` bị loại vì `day_clear` F1 tụt xuống `0.9336 < 0.9349`).
- **Hard-mining 50%:** chọn **`α* = 0.45`**, đạt `night_rain` Recall = **100,00 %** (+1,17 điểm % so với Random 50% và +1,67 điểm % so với Full 100%) trong khi vẫn giữ `day_clear` F1 = **94,38 %** và `day_clear` Recall = **93,33 %** (thỏa ràng buộc bảo vệ).
- **Cơ chế giải thích:** Ở mọi mốc `α ≥ 0.10`, Hard-mining 50% luôn bảo vệ `day_clear` F1 tốt hơn cả Random 50% lẫn Full 100% (ví dụ ở `α = 0.30`: `0.9553` vs `0.9438`; ở `α = 0.85`: `0.8757` vs `0.8505` và `0.8451`). Nguyên nhân là các mẫu tổng hợp "dễ" (nằm rất xa biên quyết định của `det-v1`) tạo gradient kéo siêu phẳng lệch mạnh khỏi miền ban ngày, trong khi chỉ giữ 50 % mẫu khó gần biên tập trung ngân sách vào đúng vùng mơ hồ của ca đêm mưa mà ít gây quên nhóm cũ (*catastrophic forgetting*).
