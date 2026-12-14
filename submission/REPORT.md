# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 202604037
- **Họ và tên:** Trần Anh Dũng
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall nhóm đêm mưa sẽ tăng ảo (cao hơn thực tế rất nhiều) vì các khung liền kề trong cùng một cảnh video có bối cảnh và đặc trưng gần như giống hệt nhau bị tách sang cả tập train lẫn tập val, khiến mô hình chỉ cần "học thuộc" cảnh thay vì tổng quát hóa. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Cả Recall đêm mưa lẫn hiệu năng ban ngày (đặc biệt là Precision/F1) đều có nguy cơ suy giảm hoặc bất ổn do mô hình học phải nhãn ảo giác (thiếu vật, lệch hộp, vật ma), gây nhiễu biên quyết định và tăng báo động giả. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Nhân bản cùng một nhóm nhỏ khung hình không tạo thêm đa dạng dữ liệu mới; cỡ mẫu hiệu dụng Kish (`ESS`) sẽ giảm mạnh so với số lượt danh nghĩa và mô hình dễ quá khớp (overfit) vào 24 khung đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn (`Targeted DR`) sẽ cho kết quả tốt hơn hẳn. Nhiễu quá rộng (`Wide DR`) phá hủy cấu trúc đặc trưng có ích, trong khi Targeted DR thu hẹp đúng khoảng cách phân phối và tỷ lệ dropout thực tế. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` và `day_clear_recall` (kèm theo `day_clear_fpr` tăng hoặc `precision` ban ngày tụt mạnh) trên tập kiểm định thật sẽ giảm vượt quá ngưỡng bảo vệ `max_day_drop`, cảnh báo mô hình đã quên đặc trưng ban ngày. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **97,22 %** (`0.972222`), đêm mưa `night_rain` = **55,00 %** (`0.55`), `macro_recall` = **84,31 %** (`0.843056`).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **81,82 %** (`0.818182`), độ thổi phồng `optimism_gap` = **+26,82 điểm %** (`+0.268182`).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Trong `honest_split`, lát cắt `day_clear` chiếm tới 360/612 mẫu (58,8 %) với Recall 97,22 %, kéo `overall` Recall lên **87,91 %** dù `night_rain` chỉ đạt **55,00 %** (lọt gần một nửa số vật cản trong mưa đêm). Trong khi đó, bản chia sai theo khung (`leaky_split`) có **216 cảnh bị chia đôi** (`shared_scene_count = 216`, `leaked_val_frames = 432/432`, tỷ lệ rò rỉ **100 %**), khiến mọi khung kiểm định đều có khung liền kề cùng cảnh nằm trong tập train; mô hình ghi nhớ bối cảnh cục bộ của các cảnh đêm mưa nên Recall đêm mưa bị thổi phồng ảo từ 55,00 % lên 81,82 % (+26,82 điểm %), che giấu hoàn toàn sự cố ca hiếm.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 mẫu | Nguồn AI sinh ban đầu chứa cả mẫu sạch lẫn nhãn ảo giác, mẫu gần trùng và rò rỉ tập val. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 197 mẫu (65 thiếu vật, 65 lệch hộp, 67 vật ma); còn lại 443 mẫu (69,22 %) | Precision mẫu sạch trên tập kiểm tay = **100,0 %** (`1.0`, 47/47 mẫu giữ lại đều sạch; `dirty_rejection_recall = 1.0`, `residual_noise_rate = 0.0`). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 108 mẫu (24 rò rỉ tập val với cosine ≥ 0,95; 84 gần trùng nội bộ); còn lại 335 mẫu sạch độc lập (chọn 140 mẫu theo ngân sách bất định) | Đảm bảo không có mẫu nào rò rỉ từ `real_val` và giảm lặp lại dư thừa trước khi trộn huấn luyện. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **215,27** (`215.274021`) | So với số lượt danh nghĩa = **852,0** (`fresh_equal_count_ess = 852.0`). Khi nhân bản ×15 trên tập ít khung đêm mưa thật, tổng bình phương trọng số `Σ w_i²` tăng vọt theo bình phương hệ số lặp khiến `ESS = (Σ w_i)² / Σ w_i²` bị chặn trần ở 215,27 (chỉ bằng 25,3 % số lượt danh nghĩa), không tạo thêm thông tin mới và dễ gây overfit. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **19,53 %** (`0.195312`), khoảng cách chuẩn L2 `mean_l2_gap` = **9,9902** (`9.990168`).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: `night_rain` Recall = **55,00 %**, `day_clear` Recall = **97,22 %** (`day_clear_f1` = **97,49 %**), `macro_recall` = **84,31 %**.
  - `raw_sim` (trộn thẳng 407 mẫu sim đã làm sạch 9 nonfinite + 4 outlier, chưa hiệu chỉnh miền): `night_rain` Recall tụt xuống **33,33 %**, `day_clear` Recall sập còn **40,00 %** (`day_clear_f1` = **50,17 %**), `macro_recall` = **63,89 %**. Nguyên nhân: đặc trưng sim lệch mạnh về trung bình/thang đo (`mean_l2_gap = 9,99`) và quá "sạch" (không có hiện tượng rớt tín hiệu cảm biến ~19,53 %), khiến biên quyết định bị kéo lệch sang miền mô phỏng và phá vỡ cả phân loại ban ngày lẫn đêm mưa.
  - `wide_dr` (nhiễu quá rộng): `night_rain` Recall tăng nhẹ lên **65,00 %** (+10,0 điểm % so với `real_only`), `day_clear` Recall = **97,78 %** (`day_clear_f1` = **98,05 %**), `macro_recall` = **86,11 %**. Tuy giữ được ban ngày, nhiễu biên độ quá lớn và dropout quá cao phá hủy cấu trúc tín hiệu hữu ích của vật thể nên cải thiện ca hiếm rất hạn chế.
  - `targeted_dr` (căn chỉnh thống kê active mean/std theo từng kênh và áp đúng `dropout_p = 19,53 %` từ log thật chưa gán nhãn): `night_rain` Recall vọt lên **98,33 %** (+43,33 điểm % so với `real_only` và **+65,00 điểm %** so với `raw_sim`), `day_clear` Recall = **96,11 %** (`day_clear_f1` = **95,58 %**), `macro_recall` = **94,17 %**.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,30** (`0.3`); các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, ngưỡng tối thiểu `0.93493` và `day_clear_recall` tối thiểu `0.93222`): **`[0.45, 0.65, 0.85]`** (tại `α = 0.45`, `day_clear_recall` tụt xuống `0.927778 < 0.93222`; tại `α = 0.65` và `0.85`, cả `day_clear_f1` lần lượt tụt xuống `0.913165`, `0.854749` và `day_clear_recall` tụt xuống `0.905556`, `0.850000`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,45** (FPR ban ngày = **5,00 %** (`0.05`), đạt `night_rain_f1` = **99,17 %** và `night_rain_recall` = **100,0 %**), sai số hiệu chuẩn `ECE` = **0,039167** (3,92 %).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **55,00 %**, F1 ban ngày = **97,49 %** (`0.97493`).
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **31,67 %** (`0.316667`), F1 ban ngày = **68,88 %** (`0.688822`). *(Tham chiếu thêm: oversample ×15 dữ liệu thật chỉ đạt đêm mưa **81,67 %**, F1 ban ngày **95,73 %**).*
  - `det-v2` đã lọc + Targeted DR tại `α* = 0,30`: đêm mưa = **98,33 %** (tại ngưỡng 0,50; đạt **100,0 %** sau hiệu chuẩn ngưỡng 0,45 trong `candidate_v2.json`), F1 ban ngày = **95,00 %** (tại ngưỡng 0,50; đạt **95,58 %** với Precision ban ngày **95,05 %** tại ngưỡng 0,45).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Khi tăng `α` từ `0,30` lên `0,85`, `corrupted_synth_test_recall` tăng liên tục từ `91,39 %` lên `96,03 %` vì mô hình ngày càng khớp với phân phối dữ liệu tổng hợp. Nếu dựa vào thước đo bị nhiễm ảnh sinh này để phát hành, ta sẽ chọn `α = 0,85` và hoàn toàn bỏ qua hiện tượng quên nhóm ban ngày (`day_clear_f1` trên tập thật tụt sâu từ `97,49 %` xuống `85,47 %`, `day_occluded` tụt từ `91,67 %` xuống `77,78 %`). Tập kiểm định phát hành bắt buộc phải 100 % là dữ liệu thật, không rò rỉ.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  1. **`B1` (`starter/audit.py` — `optimism_gap`):** trừ ngược `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`. Hậu quả: đổi dấu độ thổi phồng thành số âm, khiến kỹ sư hiểu nhầm rằng chia sai theo khung làm giảm điểm kiểm định thay vì phát hiện điểm ảo.
  2. **`B2` (`starter/label_trust.py` — `box_area`):** không chặn dưới `0.0` cho chiều rộng và chiều cao (`(x2 - x1) * (y2 - y1)`). Hậu quả: hộp không hợp lệ hoặc hộp giao của hai hộp rời nhau (cả `x2 < x1` và `y2 < y1`) nhân hai số âm thành diện tích dương, làm sai `box_iou` và để lọt nhãn ảo giác.
  3. **`B3` (`starter/sim_adapt.py` — `channel_mean_std`):** tính trung bình và độ lệch chuẩn gộp toàn ma trận (`X.mean()`, `X.std()`) rồi gán giống nhau cho cả 32 kênh thay vì tính theo `axis=0`. Hậu quả: làm hỏng hoàn toàn bước chuẩn hóa theo từng kênh trong `apply_targeted_dr`, không thu hẹp được Sim-to-Real gap.
  4. **`B4` (`starter/mixing.py` — `expected_calibration_error`):** lấy trung bình cộng đều qua các bin (`np.mean(errs)`) thay vì nhân trọng số `n_b / N`. Hậu quả: một bin rất thưa (chỉ vài mẫu) có sai số lớn sẽ chi phối toàn bộ chỉ số `ECE`, phản ánh sai chất lượng hiệu chuẩn xác suất của mô hình.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Dự đoán 1 (Đúng):** Chia theo khung làm Recall `night_rain` tăng ảo rất mạnh từ **55,00 %** lên **81,82 %** (`optimism_gap = +26,82 điểm %`) do 100 % khung kiểm định bị rò rỉ cảnh (`216` cảnh chung).
  2. **Dự đoán 2 (Đúng):** Trộn thẳng dữ liệu tổng hợp chưa lọc ở `α = 0,30` làm cả hai nhóm cùng sập nặng: `night_rain` Recall tụt từ **55,00 %** xuống **31,67 %** (-23,33 điểm %), còn `day_clear_f1` tụt từ **97,49 %** xuống **68,88 %** (-28,61 điểm %) vì 197 mẫu ảo giác trong `gen_pool` và khoảng cách miền `raw_sim` phá hỏng biên quyết định.
  3. **Dự đoán 3 (Đúng):** Oversample ×15 đạt số lượt danh nghĩa 852,0 nhưng `ESS` chỉ còn **215,27**; kết quả huấn luyện chỉ nâng Recall đêm mưa lên **81,67 %**, thua rõ rệt so với dữ liệu tổng hợp đã làm sạch + Targeted DR (**98,33 %** ở cùng ngân sách).
  4. **Dự đoán 4 (Đúng):** `Targeted DR` đạt Recall `night_rain` **98,33 %** và `macro_recall` **94,17 %**, vượt xa `Wide DR` (**65,00 %** và **86,11 %**) vì bám sát đúng thống kê kênh hoạt động và tỷ lệ dropout `19,53 %` của log thật.
  5. **Dự đoán 5 (Đúng):** Tại `α = 0,85`, `day_clear_f1` tụt xuống **85,47 %** (-12,02 điểm %) và `day_clear_recall` tụt xuống **85,00 %** (-12,22 điểm %), bị cổng bảo vệ `max_day_drop = 4,0 %` loại bỏ ngay (cùng với `α = 0,45` và `0,65`), giúp chọn điểm cân bằng `α* = 0,30`.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. **Phát lại nhật ký (Log Replay) & kiểm thử hồi quy đa lát cắt** trên toàn bộ các ca thực tế ngoài tập val (kể cả `day_occluded`, `night_clear` và các cảnh mưa nặng hạt hơn) để xác nhận không có suy giảm Precision hay báo động giả tăng đột biến khi dùng ngưỡng `0,45`.
  2. **Kiểm thử vòng kín (Closed-loop Simulation / Shadow Mode):** chạy song song `det-v2` với `det-v1` trên robot giao hàng trong môi trường mô phỏng vòng kín và chế độ bóng (shadow deployment) để đo tỷ lệ phanh gấp giả (false braking), độ trễ phát hiện sớm theo chuỗi khung thời gian (temporal consistency) và tỷ lệ va chạm/suýt va chạm.
  3. **Cổng phát hành (Release Gate) & kế hoạch hoàn tác (Rollback):** thiết lập ngưỡng cứng cho `day_clear` FPR ≤ 5 %, `night_rain` Recall ≥ 90 %, `ECE` ≤ 5 %; triển khai canary theo từng khu vực/khung giờ kèm cơ chế tự động quay về `det-v1` nếu báo động giả ban ngày vượt ngưỡng.
