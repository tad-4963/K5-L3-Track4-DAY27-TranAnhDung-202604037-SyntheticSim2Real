"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if alpha < 0.0 or alpha > 0.95:
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")

    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y)
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y)

    n_real = len(real_y)
    n_synth = len(synth_y)
    if alpha <= 0.0 or n_synth == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_real, dtype=float)

    B = float(n_real)
    X_mix = np.vstack([real_X, synth_X])
    y_mix = np.concatenate([real_y, synth_y])
    w_real = np.full(n_real, (1.0 - alpha) * B / float(n_real), dtype=float)
    w_synth = np.full(n_synth, alpha * B / float(n_synth), dtype=float)
    w_mix = np.concatenate([w_real, w_synth])
    return X_mix, y_mix, w_mix


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows không được rỗng")

    def _guard(row: dict) -> float:
        return float(row["day_clear_f1"]) if "day_clear_f1" in row else float(row["day_clear_recall"])

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard(base)
    base_dc_rec = float(base["day_clear_recall"])
    min_allowed_f1 = base_guard - float(max_day_drop)
    min_allowed_rec = base_dc_rec - float(max_day_drop)

    eligible: list[dict] = []
    rejected: list[dict] = []
    for row in sweep_rows:
        ok_f1 = _guard(row) + 1e-12 >= min_allowed_f1
        ok_rec = float(row["day_clear_recall"]) + 1e-12 >= min_allowed_rec
        if ok_f1 and ok_rec:
            eligible.append(row)
        else:
            rejected.append(row)

    pool = eligible if eligible else [base]
    best = pool[0]
    for row in pool[1:]:
        nr_r = float(row["night_rain_recall"])
        nr_b = float(best["night_rain_recall"])
        if nr_r > nr_b + 1e-9:
            best = row
        elif abs(nr_r - nr_b) <= 1e-9 and float(row["alpha"]) < float(best["alpha"]):
            best = row

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(min_allowed_f1),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(_guard(best)),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    slice_ids = np.asarray(slice_ids, dtype=int).ravel()

    nr_mask = slice_ids == 3
    dc_mask = slice_ids == 0
    dc_neg_mask = dc_mask & (y_true == 0)
    n_dc_neg = int(np.sum(dc_neg_mask))

    thresholds = [round(0.15 + 0.05 * i, 2) for i in range(15)]
    candidates: list[dict] = []
    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        # night_rain metrics
        yt_nr = y_true[nr_mask]
        yp_nr = y_pred[nr_mask]
        tp = int(np.sum((yt_nr == 1) & (yp_nr == 1)))
        fp = int(np.sum((yt_nr == 0) & (yp_nr == 1)))
        fn = int(np.sum((yt_nr == 1) & (yp_nr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        # day_clear FPR
        fp_dc = int(np.sum(y_pred[dc_neg_mask] == 1)) if n_dc_neg > 0 else 0
        fpr_dc = float(fp_dc / n_dc_neg) if n_dc_neg > 0 else 0.0
        candidates.append({
            "threshold": float(th),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(fpr_dc),
        })

    eligible = [c for c in candidates if c["day_clear_fpr"] <= float(max_day_fpr) + 1e-12]
    if eligible:
        best = eligible[0]
        for c in eligible[1:]:
            if c["night_rain_f1"] > best["night_rain_f1"] + 1e-9:
                best = c
            elif abs(c["night_rain_f1"] - best["night_rain_f1"]) <= 1e-9:
                if abs(c["threshold"] - 0.50) < abs(best["threshold"] - 0.50) - 1e-9:
                    best = c
    else:
        best = candidates[0]
        for c in candidates[1:]:
            if c["day_clear_fpr"] < best["day_clear_fpr"] - 1e-9:
                best = c
            elif abs(c["day_clear_fpr"] - best["day_clear_fpr"]) <= 1e-9:
                if c["night_rain_f1"] > best["night_rain_f1"] + 1e-9:
                    best = c
                elif abs(c["night_rain_f1"] - best["night_rain_f1"]) <= 1e-9:
                    if abs(c["threshold"] - 0.50) < abs(best["threshold"] - 0.50) - 1e-9:
                        best = c
    return best


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y, dtype=int).ravel()
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y, dtype=int).ravel()
    sl_va = np.asarray(real_val_slices, dtype=int).ravel()
    U_nr = np.asarray(real_unlabeled_nr, dtype=float)

    # 1. Baseline model on real_train
    m_base = train_detector_head(X_tr, y_tr)
    p_base_va = m_base.predict_proba(X_va)
    sm_base = audit.slice_metrics(y_va, p_base_va, sl_va, threshold=0.5)
    base_dc_f1 = sm_base["per_slice"]["day_clear"]["f1"]

    # 2. Tune Label Trust thresholds on audit subset if available, else strict defaults
    best_gen_mask = None
    if gen_pack and "prompt_boxes" in gen_pack and len(gen_pack.get("label", [])) > 0:
        has_audit = (
            "audit_mask" in gen_pack
            and "audit_is_clean" in gen_pack
            and int(np.sum(gen_pack["audit_mask"])) > 0
        )
        if has_audit:
            best_kept = -1
            for mi in (0.55, 0.60, 0.65, 0.70, 0.75):
                for ms in (0.50, 0.55, 0.60, 0.65, 0.70):
                    km_cand, _ = label_trust.filter_label_trust(
                        gen_pack, min_iou=mi, min_score=ms, max_ghosts=0
                    )
                    aq = label_trust.audit_filter_quality(
                        km_cand, gen_pack["audit_mask"], gen_pack["audit_is_clean"]
                    )
                    if aq["kept_in_audit"] > 0 and aq["clean_precision_kept"] >= 0.98:
                        n_k = int(np.sum(km_cand))
                        if n_k > best_kept:
                            best_kept = n_k
                            best_gen_mask = km_cand
        if best_gen_mask is None:
            best_gen_mask, _ = label_trust.filter_label_trust(
                gen_pack, min_iou=0.65, min_score=0.60, max_ghosts=0
            )
        gen_keep, _ = curation.dedup_and_decontaminate(
            gen_pack["emb"], best_gen_mask, X_va, dup_thresh=0.95, leak_thresh=0.95
        )
        gen_X = np.asarray(gen_pack["emb"][gen_keep], dtype=float)
        gen_y = np.asarray(gen_pack["label"][gen_keep], dtype=int).ravel()
    else:
        gen_X = np.empty((0, X_tr.shape[1]), dtype=float)
        gen_y = np.empty((0,), dtype=int)

    # 3. Sanitize sim_pool & apply multi-seed Targeted DR to reduce variance
    sim_X_clean, sim_y_clean, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(sim_X_clean) > 0 and len(U_nr) > 0:
        # Also sanitize unlabeled real log against any non-finite values
        u_fin = np.all(np.isfinite(U_nr), axis=1)
        U_clean = U_nr[u_fin] if np.any(u_fin) else U_nr
        gap_stats = sim_adapt.estimate_real_gap(sim_X_clean, U_clean)
        sim_dr_list = [
            sim_adapt.apply_targeted_dr(sim_X_clean, gap_stats, seed=101 + s, jitter_range=0.12)
            for s in range(3)
        ]
        sim_dr_X = np.vstack(sim_dr_list)
        sim_dr_y = np.tile(sim_y_clean, 3)
    else:
        sim_dr_X = np.empty((0, X_tr.shape[1]), dtype=float)
        sim_dr_y = np.empty((0,), dtype=int)

    # 4. Combine curated gen + adapted sim with balanced class weights per source
    synth_parts_X, synth_parts_y, synth_parts_w = [], [], []
    for src_X, src_y in ((gen_X, gen_y), (sim_dr_X, sim_dr_y)):
        if len(src_y) == 0:
            continue
        pos_m = src_y == 1
        neg_m = src_y == 0
        n_pos, n_neg = int(np.sum(pos_m)), int(np.sum(neg_m))
        w_src = np.ones(len(src_y), dtype=float)
        if n_pos > 0 and n_neg > 0:
            w_src[pos_m] = 0.5 / float(n_pos)
            w_src[neg_m] = 0.5 / float(n_neg)
        else:
            w_src[:] = 1.0 / float(len(src_y))
        synth_parts_X.append(src_X)
        synth_parts_y.append(src_y)
        synth_parts_w.append(w_src)

    if synth_parts_X:
        S_X = np.vstack(synth_parts_X)
        S_y = np.concatenate(synth_parts_y)
        S_w_base = np.concatenate(synth_parts_w)
        S_w_base = S_w_base / float(np.sum(S_w_base))
    else:
        S_X = np.empty((0, X_tr.shape[1]), dtype=float)
        S_y = np.empty((0,), dtype=int)
        S_w_base = np.empty((0,), dtype=float)

    # 5. Grid search over alpha, l2_reg, temperature scaling, and threshold on real_val
    B = float(len(y_tr))
    best_obj = -1e9
    best_result = {
        "w": m_base.w.copy(),
        "b": float(m_base.b),
        "threshold": 0.5,
    }

    alphas = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65) if len(S_y) > 0 else (0.0,)
    l2_regs = (1.5, 3.5, 6.0)
    temps = (0.7, 0.85, 1.0, 1.15, 1.35)
    th_grid = [round(0.25 + 0.05 * i, 2) for i in range(11)]  # 0.25 .. 0.75

    for alpha in alphas:
        if alpha <= 0.0 or len(S_y) == 0:
            X_mix, y_mix = X_tr, y_tr
            w_mix = np.ones(len(y_tr), dtype=float)
        else:
            X_mix = np.vstack([X_tr, S_X])
            y_mix = np.concatenate([y_tr, S_y])
            w_r = np.full(len(y_tr), (1.0 - alpha), dtype=float)
            w_s = S_w_base * (alpha * B)
            w_mix = np.concatenate([w_r, w_s])

        for l2_reg in l2_regs:
            head = train_detector_head(X_mix, y_mix, w_mix, l2_reg=l2_reg)
            logits_va = X_va @ head.w + head.b

            # Pick best 1D temperature on val to minimize ECE (tie-break: closest to 1.0)
            best_t = 1.0
            best_ece = 1e9
            for t in temps:
                p_t = 1.0 / (1.0 + np.exp(-np.clip(t * logits_va, -35.0, 35.0)))
                ece_t = expected_calibration_error(y_va, p_t, n_bins=10)
                if ece_t < best_ece - 1e-6 or (
                    abs(ece_t - best_ece) <= 1e-6 and abs(t - 1.0) < abs(best_t - 1.0)
                ):
                    best_ece = ece_t
                    best_t = t

            w_cal = head.w * best_t
            b_cal = float(head.b * best_t)
            p_va = DetectorHead(w=w_cal, b=b_cal).predict_proba(X_va)
            ece_va = expected_calibration_error(y_va, p_va, n_bins=10)

            for th in th_grid:
                sm = audit.slice_metrics(y_va, p_va, sl_va, threshold=th)
                nr_f1 = sm["per_slice"]["night_rain"]["f1"]
                dc_f1 = sm["per_slice"]["day_clear"]["f1"]
                # Match evaluation objective with conservative margins on val
                nr_sc = float(np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0))
                dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 15.0
                ece_pen = max(0.0, ece_va - 0.05) * 6.0
                # Slight preference for moderate threshold & alpha for generalization
                reg_pen = 0.005 * abs(th - 0.50) + 0.005 * alpha
                obj = nr_sc - dc_pen - ece_pen - reg_pen
                if obj > best_obj + 1e-9:
                    best_obj = obj
                    best_result = {
                        "w": w_cal.copy(),
                        "b": b_cal,
                        "threshold": float(th),
                    }

    return best_result
