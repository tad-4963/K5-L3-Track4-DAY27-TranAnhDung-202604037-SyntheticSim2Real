"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math
import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.shape[0] == 0 or B.shape[0] == 0:
        return np.zeros((A.shape[0], B.shape[0]), dtype=float)
    norm_a = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return (A / norm_a) @ (B / norm_b).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    embs = np.asarray(embs, dtype=float)
    cand = np.asarray(candidate_mask, dtype=bool).ravel()
    val_embs = np.asarray(val_embs, dtype=float)

    cand_idx = np.where(cand)[0]
    candidates_in = int(len(cand_idx))
    dropped_val_leak = 0
    dropped_duplicate = 0

    if candidates_in > 0 and len(val_embs) > 0:
        sim_val = cosine_sim_matrix(embs[cand_idx], val_embs)
        max_sim_val = np.max(sim_val, axis=1)
        is_leak = max_sim_val >= float(leak_thresh)
        dropped_val_leak = int(np.sum(is_leak))
        remaining_idx = cand_idx[~is_leak]
    else:
        remaining_idx = cand_idx

    kept_indices: list[int] = []
    if len(remaining_idx) > 0:
        rem_embs = embs[remaining_idx]
        norms = np.maximum(np.linalg.norm(rem_embs, axis=1, keepdims=True), 1e-12)
        rem_unit = rem_embs / norms
        kept_mat = np.empty((len(remaining_idx), embs.shape[1]), dtype=float)
        n_kept = 0
        for pos, idx in enumerate(remaining_idx):
            u = rem_unit[pos]
            if n_kept > 0 and float(np.max(kept_mat[:n_kept] @ u)) >= float(dup_thresh):
                dropped_duplicate += 1
                continue
            kept_mat[n_kept] = u
            n_kept += 1
            kept_indices.append(int(idx))

    final_keep_mask = np.zeros(len(cand), dtype=bool)
    if kept_indices:
        final_keep_mask[kept_indices] = True

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": int(dropped_val_leak),
        "dropped_duplicate": int(dropped_duplicate),
        "kept_final": int(len(kept_indices)),
    }
    return final_keep_mask, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if w.size == 0:
        return 0.0
    s = float(np.sum(w))
    if s <= 0.0:
        return 0.0
    s2 = float(np.sum(w * w))
    return float((s * s) / s2) if s2 > 0.0 else 0.0


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels, dtype=int).ravel()
    probs = np.asarray(v1_probs, dtype=float).ravel()
    km = np.asarray(keep_mask, dtype=bool).ravel()

    selected = np.zeros(len(labels), dtype=bool)
    cand_idx = np.where(km)[0]
    if budget_k <= 0 or len(cand_idx) == 0:
        return selected
    if len(cand_idx) <= budget_k:
        selected[cand_idx] = True
        return selected

    u = 1.0 - np.abs(2.0 * probs - 1.0)
    pos = sorted([int(i) for i in cand_idx if labels[i] == 1], key=lambda i: (-float(u[i]), i))
    neg = sorted([int(i) for i in cand_idx if labels[i] == 0], key=lambda i: (-float(u[i]), i))

    q = int(math.floor(budget_k * float(min_class_ratio)))
    chosen = pos[:q] + neg[:q]
    chosen_set = set(chosen)
    rem_budget = budget_k - len(chosen)
    if rem_budget > 0:
        rest = sorted(
            [int(i) for i in cand_idx if int(i) not in chosen_set],
            key=lambda i: (-float(u[i]), i),
        )
        chosen.extend(rest[:rem_budget])

    selected[chosen] = True
    return selected
