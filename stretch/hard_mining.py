"""ST2 (+5 điểm) · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách.

Chấm điểm độ bất định của `det-v1` trên kho dữ liệu tổng hợp đã làm sạch (gen + Targeted DR sim),
chỉ giữ lại 50 % mẫu gần biên quyết định nhất (`|p - 0.5|` nhỏ nhất), rồi so sánh đường cong trộn `α`
giữa:
  1. Chọn ngẫu nhiên 50 % (trung bình trên 10 seed để giảm nhiễu ngẫu nhiên),
  2. Hard-mining 50 % (gần biên quyết định nhất, có cân bằng lớp tối thiểu 40 %),
  3. Toàn bộ 100 % kho tổng hợp (tham chiếu).
Tất cả chạy ở cùng ngân sách huấn luyện (`make_same_budget_mix`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt


ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.45, 0.65, 0.85)


def build_clean_synth_pool(pack) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập real train/val và kho dữ liệu tổng hợp đã qua CP2 + CP3 + CP4."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep_trust, _ = label_trust.filter_label_trust(G, min_iou=0.60, min_score=0.55, max_ghosts=0)
    keep_gen, _ = curation.dedup_and_decontaminate(G["emb"], keep_trust, X_va, dup_thresh=0.95, leak_thresh=0.95)
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gap = sim_adapt.estimate_real_gap(sim_X, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(sim_X, gap, seed=42)

    synth_X = np.vstack([G["emb"][keep_gen], sim_dr])
    synth_y = np.concatenate([G["label"][keep_gen], sim_y])
    return X_tr, y_tr, X_va, y_va, sl_va, synth_X, synth_y


def sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, synth_X, synth_y) -> list[dict]:
    rows = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, a)
        mh = train_detector_head(Xm, ym, wm)
        probs = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs, sl_va, threshold=0.5)
        ece = mixing.expected_calibration_error(y_va, probs, n_bins=10)
        rows.append({
            "alpha": float(a),
            "night_rain_recall": float(sm["per_slice"]["night_rain"]["recall"]),
            "night_rain_f1": float(sm["per_slice"]["night_rain"]["f1"]),
            "day_clear_recall": float(sm["per_slice"]["day_clear"]["recall"]),
            "day_clear_f1": float(sm["per_slice"]["day_clear"]["f1"]),
            "macro_recall": float(sm["macro_recall"]),
            "ece": float(ece),
        })
    return rows


def run_hard_mining_experiment(pack, n_random_seeds: int = 10) -> dict:
    X_tr, y_tr, X_va, y_va, sl_va, synth_X, synth_y = build_clean_synth_pool(pack)
    n_total = len(synth_y)
    half_k = n_total // 2

    # 1. Huấn luyện det-v1 trên dữ liệu thật và chấm điểm độ bất định |p - 0.5|
    v1 = train_detector_head(X_tr, y_tr)
    v1_probs = v1.predict_proba(synth_X)
    margins = np.abs(v1_probs - 0.5)

    # Hard-mining thuần 50% (|p - 0.5| nhỏ nhất)
    hard_raw_idx = np.argsort(margins, kind="mergesort")[:half_k]
    # Hard-mining cân bằng lớp 50% (dùng select_informative_budget)
    hard_bal_mask = curation.select_informative_budget(
        synth_y, v1_probs, np.ones(n_total, dtype=bool), budget_k=half_k, min_class_ratio=0.40
    )

    curve_full = sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, synth_X, synth_y)
    curve_hard_raw = sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, synth_X[hard_raw_idx], synth_y[hard_raw_idx])
    curve_hard_bal = sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, synth_X[hard_bal_mask], synth_y[hard_bal_mask])

    # Random 50% trung bình qua nhiều seed
    rand_curves = []
    for s in range(n_random_seeds):
        rng = np.random.default_rng(1000 + s)
        ridx = rng.choice(n_total, size=half_k, replace=False)
        rand_curves.append(sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, synth_X[ridx], synth_y[ridx]))

    curve_rand_mean = []
    for i, a in enumerate(ALPHAS):
        curve_rand_mean.append({
            "alpha": float(a),
            "night_rain_recall": float(np.mean([c[i]["night_rain_recall"] for c in rand_curves])),
            "night_rain_recall_std": float(np.std([c[i]["night_rain_recall"] for c in rand_curves])),
            "night_rain_f1": float(np.mean([c[i]["night_rain_f1"] for c in rand_curves])),
            "day_clear_recall": float(np.mean([c[i]["day_clear_recall"] for c in rand_curves])),
            "day_clear_f1": float(np.mean([c[i]["day_clear_f1"] for c in rand_curves])),
            "macro_recall": float(np.mean([c[i]["macro_recall"] for c in rand_curves])),
            "ece": float(np.mean([c[i]["ece"] for c in rand_curves])),
        })

    return {
        "total_clean_synth": int(n_total),
        "subset_size_50pct": int(half_k),
        "hard_raw_pos_ratio": float(np.mean(synth_y[hard_raw_idx] == 1)),
        "hard_bal_pos_ratio": float(np.mean(synth_y[hard_bal_mask] == 1)),
        "full_pos_ratio": float(np.mean(synth_y == 1)),
        "full_100pct": curve_full,
        "random_50pct_mean10": curve_rand_mean,
        "hard_mining_50pct_raw": curve_hard_raw,
        "hard_mining_50pct_balanced": curve_hard_bal,
        "selection_full": mixing.select_mix_ratio(curve_full, max_day_drop=0.04),
        "selection_random_50pct": mixing.select_mix_ratio(curve_rand_mean, max_day_drop=0.04),
        "selection_hard_raw_50pct": mixing.select_mix_ratio(curve_hard_raw, max_day_drop=0.04),
        "selection_hard_bal_50pct": mixing.select_mix_ratio(curve_hard_bal, max_day_drop=0.04),
    }


def plot_comparison(res: dict, out_png: Path) -> None:
    alphas = [r["alpha"] for r in res["full_100pct"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    # Panel 1: night_rain recall
    ax = axes[0]
    ax.plot(alphas, [r["night_rain_recall"] for r in res["random_50pct_mean10"]], "o--", label="Random 50% (mean 10 seeds)", color="#6b7280")
    ax.plot(alphas, [r["night_rain_recall"] for r in res["hard_mining_50pct_raw"]], "s-", label="Hard-mining 50% (|p-0.5| min)", color="#dc2626")
    ax.plot(alphas, [r["night_rain_recall"] for r in res["hard_mining_50pct_balanced"]], "^-", label="Hard-mining 50% (balanced)", color="#2563eb")
    ax.plot(alphas, [r["night_rain_recall"] for r in res["full_100pct"]], "d:", label="Full 100% (reference)", color="#16a34a")
    ax.set_title("Night Rain Recall theo tỷ lệ trộn α (cùng ngân sách)")
    ax.set_xlabel("Tỷ lệ dữ liệu tổng hợp α")
    ax.set_ylabel("Night Rain Recall")
    ax.set_ylim(0.45, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: day_clear F1
    ax = axes[1]
    ax.plot(alphas, [r["day_clear_f1"] for r in res["random_50pct_mean10"]], "o--", label="Random 50% (mean 10 seeds)", color="#6b7280")
    ax.plot(alphas, [r["day_clear_f1"] for r in res["hard_mining_50pct_raw"]], "s-", label="Hard-mining 50% (|p-0.5| min)", color="#dc2626")
    ax.plot(alphas, [r["day_clear_f1"] for r in res["hard_mining_50pct_balanced"]], "^-", label="Hard-mining 50% (balanced)", color="#2563eb")
    ax.plot(alphas, [r["day_clear_f1"] for r in res["full_100pct"]], "d:", label="Full 100% (reference)", color="#16a34a")
    base_f1 = res["full_100pct"][0]["day_clear_f1"]
    ax.axhline(base_f1 - 0.04, color="#f59e0b", linestyle="-.", linewidth=1.2, label="Guardrail (-4.0%)")
    ax.set_title("Day Clear F1 (nhóm bảo vệ) theo tỷ lệ trộn α")
    ax.set_xlabel("Tỷ lệ dữ liệu tổng hợp α")
    ax.set_ylabel("Day Clear F1")
    ax.set_ylim(0.78, 1.00)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    pack = load_pack(LAB_DIR / "data" / "my_data")
    res = run_hard_mining_experiment(pack, n_random_seeds=10)

    out_json = LAB_DIR / "stretch" / "st2_hard_mining_results.json"
    out_png = LAB_DIR / "stretch" / "fig_st2_hard_mining.png"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_comparison(res, out_png)

    print(f"Tổng kho tổng hợp sạch: {res['total_clean_synth']} -> 50% = {res['subset_size_50pct']} mẫu")
    print(f"Tỷ lệ nhãn dương: full={res['full_pos_ratio']:.3f}, hard_raw={res['hard_raw_pos_ratio']:.3f}, hard_bal={res['hard_bal_pos_ratio']:.3f}")
    print("\nα     | Rand50 NR_Rec (DC_F1) | HardRaw50 NR_Rec (DC_F1) | HardBal50 NR_Rec (DC_F1) | Full100 NR_Rec (DC_F1)")
    for i, a in enumerate(ALPHAS):
        rr = res["random_50pct_mean10"][i]
        hr = res["hard_mining_50pct_raw"][i]
        hb = res["hard_mining_50pct_balanced"][i]
        fl = res["full_100pct"][i]
        print(
            f"{a:4.2f}  | {rr['night_rain_recall']:.4f} ({rr['day_clear_f1']:.4f})      "
            f"| {hr['night_rain_recall']:.4f} ({hr['day_clear_f1']:.4f})         "
            f"| {hb['night_rain_recall']:.4f} ({hb['day_clear_f1']:.4f})         "
            f"| {fl['night_rain_recall']:.4f} ({fl['day_clear_f1']:.4f})"
        )
    print(f"\nĐã lưu kết quả ST2 tại {out_json} và biểu đồ tại {out_png}")


if __name__ == "__main__":
    main()
