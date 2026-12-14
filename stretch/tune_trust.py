"""ST1 (+5 điểm) · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay 60 mẫu.

Quét lưới ngưỡng (min_iou, min_score) trên tập con kiểm tay (`audit_mask`, `audit_is_clean`)
sao cho `clean_precision_kept >= 0.98` và giữ lại được nhiều mẫu nhất, rồi đo thay đổi
hiệu năng `night_rain` ở CP5 so với ngưỡng mặc định `(min_iou=0.60, min_score=0.55)`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt


def tune_label_trust_thresholds(
    gen_pack: dict,
    min_precision: float = 0.98,
    iou_grid: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
    score_grid: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
    max_ghosts: int = 0,
) -> dict:
    """Quét lưới (min_iou, min_score) tối đa hóa số mẫu giữ lại với clean_precision_kept >= min_precision."""
    grid_rows = []
    best = None
    for mi in iou_grid:
        for ms in score_grid:
            keep, rep = label_trust.filter_label_trust(
                gen_pack, min_iou=mi, min_score=ms, max_ghosts=max_ghosts
            )
            aq = label_trust.audit_filter_quality(
                keep, gen_pack["audit_mask"], gen_pack["audit_is_clean"]
            )
            row = {
                "min_iou": float(mi),
                "min_score": float(ms),
                "kept": int(rep["kept"]),
                "retention_rate": float(rep["retention_rate"]),
                "kept_in_audit": int(aq["kept_in_audit"]),
                "clean_precision_kept": float(aq["clean_precision_kept"]),
                "dirty_rejection_recall": float(aq["dirty_rejection_recall"]),
                "residual_noise_rate": float(aq["residual_noise_rate"]),
            }
            grid_rows.append(row)
            if aq["kept_in_audit"] > 0 and aq["clean_precision_kept"] >= min_precision - 1e-12:
                if best is None or (
                    row["kept"] > best["kept"]
                    or (row["kept"] == best["kept"] and row["clean_precision_kept"] > best["clean_precision_kept"])
                    or (
                        row["kept"] == best["kept"]
                        and abs(row["clean_precision_kept"] - best["clean_precision_kept"]) <= 1e-12
                        and (row["min_iou"] + row["min_score"]) > (best["min_iou"] + best["min_score"])
                    )
                ):
                    best = row
    return {"best": best, "grid_size": len(grid_rows), "grid": grid_rows}


def evaluate_cp5_with_thresholds(pack, min_iou: float, min_score: float, max_day_drop: float = 0.04) -> dict:
    """Chạy lại luồng CP2 -> CP3 -> CP4 -> CP5 với cặp ngưỡng (min_iou, min_score) cho trước."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep_trust, trust_rep = label_trust.filter_label_trust(
        G, min_iou=min_iou, min_score=min_score, max_ghosts=0
    )
    aq = label_trust.audit_filter_quality(keep_trust, G["audit_mask"], G["audit_is_clean"])
    keep_gen, cur_stats = curation.dedup_and_decontaminate(
        G["emb"], keep_trust, X_va, dup_thresh=0.95, leak_thresh=0.95
    )

    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gap = sim_adapt.estimate_real_gap(sim_X, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(sim_X, gap, seed=42)

    cur_X = np.vstack([G["emb"][keep_gen], sim_dr])
    cur_y = np.concatenate([G["label"][keep_gen], sim_y])

    alphas = (0.0, 0.1, 0.2, 0.3, 0.45, 0.65, 0.85)
    sweep_rows = []
    heads = {}
    for a in alphas:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        probs = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs, sl_va, threshold=0.5)
        ece = mixing.expected_calibration_error(y_va, probs, n_bins=10)
        sweep_rows.append({
            "alpha": float(a),
            "night_rain_recall": float(sm["per_slice"]["night_rain"]["recall"]),
            "night_rain_f1": float(sm["per_slice"]["night_rain"]["f1"]),
            "day_clear_recall": float(sm["per_slice"]["day_clear"]["recall"]),
            "day_clear_f1": float(sm["per_slice"]["day_clear"]["f1"]),
            "macro_recall": float(sm["macro_recall"]),
            "ece": float(ece),
        })
        heads[a] = (mh, probs)

    sel = mixing.select_mix_ratio(sweep_rows, max_day_drop=max_day_drop)
    sel_a = sel["selected_alpha"]
    _, sel_probs = heads[sel_a]
    cal = mixing.calibrate_decision_threshold(y_va, sel_probs, sl_va, max_day_fpr=0.05)

    return {
        "min_iou": float(min_iou),
        "min_score": float(min_score),
        "trust_kept": int(trust_rep["kept"]),
        "gen_kept_after_dedup": int(cur_stats["kept_final"]),
        "clean_precision_kept": float(aq["clean_precision_kept"]),
        "dirty_rejection_recall": float(aq["dirty_rejection_recall"]),
        "selected_alpha": float(sel_a),
        "selected_night_rain_recall": float(sel["selected_night_rain_recall"]),
        "selected_day_clear_f1": float(sel["selected_day_clear_f1"]),
        "calibrated_threshold": float(cal["threshold"]),
        "calibrated_night_rain_f1": float(cal["night_rain_f1"]),
        "calibrated_night_rain_recall": float(cal["night_rain_recall"]),
        "calibrated_day_clear_fpr": float(cal["day_clear_fpr"]),
        "sweep": sweep_rows,
    }


def main() -> None:
    datasets = {
        "my_data": LAB_DIR / "data" / "my_data",
        "P1": LAB_DIR / "tests" / "fixtures" / "P1",
        "P2": LAB_DIR / "tests" / "fixtures" / "P2",
    }
    summary = {}
    for name, path in datasets.items():
        if not (path / "meta.json").is_file():
            continue
        pack = load_pack(path)
        tuning = tune_label_trust_thresholds(pack.gen, min_precision=0.98)
        best = tuning["best"]
        default_res = evaluate_cp5_with_thresholds(pack, min_iou=0.60, min_score=0.55)
        tuned_res = evaluate_cp5_with_thresholds(
            pack, min_iou=best["min_iou"], min_score=best["min_score"]
        )
        summary[name] = {
            "tuned_params": {
                "min_iou": best["min_iou"],
                "min_score": best["min_score"],
                "clean_precision_kept": best["clean_precision_kept"],
                "kept_vs_default": f"{tuned_res['trust_kept']} vs {default_res['trust_kept']} ({tuned_res['trust_kept'] - default_res['trust_kept']:+d})",
                "after_dedup_vs_default": f"{tuned_res['gen_kept_after_dedup']} vs {default_res['gen_kept_after_dedup']} ({tuned_res['gen_kept_after_dedup'] - default_res['gen_kept_after_dedup']:+d})",
            },
            "default_0.60_0.55": default_res,
            "tuned_best": tuned_res,
            "delta_night_rain_recall": round(
                tuned_res["selected_night_rain_recall"] - default_res["selected_night_rain_recall"], 6
            ),
            "delta_day_clear_f1": round(
                tuned_res["selected_day_clear_f1"] - default_res["selected_day_clear_f1"], 6
            ),
        }
        print(
            f"[{name}] Default (0.60, 0.55): kept={default_res['trust_kept']} (dedup={default_res['gen_kept_after_dedup']}), "
            f"alpha*={default_res['selected_alpha']:.2f}, NR_rec={default_res['selected_night_rain_recall']:.4f}, "
            f"DC_F1={default_res['selected_day_clear_f1']:.4f}"
        )
        print(
            f"[{name}] Tuned   ({best['min_iou']:.2f}, {best['min_score']:.2f}): kept={tuned_res['trust_kept']} (dedup={tuned_res['gen_kept_after_dedup']}), "
            f"prec={best['clean_precision_kept']:.4f}, alpha*={tuned_res['selected_alpha']:.2f}, "
            f"NR_rec={tuned_res['selected_night_rain_recall']:.4f} ({summary[name]['delta_night_rain_recall']:+.4f}), "
            f"DC_F1={tuned_res['selected_day_clear_f1']:.4f} ({summary[name]['delta_day_clear_f1']:+.4f})"
        )

    out_path = LAB_DIR / "stretch" / "st1_tune_trust_results.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Đã lưu kết quả ST1 tại {out_path}")


if __name__ == "__main__":
    main()
