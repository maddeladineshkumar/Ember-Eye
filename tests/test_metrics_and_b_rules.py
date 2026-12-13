"""Tests for D-04 Metric Contract v1.0, 8-CC size-bin conservation, threshold ties, and B_RULES."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from src.data.radiometry import extract_core_bands, process_fusioka_l1c
from src.eval.metrics import (
    SIZE_BINS,
    StreamingLogitFloat16AP,
    StreamingThresholdSweep,
    TileMetricsAccumulator,
    combine_b_rules,
    compute_binary_metrics_from_counts,
    compute_patch_confusion_and_size_bins,
    evaluate_split_predictions,
    select_threshold_oof,
)
from src.utils.config import REPO_ROOT


def test_binary_metrics_edge_cases() -> None:
    # All empty (TP=FP=FN=0): P=0, R=0, F1=1.0, IoU=1.0 per D-04
    m0 = compute_binary_metrics_from_counts(0, 0, 0)
    assert m0 == {"precision": 0.0, "recall": 0.0, "f1": 1.0, "iou": 1.0}

    # TP=0 with FP>0 or FN>0: F1=0.0, IoU=0.0
    m1 = compute_binary_metrics_from_counts(0, 4, 2)
    assert m1 == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 0.0}

    m2 = compute_binary_metrics_from_counts(3, 1, 2)
    assert m2["precision"] == pytest.approx(0.75)
    assert m2["recall"] == pytest.approx(0.60)
    assert m2["f1"] == pytest.approx(6.0 / 9.0)
    assert m2["iou"] == pytest.approx(3.0 / 6.0)


def test_8cc_size_bins_tie_breaking_nodata_and_conservation() -> None:
    gt = np.zeros((16, 16), dtype=np.uint8)
    pred = np.zeros((16, 16), dtype=np.uint8)
    valid = np.ones((16, 16), dtype=bool)

    # 1. Diagonal 2-pixel tiny GT component at (1,1) and (2,2) -> 8-CC merges into area=2 (tiny_1_2px)
    gt[1, 1] = 1
    gt[2, 2] = 1
    pred[1, 1] = 1        # 1 TP on tiny
    pred[1, 2] = 1        # 1 FP attached to tiny GT component -> FP goes to tiny_1_2px
    # (2,2) missed -> 1 FN on tiny

    # 2. Predicted bridge overlapping tiny GT (area=1, ov=1) AND large GT (area=12, ov=1)
    # Tie on overlap_area=1 -> D-04 tie-breaker picks largest GT component area (large_gt_10px)!
    gt[5, 1] = 1          # tiny GT area=1
    gt[5, 4:10] = 1
    gt[6, 4:10] = 1       # large GT 2x6 area=12
    pred[5, 1:5] = 1      # touches gt[5,1] (1 px) AND gt[5,4] (1 px), plus FP at (5,2),(5,3) -> 2 FP -> large_gt_10px!

    # 3. Standalone FP component of size 4 (small_3_10px) at row 10, cols 1..4
    pred[10, 1:5] = 1     # 4 FP -> small_3_10px

    # 4. Pure FN component of size 3 (small_3_10px) at row 12, cols 1..3
    gt[12, 1:4] = 1       # 3 FN -> small_3_10px

    # 5. Fake GT=1 & Pred=1 on invalid NO_DATA cells -> MUST be completely excluded!
    valid[14, 14] = False
    gt[14, 14] = 1
    pred[14, 14] = 1
    valid[14, 15] = False
    pred[14, 15] = 1

    res = compute_patch_confusion_and_size_bins(gt, pred, valid)
    # Exact hand totals:
    # tiny_1_2px: GT components {(1,1),(2,2)} [TP=1, FN=1] + {(5,1)} [TP=1, FN=0]; FP from (1,2)=1
    # small_3_10px: GT {(12,1..3)} [TP=0, FN=3]; standalone FP (10,1..4)=4
    # large_gt_10px: GT {2x6 block=12} [TP=1, FN=11]; bridged FP (5,2..3)=2
    assert res["tp"] == 3
    assert res["fp"] == 7
    assert res["fn"] == 15
    assert res["valid_pixels"] == 16 * 16 - 2
    assert res["bin_counts"]["tiny_1_2px"] == {"tp": 2, "fp": 1, "fn": 1}
    assert res["bin_counts"]["small_3_10px"] == {"tp": 0, "fp": 4, "fn": 3}
    assert res["bin_counts"]["large_gt_10px"] == {"tp": 1, "fp": 2, "fn": 11}


def test_scene_macro_zero_fire_handling_and_pr_auc() -> None:
    valid = np.ones((10, 10), dtype=bool)
    # Tile A (positive): 2 GT, 2 TP, 2 FP -> F1=2*2/(4+2+0)=2/3, IoU=2/4=0.5
    gt_a = np.zeros((10, 10), dtype=np.uint8)
    gt_a[0, :2] = 1
    prob_a = np.full((10, 10), 0.1, dtype=np.float32)
    prob_a[0, :4] = 0.9
    pred_a = prob_a >= 0.5

    # Tile B (positive): 2 GT, 0 TP, 1 FP, 2 FN -> F1=0.0, IoU=0.0
    gt_b = np.zeros((10, 10), dtype=np.uint8)
    gt_b[0, :2] = 1
    prob_b = np.full((10, 10), 0.1, dtype=np.float32)
    prob_b[2, 0] = 0.9
    pred_b = prob_b >= 0.5

    # Tile Z (zero-fire): 0 GT, 3 FP out of 100 valid px -> zero_fire_tile_fp_rate = 0.03
    gt_z = np.zeros((10, 10), dtype=np.uint8)
    prob_z = np.full((10, 10), 0.1, dtype=np.float32)
    prob_z[5, :3] = 0.9
    pred_z = prob_z >= 0.5

    m = evaluate_split_predictions(
        ["T_POS1", "T_POS2", "T_ZERO"],
        [gt_a, gt_b, gt_z],
        [pred_a, pred_b, pred_z],
        [valid, valid, valid],
        probs=[prob_a, prob_b, prob_z],
    )
    assert m["positive_scene_count"] == 2
    assert m["zero_fire_scene_count"] == 1
    assert m["scene_macro_f1"] == pytest.approx((2.0 / 3.0 + 0.0) / 2.0)
    assert m["scene_macro_iou"] == pytest.approx((0.5 + 0.0) / 2.0)
    assert m["zero_fire_tile_fp_pixels"] == 3
    assert m["zero_fire_tile_valid_pixels"] == 100
    assert m["zero_fire_tile_fp_rate"] == pytest.approx(0.03)
    assert 0.0 <= m["pr_auc"] <= 1.0

    # Fold with no zero-fire tiles -> zero_fire_tile_fp_rate is None
    m_pos_only = evaluate_split_predictions(["T_POS1"], [gt_a], [pred_a], [valid])
    assert m_pos_only["zero_fire_tile_fp_rate"] is None
    assert m_pos_only["pr_auc"] is None


def test_select_threshold_oof_tie_breaking() -> None:
    valid = np.ones((4, 4), dtype=bool)
    gt = np.zeros((4, 4), dtype=np.uint8)
    gt[0, 0] = 1
    # Probs: positive pixel at 0.70, negative pixels at 0.10.
    # Every tau in [0.105, 0.70] gives identical F1 = 1.0!
    # Distances to 0.50: 0.50 is inside [0.105, 0.70], so tau = 0.50 wins!
    prob1 = np.full((4, 4), 0.10, dtype=np.float32)
    prob1[0, 0] = 0.70
    tau1, score1 = select_threshold_oof(["T1"], [gt], [prob1], [valid])
    assert score1 == pytest.approx(1.0)
    assert tau1 == pytest.approx(0.50)

    # Symmetrical tie around 0.50:
    # Suppose pos=0.60 and one neg=0.40? Wait: tau<=0.40 has FP, tau>0.60 has FN.
    # Create exact tie between [0.35..0.40] and [0.60..0.65] -> closest to 0.50 are 0.40 and 0.60;
    # D-04 picks lower threshold (0.40)!
    # How: if pos1=0.60, pos2=0.40, neg=0.399? No, at tau=0.40 TP=2,FP=1->F1=4/5; at tau=0.60 TP=1,FP=0,FN=1->F1=2/3.
    # Easier: 1 pos at 0.60, 1 neg at 0.35 -> F1=1.0 on [0.355..0.60], closest to 0.50 is 0.50.
    # Force an exact valley around 0.50? Impossible on monotonic thresholding of a single scene with fixed counts unless F1 happens to match at 0.40 and 0.60!
    # Build two tiles where F1(0.40) == F1(0.60) > F1(0.50)? No, F1 can dip at 0.50:
    # Tile 1: 1 pos at 0.60, 1 neg at 0.45 -> F1(0.40)=2/3, F1(0.50)=1.0, F1(0.60)=1.0 -> asymmetric tie: 0.50 closer.
    # Instead test asymmetric range [0.545..0.80] where F1=1.0 -> closest to 0.50 is 0.545!
    prob2 = np.full((4, 4), 0.54, dtype=np.float32)
    prob2[0, 0] = 0.80
    tau2, score2 = select_threshold_oof(["T1"], [gt], [prob2], [valid])
    assert score2 == pytest.approx(1.0)
    assert tau2 == pytest.approx(0.545, abs=1e-6)

    # Exact symmetric tie around 0.50 between 0.40 and 0.60 (both dist 0.10 from 0.50; 0.50 dips to 4/6)
    gt_t1 = np.zeros((4, 4), dtype=np.uint8)
    gt_t1[0, 0] = 1
    gt_t1[0, 1] = 1
    p_t1 = np.zeros((4, 4), dtype=np.float32)
    p_t1[0, 0] = 0.90
    p_t1[0, 1] = 0.40

    gt_t2 = np.zeros((4, 4), dtype=np.uint8)
    gt_t2[0, 0] = 1
    p_t2 = np.zeros((4, 4), dtype=np.float32)
    p_t2[0, 0] = 0.90
    p_t2[0, 1] = 0.599

    tau_sym, score_sym = select_threshold_oof(
        ["T1", "T2"], [gt_t1, gt_t2], [p_t1, p_t2], [valid, valid]
    )
    assert score_sym == pytest.approx(5.0 / 6.0)
    assert tau_sym == pytest.approx(0.40, abs=1e-6)


def test_combine_b_rules_voting_and_intersection() -> None:
    k = np.array([[1, 1, 0], [0, 1, 0]], dtype=np.uint16)
    l = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.uint16)
    m = np.array([[1, 0, 0], [1, 0, 0]], dtype=np.uint16)
    out = combine_b_rules(k, l, m)
    assert np.array_equal(out["Voting"], np.array([[True, False, False], [False, True, False]]))
    assert np.array_equal(out["Intersection"], np.array([[True, False, False], [False, False, False]]))


def test_single_patch_p00050_b_rules_and_fold_table_conservation() -> None:
    # Hand-verified numbers from T12TUQ_20200813T181931_20m_stack_p00050.tif
    f_root = REPO_ROOT / "data" / "raw" / "fusioka_s2" / "gdal_croped_full"
    img = tifffile.imread(f_root / "imgs_256_with_nodata" / "T12TUQ_20200813T181931_20m_stack_p00050.tif")
    ann = tifffile.imread(f_root / "annotations" / "T12TUQ_20200813T181931_20m_stack_maskf_p00050.tif")
    kato = tifffile.imread(f_root / "methods" / "KatoNakamura" / "T12TUQ_20200813T181931_mask_p00050.tif")
    liu = tifffile.imread(f_root / "methods" / "Liu" / "T12TUQ_20200813T181931_mask_p00050.tif")
    murphy = tifffile.imread(f_root / "methods" / "Murphy" / "T12TUQ_20200813T181931_mask_p00050.tif")

    rad = process_fusioka_l1c(extract_core_bands(img))
    rules = combine_b_rules(kato, liu, murphy)

    expected = {
        "Kato": (163, 1, 216),
        "Liu": (357, 486, 22),
        "Murphy": (379, 355, 0),
        "Voting": (372, 342, 7),
        "Intersection": (148, 1, 231),
    }
    for name, (exp_tp, exp_fp, exp_fn) in expected.items():
        res = compute_patch_confusion_and_size_bins(ann, rules[name], rad.valid_mask)
        assert (res["tp"], res["fp"], res["fn"]) == (exp_tp, exp_fp, exp_fn)

    # Verify generated Phase 1 fold & summary tables
    fold_csv = REPO_ROOT / "outputs" / "tables" / "b_rules_fold_metrics.csv"
    sum_csv = REPO_ROOT / "outputs" / "tables" / "b_rules_summary.csv"
    assert fold_csv.is_file()
    assert sum_csv.is_file()

    fdf = pd.read_csv(fold_csv)
    assert len(fdf) == 25
    assert set(fdf["model_name"]) == {"Kato", "Liu", "Murphy", "Voting", "Intersection"}
    assert set(fdf["outer_fold"]) == {0, 1, 2, 3, 4}

    # Exact pixel conservation across size bins in every single fold row
    for row in fdf.itertuples(index=False):
        assert row.tp_tiny_1_2px + row.tp_small_3_10px + row.tp_large_gt_10px == row.micro_tp
        assert row.fp_tiny_1_2px + row.fp_small_3_10px + row.fp_large_gt_10px == row.micro_fp
        assert row.fn_tiny_1_2px + row.fn_small_3_10px + row.fn_large_gt_10px == row.micro_fn

    # Each rule evaluated across all 5 outer folds sums to exact 19,274 GT fire pixels
    for rule_name, grp in fdf.groupby("model_name"):
        assert int(grp["gt_fire_pixels"].sum()) == 19274, f"{rule_name} fold GT fire px != 19274"


def test_metrics_rejects_broadcasting_nonfinite_probs_and_float64_threshold_boundary() -> None:
    valid = np.ones((4, 4), dtype=bool)
    gt = np.zeros((4, 4), dtype=np.uint8)
    pred = np.zeros((4, 4), dtype=np.uint8)

    # Reject 3D/mismatched shapes instead of silently NumPy-broadcasting
    with pytest.raises(ValueError, match="matching 2D shapes"):
        compute_patch_confusion_and_size_bins(gt[:, :, None], pred, valid)
    with pytest.raises(ValueError, match="matching 2D"):
        combine_b_rules(gt[:, :, None], gt, gt)

    # Reject NaN probabilities and mixed probs=None/not-None
    acc = TileMetricsAccumulator()
    p_nan = np.zeros((4, 4), dtype=np.float32)
    p_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        acc.add_patch("T1", gt, pred, valid, probs=p_nan)

    acc2 = TileMetricsAccumulator()
    acc2.add_patch("T1", gt, pred, valid)
    with pytest.raises(ValueError, match="Cannot mix probs=None"):
        acc2.add_patch("T1", gt, pred, valid, probs=np.zeros((4, 4), dtype=np.float32))

    # Float64 exact threshold boundary (0.70 >= 0.70 must stay True without float32 truncation)
    gt_f64 = np.zeros((4, 4), dtype=np.uint8)
    gt_f64[0, 0] = 1
    p_f64 = np.full((4, 4), 0.10, dtype=np.float64)
    p_f64[0, 0] = 0.70
    tau, score = select_threshold_oof(["T1"], [gt_f64], [p_f64], [valid], grid_min=0.70, grid_max=0.70, grid_steps=1)
    assert tau == pytest.approx(0.70)
    assert score == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Non-finite"):
        select_threshold_oof(["T1"], [gt_f64], [p_nan], [valid])


def test_streaming_threshold_curve_summary_and_logit_f16_ap() -> None:
    from scipy.special import expit
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(2026)
    sweeper = StreamingThresholdSweep(grid_min=0.10, grid_max=0.90, grid_steps=9)
    y_t1 = np.array([1, 1, 0, 0], dtype=bool)
    p_t1 = np.array([0.85, 0.45, 0.35, 0.05], dtype=np.float32)
    y_tz = np.array([0, 0, 0, 0], dtype=bool)
    p_tz = np.array([0.55, 0.25, 0.05, 0.01], dtype=np.float32)

    sweeper.add_pixels("T1", y_t1, p_t1)
    sweeper.add_pixels("TZ", y_tz, p_tz)
    tau_fin, score_fin = sweeper.finalize()
    curve = sweeper.curve_summary()
    assert curve["best_tau"] == pytest.approx(tau_fin)
    assert curve["best_scene_macro_f1"] == pytest.approx(score_fin)
    assert len(curve["taus"]) == 9
    assert curve["positive_scene_count"] == 1
    assert curve["zero_fire_scene_count"] == 1
    assert curve["zero_fire_tile_valid_pixels"] == 4
    # At tau=0.50 (index 4): T1 TP=1,FP=0,FN=1; TZ FP=1 -> micro_P=1/2, micro_R=1/2, micro_F1=0.5, zf_fpr=0.25
    assert curve["micro_precision"][4] == pytest.approx(0.5)
    assert curve["micro_recall"][4] == pytest.approx(0.5)
    assert curve["micro_f1"][4] == pytest.approx(0.5)
    assert curve["zero_fire_tile_fp_rate"][4] == pytest.approx(0.25)

    # StreamingLogitFloat16AP must match sklearn AP on float16-quantized logits to ~1e-12
    z = rng.normal(loc=-2.0, scale=4.5, size=5000).astype(np.float32)
    z[:10] = np.array([-64.0, -15.0, -0.0, 0.0, 0.001, 5.0, 12.0, 64.0, 3.0, 3.0], dtype=np.float32)
    y = (rng.uniform(size=5000) < expit(z)).astype(bool)
    y[8] = True
    y[9] = False  # force exact tie at z=3.0

    ap_acc = StreamingLogitFloat16AP()
    ap_acc.add_logits(y[:2000], z[:2000])
    ap_acc.add_logits(y[2000:], z[2000:])
    ap_stream = ap_acc.finalize()
    z_q = np.clip(z, -64.0, 64.0).astype(np.float16).astype(np.float64)
    ap_sk = float(average_precision_score(y, expit(z_q)))
    ap_exact = float(average_precision_score(y, expit(z.astype(np.float64))))
    assert ap_stream == pytest.approx(ap_sk, abs=1e-12)
    assert abs(ap_stream - ap_exact) < 5e-4

    # Empty / single-class returns None
    ap_empty = StreamingLogitFloat16AP()
    ap_empty.add_logits(np.zeros(10, dtype=bool), np.zeros(10, dtype=np.float32))
    assert ap_empty.finalize() is None

    # TileMetricsAccumulator(streaming_ap=True) must match standard TileMetricsAccumulator closely with 0 buffered chunks
    acc_std = TileMetricsAccumulator()
    acc_stream = TileMetricsAccumulator(streaming_ap=True)
    for k in range(4):
        gt_k = np.zeros((16, 16), dtype=bool)
        if k < 2:
            gt_k[2:4, 2:4] = True
        p_k = expit(rng.normal(loc=-2.0 + 4.0 * gt_k.astype(np.float32), scale=1.5)).astype(np.float32)
        v_k = np.ones((16, 16), dtype=bool)
        pred_k = p_k >= 0.5
        acc_std.add_patch(f"T{k}", gt_k, pred_k, v_k, probs=p_k)
        acc_stream.add_patch(f"T{k}", gt_k, pred_k, v_k, probs=p_k)
    m_std = acc_std.evaluate_tiles()
    m_stream = acc_stream.evaluate_tiles()
    assert len(acc_stream._p_chunks) == 0 and len(acc_stream._y_chunks) == 0
    assert m_stream["micro_f1"] == pytest.approx(m_std["micro_f1"], abs=1e-12)
    assert abs(m_stream["pr_auc"] - m_std["pr_auc"]) < 5e-4


def test_sweep_weighted_threshold_grid_excludes_zero_fire_tiles_and_matches_d09() -> None:
    """Zero-fire tiles must not enter scene-macro fire F1; FP rate stays reported separately."""
    from src.eval.phase_bc_experiments import sweep_weighted_threshold_grid
    from src.models.tabular_gbdt import select_threshold_oof_weighted

    # Two fire-bearing tiles with distinct HT negative weights + exact ties
    tids_pos = np.array(["T1", "T1", "T1", "T1", "T2", "T2", "T2", "T2"])
    y_pos = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=np.int32)
    p_pos = np.array([0.90, 0.40, 0.25, 0.10, 0.85, 0.60, 0.30, 0.05], dtype=np.float64)
    st_pos = np.array(
        [
            "fire_pos",
            "fire_pos",
            "hard_swir_clutter",
            "ordinary_background",
            "fire_pos",
            "hard_swir_clutter",
            "ordinary_background",
            "ordinary_background",
        ]
    )
    w_hard = 10.0
    w_ord = 50.0
    w_pos = np.where(y_pos == 1, 1.0, np.where(st_pos == "hard_swir_clutter", w_hard, w_ord))
    grid = np.linspace(0.05, 0.95, 19)

    res_pos_only = sweep_weighted_threshold_grid(tids_pos, y_pos, p_pos, w_pos, grid)
    assert res_pos_only["n_pos_tiles"] == 2
    assert res_pos_only["n_zero_tiles"] == 0
    assert all(r["weighted_zf_fp_rate"] is None for r in res_pos_only["curve"])

    # Add a zero-fire tile whose scores cross thresholds and trigger weighted + unweighted FPs
    tids_mix = np.concatenate([tids_pos, np.array(["TZ", "TZ", "TZ"])])
    y_mix = np.concatenate([y_pos, np.array([0, 0, 0], dtype=np.int32)])
    p_mix = np.concatenate([p_pos, np.array([0.95, 0.45, 0.05], dtype=np.float64)])
    st_mix = np.concatenate([st_pos, np.array(["hard_swir_clutter", "ordinary_background", "ordinary_background"])])
    w_mix = np.concatenate([w_pos, np.array([w_hard, w_ord, w_ord])])

    res_with_zero = sweep_weighted_threshold_grid(tids_mix, y_mix, p_mix, w_mix, grid)
    assert res_with_zero["n_pos_tiles"] == 2
    assert res_with_zero["n_zero_tiles"] == 1
    assert res_with_zero["best_tau"] == pytest.approx(res_pos_only["best_tau"], abs=1e-12)
    assert res_with_zero["best_scene_macro_f1"] == pytest.approx(res_pos_only["best_scene_macro_f1"], abs=1e-12)
    for r0, r1 in zip(res_pos_only["curve"], res_with_zero["curve"]):
        assert r1["weighted_scene_macro_f1"] == pytest.approx(r0["weighted_scene_macro_f1"], abs=1e-12)

    # Zero-fire tile false-positive metrics are reported separately at tau=0.50 (index 9: FP={0.95}->1 px, wt=10 / 110)
    idx_05 = [round(r["threshold"], 6) for r in res_with_zero["curve"]].index(0.5)
    row_05 = res_with_zero["curve"][idx_05]
    assert row_05["zero_fire_tile_fp_pixels"] == 1
    assert row_05["zero_fire_tile_fp_rate"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert row_05["weighted_zf_fp_rate"] == pytest.approx(10.0 / 110.0, abs=1e-12)

    # D-04 tie rule check: symmetric plateau {0.30, 0.70} selects lower tau (0.30), while closer to 0.50 wins
    t_tie = np.array(["T1", "T1", "TZ"])
    y_tie = np.array([1, 0, 0], dtype=np.int32)
    p_tie = np.array([0.80, 0.20, 0.75], dtype=np.float64)
    w_tie = np.array([1.0, 5.0, 100.0], dtype=np.float64)
    tie_res = sweep_weighted_threshold_grid(t_tie, y_tie, p_tie, w_tie, [0.30, 0.70])
    assert tie_res["best_tau"] == pytest.approx(0.30, abs=1e-12)
    assert tie_res["best_scene_macro_f1"] == pytest.approx(1.0, abs=1e-12)

    # Zero fire-bearing tiles must raise an explicit error
    with pytest.raises(ValueError, match="zero positive-fire tiles"):
        sweep_weighted_threshold_grid(
            np.array(["TZ", "TZ"]),
            np.array([0, 0], dtype=np.int32),
            np.array([0.2, 0.8], dtype=np.float64),
            np.array([10.0, 50.0], dtype=np.float64),
            grid,
        )

    # Exact parity with D-09 1,900-pt grid & select_threshold_oof_weighted (including unsorted fallback)
    d09_grid = np.array([float(round(float(t), 10)) for t in np.linspace(0.05, 0.9999, 1900)], dtype=np.float64)
    tau_oof, score_oof = select_threshold_oof_weighted(
        tids_mix, y_mix, p_mix, st_mix, w_hard_clutter=w_hard, w_ordinary_bg=w_ord, grid_min=0.05, grid_max=0.9999, grid_steps=1900
    )
    sw_d09 = sweep_weighted_threshold_grid(tids_mix, y_mix, p_mix, w_mix, d09_grid)
    assert sw_d09["best_tau"] == pytest.approx(tau_oof, abs=1e-12)
    assert sw_d09["best_scene_macro_f1"] == pytest.approx(score_oof, abs=1e-12)
    sw_unsorted = sweep_weighted_threshold_grid(tids_mix, y_mix, p_mix, w_mix, grid[::-1])
    assert sw_unsorted["best_tau"] == pytest.approx(res_with_zero["best_tau"], abs=1e-12)
    assert sw_unsorted["best_scene_macro_f1"] == pytest.approx(res_with_zero["best_scene_macro_f1"], abs=1e-12)
