"""Focused unit and integration tests for Phase 5 M5a non-empty conformal triage."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sklearn.metrics import average_precision_score

from src.data.radiometry import process_calfire_l2a
from src.data.registry import audit_registry, connect_registry, init_registry, upsert_patches
from src.eval.metrics import METRIC_CONTRACT_VERSION
from src.eval.phase4_external import (
    CalFireChipSample,
    SeamlinesSample,
    _compute_exact_pr_auc,
    compute_exact_pr_auc_from_files,
)
from src.uq_xai.clean_rebuild import run_clean_nested_rebuild
from src.uq_xai.conformal import (
    CALIBRATION_MODES,
    COVERAGE_CLAIM,
    EVAL_UNITS,
    CalFireAnalystReviewTriageAccumulator,
    CalibrationBlockedError,
    StreamingRadixQuantileCalibrator,
    TriageEvaluationAccumulator,
    apply_nonempty_triage,
    assert_calibration_isolation,
    audit_checkout_calibration_suitability,
    audit_clean_nested_provenance,
    audit_stage2_oof_parquet_for_conformal,
    calibrate_conformal_quantiles,
    compute_conformal_order_index,
    compute_higher_quantile,
    compute_nonconformity_scores,
    finalize_clean_nested_phase5,
    run_phase5_conformal,
    run_phase5_from_clean_predictors,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config


def test_conformal_higher_quantile_and_k_rule() -> None:
    # Exact k = min(ceil((n + 1) * (1 - alpha)), n) boundary checks
    assert compute_conformal_order_index(1, 0.05) == 1
    assert compute_conformal_order_index(19, 0.05) == 19  # ceil(20 * 0.95) = 19 -> sample max
    assert compute_conformal_order_index(20, 0.05) == 20  # ceil(21 * 0.95) = 20 -> sample max
    assert compute_conformal_order_index(9, 0.10) == 9    # ceil(10 * 0.90) = 9 -> sample max
    assert compute_conformal_order_index(10, 0.10) == 10  # ceil(11 * 0.90) = 10 -> sample max
    assert compute_conformal_order_index(19, 0.10) == 18  # ceil(20 * 0.90) = 18

    scores = np.linspace(0.01, 0.99, 100)
    for alpha in (0.05, 0.10):
        k = compute_conformal_order_index(len(scores), alpha)
        expected = float(np.sort(scores)[k - 1])
        assert compute_higher_quantile(scores, alpha) == pytest.approx(expected, abs=1e-12)

    # With n=20 and alpha=0.10, k=19: the required score is the 19th,
    # not the 20th value that NumPy's higher interpolation at q=k/n returns.
    rank_example = np.arange(1.0, 21.0, dtype=np.float64) / 20.0
    assert compute_conformal_order_index(rank_example.size, 0.10) == 19
    assert compute_higher_quantile(rank_example, 0.10) == pytest.approx(0.95, abs=1e-12)

    # k == n case strictly returns sample max even when (n+1)*(1-alpha) > n
    small = np.array([0.1, 0.2, 0.4, 0.85], dtype=np.float64)
    assert compute_higher_quantile(small, 0.05) == pytest.approx(0.85, abs=1e-12)
    assert compute_higher_quantile(small, 0.10) == pytest.approx(0.85, abs=1e-12)

    # Ties handled cleanly by method="higher"
    tied = np.array([0.2] * 90 + [0.7] * 10, dtype=np.float64)
    assert compute_higher_quantile(tied, 0.10) == pytest.approx(0.7, abs=1e-12)

    with pytest.raises(ValueError):
        compute_higher_quantile(np.array([], dtype=np.float64), 0.05)
    with pytest.raises(ValueError):
        compute_higher_quantile(np.array([0.1, np.nan]), 0.05)
    with pytest.raises(ValueError):
        compute_conformal_order_index(10, 1.0)


def test_marginal_and_class_mondrian_modes() -> None:
    # 100 non-fire pixels with low p_hat (scores s_0 = p_hat in [0.01..0.20])
    # 20 fire pixels with moderate p_hat (scores s_1 = 1 - p_hat in [0.05..0.45])
    y_cal = np.array([0] * 100 + [1] * 20, dtype=np.uint8)
    p_0 = np.linspace(0.01, 0.20, 100)
    p_1 = 1.0 - np.linspace(0.05, 0.45, 20)
    p_cal = np.concatenate([p_0, p_1])

    scores = compute_nonconformity_scores(y_cal, p_cal)
    assert np.allclose(scores[:100], p_0)
    assert np.allclose(scores[100:], 1.0 - p_1)

    for alpha in (0.05, 0.10):
        marg = calibrate_conformal_quantiles(y_cal, p_cal, alpha=alpha, cal_mode="marginal_nonempty_triage")
        assert marg["q_hat_0"] == marg["q_hat_1"]
        assert marg["use_mapie"] is False
        assert marg["quantile_method"] == "higher"
        assert marg["q_hat_0"] == pytest.approx(compute_higher_quantile(scores, alpha), abs=1e-12)

        mond = calibrate_conformal_quantiles(
            y_cal, p_cal, alpha=alpha, cal_mode="mondrian_class_conditional_nonempty"
        )
        assert mond["q_hat_0"] == pytest.approx(compute_higher_quantile(p_0, alpha), abs=1e-12)
        assert mond["q_hat_1"] == pytest.approx(compute_higher_quantile(1.0 - p_1, alpha), abs=1e-12)
        assert mond["q_hat_0"] != pytest.approx(mond["q_hat_1"], abs=1e-6)


def test_empty_set_routing_guarantees_zero_empty_fraction() -> None:
    # q_0 = 0.20, q_1 = 0.30 -> 1 - q_1 = 0.70.
    # Probabilities strictly in (0.20, 0.70) fall in raw empty set and must route to {0, 1} Review!
    probs = np.array([[0.10, 0.20, 0.35], [0.55, 0.70, 0.90]], dtype=np.float64)
    valid = np.array([[True, True, True], [True, True, False]], dtype=bool)
    y_true = np.array([[0, 0, 1], [0, 1, 1]], dtype=np.uint8)

    triage = apply_nonempty_triage(probs, q_hat_0=0.20, q_hat_1=0.30, valid_mask=valid)
    # Valid pixels: (0,0)=0.10->{0}, (0,1)=0.20->{0}, (0,2)=0.35->raw empty->{0,1},
    # (1,0)=0.55->raw empty->{0,1}, (1,1)=0.70->{1}. Invalid: (1,2)->all False.
    assert triage["is_safe"].tolist() == [[True, True, False], [False, False, False]]
    assert triage["is_review"].tolist() == [[False, False, True], [True, False, False]]
    assert triage["is_fire"].tolist() == [[False, False, False], [False, True, False]]
    assert triage["raw_empty"].tolist() == [[False, False, True], [True, False, False]]
    assert triage["set_size"].tolist() == [[1, 1, 2], [2, 1, 0]]

    acc = TriageEvaluationAccumulator(q_hat_0=0.20, q_hat_1=0.30, has_labels=True)
    acc.add_patch(patch_id="p0", group_id="C0", probs=probs, valid_mask=valid, y_true=y_true)
    s = acc.summarize()["pixel_20m"]
    assert s["valid_pixels"] == 5
    assert s["empty_fraction"] == 0.0
    assert s["raw_empty_rate"] == pytest.approx(2.0 / 5.0, abs=1e-12)
    assert s["safe_fraction"] == pytest.approx(2.0 / 5.0, abs=1e-12)
    assert s["uncertain_fraction"] == pytest.approx(2.0 / 5.0, abs=1e-12)
    assert s["fire_fraction"] == pytest.approx(1.0 / 5.0, abs=1e-12)
    assert s["mean_set_size"] == pytest.approx(7.0 / 5.0, abs=1e-12)
    # Covered pixels: (0,0) y=0 in {0}, (0,1) y=0 in {0}, (0,2) y=1 in {0,1}, (1,0) y=0 in {0,1}, (1,1) y=1 in {1} -> 5/5
    assert s["empirical_coverage"] == pytest.approx(1.0, abs=1e-12)


def test_leakage_and_population_guards(tmp_path: Path) -> None:
    manifest = {
        "cluster_to_fold": {"C0": 0, "C1": 1, "C2": 1},
        "tile_to_fold": {"T0": 0, "T1": 1, "T2": 1},
    }
    # Outer-test cluster / tile leakage raises immediately
    with pytest.raises(ValueError, match="Outer-test cluster leakage"):
        assert_calibration_isolation(
            cal_patch_ids=["p_train", "p_leak"],
            cal_tile_ids=["T1", "T0"],
            cal_cluster_ids=["C1", "C0"],
            outer_fold=0,
            manifest=manifest,
        )
    # External Seamlines / CalFire leakage raises immediately
    with pytest.raises(ValueError, match="Seamlines patch leakage"):
        assert_calibration_isolation(
            cal_patch_ids=["p_sl"],
            cal_tile_ids=["T1"],
            cal_cluster_ids=["C1"],
            outer_fold=0,
            manifest=manifest,
            seamlines_patch_ids={"p_sl"},
        )
    with pytest.raises(ValueError, match="CalFire chip leakage"):
        assert_calibration_isolation(
            cal_patch_ids=["p_cf"],
            cal_tile_ids=["T1"],
            cal_cluster_ids=["C1"],
            outer_fold=0,
            manifest=manifest,
            calfire_patch_ids={"p_cf"},
        )

    # Sampled-only + tree-count/epoch-leaked OOF parquet fails suitability check
    oof_p = tmp_path / "stage2_oof_probs_fold0.parquet"
    df_bad = pd.DataFrame(
        {
            "patch_id": ["p1", "p2"],
            "tile_id": ["T1", "T2"],
            "cluster_id": ["C1", "C2"],
            "outer_fold": [0, 0],
            "inner_fold": [0, 1],
            "label": [1, 0],
            "stratum": ["fire_pos", "hard_swir_clutter"],
            "p_m4_lightgbm": [0.9, 0.1],
            "p_m4_xgboost": [0.85, 0.15],
        }
    )
    pq.write_table(pa.Table.from_pandas(df_bad, preserve_index=False), oof_p)

    p3_prov = {
        "models": {
            "M4_lightgbm": {
                "tuned_n_trees": 112,
                "inner_warmup_best_iters": [103, 100, 135, 109],
                "nested_oof_tree_count_isolation": False,
            },
            "M4_xgboost": {
                "tuned_n_trees": 256,
                "inner_warmup_best_iters": [170, 213, 437, 205],
                "nested_oof_tree_count_isolation": False,
            },
        }
    }
    m2_prov = {
        "nested_val_checkpoint_isolation": False,
        "inner_models": {"0": {"best_epoch": 12, "epochs": 40}, "1": {"best_epoch": 28, "epochs": 40}},
    }
    audit = audit_stage2_oof_parquet_for_conformal(
        oof_parquet_path=oof_p,
        outer_fold=0,
        expected_outer_train_valid_pixels=1000,
        phase3_fold_provenance=p3_prov,
        m2_fold_provenance=m2_prov,
        manifest=manifest,
    )
    assert audit["suitable"] is False
    assert any("sampled_subset_only" in r for r in audit["reasons"])
    assert any("stage2_held_out_cluster_tree_count_influence" in r for r in audit["reasons"])
    assert any("stage1_m2_held_out_cluster_best_epoch_selection" in r for r in audit["reasons"])

    # Clean full-population nested provenance passes suitability check
    p3_clean = {
        "models": {
            "M4_lightgbm": {"nested_oof_tree_count_isolation": True},
            "M4_xgboost": {"nested_oof_tree_count_isolation": True},
        }
    }
    m2_clean = {"nested_val_checkpoint_isolation": True, "inner_models": {}}
    audit_ok = audit_stage2_oof_parquet_for_conformal(
        oof_parquet_path=oof_p,
        outer_fold=0,
        expected_outer_train_valid_pixels=2,
        phase3_fold_provenance=p3_clean,
        m2_fold_provenance=m2_clean,
        manifest=manifest,
    )
    assert audit_ok["suitable"] is True
    assert audit_ok["reasons"] == []


def test_real_checkout_calibration_suitability_blocks_cleanly() -> None:
    """Verify the real repository audit catches sampled/leaked OOF + missing M2 checkpoints without DB edits."""
    report = audit_checkout_calibration_suitability(REPO_ROOT)
    assert report["saved_stage2_oof_suitable"] is False
    assert report["can_proceed"] is False
    assert report["m2_pth_checkpoints_found"] == 0
    assert report["m2_outer_train_full_handoffs_found"] == 0
    for f in range(5):
        fa = report["folds"][str(f)]
        assert fa["suitable"] is False
        assert fa["is_full_valid_pixel_population"] is False
        assert fa["m2_oof_covers_full_population"] is False
        assert any("sampled_subset_only" in r for r in fa["reasons"])
        assert any("stage2_held_out_cluster_tree_count_influence" in r for r in fa["reasons"])
        assert any("stage1_m2_held_out_cluster_best_epoch_selection" in r for r in fa["reasons"])

    # Record existing counts before blocked attempt; blocked run must not alter SQLite state
    conn_before = connect_registry(REPO_ROOT / "data" / "active_fire_registry.db")
    try:
        n_m5_before = int(conn_before.execute("SELECT COUNT(*) FROM experiment_runs WHERE model_stage = 'M5';").fetchone()[0])
        n_ca_before = int(conn_before.execute("SELECT COUNT(*) FROM conformal_audit;").fetchone()[0])
    finally:
        conn_before.close()

    with pytest.raises(CalibrationBlockedError):
        run_phase5_conformal(root=REPO_ROOT)

    conn = connect_registry(REPO_ROOT / "data" / "active_fire_registry.db")
    try:
        n_m5 = int(conn.execute("SELECT COUNT(*) FROM experiment_runs WHERE model_stage = 'M5';").fetchone()[0])
        n_ca = int(conn.execute("SELECT COUNT(*) FROM conformal_audit;").fetchone()[0])
        assert n_m5 == n_m5_before
        assert n_ca == n_ca_before
    finally:
        conn.close()


def test_triage_reporting_and_calfire_separation_end_to_end(tmp_path: Path) -> None:
    """Verify full-population M5a execution, CSV/DB outputs, CalFire separation, and provenance."""
    cfg_m5 = load_config(REPO_ROOT / "configs" / "m5_uq_xai.yaml", REPO_ROOT / "configs" / "base.yaml")
    cfg_m5["paths"]["tables_dir"] = str(tmp_path / "outputs" / "tables")
    db_path = tmp_path / "data" / "active_fire_registry.db"
    cfg_m5["paths"]["registry_db"] = str(db_path)
    cfg_hash = compute_config_hash(cfg_m5)

    conn = init_registry(db_path)
    conn.close()

    manifest = {
        "cluster_to_fold": {"C_TEST": 0, "C_TR1": 1, "C_TR2": 2},
        "tile_to_fold": {"T_TEST": 0, "T_TR1": 1, "T_TR2": 2},
    }
    rng = np.random.default_rng(7)
    # Full calibration array of 400 valid pixels strictly from outer_train
    cal_y = np.array([1] * 40 + [0] * 360, dtype=np.uint8)
    cal_probs = np.concatenate([rng.uniform(0.65, 0.98, 40), rng.uniform(0.01, 0.35, 360)])

    # Synthetic outer_test patches across 2 clusters/scenes with NO_DATA corner
    v_test = np.ones((8, 8), dtype=bool)
    v_test[0, 0] = False
    y_t0 = np.zeros((8, 8), dtype=np.uint8)
    y_t0[3:5, 3:5] = 1
    p_t0 = np.full((8, 8), 0.05, dtype=np.float64)
    p_t0[3:5, 3:5] = 0.90
    p_t0[1, 1] = 0.50  # boundary review candidate

    y_t1 = np.zeros((8, 8), dtype=np.uint8)
    p_t1 = np.full((8, 8), 0.04, dtype=np.float64)

    # Seamlines OOD patch (all bg, includes bright false-alarm candidate)
    p_sl = np.full((8, 8), 0.03, dtype=np.float64)
    p_sl[2:4, 2:4] = 0.85

    # CalFire rule-mask patch (with ignore==255 masked out in valid_mask)
    v_cf = np.ones((8, 8), dtype=bool)
    v_cf[0:2, 0:2] = False
    r_cf = np.zeros((8, 8), dtype=np.uint8)
    r_cf[4:6, 4:6] = 1
    p_cf = np.full((8, 8), 0.05, dtype=np.float64)
    p_cf[4:6, 4:6] = 0.92
    p_cf[0, 0] = 0.99  # inside ignore==255, must be excluded!

    # CalFire analyst-review chip (chip/component units only)
    h_cf = np.zeros((8, 8), dtype=bool)
    h_cf[4:6, 4:6] = True
    h_cf_neg = np.zeros((8, 8), dtype=bool)

    res = run_phase5_from_clean_predictors(
        fold_inputs=[
            {
                "outer_fold": 0,
                "model_name": "hybrid_unet_20m_lightgbm",
                "threshold": 0.95,
                "cal_y": cal_y,
                "cal_probs": cal_probs,
                "cal_patch_ids": ["tr_p1", "tr_p2"],
                "cal_tile_ids": ["T_TR1", "T_TR2"],
                "cal_cluster_ids": ["C_TR1", "C_TR2"],
                "manifest": manifest,
                "expected_outer_train_valid_pixels": 400,
                "calibration_is_leak_free": True,
                "outer_test_patches": [
                    ("te_p0", "C_TEST_A", p_t0, v_test, y_t0),
                    ("te_p1", "C_TEST_B", p_t1, v_test, y_t1),
                ],
                "seamlines_patches": [("sl_p0", "T_SL", p_sl, v_test)],
                "calfire_rule_patches": [("cf_p0", "Slater", p_cf, v_cf, r_cf)],
                "calfire_review_chips": [
                    ("cf_p0", "Slater", p_cf, v_cf, h_cf),
                    ("cf_p1", "Windy", p_t1, v_cf, h_cf_neg),
                ],
                "seamlines_patch_ids": {"sl_p0"},
                "calfire_patch_ids": {"cf_p0", "cf_p1"},
                "calfire_fires": {"Slater", "Windy"},
                "baseline_micro_f1": 0.80,
                "baseline_scene_macro_f1": 0.78,
            }
        ],
        cfg_m5=cfg_m5,
        repo_root=tmp_path,
        db_path=db_path,
        config_hash=cfg_hash,
        seed=42,
        hardware_profile="cpu_tabular_uq",
        split_manifest_id="fusioka_24c_5f_seed42_v1",
    )

    # 2 modes x 2 alphas x 3 eval_units = 12 conformal_audit rows
    assert res["n_conformal_audit_rows"] == 12
    fold_df = pd.read_csv(res["fold_metrics_csv"])
    assert len(fold_df) == 12
    assert set(fold_df["cal_mode"]) == set(CALIBRATION_MODES)
    assert set(fold_df["alpha"]) == {0.05, 0.10}
    assert set(fold_df["eval_unit"]) == set(EVAL_UNITS)
    assert (fold_df["empty_fraction"] == 0.0).all()
    assert (fold_df["coverage_claim"] == COVERAGE_CLAIM).all()
    assert (fold_df["config_hash"] == cfg_hash).all()
    assert (fold_df["prediction_source_mismatch_disclosed"] == True).all()  # noqa: E712

    cf_rule_df = pd.read_csv(res["calfire_rule_csv"])
    assert (cf_rule_df["assessment_type"] == "swir_rule_mask_agreement_not_human_gt").all()
    assert (cf_rule_df["valid_pixels"] == 60).all()  # 64 - 4 ignore==255 pixels excluded

    cf_rev_df = pd.read_csv(res["calfire_review_csv"])
    assert (cf_rev_df["assessment_unit"] == "analyst_review_chip_and_component_units_only").all()
    assert (cf_rev_df["pixel_human_gt_coverage_claimed"] == False).all()  # noqa: E712
    assert (cf_rev_df["n_reviewed_chips"] == 2).all()

    conn_chk = connect_registry(db_path)
    try:
        reg_audit = audit_registry(conn_chk, repo_root=tmp_path, require_empty_normalization_stats=False)
        assert reg_audit["running_experiment_runs"] == 0
        ca_rows = conn_chk.execute("SELECT COUNT(*) FROM conformal_audit;").fetchone()[0]
        assert int(ca_rows) == 12
    finally:
        conn_chk.close()


def test_streaming_radix_quantile_calibrator_exact_parity(tmp_path: Path) -> None:
    """Verify streaming calibration returns the exact kth score across skewed & tied data."""
    rng = np.random.default_rng(2026)
    # Construct heavy exact zeros, tiny exponential tail near 1e-12, and smooth positives
    p0_zeros = np.zeros(1200, dtype=np.float64)
    p0_tiny = rng.uniform(1e-13, 1e-9, size=900)
    p0_mid = rng.uniform(1e-4, 0.35, size=1400)
    p0 = np.concatenate([p0_zeros, p0_tiny, p0_mid])
    rng.shuffle(p0)

    # Small boundary n1=19 tests k == n sample-max edge at alpha=0.05
    p1 = rng.uniform(0.55, 0.99, size=19)
    y_all = np.concatenate([np.zeros(p0.size, dtype=np.uint8), np.ones(p1.size, dtype=np.uint8)])
    p_all = np.concatenate([p0, p1])

    perm = rng.permutation(y_all.size)
    y_all = y_all[perm]
    p_all = p_all[perm]

    # Deliberately set tiny max_ram_gather_elems=64 & read_chunk_elems=127 to force multi-pass disk zoom
    scratch_dir = tmp_path / "radix_scratch"
    with StreamingRadixQuantileCalibrator(
        temp_dir=scratch_dir,
        prefix="test_radix",
        max_ram_gather_elems=64,
        read_chunk_elems=127,
    ) as cal:
        for start in range(0, y_all.size, 211):
            cal.update(y_all[start : start + 211], p_all[start : start + 211])
        got = cal.calibrate_all(alphas=(0.05, 0.10), cal_modes=CALIBRATION_MODES)

    assert not (scratch_dir / "test_radix_s0.f64.bin").exists()
    scores_all = np.where(y_all == 1, 1.0 - p_all, p_all)

    def direct_kth(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        k = min(int(np.ceil((n + 1) * (1.0 - alpha))), n)
        return float(np.sort(scores)[k - 1])

    for mode in CALIBRATION_MODES:
        for alpha in (0.05, 0.10):
            cur = got[(mode, alpha)]
            assert cur["n_cal_total"] == len(y_all)
            assert cur["n_cal_fire"] == int(np.sum(y_all == 1))
            assert cur["n_cal_nonfire"] == int(np.sum(y_all == 0))
            if mode == "marginal_nonempty_triage":
                expected_0 = expected_1 = direct_kth(scores_all, alpha)
            else:
                expected_0 = direct_kth(scores_all[y_all == 0], alpha)
                expected_1 = direct_kth(scores_all[y_all == 1], alpha)
            assert cur["q_hat_0"] == pytest.approx(expected_0, abs=1e-15)
            assert cur["q_hat_1"] == pytest.approx(expected_1, abs=1e-15)


def test_end_to_end_clean_nested_rebuild_and_safety_abort(tmp_path: Path) -> None:
    """Synthetic end-to-end test of clean nested rebuild, streaming M5a, and fail-closed safety gate."""
    import tifffile
    from PIL import Image

    base_cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    cfg_m2 = load_config(REPO_ROOT / "configs" / "m2_unet.yaml", REPO_ROOT / "configs" / "base.yaml")
    cfg_m4 = load_config(REPO_ROOT / "configs" / "m4_hybrid.yaml", REPO_ROOT / "configs" / "base.yaml")
    cfg_m5 = load_config(REPO_ROOT / "configs" / "m5_uq_xai.yaml", REPO_ROOT / "configs" / "base.yaml")

    for c in (base_cfg, cfg_m2, cfg_m4, cfg_m5):
        c["paths"]["tables_dir"] = str(tmp_path / "outputs" / "tables")
        c["paths"]["figures_dir"] = str(tmp_path / "outputs" / "figures")
        c["paths"]["logs_dir"] = str(tmp_path / "outputs" / "logs")
        c["paths"]["checkpoints_dir"] = str(tmp_path / "outputs" / "checkpoints")
        c["paths"]["features_dir"] = str(tmp_path / "data" / "features")
        c["paths"]["registry_db"] = str(tmp_path / "data" / "active_fire_registry.db")

    cfg_m2["training"]["epochs"] = 2
    cfg_m2["training"]["batch_size_small_gpu"] = 2
    cfg_m2["training"]["num_workers"] = 0
    cfg_m2["training"]["use_amp"] = False

    cfg_m4["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 4
    cfg_m4["cv_for_trees_and_threshold"]["grid_steps"] = 19
    for lib in ("lightgbm", "xgboost"):
        cfg_m4["models"][lib]["n_estimators"] = 12
        cfg_m4["models"][lib]["early_stopping_rounds"] = 3
    cfg_m4["models"]["lightgbm"]["min_child_samples"] = 1
    cfg_m4["models"]["xgboost"]["min_child_weight"] = 0.05

    tables_dir = tmp_path / "outputs" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)

    # Verify calling source='clean_nested_v2' before rebuild blocks cleanly with zero DB writes
    with pytest.raises(CalibrationBlockedError):
        run_phase5_conformal(
            root=tmp_path,
            cfg_m5=cfg_m5,
            cfg_m2=cfg_m2,
            cfg_m4=cfg_m4,
            db_path=db_path,
            source="clean_nested_v2",
            generate_if_missing=False,
            folds=(0,),
            epochs=2,
        )

    # Create 20 clusters across 5 outer folds (4 clusters per fold -> fold 0 outer_train has 16 clusters across 4 inner folds)
    rng = np.random.default_rng(123)
    raw_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    (raw_dir / "imgs").mkdir(parents=True, exist_ok=True)
    (raw_dir / "anns").mkdir(parents=True, exist_ok=True)

    cluster_to_fold: dict[str, int] = {}
    tile_to_fold: dict[str, int] = {}
    tile_to_cluster: dict[str, str] = {}
    patch_records: list[dict[str, Any]] = []
    db_patches: list[dict[str, Any]] = []

    for c_idx in range(20):
        f_id = c_idx // 4
        cid = f"C_{c_idx:02d}"
        tid = f"T_{c_idx:02d}"
        cluster_to_fold[cid] = f_id
        tile_to_fold[tid] = f_id
        tile_to_cluster[tid] = cid

        # Two 32x32 L1C patches per cluster -> both with clear fire core + hard SWIR clutter
        for p_local in range(2):
            pid = f"{tid}_p{p_local:02d}"
            img = rng.integers(500, 1800, size=(32, 32, 3), dtype=np.uint16)
            msk = np.zeros((32, 32), dtype=np.uint8)
            img[0:2, 0:2, :] = 0  # NO_DATA corner (4 pixels)
            # Fire pixel signature: strong B12 relative to B8A
            fx, fy = 10 + p_local * 4, 12
            img[fx : fx + 2, fy : fy + 2, 0] = 13500
            img[fx : fx + 2, fy : fy + 2, 1] = 8500
            img[fx : fx + 2, fy : fy + 2, 2] = 2200
            msk[fx : fx + 2, fy : fy + 2] = 1
            # Hard clutter signature: high B12 AND high B8A (ratio < 2)
            img[20:22, 20:22, 0] = 4500
            img[20:22, 20:22, 1] = 4000
            img[20:22, 20:22, 2] = 3500

            img_p = raw_dir / "imgs" / f"{pid}.tif"
            ann_p = raw_dir / "anns" / f"{pid}_mask.tif"
            tifffile.imwrite(img_p, img)
            tifffile.imwrite(ann_p, msk)

            r12 = np.maximum(img[:, :, 0].astype(np.float32) / 10000.0, 0.0)
            r8a = np.maximum(img[:, :, 2].astype(np.float32) / 10000.0, 0.0)
            valid = (img[:, :, 0] != 0) & (img[:, :, 1] != 0) & (img[:, :, 2] != 0)
            fire = (msk > 0) & valid
            hard = valid & (~fire) & (r12 >= 0.25) & ((r12 / (r8a + 1e-8)) < 2.0)
            n_val = int(np.count_nonzero(valid))
            n_fire = int(np.count_nonzero(fire))
            n_hard = int(np.count_nonzero(hard))
            n_ord = n_val - n_fire - n_hard

            rec = {
                "patch_id": pid,
                "tile_id": tid,
                "cluster_id": cid,
                "outer_fold": f_id,
                "valid_pixels": n_val,
                "fire_pixels": n_fire,
                "sat_pixels": 0,
                "hard_clutter_pixels": n_hard,
                "ordinary_bg_pixels": n_ord,
                "img_rel_path": img_p.relative_to(tmp_path).as_posix(),
                "ann_rel_path": ann_p.relative_to(tmp_path).as_posix(),
            }
            patch_records.append(rec)
            db_patches.append(
                {
                    "patch_id": pid,
                    "dataset": "fusioka_s2",
                    "tile_id": tid,
                    "cluster_id": cid,
                    "outer_fold": f_id,
                    "fire_pixels": n_fire,
                    "valid_pixels": n_val,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            )

    inner_4fold_splits: dict[str, dict[str, int]] = {}
    for f_id in range(5):
        train_cids = sorted(c for c, cf in cluster_to_fold.items() if cf != f_id)
        inner_4fold_splits[str(f_id)] = {cid: idx % 4 for idx, cid in enumerate(train_cids)}

    all_test_tiles = sorted(tile_to_fold.keys())
    manifest = {
        "split_manifest_id": cfg_m5["splits"]["split_manifest_id"],
        "never_use_upstream_mixed_folds": True,
        "num_folds": 5,
        "inner_num_folds": 4,
        "locked_close_pairs": [],
        "clusters": [
            {"cluster_id": cid, "tiles": [tid], "lat": 35.0 + 0.1 * i, "lon": -120.0 + 0.1 * i, "fire_pixels": 8}
            for i, (cid, tid) in enumerate(zip(cluster_to_fold.keys(), tile_to_fold.keys()))
        ],
        "cluster_to_fold": cluster_to_fold,
        "tile_to_fold": tile_to_fold,
        "tile_to_cluster": tile_to_cluster,
        "inner_4fold_splits": inner_4fold_splits,
        "macro_regional_holdout": {
            "holdout_tiles": all_test_tiles[:4],
            "train_tiles": all_test_tiles[4:],
            "min_haversine_km": 100.0,
        },
    }
    (tables_dir / f"split_manifest_{cfg_m5['splits']['split_manifest_id']}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # Synthetic Seamlines (32x32)
    sl_dir = tmp_path / "data" / "raw" / "seamlines"
    sl_dir.mkdir(parents=True, exist_ok=True)
    sl_samples: list[SeamlinesSample] = []
    for i in range(2):
        pid = f"T99SL_2020_b12b11b8a_p00{i}"
        arr = rng.integers(600, 1500, size=(32, 32, 3), dtype=np.uint16)
        arr[0, 0, :] = 0
        p = sl_dir / f"{pid}.tif"
        tifffile.imwrite(p, arr)
        sl_samples.append(SeamlinesSample(patch_id=pid, image_path=p, kato_path=p, liu_path=p, murphy_path=p))
        db_patches.append(
            {
                "patch_id": pid,
                "dataset": "fusioka_seamlines",
                "tile_id": "T99SL",
                "cluster_id": None,
                "outer_fold": None,
                "fire_pixels": 0,
                "valid_pixels": 1023,
                "sat_pixels": 0,
                "has_nan": 0,
                "has_inf": 0,
            }
        )

    # Synthetic CalFire (32x32 PNGs, 4 test chips across 2 fires, 2 with analyst hand_mask)
    cf_dir = tmp_path / "data" / "raw" / "calfire"
    (cf_dir / "images").mkdir(parents=True, exist_ok=True)
    (cf_dir / "masks").mkdir(parents=True, exist_ok=True)
    (cf_dir / "hand").mkdir(parents=True, exist_ok=True)
    cf_samples: list[CalFireChipSample] = []
    for idx, (fire, has_hand) in enumerate([("Slater", True), ("Slater", False), ("Windy", True), ("Windy", False)]):
        fn = f"{fire.lower()}_chip_{idx}.png"
        pid = Path(fn).stem
        img = rng.integers(15, 60, size=(32, 32, 3), dtype=np.uint8)
        msk = np.zeros((32, 32), dtype=np.uint8)
        msk[0:2, 0:2] = 255  # ignore==255 border
        img[14:17, 14:17, 0] = 240
        img[14:17, 14:17, 1] = 170
        img[14:17, 14:17, 2] = 40
        msk[14:17, 14:17] = 1
        img_p = cf_dir / "images" / fn
        msk_p = cf_dir / "masks" / fn
        hm_p: Path | None = None
        if has_hand:
            hm = np.zeros((32, 32), dtype=np.uint8)
            if fire == "Slater":
                hm[14:17, 14:17] = 1
            else:
                # Negative hand-reviewed chip in Windy (zero fire inside chip)
                img[14:17, 14:17, :] = 35
                msk[14:17, 14:17] = 0
            hm_p = cf_dir / "hand" / fn
            Image.fromarray(hm).save(hm_p)
        Image.fromarray(img).save(img_p)
        Image.fromarray(msk).save(msk_p)
        rad_cf = process_calfire_l2a(img, msk)
        exp_fire = int(np.count_nonzero((msk == 1) & rad_cf.valid_mask))
        cf_samples.append(
            CalFireChipSample(
                patch_id=pid,
                file_name=fn,
                fire=fire,
                date="2020-09-08",
                day_of_burn=1,
                expected_fire_px=exp_fire,
                image_path=img_p,
                mask_path=msk_p,
                hand_mask_path=hm_p,
            )
        )
        db_patches.append(
            {
                "patch_id": pid,
                "dataset": "calfire",
                "tile_id": fire,
                "cluster_id": None,
                "outer_fold": None,
                "fire_pixels": exp_fire,
                "valid_pixels": int(np.count_nonzero(rad_cf.valid_mask)),
                "sat_pixels": int(np.count_nonzero(rad_cf.sat_swir)),
                "has_nan": 0,
                "has_inf": 0,
            }
        )

    upsert_patches(conn, db_patches)
    conn.close()

    run_clean_nested_rebuild(
        root=tmp_path,
        cfg_m2=cfg_m2,
        cfg_m4=cfg_m4,
        cfg_m5=cfg_m5,
        db_path=db_path,
        folds=(0,),
        epochs=2,
        patch_records=patch_records,
        seamlines_samples=sl_samples,
        calfire_samples=cf_samples,
        encoder_weights=None,
        seamlines_expected_shape=(32, 32, 3),
        calfire_expected_shape=(32, 32, 3),
    )

    audit_ok = audit_clean_nested_provenance(
        root=tmp_path,
        cfg_m2=cfg_m2,
        cfg_m4=cfg_m4,
        cfg_m5=cfg_m5,
        db_path=db_path,
        expected_epochs=2,
        folds=(0,),
    )
    assert audit_ok["can_proceed"] is True
    assert audit_ok["folds"]["0"]["expected_outer_train_valid_pixels"] == 32 * 1020

    # Write synthetic baseline Phase 2-4 summary CSVs matching real repository column schemas
    pd.DataFrame(
        [
            {
                "model_stage": "M2",
                "model_name": "resnet18_unet_3band",
                "fold_mean_micro_f1": 0.70,
                "fold_mean_scene_macro_f1": 0.65,
                "fold_mean_pr_auc": 0.80,
            }
        ]
    ).to_csv(tables_dir / "m2_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "model_stage": "M4",
                "model_name": "hybrid_unet_20m_lightgbm",
                "fold_mean_micro_f1": 0.55,
                "fold_mean_scene_macro_f1": 0.50,
                "fold_mean_pr_auc": 0.78,
            },
            {
                "model_stage": "M4",
                "model_name": "hybrid_unet_20m_xgboost",
                "fold_mean_micro_f1": 0.52,
                "fold_mean_scene_macro_f1": 0.48,
                "fold_mean_pr_auc": 0.79,
            },
        ]
    ).to_csv(tables_dir / "m4_summary.csv", index=False)
    pd.DataFrame(
        [
            {"model_stage": "M2", "model_name": "resnet18_unet_3band", "seamline_fp_rate_mean": 1e-6},
            {"model_stage": "M4", "model_name": "hybrid_unet_20m_lightgbm", "seamline_fp_rate_mean": 5e-5},
            {"model_stage": "M4", "model_name": "hybrid_unet_20m_xgboost", "seamline_fp_rate_mean": 4e-5},
        ]
    ).to_csv(tables_dir / "phase4_seamlines_summary.csv", index=False)
    pd.DataFrame(
        [
            {"model_stage": "M2", "model_name": "resnet18_unet_3band", "calfire_rule_mask_f1_mean": 0.67},
            {"model_stage": "M4", "model_name": "hybrid_unet_20m_lightgbm", "calfire_rule_mask_f1_mean": 0.37},
            {"model_stage": "M4", "model_name": "hybrid_unet_20m_xgboost", "calfire_rule_mask_f1_mean": 0.30},
        ]
    ).to_csv(tables_dir / "phase4_calfire_rule_mask_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "model_stage": "M2",
                "model_name": "resnet18_unet_3band",
                "calfire_review_chip_agreement_mean": 0.85,
                "calfire_review_component_agreement_mean": 0.84,
            },
            {
                "model_stage": "M4",
                "model_name": "hybrid_unet_20m_lightgbm",
                "calfire_review_chip_agreement_mean": 0.42,
                "calfire_review_component_agreement_mean": 0.30,
            },
            {
                "model_stage": "M4",
                "model_name": "hybrid_unet_20m_xgboost",
                "calfire_review_chip_agreement_mean": 0.40,
                "calfire_review_component_agreement_mean": 0.27,
            },
        ]
    ).to_csv(tables_dir / "phase4_calfire_analyst_review_summary.csv", index=False)

    res = finalize_clean_nested_phase5(
        root=tmp_path,
        cfg_m2=cfg_m2,
        cfg_m4=cfg_m4,
        cfg_m5=cfg_m5,
        db_path=db_path,
        expected_epochs=2,
        folds=(0,),
    )
    assert res["status"] == "completed"
    assert res["n_conformal_audit_rows"] == 24  # 1 fold x 2 models x 2 modes x 2 alphas x 3 units
    assert Path(res["diagnostic_figure"]).is_file()
    fold_df = pd.read_csv(res["fold_metrics_csv"])
    assert (fold_df["empty_fraction"] == 0.0).all()
    assert (fold_df["n_cal_total"] == 32 * 1020).all()

    sum_df = pd.read_csv(res["summary_csv"])
    for rate_col in ("patch_all_safe_rate_mean", "patch_with_review_rate_mean", "patch_with_confident_fire_rate_mean"):
        assert rate_col in sum_df.columns
    sl_sum_df = pd.read_csv(res["seamlines_summary_csv"])
    assert "patch_all_safe_rate_mean" in sl_sum_df.columns

    comp_df = pd.read_csv(tables_dir / "m5_clean_v2" / "nested_v2_vs_baseline_comparison.csv")
    assert len(comp_df) == 3
    assert {"delta_micro_f1", "baseline_calfire_chip_agreement", "nested_v2_calfire_component_agreement"}.issubset(
        comp_df.columns
    )

    conn = connect_registry(db_path)
    try:
        m4_v2_rows = conn.execute(
            "SELECT calfire_review_chip_agreement, calfire_review_component_agreement FROM experiment_runs WHERE model_name LIKE '%nested_v2' AND model_stage='M4';"
        ).fetchall()
        assert len(m4_v2_rows) == 2
        assert all(r["calfire_review_chip_agreement"] is not None for r in m4_v2_rows)
        assert all(r["calfire_review_component_agreement"] is not None for r in m4_v2_rows)
    finally:
        conn.close()

    # Safety gate test 1: leaked inner fold in nested tree tuning -> must abort cleanly
    comp_p = tables_dir / "m5_clean_v2" / "fold0_complete.json"
    comp_orig_text = comp_p.read_text(encoding="utf-8")
    comp_leaked = json.loads(comp_orig_text)
    comp_leaked["nested_cal_models"]["0"]["libs"]["lightgbm"]["inner_folds_tuned_on"] = [0, 1, 2, 3]
    comp_p.write_text(json.dumps(comp_leaked), encoding="utf-8")
    with pytest.raises(CalibrationBlockedError):
        finalize_clean_nested_phase5(
            root=tmp_path,
            cfg_m2=cfg_m2,
            cfg_m4=cfg_m4,
            cfg_m5=cfg_m5,
            db_path=db_path,
            expected_epochs=2,
            folds=(0,),
        )
    comp_p.write_text(comp_orig_text, encoding="utf-8")

    # Safety gate test 2: tamper provenance flag -> must abort BEFORE rewriting Phase 5 CSVs
    comp_data = json.loads(comp_orig_text)
    comp_data["nested_oof_tree_count_isolation"] = False
    comp_p.write_text(json.dumps(comp_data), encoding="utf-8")
    with pytest.raises(CalibrationBlockedError):
        finalize_clean_nested_phase5(
            root=tmp_path,
            cfg_m2=cfg_m2,
            cfg_m4=cfg_m4,
            cfg_m5=cfg_m5,
            db_path=db_path,
            expected_epochs=2,
            folds=(0,),
        )


def test_chunked_streaming_pr_auc_exact_parity_and_edge_cases(tmp_path: Path) -> None:
    """Verify chunked and flat-file exact PR-AUC matches sklearn across ties and multi-chunk boundaries."""
    rng = np.random.default_rng(7)
    n = 50_000
    y = (rng.random(n) < 0.015).astype(np.uint8)
    # Mix continuous scores with exact ties shared between positive & negative labels
    p = rng.random(n).astype(np.float32)
    tie_idx = rng.choice(n, size=5_000, replace=False)
    p[tie_idx[:2500]] = np.float32(0.42)
    p[tie_idx[2500:]] = np.float32(0.0)
    y[tie_idx[0]] = 1
    y[tie_idx[1]] = 0
    y[tie_idx[2500]] = 1
    y[tie_idx[2501]] = 0

    expected = float(average_precision_score(y, p))
    got_mem = _compute_exact_pr_auc(y, p, chunk_elems=1_337)
    assert got_mem == pytest.approx(expected, abs=1e-12)

    y_bin = tmp_path / "y.u8.bin"
    p_bin = tmp_path / "p.f32.bin"
    y.tofile(y_bin)
    p.tofile(p_bin)
    got_file = compute_exact_pr_auc_from_files(y_bin, p_bin, chunk_elems=1_337)
    assert got_file == pytest.approx(expected, abs=1e-12)

    assert _compute_exact_pr_auc(np.array([], dtype=np.uint8), np.array([], dtype=np.float32)) is None
    assert _compute_exact_pr_auc(np.zeros(20, dtype=np.uint8), p[:20]) is None
    assert _compute_exact_pr_auc(np.ones(20, dtype=np.uint8), p[:20]) is None

    (tmp_path / "short.u8.bin").write_bytes(b"\x00\x01")
    with pytest.raises(ValueError, match="Element count mismatch"):
        compute_exact_pr_auc_from_files(tmp_path / "short.u8.bin", p_bin)


