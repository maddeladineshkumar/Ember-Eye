"""Tests for Stage-2 M1/M4 GBDT warmup, HT threshold tuning, end-to-end pipeline, and reporting."""

from __future__ import annotations

import json
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tifffile

from src.data.radiometry import extract_core_bands, process_fusioka_l1c
from src.data.registry import audit_registry, init_registry, replace_patches
from src.data.splits import build_fusioka_split_manifest, export_split_artifacts
from src.eval.metrics import METRIC_CONTRACT_VERSION, select_threshold_oof
from src.eval.reporting import build_phase3_comparison_tables, generate_phase3_figures
from src.features.build_parquet import build_fold_feature_parquets
from src.features.swir_physics import M1_FEATURE_NAMES, extract_physics_and_texture_at_coords
from src.models.m2_unet import (
    compute_dl_spatial_from_logits,
    run_m2_pipeline,
    save_handoff_logit_archive,
)
from src.models.tabular_gbdt import (
    _tune_and_refit_single_fold_model,
    early_stop_after_warmup,
    OOF_PROVENANCE_METADATA_KEY,
    OOF_PROVENANCE_SCHEMA_VERSION,
    read_stage2_oof_provenance,
    raw_early_stop_iter,
    run_phase3_tabular_pipeline,
    reuse_compatible_oof_prediction_columns,
    select_threshold_oof_weighted,
    write_stage2_oof_probabilities_atomic,
)
from src.utils.config import load_config


def test_oof_prediction_reuse_requires_matching_per_column_provenance(tmp_path: Path) -> None:
    base = pd.DataFrame(
        {
            "patch_id": ["p0", "p1"],
            "tile_id": ["T00AAA", "T00AAA"],
            "cluster_id": ["c0", "c0"],
            "outer_fold": np.array([0, 0], dtype=np.int8),
            "inner_fold": np.array([1, 1], dtype=np.int8),
            "row": np.array([2, 3], dtype=np.int16),
            "col": np.array([4, 5], dtype=np.int16),
            "label": np.array([1, 0], dtype=np.uint8),
            "stratum": ["fire_pos", "ordinary_background"],
        }
    )
    feature_identity = {
        "path": "data/features/m1_train_fold0.parquet",
        "size_bytes": 123,
        "sha256": "feature-table-digest",
        "feature_cache_signature": "feature-cache-signature",
    }

    def provenance(config_hash: str) -> dict[str, object]:
        return {
            "model_stage": "M1",
            "library": "lightgbm",
            "effective_config_hash": config_hash,
            "outer_fold": 0,
            "split_manifest_id": "split-v1",
            "seed": 42,
            "training_feature_table_identity": feature_identity,
        }

    matching = provenance("cfg-current")
    mismatched = provenance("cfg-old")
    previous = base.copy()
    previous["p_m1_lightgbm"] = np.array([0.9, 0.1], dtype=np.float32)
    previous["p_m1_xgboost"] = np.array([0.8, 0.2], dtype=np.float32)
    previous_provenance = {
        "schema_version": OOF_PROVENANCE_SCHEMA_VERSION,
        "outer_fold": 0,
        "split_manifest_id": "split-v1",
        "seed": 42,
        "columns": {
            "p_m1_lightgbm": matching,
            "p_m1_xgboost": mismatched,
        },
    }
    expected = {
        "p_m1_lightgbm": matching,
        "p_m1_xgboost": provenance("cfg-current"),
    }

    merged, status = reuse_compatible_oof_prediction_columns(
        base,
        previous,
        previous_provenance,
        expected,
    )
    assert status["reused"] == ["p_m1_lightgbm"]
    assert status["rejected"] == {"p_m1_xgboost": "missing_or_mismatched_provenance"}
    assert "p_m1_lightgbm" in merged
    assert "p_m1_xgboost" not in merged

    saved_provenance = {
        **previous_provenance,
        "columns": {"p_m1_lightgbm": matching},
    }
    output_path = tmp_path / "stage2_oof_probs_fold0.parquet"
    write_stage2_oof_probabilities_atomic(
        merged,
        output_path,
        provenance_payload=saved_provenance,
    )
    read_prov, error = read_stage2_oof_provenance(output_path)
    assert error is None
    assert read_prov is not None
    assert read_prov["columns"]["p_m1_lightgbm"] == matching
    assert pd.read_parquet(output_path)["p_m1_lightgbm"].tolist() == pytest.approx([0.9, 0.1])


def test_oof_prediction_with_missing_provenance_is_not_reused() -> None:
    base = pd.DataFrame(
        {
            "patch_id": ["p0"],
            "tile_id": ["T00AAA"],
            "cluster_id": ["c0"],
            "outer_fold": [0],
            "inner_fold": [1],
            "row": [2],
            "col": [4],
            "label": [1],
            "stratum": ["fire_pos"],
        }
    )
    previous = base.assign(p_m4_xgboost=np.array([0.95], dtype=np.float32))
    merged, status = reuse_compatible_oof_prediction_columns(
        base,
        previous,
        None,
        {"p_m4_xgboost": {"effective_config_hash": "cfg"}},
    )
    assert "p_m4_xgboost" not in merged
    assert status["rejected"] == {"p_m4_xgboost": "missing_or_mismatched_provenance"}


def test_unreadable_oof_provenance_is_not_reused(tmp_path: Path) -> None:
    rows = pd.DataFrame(
        {
            "patch_id": ["p0"],
            "tile_id": ["T00AAA"],
            "cluster_id": ["c0"],
            "outer_fold": [0],
            "inner_fold": [1],
            "row": [2],
            "col": [4],
            "label": [1],
            "stratum": ["fire_pos"],
            "p_m4_xgboost": np.array([0.95], dtype=np.float32),
        }
    )
    path = tmp_path / "unreadable_provenance.parquet"
    table = pa.Table.from_pandas(rows, preserve_index=False)
    table = table.replace_schema_metadata({OOF_PROVENANCE_METADATA_KEY: b"not-json"})
    pq.write_table(table, path)

    provenance, error = read_stage2_oof_provenance(path)
    assert provenance is None
    assert error is not None
    base = rows.drop(columns=["p_m4_xgboost"])
    merged, status = reuse_compatible_oof_prediction_columns(
        base,
        rows,
        provenance,
        {"p_m4_xgboost": {"effective_config_hash": "cfg-current"}},
    )
    assert "p_m4_xgboost" not in merged
    assert status["rejected"] == {"p_m4_xgboost": "missing_or_mismatched_provenance"}


def test_early_stop_after_warmup_prevents_premature_collapse() -> None:
    # Curve peaks noisily at iter 7 (0.9990), dips slightly for 50 rounds, then climbs to 0.9999 at iter 180
    curve = [0.994] * 100
    curve[6] = 0.9990  # iter 7
    for i in range(100, 180):
        curve.append(0.9991 + 0.0008 * ((i - 100) / 80.0))
    curve.extend([0.9995] * 60)

    assert raw_early_stop_iter(curve, patience=50, higher_is_better=True) == 7
    assert early_stop_after_warmup(curve, patience=50, min_iter=100, higher_is_better=True) == 180

    # Short curve < min_iter clamps safely without IndexError
    short_curve = [0.5, 0.7, 0.65]
    assert early_stop_after_warmup(short_curve, patience=50, min_iter=100, higher_is_better=True) == 3


def test_select_threshold_oof_weighted_matches_unweighted_and_ht_scales_fp() -> None:
    rng = np.random.default_rng(11)
    # Construct 2 positive tiles + 1 zero-fire tile
    tids = np.array(["T1"] * 40 + ["T2"] * 40 + ["TZ"] * 40)
    y = np.zeros(120, dtype=np.int32)
    y[:4] = 1
    y[40:44] = 1
    strata = np.array(["ordinary_background"] * 120, dtype=object)
    strata[y == 1] = "fire_pos"
    strata[10:20] = "hard_swir_clutter"
    strata[50:60] = "hard_swir_clutter"

    p = rng.uniform(0.01, 0.25, size=120).astype(np.float64)
    p[y == 1] = np.array([0.92, 0.88, 0.85, 0.72, 0.91, 0.89, 0.84, 0.70])
    # Inject 2 hard-clutter samples at 0.75 and 1 ordinary bg at 0.60
    p[10] = 0.75
    p[50] = 0.75
    p[25] = 0.60

    # When w_hard == w_ord == 1.0, must match select_threshold_oof on tile patches
    gt_patches = [y[:40].reshape(1, 40), y[40:80].reshape(1, 40), y[80:].reshape(1, 40)]
    p_patches = [p[:40].reshape(1, 40), p[40:80].reshape(1, 40), p[80:].reshape(1, 40)]
    v_patches = [np.ones((1, 40), dtype=bool)] * 3
    tau_ref, sc_ref = select_threshold_oof(["T1", "T2", "TZ"], gt_patches, p_patches, v_patches)
    tau_w1, sc_w1 = select_threshold_oof_weighted(
        tids, y, p, strata, w_hard_clutter=1.0, w_ordinary_bg=1.0
    )
    assert tau_w1 == pytest.approx(tau_ref, abs=1e-12)
    assert sc_w1 == pytest.approx(sc_ref, abs=1e-12)

    # Under large HT weight (w_hard=500), FP at p=0.75 destroys F1 at tau<=0.75 -> tau_ht > 0.75!
    tau_ht, _ = select_threshold_oof_weighted(
        tids, y, p, strata, w_hard_clutter=500.0, w_ordinary_bg=1000.0
    )
    assert tau_ht > 0.75

    # Reject non-finite probs & unknown strata
    p_bad = p.copy()
    p_bad[0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        select_threshold_oof_weighted(tids, y, p_bad, strata, w_hard_clutter=1.0, w_ordinary_bg=1.0)
    st_bad = strata.copy()
    st_bad[0] = "bogus"
    with pytest.raises(ValueError, match="Unknown strata"):
        select_threshold_oof_weighted(tids, y, p, st_bad, w_hard_clutter=1.0, w_ordinary_bg=1.0)


def test_phase3_end_to_end_synthetic_pipeline_and_reporting(tmp_path: Path) -> None:
    """Run synthetic Phase 2 -> Parquet -> Phase 3 M1/M4 LGBM+XGBoost -> Comparison & Figures."""
    cfg_m2 = load_config("configs/m2_unet.yaml")
    cfg_m1 = load_config("configs/m1_tabular.yaml")
    cfg_m4 = load_config("configs/m4_hybrid.yaml")

    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T43TGH", "T21WXU", "T30PYB"}
    tile_stats = [
        {
            "tile_id": t,
            "fire_pixels": 0 if t in zero_fire else 4,
            "fire_patches": 0 if t in zero_fire else 1,
            "total_patches": 2,
            "valid_patches": 2,
            "jointly_valid_patches": 2,
            "valid_pixels": 2 * 32 * 32,
        }
        for t in tiles
    ]
    manifest = build_fusioka_split_manifest(tile_stats, cfg_m4)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    rng = np.random.default_rng(101)
    patch_rows = []
    for t in tiles:
        for p_num in (1, 2):
            arr = rng.integers(800, 1500, size=(32, 32, 6), dtype=np.uint16)
            ann = np.zeros((32, 32), dtype=np.uint8)
            if p_num == 1 and t not in zero_fire:
                arr[8:10, 8:10, 5] = 24000
                arr[8:10, 8:10, 4] = 11000
                ann[8:10, 8:10] = 1
            else:
                arr[18:22, 18:22, 5] = 3500
                arr[18:22, 18:22, 3] = 2400  # hard clutter
            stem = f"{t}_20200801T000000_20m_stack_p0000{p_num}"
            tifffile.imwrite(imgs_dir / f"{stem}.tif", arr)
            tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p0000{p_num}.tif", ann)
            patch_rows.append(
                {
                    "patch_id": stem,
                    "dataset": "fusioka_s2",
                    "tile_id": t,
                    "cluster_id": manifest["tile_to_cluster"][t],
                    "outer_fold": manifest["tile_to_fold"][t],
                    "fire_pixels": int(ann.sum()),
                    "valid_pixels": 32 * 32,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            )

    db_path = tmp_path / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)
    replace_patches(conn, patch_rows)
    conn.close()

    def _patch_paths(c: dict) -> dict:
        out = json.loads(json.dumps(c))
        out["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
        out["paths"]["registry_db"] = str(db_path)
        out["paths"]["features_dir"] = str(tmp_path / "data" / "features")
        out["paths"]["outputs_dir"] = str(tmp_path / "outputs")
        out["paths"]["checkpoints_dir"] = str(tmp_path / "outputs" / "checkpoints")
        out["paths"]["predictions_dir"] = str(tmp_path / "outputs" / "predictions")
        out["paths"]["tables_dir"] = str(tables_dir)
        out["paths"]["figures_dir"] = str(tmp_path / "outputs" / "figures")
        out["paths"]["logs_dir"] = str(tmp_path / "outputs" / "logs")
        out["datasets"]["fusioka_s2"]["expected_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(
            r["fire_pixels"] for r in patch_rows
        )
        return out

    cfg_m2_tmp = _patch_paths(cfg_m2)
    cfg_m1_tmp = _patch_paths(cfg_m1)
    cfg_m4_tmp = _patch_paths(cfg_m4)

    # Keep unit test fast while testing warmup + early stopping
    for c_s in (cfg_m1_tmp, cfg_m4_tmp):
        c_s["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 5
        for lib in ("lightgbm", "xgboost"):
            c_s["models"][lib]["n_estimators"] = 12
            c_s["models"][lib]["early_stopping_rounds"] = 3
            c_s["models"][lib]["min_child_samples" if lib == "lightgbm" else "min_child_weight"] = 2

    # 1. Run Phase 2 M2 on all 5 folds (1 epoch, no external handoff needed for Phase 3)
    run_m2_pipeline(
        cfg_m2_tmp,
        repo_root=tmp_path,
        folds=[0, 1, 2, 3, 4],
        resume=False,
        epochs_override=1,
        batch_size_override=8,
        num_workers_override=0,
        cooldown_inner_sec=0.0,
        cooldown_outer_sec=0.0,
        keep_checkpoints=False,
        export_handoff=True,
        export_external_handoff=False,
        encoder_weights=None,
    )

    # 2. Build fold-isolated 13-feature M1 and 18-feature M4 Parquets
    pq_res = build_fold_feature_parquets(
        cfg_m4=cfg_m4_tmp, cfg_m1=cfg_m1_tmp, repo_root=tmp_path, num_workers=1, rebuild=True
    )
    assert pq_res["total_features_dir_mb"] < 2048.0

    # 3. Run Phase 3 M1 + M4 (LightGBM + XGBoost) across all 5 outer folds
    p3_res = run_phase3_tabular_pipeline(
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        eval_batch_size=8,
        use_cuda_median=False,
        xgb_fit_device="cpu",
        run_tag="testrun",
    )
    assert p3_res["outputs_total_mb"] < 200.0
    assert p3_res["logs_total_mb"] < 5.0
    assert p3_res["features_total_mb"] < 2048.0
    assert Path(p3_res["m1_fold_metrics_csv"]).is_file()
    assert Path(p3_res["m4_fold_metrics_csv"]).is_file()
    assert Path(p3_res["m1_summary_csv"]).is_file()
    assert Path(p3_res["m4_summary_csv"]).is_file()
    assert Path(p3_res["tile_metrics_csv"]).is_file()
    assert Path(p3_res["provenance_json"]).is_file()

    m1_df = pd.read_csv(p3_res["m1_fold_metrics_csv"])
    m4_df = pd.read_csv(p3_res["m4_fold_metrics_csv"])
    assert len(m1_df) == 10  # 2 libs x 5 folds
    assert len(m4_df) == 10
    for df_chk in (m1_df, m4_df):
        for r in df_chk.itertuples(index=False):
            assert r.tp_tiny_1_2px + r.tp_small_3_10px + r.tp_large_gt_10px == r.micro_tp
            assert r.fp_tiny_1_2px + r.fp_small_3_10px + r.fp_large_gt_10px == r.micro_fp
            assert r.fn_tiny_1_2px + r.fn_small_3_10px + r.fn_large_gt_10px == r.micro_fn
            assert r.tuning_split == "outer_train"
            assert 0.0 <= r.pr_auc <= 1.0

    # Verify SQLite registry contains 10 completed M1 + 10 completed M4 runs, 0 running, NULL external fields
    c = init_registry(db_path)
    try:
        assert int(c.execute("SELECT COUNT(*) FROM experiment_runs WHERE status = 'running';").fetchone()[0]) == 0
        for stg in ("M1", "M4"):
            rows = c.execute(
                "SELECT * FROM experiment_runs WHERE model_stage = ? AND status = 'completed';",
                (stg,),
            ).fetchall()
            assert len(rows) == 10
            assert all(r["tuning_split"] == "outer_train" for r in rows)
            assert all(r["seamline_fp_rate"] is None and r["calfire_rule_mask_f1"] is None for r in rows)
            assert all(r["metric_contract_version"] == METRIC_CONTRACT_VERSION for r in rows)
        audit_summary = audit_registry(c, repo_root=tmp_path, require_empty_normalization_stats=False)
        assert audit_summary["running_experiment_runs"] == 0
        assert audit_summary["experiment_run_status_counts"]["completed"] == 25  # 5 M2 + 10 M1 + 10 M4
    finally:
        c.close()

    # 4. Synthesize minimal B_RULES CSV aligned with M2 folds and test Phase 3 comparison tables & figures
    m2_df = pd.read_csv(tables_dir / "m2_fold_metrics.csv")
    b_rows = []
    for rname in ("Kato", "Liu", "Murphy", "Voting", "Intersection"):
        tmp_b = m2_df.copy()
        tmp_b["run_id"] = [f"b_{rname.lower()}_f{f}" for f in tmp_b["outer_fold"]]
        tmp_b["model_stage"] = "B_RULES"
        tmp_b["model_name"] = rname
        tmp_b["threshold"] = np.nan
        tmp_b["threshold_selection_method"] = "deterministic_rule"
        tmp_b["tuning_split"] = None
        tmp_b["pr_auc"] = np.nan
        b_rows.append(tmp_b)
    pd.concat(b_rows, ignore_index=True).to_csv(tables_dir / "b_rules_fold_metrics.csv", index=False)

    cmp_res = build_phase3_comparison_tables(cfg=cfg_m4_tmp, repo_root=tmp_path)
    fig_res = generate_phase3_figures(cfg=cfg_m4_tmp, repo_root=tmp_path)
    assert Path(cmp_res["fold_comparison_csv"]).is_file()
    assert Path(cmp_res["summary_comparison_csv"]).is_file()
    assert Path(cmp_res["paired_deltas_csv"]).is_file()
    assert Path(fig_res["primary_cv_png"]).stat().st_size > 0
    assert Path(fig_res["size_and_variability_png"]).stat().st_size > 0

    sum_cmp = pd.read_csv(cmp_res["summary_comparison_csv"])
    assert len(sum_cmp) == 10  # 5 B_RULES + 2 M1 + 1 M2 + 2 M4

    # 5. Verify resume=True skips completed folds cleanly without altering run_ids or duplicating rows
    p3_resumed = run_phase3_tabular_pipeline(
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        eval_batch_size=8,
        use_cuda_median=False,
        xgb_fit_device="cpu",
        run_tag="resumetest",
        resume=True,
    )
    assert len(pd.read_csv(p3_resumed["m1_fold_metrics_csv"])) == 10
    assert len(pd.read_csv(p3_resumed["m4_fold_metrics_csv"])) == 10
    assert all(
        rid.endswith("_testrun")
        for rid in pd.read_csv(p3_resumed["m1_fold_metrics_csv"])["run_id"]
    )


def test_select_threshold_oof_weighted_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Unknown strata"):
        select_threshold_oof_weighted(
            np.array(["T1", "T1"]),
            np.array([1, 0]),
            np.array([0.8, 0.2]),
            np.array(["fire_pos", "bogus"]),
            w_hard_clutter=1.0,
            w_ordinary_bg=1.0,
        )
    with pytest.raises(ValueError, match="zero positive-fire tiles"):
        select_threshold_oof_weighted(
            np.array(["T1", "T2"]),
            np.array([0, 0]),
            np.array([0.1, 0.2]),
            np.array(["ordinary_background", "hard_swir_clutter"]),
            w_hard_clutter=1.0,
            w_ordinary_bg=1.0,
        )
    with pytest.raises(ValueError, match="Empty arrays"):
        select_threshold_oof_weighted(
            np.array([]),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float64),
            np.array([], dtype=object),
            w_hard_clutter=1.0,
            w_ordinary_bg=1.0,
        )


def test_phase3_failure_marks_failed_and_prevents_stale_running(tmp_path: Path) -> None:
    cfg_m1 = load_config("configs/m1_tabular.yaml")
    cfg_m4 = load_config("configs/m4_hybrid.yaml")

    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T43TGH", "T21WXU", "T30PYB"}
    tile_stats = [
        {
            "tile_id": t,
            "fire_pixels": 0 if t in zero_fire else 2,
            "fire_patches": 0 if t in zero_fire else 1,
            "total_patches": 1,
            "valid_patches": 1,
            "jointly_valid_patches": 1,
            "valid_pixels": 16 * 16,
        }
        for t in tiles
    ]
    manifest = build_fusioka_split_manifest(tile_stats, cfg_m1)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    patch_rows = []
    for t in tiles:
        arr = np.full((16, 16, 6), 1000, dtype=np.uint16)
        ann = np.zeros((16, 16), dtype=np.uint8)
        if t not in zero_fire:
            ann[4, 4:6] = 1
        stem = f"{t}_20200801T000000_20m_stack_p00001"
        tifffile.imwrite(imgs_dir / f"{stem}.tif", arr)
        tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p00001.tif", ann)
        patch_rows.append(
            {
                "patch_id": stem,
                "dataset": "fusioka_s2",
                "tile_id": t,
                "cluster_id": manifest["tile_to_cluster"][t],
                "outer_fold": manifest["tile_to_fold"][t],
                "fire_pixels": int(ann.sum()),
                "valid_pixels": 16 * 16,
                "sat_pixels": 0,
                "has_nan": 0,
                "has_inf": 0,
            }
        )

    db_path = tmp_path / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)
    try:
        replace_patches(conn, patch_rows)
    finally:
        conn.close()

    def _patch(c: dict) -> dict:
        out = json.loads(json.dumps(c))
        out["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
        out["paths"]["registry_db"] = str(db_path)
        out["paths"]["features_dir"] = str(tmp_path / "data" / "features")
        out["paths"]["outputs_dir"] = str(tmp_path / "outputs")
        out["paths"]["checkpoints_dir"] = str(tmp_path / "outputs" / "checkpoints")
        out["paths"]["predictions_dir"] = str(tmp_path / "outputs" / "predictions")
        out["paths"]["tables_dir"] = str(tables_dir)
        out["paths"]["figures_dir"] = str(tmp_path / "outputs" / "figures")
        out["paths"]["logs_dir"] = str(tmp_path / "outputs" / "logs")
        out["datasets"]["fusioka_s2"]["expected_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(
            r["fire_pixels"] for r in patch_rows
        )
        return out

    cfg_m1_tmp = _patch(cfg_m1)
    cfg_m4_tmp = _patch(cfg_m4)

    # Missing M1/M4 Parquets on fold 0 triggers FileNotFoundError and marks running rows as 'failed'
    with pytest.raises(FileNotFoundError, match="Missing M1 fold"):
        run_phase3_tabular_pipeline(
            folds=[0],
            stages=("M1",),
            gbdt_libs=("lightgbm",),
            cfg_m1=cfg_m1_tmp,
            cfg_m4=cfg_m4_tmp,
            repo_root=tmp_path,
            run_tag="failtest",
        )

    c = init_registry(db_path)
    try:
        running = int(c.execute("SELECT COUNT(*) FROM experiment_runs WHERE status = 'running';").fetchone()[0])
        failed = int(c.execute("SELECT COUNT(*) FROM experiment_runs WHERE status = 'failed';").fetchone()[0])
        assert running == 0
        assert failed == 1
    finally:
        c.close()


def test_tune_and_refit_rejects_invalid_cv_config_overrides(tmp_path: Path) -> None:
    base_cfg = load_config("configs/m1_tabular.yaml")
    X = np.zeros((40, 13), dtype=np.float32)
    y = np.array([1] * 8 + [0] * 32, dtype=np.int32)
    in_f = np.arange(40, dtype=np.int32) % 4
    tids = np.array(["T12TUQ"] * 40)
    strata = np.array(["fire_pos"] * 8 + ["hard_swir_clutter"] * 16 + ["ordinary_background"] * 16)

    invalid_overrides = [
        {"strategy": "kfold"},
        {"split": "outer_test"},
        {"objective": "micro_f1"},
        {"oof_tree_count_refit": False},
        {"oof_stratum_weighting": "unweighted"},
        {"grid_steps": 1},
        {"grid_min": 0.9, "grid_max": 0.5},
        {"min_early_stopping_warmup_rounds": 0},
    ]
    for ov in invalid_overrides:
        cfg = json.loads(json.dumps(base_cfg))
        cfg["cv_for_trees_and_threshold"].update(ov)
        with pytest.raises(ValueError):
            _tune_and_refit_single_fold_model(
                stage="M1",
                gbdt_lib="lightgbm",
                outer_fold=0,
                X_train=X,
                y_train=y,
                inner_folds=in_f,
                tile_ids=tids,
                strata=strata,
                w_hard=1.0,
                w_ord=1.0,
                cfg=cfg,
                ckpt_path=tmp_path / "m1.txt",
                seed=42,
            )


def test_float64_threshold_boundary_parity() -> None:
    tau_star = 0.95
    p32_below = np.array([np.float32(0.95)], dtype=np.float32)  # 0.949999988079071 < 0.95 in float64
    p32_above = np.array([np.nextafter(np.float32(0.95), np.float32(1.0))], dtype=np.float32)

    assert not bool((p32_below.astype(np.float64, copy=False) >= float(tau_star))[0])
    assert bool((p32_above.astype(np.float64, copy=False) >= float(tau_star))[0])

    # Confirm select_threshold_oof_weighted also evaluates in float64 precision
    y = np.array([1, 0], dtype=np.int32)
    tids = np.array(["T12TUQ", "T12TUQ"])
    strata = np.array(["fire_pos", "hard_swir_clutter"])
    probs = np.array([float(p32_above[0]), float(p32_below[0])], dtype=np.float32)
    best_tau, best_f1 = select_threshold_oof_weighted(
        tile_ids=tids,
        labels=y,
        probs=probs,
        strata=strata,
        w_hard_clutter=1.0,
        w_ordinary_bg=1.0,
        grid_min=0.95,
        grid_max=0.95,
        grid_steps=1,
    )
    assert best_tau == pytest.approx(0.95)
    assert best_f1 == pytest.approx(1.0)


def test_resume_partial_folds_preserves_prior_folds_underscore_run_tag_and_requires_inner_details(
    tmp_path: Path,
) -> None:
    cfg_m1 = load_config("configs/m1_tabular.yaml")
    cfg_m4 = load_config("configs/m4_hybrid.yaml")

    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T43TGH", "T21WXU", "T30PYB"}
    tile_stats = [
        {
            "tile_id": t,
            "fire_pixels": 0 if t in zero_fire else 4,
            "fire_patches": 0 if t in zero_fire else 1,
            "total_patches": 1,
            "valid_patches": 1,
            "jointly_valid_patches": 1,
            "valid_pixels": 16 * 16,
        }
        for t in tiles
    ]
    manifest = build_fusioka_split_manifest(tile_stats, cfg_m1)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    patch_rows = []
    rad_by_pid = {}
    ann_by_pid = {}
    for t in tiles:
        arr = np.full((16, 16, 6), 1000, dtype=np.uint16)
        arr[2:4, 2:4, 5] = 4500  # hard clutter
        ann = np.zeros((16, 16), dtype=np.uint8)
        if t not in zero_fire:
            arr[8:10, 8:10, 5] = 18000
            arr[8:10, 8:10, 4] = 8000
            ann[8:10, 8:10] = 1
        stem = f"{t}_20200801T000000_20m_stack_p00001"
        tifffile.imwrite(imgs_dir / f"{stem}.tif", arr)
        tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p00001.tif", ann)
        rad_by_pid[stem] = process_fusioka_l1c(extract_core_bands(arr))
        ann_by_pid[stem] = ann
        patch_rows.append(
            {
                "patch_id": stem,
                "dataset": "fusioka_s2",
                "tile_id": t,
                "cluster_id": manifest["tile_to_cluster"][t],
                "outer_fold": manifest["tile_to_fold"][t],
                "fire_pixels": int(ann.sum()),
                "valid_pixels": 16 * 16,
                "sat_pixels": 0,
                "has_nan": 0,
                "has_inf": 0,
            }
        )

    db_path = tmp_path / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)
    try:
        replace_patches(conn, patch_rows)
    finally:
        conn.close()

    def _patch(c: dict) -> dict:
        out = json.loads(json.dumps(c))
        out["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
        out["paths"]["registry_db"] = str(db_path)
        out["paths"]["features_dir"] = str(tmp_path / "data" / "features")
        out["paths"]["outputs_dir"] = str(tmp_path / "outputs")
        out["paths"]["checkpoints_dir"] = str(tmp_path / "outputs" / "checkpoints")
        out["paths"]["predictions_dir"] = str(tmp_path / "outputs" / "predictions")
        out["paths"]["tables_dir"] = str(tables_dir)
        out["paths"]["figures_dir"] = str(tmp_path / "outputs" / "figures")
        out["paths"]["logs_dir"] = str(tmp_path / "outputs" / "logs")
        out["datasets"]["fusioka_s2"]["expected_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(
            r["fire_pixels"] for r in patch_rows
        )
        out["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 2
        out["cv_for_trees_and_threshold"]["grid_steps"] = 19
        out["models"]["lightgbm"]["n_estimators"] = 8
        out["models"]["lightgbm"]["early_stopping_rounds"] = 3
        out["models"]["lightgbm"]["min_child_samples"] = 5
        return out

    cfg_m1_tmp = _patch(cfg_m1)
    cfg_m4_tmp = _patch(cfg_m4)

    feat_dir = tmp_path / "data" / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    for f_id in (0, 1):
        in_splits = manifest["inner_4fold_splits"]
        in_map = in_splits[str(f_id)] if str(f_id) in in_splits else in_splits[f_id]
        rows_list = []
        for pr in patch_rows:
            if int(pr["outer_fold"]) == f_id:
                continue
            pid = pr["patch_id"]
            cid = pr["cluster_id"]
            in_f = int(in_map[cid])
            rr, cc = np.meshgrid(np.arange(16, dtype=np.int16), np.arange(16, dtype=np.int16), indexing="ij")
            rr_f = rr.ravel()
            cc_f = cc.ravel()
            feats = extract_physics_and_texture_at_coords(rad_by_pid[pid], rr_f, cc_f)
            ann = ann_by_pid[pid].ravel()
            # Keep all positives + first 40 negatives
            pos_idx = np.flatnonzero(ann > 0)
            neg_idx = np.flatnonzero(ann == 0)[:40]
            sel = np.concatenate([pos_idx, neg_idx])
            df_p = pd.DataFrame(
                {
                    "patch_id": [pid] * len(sel),
                    "tile_id": [pr["tile_id"]] * len(sel),
                    "cluster_id": [cid] * len(sel),
                    "outer_fold": np.full(len(sel), f_id, dtype=np.int8),
                    "inner_fold": np.full(len(sel), in_f, dtype=np.int8),
                    "row": rr_f[sel].astype(np.int16),
                    "col": cc_f[sel].astype(np.int16),
                    "label": ann[sel].astype(np.uint8),
                    "stratum": [
                        "fire_pos"
                        if ann[idx] > 0
                        else ("hard_swir_clutter" if idx % 2 == 0 else "ordinary_background")
                        for idx in sel
                    ],
                }
            )
            for fname in M1_FEATURE_NAMES:
                df_p[fname] = feats[fname][sel].astype(np.float32)
            rows_list.append(df_p)
        pd.concat(rows_list, ignore_index=True).to_parquet(
            feat_dir / f"m1_train_fold{f_id}.parquet", index=False
        )

    # 1. Run Fold 0 with an underscore-containing run_tag
    run_phase3_tabular_pipeline(
        folds=[0],
        stages=("M1",),
        gbdt_libs=("lightgbm",),
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        use_cuda_median=False,
        run_tag="tag_with_underscores_v1",
        resume=False,
    )
    f0_prov = json.loads((tables_dir / "phase3_fold0_provenance.json").read_text(encoding="utf-8"))
    assert len(f0_prov["models"]["M1_lightgbm"]["inner_details"]) == 4

    # 2. Resume Fold 1 -> must preserve Fold 0 in CSVs & provenance!
    run_phase3_tabular_pipeline(
        folds=[1],
        stages=("M1",),
        gbdt_libs=("lightgbm",),
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        use_cuda_median=False,
        run_tag="resume_tag_v2",
        resume=True,
    )
    m1_df = pd.read_csv(tables_dir / "m1_fold_metrics.csv")
    assert sorted(m1_df["outer_fold"].tolist()) == [0, 1]
    assert "tag_with_underscores_v1" in str(m1_df.loc[m1_df["outer_fold"] == 0, "run_id"].iloc[0])
    assert "resume_tag_v2" in str(m1_df.loc[m1_df["outer_fold"] == 1, "run_id"].iloc[0])

    # 3. Remove phase3_fold0_provenance.json, resume Fold 1 -> non-target Fold 0 still preserved AND underscore checkpoint resolved!
    (tables_dir / "phase3_fold0_provenance.json").unlink()
    run_phase3_tabular_pipeline(
        folds=[1],
        stages=("M1",),
        gbdt_libs=("lightgbm",),
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        use_cuda_median=False,
        run_tag="preserve_tag_v3",
        resume=True,
    )
    prov_all = json.loads((tables_dir / "phase3_provenance.json").read_text(encoding="utf-8"))
    ckpt_recov = prov_all["folds"]["0"]["models"]["M1_lightgbm"]["checkpoint_path"]
    assert ckpt_recov is not None and Path(ckpt_recov).is_file()
    assert "tag_with_underscores_v1" in ckpt_recov

    # 4. Now resume [0, 1] -> Fold 1 skipped (stays resume_tag_v2), Fold 0 re-run (repair_tag_v4) due to missing fold0 provenance!
    run_phase3_tabular_pipeline(
        folds=[0, 1],
        stages=("M1",),
        gbdt_libs=("lightgbm",),
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        use_cuda_median=False,
        run_tag="repair_tag_v4",
        resume=True,
    )
    m1_df2 = pd.read_csv(tables_dir / "m1_fold_metrics.csv")
    assert sorted(m1_df2["outer_fold"].tolist()) == [0, 1]
    assert "repair_tag_v4" in str(m1_df2.loc[m1_df2["outer_fold"] == 0, "run_id"].iloc[0])
    assert "resume_tag_v2" in str(m1_df2.loc[m1_df2["outer_fold"] == 1, "run_id"].iloc[0])
    assert (tables_dir / "phase3_fold0_provenance.json").is_file()


def test_partial_stage_and_lib_resume_preserves_other_variants_and_rejects_empty_or_duplicate(
    tmp_path: Path,
) -> None:
    from src.models.m2_unet import plan_d03_patch_samples

    cfg_m1 = load_config("configs/m1_tabular.yaml")
    cfg_m4 = load_config("configs/m4_hybrid.yaml")

    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T43TGH", "T21WXU", "T30PYB"}
    tile_stats = [
        {
            "tile_id": t,
            "fire_pixels": 0 if t in zero_fire else 4,
            "fire_patches": 0 if t in zero_fire else 1,
            "total_patches": 1,
            "valid_patches": 1,
            "jointly_valid_patches": 1,
            "valid_pixels": 16 * 16,
        }
        for t in tiles
    ]
    manifest = build_fusioka_split_manifest(tile_stats, cfg_m1)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    patch_rows = []
    idx_rows = []
    rad_by_pid = {}
    ann_by_pid = {}
    for t in tiles:
        arr = np.full((16, 16, 6), 1000, dtype=np.uint16)
        arr[2:4, 2:4, 5] = 3500
        arr[2:4, 2:4, 3] = 2500
        ann = np.zeros((16, 16), dtype=np.uint8)
        if t not in zero_fire:
            arr[8:10, 8:10, 5] = 18000
            arr[8:10, 8:10, 4] = 8000
            ann[8:10, 8:10] = 1
        stem = f"{t}_20200801T000000_20m_stack_p00001"
        tifffile.imwrite(imgs_dir / f"{stem}.tif", arr)
        tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p00001.tif", ann)
        rad = process_fusioka_l1c(extract_core_bands(arr))
        rad_by_pid[stem] = rad
        ann_by_pid[stem] = ann
        r12, r8a = rad.reflectance[:, :, 0], rad.reflectance[:, :, 2]
        hard_px = int((rad.valid_mask & (ann == 0) & (r12 >= 0.25) & ((r12 / (r8a + 1e-8)) < 2.0)).sum())
        fire_px = int(ann.sum())
        img_rel = f"data/raw/fusioka_s2/gdal_croped_full/imgs_256_with_nodata/{stem}.tif"
        ann_rel = f"data/raw/fusioka_s2/gdal_croped_full/annotations/{t}_20200801T000000_20m_stack_maskf_p00001.tif"
        patch_rows.append(
            {
                "patch_id": stem,
                "dataset": "fusioka_s2",
                "tile_id": t,
                "cluster_id": manifest["tile_to_cluster"][t],
                "outer_fold": manifest["tile_to_fold"][t],
                "fire_pixels": fire_px,
                "valid_pixels": 16 * 16,
                "sat_pixels": 0,
                "has_nan": 0,
                "has_inf": 0,
            }
        )
        idx_rows.append(
            {
                "patch_id": stem,
                "tile_id": t,
                "cluster_id": manifest["tile_to_cluster"][t],
                "outer_fold": manifest["tile_to_fold"][t],
                "valid_pixels": 16 * 16,
                "fire_pixels": fire_px,
                "sat_pixels": 0,
                "hard_clutter_pixels": hard_px,
                "ordinary_bg_pixels": 16 * 16 - fire_px - hard_px,
                "img_rel_path": img_rel,
                "ann_rel_path": ann_rel,
            }
        )

    feat_dir = tmp_path / "data" / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(idx_rows).to_csv(feat_dir / "fusioka_patch_index.csv", index=False)

    db_path = tmp_path / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)
    try:
        replace_patches(conn, patch_rows)
    finally:
        conn.close()

    def _patch(c: dict) -> dict:
        out = json.loads(json.dumps(c))
        out["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
        out["paths"]["registry_db"] = str(db_path)
        out["paths"]["features_dir"] = str(tmp_path / "data" / "features")
        out["paths"]["outputs_dir"] = str(tmp_path / "outputs")
        out["paths"]["checkpoints_dir"] = str(tmp_path / "outputs" / "checkpoints")
        out["paths"]["predictions_dir"] = str(tmp_path / "outputs" / "predictions")
        out["paths"]["tables_dir"] = str(tables_dir)
        out["paths"]["figures_dir"] = str(tmp_path / "outputs" / "figures")
        out["paths"]["logs_dir"] = str(tmp_path / "outputs" / "logs")
        out["datasets"]["fusioka_s2"]["expected_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(
            r["fire_pixels"] for r in patch_rows
        )
        out["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 2
        out["cv_for_trees_and_threshold"]["grid_steps"] = 19
        for lb in ("lightgbm", "xgboost"):
            out["models"][lb]["n_estimators"] = 8
            out["models"][lb]["early_stopping_rounds"] = 3
            out["models"][lb]["min_child_samples" if lb == "lightgbm" else "min_child_weight"] = 2
        return out

    cfg_m1_tmp = _patch(cfg_m1)
    cfg_m4_tmp = _patch(cfg_m4)

    # Empty stages / gbdt_libs must be rejected cleanly
    with pytest.raises(ValueError, match="stages must be non-empty"):
        run_phase3_tabular_pipeline(
            folds=[0],
            stages=(),
            gbdt_libs=("lightgbm",),
            cfg_m1=cfg_m1_tmp,
            cfg_m4=cfg_m4_tmp,
            repo_root=tmp_path,
            use_cuda_median=False,
        )
    with pytest.raises(ValueError, match="gbdt_libs must be non-empty"):
        run_phase3_tabular_pipeline(
            folds=[0],
            stages=("M1",),
            gbdt_libs=(),
            cfg_m1=cfg_m1_tmp,
            cfg_m4=cfg_m4_tmp,
            repo_root=tmp_path,
            use_cuda_median=False,
        )

    # Build fold 0 M2 OOF + handoff + M1/M4 Parquets
    tr_recs = [r for r in idx_rows if int(r["outer_fold"]) != 0]
    te_recs = [r for r in idx_rows if int(r["outer_fold"]) == 0]
    plan0 = plan_d03_patch_samples(tr_recs, seed=42, outer_fold=0, background_ratio_per_pos=20)
    in_map = manifest["inner_4fold_splits"]["0"]

    oof_rows = []
    for r in tr_recs:
        pid = r["patch_id"]
        rad = rad_by_pid[pid]
        ann = ann_by_pid[pid]
        r12, r8a = rad.reflectance[:, :, 0], rad.reflectance[:, :, 2]
        hard_m = rad.valid_mask & (ann == 0) & (r12 >= 0.25) & ((r12 / (r8a + 1e-8)) < 2.0)
        ord_m = rad.valid_mask & (ann == 0) & (~hard_m)
        inf_k = in_map[r["cluster_id"]]
        if (ann > 0).any():
            rr, cc = np.nonzero(ann > 0)
            for ri, ci in zip(rr.tolist(), cc.tolist()):
                oof_rows.append((pid, r["tile_id"], r["cluster_id"], 0, inf_k, f"m2_i{inf_k}", ri, ci, 1, "fire_pos", 0.9, 2.2, 0.3, 0.6, 0.9))
        if pid in plan0["hard_offsets_by_patch"]:
            hr, hc = np.nonzero(hard_m)
            off = plan0["hard_offsets_by_patch"][pid]
            for ri, ci in zip(hr[off].tolist(), hc[off].tolist()):
                oof_rows.append((pid, r["tile_id"], r["cluster_id"], 0, inf_k, f"m2_i{inf_k}", ri, ci, 0, "hard_swir_clutter", 0.1, -2.2, 0.3, 0.1, 0.2))
        if pid in plan0["ord_offsets_by_patch"]:
            or_r, or_c = np.nonzero(ord_m)
            off = plan0["ord_offsets_by_patch"][pid]
            for ri, ci in zip(or_r[off].tolist(), or_c[off].tolist()):
                oof_rows.append((pid, r["tile_id"], r["cluster_id"], 0, inf_k, f"m2_i{inf_k}", ri, ci, 0, "ordinary_background", 0.01, -4.6, 0.05, 0.01, 0.02))

    preds_dir = tmp_path / "outputs" / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    oof_cols = [
        "patch_id", "tile_id", "cluster_id", "outer_fold", "inner_fold", "source_model_id",
        "row", "col", "label", "stratum", "p_dl", "dl_logit", "h_dl_entropy", "p_dl_3x3_mean", "p_dl_9x9_max",
    ]
    pd.DataFrame(oof_rows, columns=oof_cols).to_parquet(
        preds_dir / "m2_oof_dl_spatial_fold0.parquet", index=False
    )

    handoff_dir = tmp_path / "data" / "features" / "m2_handoff"
    save_handoff_logit_archive(
        handoff_dir / "outer_test_fold0_zdl_f16.parquet",
        handoff_dir / "outer_test_fold0_zdl_index.json",
        [r["patch_id"] for r in te_recs],
        [np.where(ann_by_pid[r["patch_id"]] > 0, 2.2, -3.5).astype(np.float32) for r in te_recs],
    )
    build_fold_feature_parquets(
        folds=[0], cfg_m4=cfg_m4_tmp, cfg_m1=cfg_m1_tmp, repo_root=tmp_path, num_workers=1, rebuild=True
    )

    # Full Fold 0 run across M1+M4 and lightgbm+xgboost
    run_phase3_tabular_pipeline(
        folds=[0],
        stages=("M1", "M4"),
        gbdt_libs=("lightgbm", "xgboost"),
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        eval_batch_size=8,
        use_cuda_median=False,
        xgb_fit_device="cpu",
        run_tag="full_init",
        resume=False,
    )

    # Remove ONLY m1_lightgbm checkpoint so Fold 0 must re-run ("M1", "lightgbm") when resuming subset
    ckpt_m1_lgb = tmp_path / "outputs" / "checkpoints" / "phase3_gbdt" / "m1_lightgbm_fold0_full_init.txt"
    ckpt_m1_lgb.unlink()
    run_phase3_tabular_pipeline(
        folds=[0],
        stages=("M1",),
        gbdt_libs=("lightgbm",),
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        eval_batch_size=8,
        use_cuda_median=False,
        xgb_fit_device="cpu",
        run_tag="partial_fix",
        resume=True,
    )

    m1_df = pd.read_csv(tables_dir / "m1_fold_metrics.csv")
    m4_df = pd.read_csv(tables_dir / "m4_fold_metrics.csv")
    tile_df = pd.read_csv(tables_dir / "phase3_tile_metrics.csv")
    oof_p = pd.read_parquet(preds_dir / "stage2_oof_probs_fold0.parquet")
    f0_prov = json.loads((tables_dir / "phase3_fold0_provenance.json").read_text(encoding="utf-8"))

    assert set(m1_df["model_name"]) == {"pure_physics_20m_lightgbm", "pure_physics_20m_xgboost"}
    assert set(m4_df["model_name"]) == {"hybrid_unet_20m_lightgbm", "hybrid_unet_20m_xgboost"}
    assert "partial_fix" in str(m1_df.loc[m1_df["gbdt_lib"] == "lightgbm", "run_id"].iloc[0])
    assert "full_init" in str(m1_df.loc[m1_df["gbdt_lib"] == "xgboost", "run_id"].iloc[0])
    assert all("full_init" in rid for rid in m4_df["run_id"].astype(str))
    assert len(tile_df[["model_stage", "model_name"]].drop_duplicates()) == 4
    assert {"p_m1_lightgbm", "p_m1_xgboost", "p_m4_lightgbm", "p_m4_xgboost"}.issubset(oof_p.columns)
    assert set(f0_prov["models"].keys()) == {"M1_lightgbm", "M1_xgboost", "M4_lightgbm", "M4_xgboost"}

    # Duplicate CSV row must prevent resume skip (even if len == len across another filter)
    dup_df = pd.concat([m1_df, m1_df.iloc[[0]]], ignore_index=True)
    dup_df.to_csv(tables_dir / "m1_fold_metrics.csv", index=False)
    run_phase3_tabular_pipeline(
        folds=[0],
        stages=("M1",),
        gbdt_libs=("lightgbm", "xgboost"),
        cfg_m1=cfg_m1_tmp,
        cfg_m4=cfg_m4_tmp,
        repo_root=tmp_path,
        eval_batch_size=8,
        use_cuda_median=False,
        xgb_fit_device="cpu",
        run_tag="dedup_rerun",
        resume=True,
    )
    m1_after = pd.read_csv(tables_dir / "m1_fold_metrics.csv")
    assert len(m1_after) == 2
    assert all("dedup_rerun" in rid for rid in m1_after["run_id"].astype(str))


def test_xgboost_cuda_fit_and_cpu_eval_emits_no_device_mismatch_warning(tmp_path: Path) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for XGBoost device-switch check")

    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(size=(n, 6)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.2).astype(np.uint8)
    inner_folds = np.arange(n, dtype=np.int8) % 4
    tile_ids = np.array([f"T{idx % 4}" for idx in range(n)], dtype=object)
    strata = np.where(y == 1, "fire_pos", "ordinary_background").astype(object)

    cfg = load_config("configs/m1_tabular.yaml")
    cfg = json.loads(json.dumps(cfg))
    cfg["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 2
    cfg["cv_for_trees_and_threshold"]["grid_steps"] = 19
    cfg["models"]["xgboost"]["n_estimators"] = 10
    cfg["models"]["xgboost"]["early_stopping_rounds"] = 3
    cfg["models"]["xgboost"]["min_child_weight"] = 2

    ckpt = tmp_path / "xgb_cuda_test.ubj"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _tune_and_refit_single_fold_model(
            stage="M1",
            gbdt_lib="xgboost",
            outer_fold=0,
            X_train=x,
            y_train=y,
            inner_folds=inner_folds,
            tile_ids=tile_ids,
            strata=strata,
            w_hard=1.0,
            w_ord=1.0,
            cfg=cfg,
            ckpt_path=ckpt,
            seed=42,
            xgb_fit_device="cuda",
        )
        probs = res["model"].predict_proba(x[:32])[:, 1]
        probs_inplace = res["model"].get_booster().inplace_predict(x[:32])
    assert np.isfinite(probs).all() and np.isfinite(probs_inplace).all()
    xgb_device_warnings = [
        str(w.message)
        for w in caught
        if "mismatched devices" in str(w.message) or "Falling back to prediction using DMatrix" in str(w.message)
    ]
    assert xgb_device_warnings == []


def test_phase3_comparison_rejects_mixed_config_hashes_and_labels_policy(tmp_path: Path) -> None:
    """Verify reporting rejects mixed config hashes within a model and records hash + threshold policy."""
    tables_dir = tmp_path / "outputs" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/base.yaml")
    cfg["paths"]["tables_dir"] = str(tables_dir)
    manifest_id = str(cfg["splits"]["split_manifest_id"])

    def _make_rows(stage: str, model_name: str, cfg_hash: str | None) -> list[dict[str, Any]]:
        rows = []
        for f in range(5):
            r: dict[str, Any] = {
                "run_id": f"{stage.lower()}_{model_name}_f{f}",
                "model_stage": stage,
                "model_name": model_name,
                "outer_fold": f,
                "split_manifest_id": manifest_id,
                "metric_contract_version": METRIC_CONTRACT_VERSION,
                "threshold": np.nan if stage == "B_RULES" else 0.9,
                "threshold_selection_method": "deterministic_rule" if stage == "B_RULES" else "inner_cluster_4fold_oof_ht_scene_macro_f1",
                "tuning_split": None if stage == "B_RULES" else "outer_train",
                "micro_tp": 10,
                "micro_fp": 2,
                "micro_fn": 1,
                "micro_tn": 1000,
                "valid_pixels": 1013,
                "gt_fire_pixels": 11,
                "micro_precision": 10 / 12,
                "micro_recall": 10 / 11,
                "micro_f1": 20 / 23,
                "micro_iou": 10 / 13,
                "scene_macro_f1": 0.85,
                "scene_macro_iou": 0.75,
                "pr_auc": np.nan if stage == "B_RULES" else 0.9,
                "iou_tiny_1_2px": 0.5,
                "recall_tiny_1_2px": 0.5,
                "tp_tiny_1_2px": 2,
                "fp_tiny_1_2px": 1,
                "fn_tiny_1_2px": 1,
                "iou_small_3_10px": 0.8,
                "recall_small_3_10px": 0.8,
                "tp_small_3_10px": 4,
                "fp_small_3_10px": 1,
                "fn_small_3_10px": 0,
                "iou_large_gt_10px": 1.0,
                "recall_large_gt_10px": 1.0,
                "tp_large_gt_10px": 4,
                "fp_large_gt_10px": 0,
                "fn_large_gt_10px": 0,
                "zero_fire_tile_fp_pixels": 0,
                "zero_fire_tile_valid_pixels": 100,
                "zero_fire_tile_fp_rate": 0.0,
            }
            if cfg_hash is not None:
                r["config_hash"] = cfg_hash
            rows.append(r)
        return rows

    b_rows = [row for n in ("Kato", "Liu", "Murphy", "Voting", "Intersection") for row in _make_rows("B_RULES", n, None)]
    m2_rows = _make_rows("M2", "resnet18_unet_3band", None)
    m1_rows = _make_rows("M1", "pure_physics_20m_lightgbm", "hash_m1_a") + _make_rows("M1", "pure_physics_20m_xgboost", "hash_m1_a")
    m4_rows = _make_rows("M4", "hybrid_unet_20m_lightgbm", "hash_m4_a") + _make_rows("M4", "hybrid_unet_20m_xgboost", "hash_m4_a")

    pd.DataFrame(b_rows).to_csv(tables_dir / "b_rules_fold_metrics.csv", index=False)
    pd.DataFrame(m2_rows).to_csv(tables_dir / "m2_fold_metrics.csv", index=False)
    pd.DataFrame(m1_rows).to_csv(tables_dir / "m1_fold_metrics.csv", index=False)
    pd.DataFrame(m4_rows).to_csv(tables_dir / "m4_fold_metrics.csv", index=False)
    (tables_dir / "m2_oof_provenance.json").write_text(json.dumps({"config_hash": "hash_m2"}), encoding="utf-8")

    res = build_phase3_comparison_tables(cfg=cfg, repo_root=tmp_path)
    sum_df = pd.read_csv(res["summary_comparison_csv"])
    assert {"config_hash", "threshold_policy"}.issubset(sum_df.columns)
    assert set(sum_df.loc[sum_df["model_stage"] == "M1", "config_hash"]) == {"hash_m1_a"}
    assert set(sum_df.loc[sum_df["model_stage"] == "M2", "config_hash"]) == {"hash_m2"}

    # Mixing hashes within M1 fold rows must raise ValueError
    m1_mixed = pd.DataFrame(m1_rows)
    m1_mixed.loc[0, "config_hash"] = "hash_m1_stale"
    m1_mixed.to_csv(tables_dir / "m1_fold_metrics.csv", index=False)
    with pytest.raises(ValueError, match="mixes multiple config_hashes"):
        build_phase3_comparison_tables(cfg=cfg, repo_root=tmp_path)


def test_phase_c_weights_bagging_calibration_and_diagnostics() -> None:
    from src.models.tabular_gbdt import (
        apply_posthoc_calibrator,
        build_ht_sample_weights,
        compute_gbdt_oof_diagnostics,
        extract_effective_gbdt_params,
    )

    rng = np.random.default_rng(7)
    n = 400
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=n) > 1.2).astype(np.int32)
    y[:20] = 1
    y[20:] = 0
    strata = np.array(
        ["fire_pos"] * 20 + ["hard_swir_clutter"] * 190 + ["ordinary_background"] * 190,
        dtype=object,
    )
    inner_folds = np.array([i % 4 for i in range(n)], dtype=np.int32)
    tile_ids = np.array([f"T{i % 4}" if (i % 4 != 3 or i >= 20) else "T0" for i in range(n)], dtype=object)

    w_raw = build_ht_sample_weights(y, strata, w_hard=100.0, w_ord=300.0, mode="ht_raw")
    w_mean1 = build_ht_sample_weights(y, strata, w_hard=100.0, w_ord=300.0, mode="ht_mean1")
    assert w_raw is not None and w_mean1 is not None
    assert w_raw[0] == 1.0 and w_raw[20] == 100.0 and w_raw[399] == 300.0
    assert float(np.mean(w_mean1)) == pytest.approx(1.0, abs=1e-9)
    assert float(w_mean1[20] / w_mean1[0]) == pytest.approx(100.0, rel=1e-9)
    assert float(w_mean1[399] / w_mean1[20]) == pytest.approx(3.0, rel=1e-9)

    cfg = load_config("configs/m1_tabular.yaml")
    cfg["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 5
    cfg["cv_for_trees_and_threshold"]["grid_steps"] = 21
    cfg["models"]["lightgbm"]["n_estimators"] = 12
    cfg["models"]["lightgbm"]["early_stopping_rounds"] = 3
    cfg["models"]["lightgbm"]["min_child_samples"] = 5
    cfg["models"]["lightgbm"]["n_jobs"] = 2
    cfg["models"]["xgboost"]["n_estimators"] = 12
    cfg["models"]["xgboost"]["early_stopping_rounds"] = 3
    cfg["models"]["xgboost"]["min_child_weight"] = 0.01
    cfg["models"]["xgboost"]["n_jobs"] = 2

    res_f0 = _tune_and_refit_single_fold_model(
        stage="M1",
        gbdt_lib="lightgbm",
        outer_fold=0,
        X_train=X,
        y_train=y,
        inner_folds=inner_folds,
        tile_ids=tile_ids,
        strata=strata,
        w_hard=100.0,
        w_ord=300.0,
        cfg=cfg,
        ckpt_path=None,
        seed=42,
        save_checkpoint=False,
    )
    res_f1 = _tune_and_refit_single_fold_model(
        stage="M1",
        gbdt_lib="lightgbm",
        outer_fold=0,
        X_train=X,
        y_train=y,
        inner_folds=inner_folds,
        tile_ids=tile_ids,
        strata=strata,
        w_hard=100.0,
        w_ord=300.0,
        cfg=cfg,
        ckpt_path=None,
        seed=42,
        model_params_override={"subsample_freq": 1},
        val_sample_weight_mode="ht_mean1",
        val_selection_metric="logloss",
        posthoc_calibration="platt_ht",
        save_checkpoint=False,
    )
    assert res_f0["effective_params"]["booster_params"]["bagging_freq"] == "0"
    assert res_f1["effective_params"]["booster_params"]["bagging_freq"] == "1"
    assert res_f1["calibrator"] is not None
    assert np.isfinite(res_f1["p_oof"]).all()
    assert res_f1["oof_diagnostics"]["ht_mean_pred"] < res_f0["oof_diagnostics"]["ht_mean_pred"]
    assert len(res_f1["oof_diagnostics"]["reliability_bins"]) >= 1

    # Verify XGBoost weighted validation + isotonic calibration path cleanly
    res_xgb = _tune_and_refit_single_fold_model(
        stage="M1",
        gbdt_lib="xgboost",
        outer_fold=0,
        X_train=X,
        y_train=y,
        inner_folds=inner_folds,
        tile_ids=tile_ids,
        strata=strata,
        w_hard=100.0,
        w_ord=300.0,
        cfg=cfg,
        ckpt_path=None,
        seed=42,
        fit_sample_weight_mode="ht_mean1",
        val_sample_weight_mode="ht_mean1",
        val_selection_metric="logloss",
        posthoc_calibration="isotonic_ht",
        save_checkpoint=False,
    )
    cal_probs = apply_posthoc_calibrator(res_xgb["calibrator"], np.array([0.01, 0.5, 0.99]))
    assert cal_probs.shape == (3,) and np.isfinite(cal_probs).all()
    assert res_xgb["oof_diagnostics"]["ht_ap"] >= 0.0
    eff_xgb = extract_effective_gbdt_params(res_xgb["model"], "xgboost")
    assert "sklearn_params" in eff_xgb
    # Verify C3 bounded reg_lambda override propagates to both LightGBM and XGBoost internals
    res_lgb_reg = _tune_and_refit_single_fold_model(
        stage="M1",
        gbdt_lib="lightgbm",
        outer_fold=0,
        X_train=X,
        y_train=y,
        inner_folds=inner_folds,
        tile_ids=tile_ids,
        strata=strata,
        w_hard=100.0,
        w_ord=300.0,
        cfg=cfg,
        ckpt_path=None,
        seed=42,
        model_params_override={"reg_lambda": 10.0},
        save_checkpoint=False,
    )
    assert float(res_lgb_reg["effective_params"]["booster_params"]["lambda_l2"]) == pytest.approx(10.0)
    assert float(eff_xgb["sklearn_params"]["reg_lambda"]) == pytest.approx(1.0)
    diag_check = compute_gbdt_oof_diagnostics(
        y, res_xgb["p_oof"], strata, tile_ids, w_hard=100.0, w_ord=300.0, tau_star=res_xgb["tau_star"]
    )
    assert "fire_pos" in diag_check["strata"] and "hard_swir_clutter" in diag_check["strata"]


def test_run_phase_c_gbdt_experiment_inner_selection_before_outer(tmp_path: Path) -> None:
    from src.data.registry import connect_registry
    from src.eval.phase_c_experiments import run_phase_c_gbdt_experiment

    cfg_m1 = load_config("configs/m1_tabular.yaml")
    cfg_m4 = load_config("configs/m4_hybrid.yaml")
    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T43TGH", "T21WXU", "T30PYB"}
    tile_stats = [
        {
            "tile_id": t,
            "fire_pixels": 0 if t in zero_fire else 6,
            "fire_patches": 0 if t in zero_fire else 1,
            "total_patches": 2,
            "valid_patches": 2,
            "jointly_valid_patches": 2,
            "valid_pixels": 2 * 32 * 32,
        }
        for t in tiles
    ]
    manifest = build_fusioka_split_manifest(tile_stats, cfg_m4)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    rng = np.random.default_rng(17)
    patch_rows = []
    for t in tiles:
        for p_num in (1, 2):
            arr = rng.integers(800, 1500, size=(32, 32, 6), dtype=np.uint16)
            ann = np.zeros((32, 32), dtype=np.uint8)
            if p_num == 1 and t not in zero_fire:
                arr[8:10, 8:11, 5] = 24000
                arr[8:10, 8:11, 4] = 11000
                ann[8:10, 8:11] = 1
            else:
                arr[18:22, 18:22, 5] = 3500
                arr[18:22, 18:22, 3] = 2400
            stem = f"{t}_20200801T000000_20m_stack_p0000{p_num}"
            tifffile.imwrite(imgs_dir / f"{stem}.tif", arr)
            tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p0000{p_num}.tif", ann)
            patch_rows.append(
                {
                    "patch_id": stem,
                    "dataset": "fusioka_s2",
                    "tile_id": t,
                    "cluster_id": manifest["tile_to_cluster"][t],
                    "outer_fold": manifest["tile_to_fold"][t],
                    "fire_pixels": int(ann.sum()),
                    "valid_pixels": 32 * 32,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            )

    db_path = tmp_path / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)
    replace_patches(conn, patch_rows)
    conn.close()

    def _patch(c: dict) -> dict:
        out = json.loads(json.dumps(c))
        out["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
        out["paths"]["registry_db"] = str(db_path)
        out["paths"]["features_dir"] = str(tmp_path / "data" / "features")
        out["paths"]["outputs_dir"] = str(tmp_path / "outputs")
        out["paths"]["checkpoints_dir"] = str(tmp_path / "outputs" / "checkpoints")
        out["paths"]["predictions_dir"] = str(tmp_path / "outputs" / "predictions")
        out["paths"]["tables_dir"] = str(tables_dir)
        out["paths"]["figures_dir"] = str(tmp_path / "outputs" / "figures")
        out["paths"]["logs_dir"] = str(tmp_path / "outputs" / "logs")
        out["datasets"]["fusioka_s2"]["expected_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(patch_rows)
        out["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(r["fire_pixels"] for r in patch_rows)
        out["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 4
        out["cv_for_trees_and_threshold"]["grid_steps"] = 21
        out["models"]["lightgbm"]["n_estimators"] = 10
        out["models"]["lightgbm"]["early_stopping_rounds"] = 3
        out["models"]["lightgbm"]["min_child_samples"] = 5
        out["models"]["lightgbm"]["n_jobs"] = 2
        return out

    cfg_m1_t = _patch(cfg_m1)
    cfg_m4_t = _patch(cfg_m4)

    # Create synthetic M1 parquet for fold 0 using real feature schema
    feat_dir = tmp_path / "data" / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                **r,
                "hard_clutter_pixels": 16,
                "ordinary_bg_pixels": 1024 - 16 - r["fire_pixels"],
                "img_rel_path": f"data/raw/fusioka_s2/gdal_croped_full/imgs_256_with_nodata/{r['patch_id']}.tif",
                "ann_rel_path": f"data/raw/fusioka_s2/gdal_croped_full/annotations/{r['tile_id']}_20200801T000000_20m_stack_maskf_{r['patch_id'].split('_')[-1]}.tif",
            }
            for r in patch_rows
        ]
    ).to_csv(feat_dir / "fusioka_patch_index.csv", index=False)

    f0_train = [r for r in patch_rows if r["outer_fold"] != 0]
    in_map0 = manifest["inner_4fold_splits"]["0"]
    rows_m1 = []
    for r in f0_train:
        in_f = int(in_map0[r["cluster_id"]])
        n_fp = max(r["fire_pixels"], 0)
        for px in range(n_fp):
            d = {"patch_id": r["patch_id"], "tile_id": r["tile_id"], "cluster_id": r["cluster_id"],
                 "outer_fold": 0, "inner_fold": in_f, "row": 8, "col": 8 + px, "label": 1, "stratum": "fire_pos"}
            for c in M1_FEATURE_NAMES:
                d[c] = float(rng.normal(2.0, 0.4))
            rows_m1.append(d)
        for st in ("hard_swir_clutter", "ordinary_background"):
            for k in range(8):
                d = {"patch_id": r["patch_id"], "tile_id": r["tile_id"], "cluster_id": r["cluster_id"],
                     "outer_fold": 0, "inner_fold": in_f, "row": 18, "col": 18 + k, "label": 0, "stratum": st}
                for c in M1_FEATURE_NAMES:
                    d[c] = float(rng.normal(-1.0 if st == "ordinary_background" else 0.2, 0.5))
                rows_m1.append(d)
    pd.DataFrame(rows_m1).to_parquet(feat_dir / "m1_train_fold0.parquet", index=False)

    cands = [
        {"candidate_id": "base_f0", "stages": ["M1"], "gbdt_libs": ["lightgbm"], "model_params_override": {"lightgbm": {}}},
        {"candidate_id": "bag_f1", "stages": ["M1"], "gbdt_libs": ["lightgbm"], "model_params_override": {"lightgbm": {"subsample_freq": 1}}},
    ]
    rep = run_phase_c_gbdt_experiment(
        experiment_id="TEST_C1",
        phase="C1",
        decision_ref="D-13",
        hypothesis="unit test",
        artifact_prefix="test_c1",
        candidates=cands,
        baseline_candidate_id="base_f0",
        repo_root=tmp_path,
        folds=[0],
        eval_outer_test=True,
        cfg_m1=cfg_m1_t,
        cfg_m4=cfg_m4_t,
        eval_batch_size=8,
        use_cuda_median=False,
    )
    assert rep["status"] == "completed"
    assert (tables_dir / "experiments/test_c1_inner_selection.json").is_file()
    sel = json.loads((tables_dir / "experiments/test_c1_inner_selection.json").read_text())
    assert sel["selected_by_inner_only"] is True
    assert sel["winners"]["M1__lightgbm"]["selected_candidate_id"] in {"base_f0", "bag_f1"}
    assert rep["effective_param_samples"]["base_f0__M1__lightgbm"]["booster_params"]["bagging_freq"] == "0"
    assert rep["effective_param_samples"]["bag_f1__M1__lightgbm"]["booster_params"]["bagging_freq"] == "1"

    # Production DB untouched, isolated DB audited cleanly
    with connect_registry(db_path) as c_prod:
        assert int(c_prod.execute("SELECT COUNT(*) FROM experiment_runs;").fetchone()[0]) == 0
    with connect_registry(tmp_path / "data/phase_bc_experiments_registry.db") as c_exp:
        aud = audit_registry(c_exp, repo_root=tmp_path, require_empty_normalization_stats=False)
        assert aud["running_experiment_runs"] == 0
        assert aud["experiment_run_status_counts"]["completed"] == 2
