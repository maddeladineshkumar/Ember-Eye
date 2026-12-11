"""Unit and end-to-end integration tests for Phase 6 (M5b) grouped TreeSHAP, LOGO ΔPR-AUC, and collinearity."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import tifffile
import xgboost as xgb

from src.data.radiometry import extract_core_bands, process_fusioka_l1c
from src.data.registry import audit_registry, connect_registry, init_registry, upsert_experiment_run, upsert_normalization_stat, upsert_patches
from src.data.splits import build_fusioka_split_manifest, export_split_artifacts
from src.eval.metrics import METRIC_CONTRACT_VERSION
from src.features.build_parquet import build_fold_feature_parquets, file_identity, sha256_file
from src.features.swir_physics import DL_SPATIAL_FEATURES, M1_FEATURE_NAMES, M4_FEATURE_NAMES, resolve_feature_schema
from src.models.m2_unet import plan_d03_patch_samples, save_handoff_logit_archive
from src.models.tabular_gbdt import run_phase3_tabular_pipeline
from src.uq_xai.grouped_shap import (
    _VectorReservoir,
    build_logo_ablation_specs,
    compute_collinearity_disclosure,
    compute_treeshap_log_odds,
    run_phase6_m5b,
    verify_phase6_provenance,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config


def test_logo_ablation_specs_and_m1_na_discipline() -> None:
    schema = resolve_feature_schema()
    specs = build_logo_ablation_specs(schema)
    assert len(specs) == 10  # 2 libs * (2 M1 groups + 3 M4 groups)

    m1_specs = [s for s in specs if s.stage == "M1"]
    m4_specs = [s for s in specs if s.stage == "M4"]
    assert len(m1_specs) == 4
    assert len(m4_specs) == 6
    assert {s.dropped_group for s in m1_specs} == {"swir_physics", "local_contrast_texture"}
    assert {s.dropped_group for s in m4_specs} == {"dl_spatial", "swir_physics", "local_contrast_texture"}

    for s in m1_specs:
        assert not any(f in DL_SPATIAL_FEATURES for f in s.retained_features)
    for s in m4_specs:
        if s.dropped_group == "dl_spatial":
            assert tuple(s.retained_features) == M1_FEATURE_NAMES
        elif s.dropped_group == "swir_physics":
            assert len(s.retained_features) == 10
        elif s.dropped_group == "local_contrast_texture":
            assert len(s.retained_features) == 13


def test_treeshap_log_odds_additivity_and_failure_gate(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 8)).astype(np.float32)
    y = ((1.8 * X[:, 0] - 1.1 * X[:, 2] + 0.3 * rng.normal(size=300)) > 0.4).astype(np.int32)

    lgb_clf = lgb.LGBMClassifier(n_estimators=50, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
    lgb_clf.fit(X[:200], y[:200])
    lgb_path = tmp_path / "m_lgb.txt"
    lgb_clf.booster_.save_model(str(lgb_path))
    reloaded_lgb = lgb.Booster(model_file=str(lgb_path))

    res_lgb = compute_treeshap_log_odds(reloaded_lgb, "lightgbm", X[200:], additivity_atol=1e-4)
    assert res_lgb["shap_values"].shape == (100, 8)
    assert res_lgb["max_abs_residual"] <= 1e-4

    xgb_clf = xgb.XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.05, tree_method="hist", random_state=42)
    xgb_clf.fit(X[:200], y[:200])
    xgb_path = tmp_path / "m_xgb.ubj"
    xgb_clf.save_model(str(xgb_path))
    reloaded_xgb = xgb.XGBClassifier()
    reloaded_xgb.load_model(str(xgb_path))

    res_xgb = compute_treeshap_log_odds(reloaded_xgb, "xgboost", X[200:], additivity_atol=1e-4)
    assert res_xgb["shap_values"].shape == (100, 8)
    assert res_xgb["max_abs_residual"] <= 1e-4

    # Hard assertion gate must fail if residual exceeds configured tolerance
    with pytest.raises(AssertionError, match="additivity violated"):
        compute_treeshap_log_odds(reloaded_xgb, "xgboost", X[200:], additivity_atol=1e-12)


def test_vector_reservoir_uniform_and_bounded() -> None:
    res = _VectorReservoir(capacity=25, seed=42)
    for b in range(10):
        mask = np.zeros(100, dtype=bool)
        mask[b : b + 30] = True
        res.add_masked_array_batch(mask, lambda idx, b=b: [{"b": b, "idx": int(i)} for i in idx])
    assert res.population_count == 300
    assert len(res.rows) == 25
    assert len({(r["b"], r["idx"]) for r in res.rows}) == 25


def _build_synthetic_phase6_repo(tmp_path: Path) -> Path:
    """Create a complete 5-fold synthetic repo with Phase 1-4 artifacts ready for M5b."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    for fname in ("base.yaml", "m1_tabular.yaml", "m2_unet.yaml", "m4_hybrid.yaml", "m5_uq_xai.yaml"):
        shutil.copy2(REPO_ROOT / "configs" / fname, root / "configs" / fname)

    cfg_base = load_config(root / "configs" / "base.yaml")
    cfg_m1 = load_config(root / "configs" / "m1_tabular.yaml", root / "configs" / "base.yaml")
    cfg_m2 = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    cfg_m4 = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")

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
            "total_patches": 1,
            "valid_patches": 1,
            "jointly_valid_patches": 1,
            "valid_pixels": 32 * 32,
        }
        for t in tiles
    ]
    manifest = build_fusioka_split_manifest(tile_stats, cfg_m4)
    tables_dir = root / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    # 1. Fusioka S2 raw imagery & annotations (32x32 6-band uint16)
    fusioka_dir = root / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    rng = np.random.default_rng(123)
    patch_rows: list[dict[str, Any]] = []
    idx_rows: list[dict[str, Any]] = []
    rad_by_pid: dict[str, Any] = {}
    ann_by_pid: dict[str, np.ndarray] = {}

    for t in tiles:
        arr = rng.integers(800, 1400, size=(32, 32, 6), dtype=np.uint16)
        arr[2:4, 2:4, 5] = 3800  # hard clutter
        arr[2:4, 2:4, 3] = 2600
        ann = np.zeros((32, 32), dtype=np.uint8)
        if t not in zero_fire:
            # Tiny 2px component + small 4px component (including one saturated core!)
            arr[8, 8:10, 5] = 22000
            arr[8, 8:10, 4] = 10000
            ann[8, 8:10] = 1
            arr[14:16, 14:16, 5] = 65535
            arr[14:16, 14:16, 4] = 65535
            ann[14:16, 14:16] = 1
        stem = f"{t}_20200801T000000_20m_stack_p00001"
        tifffile.imwrite(imgs_dir / f"{stem}.tif", arr)
        tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p00001.tif", ann)
        rad = process_fusioka_l1c(extract_core_bands(arr))
        rad_by_pid[stem] = rad
        ann_by_pid[stem] = ann
        r12, r8a = rad.reflectance[:, :, 0], rad.reflectance[:, :, 2]
        hard_px = int((rad.valid_mask & (ann == 0) & (r12 >= 0.25) & ((r12 / (r8a + 1e-8)) < 2.0)).sum())
        sat_px = int(rad.sat_swir.sum())
        fire_px = int(ann.sum())
        patch_rows.append(
            {
                "patch_id": stem,
                "dataset": "fusioka_s2",
                "tile_id": t,
                "cluster_id": manifest["tile_to_cluster"][t],
                "outer_fold": manifest["tile_to_fold"][t],
                "fire_pixels": fire_px,
                "valid_pixels": 32 * 32,
                "sat_pixels": sat_px,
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
                "valid_pixels": 32 * 32,
                "fire_pixels": fire_px,
                "sat_pixels": sat_px,
                "hard_clutter_pixels": hard_px,
                "ordinary_bg_pixels": 32 * 32 - fire_px - hard_px,
                "img_rel_path": f"data/raw/fusioka_s2/gdal_croped_full/imgs_256_with_nodata/{stem}.tif",
                "ann_rel_path": f"data/raw/fusioka_s2/gdal_croped_full/annotations/{t}_20200801T000000_20m_stack_maskf_p00001.tif",
            }
        )

    feat_dir = root / "data" / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(idx_rows).to_csv(feat_dir / "fusioka_patch_index.csv", index=False)

    # 2. Seamlines raw (2 patches, 16x16x3 uint16, bright clutter triggering FPs)
    sl_img_dir = root / "data" / "raw" / "fusioka_seamlines" / "gdal_patches_441"
    sl_alg_root = root / "data" / "raw" / "fusioka_seamlines" / "gdal_algorithms_441"
    sl_img_dir.mkdir(parents=True)
    for sub in ("KatoNakamura", "Liu", "Murphy"):
        (sl_alg_root / sub).mkdir(parents=True)
    sl_pids = ["T01AAA_20200801_b12b11b8a_p00001", "T01BBB_20200802_b12b11b8a_p00002"]
    sl_arrays: dict[str, np.ndarray] = {}
    for idx_p, pid in enumerate(sl_pids):
        arr = np.full((16, 16, 3), 1000, dtype=np.uint16)
        if idx_p == 0:
            arr[8:11, 8:11, 0] = 24000  # looks like fire to physics/DL -> Seamlines FP
            arr[8:11, 8:11, 1] = 10000
        tifffile.imwrite(sl_img_dir / f"{pid}.tif", arr)
        sl_arrays[pid] = arr
        stem = pid.replace("_b12b11b8a_", "_mask_")
        for sub in ("KatoNakamura", "Liu", "Murphy"):
            tifffile.imwrite(sl_alg_root / sub / f"{stem}.tif", np.zeros((16, 16), dtype=np.uint8))
        patch_rows.append(
            {
                "patch_id": pid,
                "dataset": "fusioka_seamlines",
                "tile_id": pid[:6],
                "cluster_id": None,
                "outer_fold": None,
                "fire_pixels": 0,
                "valid_pixels": 16 * 16,
                "sat_pixels": 0,
                "has_nan": 0,
                "has_inf": 0,
            }
        )

    # 3. CalFire raw (4 test chips across 4 fires, 2 with analyst hand_masks)
    cf_root = root / "data" / "raw" / "calfire_s2_25fires"
    for d in ("images", "masks", "analyst_review/hand_masks"):
        (cf_root / d).mkdir(parents=True)
    pd.DataFrame(
        [
            {"fire": "CALDWELL", "split": "test", "chips": 1, "fire_chips": 1, "fire_px": 4},
            {"fire": "Hopkins", "split": "test", "chips": 1, "fire_chips": 0, "fire_px": 0},
            {"fire": "Slater", "split": "test", "chips": 1, "fire_chips": 0, "fire_px": 0},
            {"fire": "Windy", "split": "test", "chips": 1, "fire_chips": 0, "fire_px": 0},
        ]
    ).to_csv(cf_root / "partitions.csv", index=False)

    cf_specs = [
        ("caldwell_2020-07-23_r0c0.png", "CALDWELL", True, True),
        ("hopkins_2021-09-12_r0c0.png", "Hopkins", False, True),
        ("slater_2020-09-19_r0c0.png", "Slater", False, False),
        ("windy_2021-09-20_r0c0.png", "Windy", False, False),
    ]
    cf_sum_rows = []
    cf_arrays: dict[str, np.ndarray] = {}
    for fn, fire, is_pos, has_hand in cf_specs:
        img = np.full((16, 16, 3), 30, dtype=np.uint8)
        msk = np.zeros((16, 16), dtype=np.uint8)
        hm = np.zeros((16, 16), dtype=np.uint8)
        if is_pos:
            img[6:8, 6:8, 0] = 255
            img[6:8, 6:8, 1] = 255
            img[6:8, 6:8, 2] = 50
            msk[6:8, 6:8] = 1
            hm[6:8, 6:8] = 1
        elif has_hand:
            # Negative analyst chip with bright false-alarm spot
            img[4:6, 4:6, 0] = 240
            img[4:6, 4:6, 1] = 110
            img[4:6, 4:6, 2] = 40
        Image.fromarray(img).save(cf_root / "images" / fn)
        Image.fromarray(msk).save(cf_root / "masks" / fn)
        if has_hand:
            Image.fromarray(hm).save(cf_root / "analyst_review" / "hand_masks" / fn)
        pid = Path(fn).stem
        cf_arrays[pid] = img
        cf_sum_rows.append({"file_name": fn, "fire": fire, "date": "2020-08-01", "day_of_burn": 1, "fire_px": int((msk == 1).sum()), "nodata_pct": 0.0})
        patch_rows.append(
            {
                "patch_id": pid,
                "dataset": "calfire",
                "tile_id": fire,
                "cluster_id": None,
                "outer_fold": None,
                "fire_pixels": int((msk == 1).sum()),
                "valid_pixels": 16 * 16,
                "sat_pixels": int(((img[:, :, 0] == 255) | (img[:, :, 1] == 255)).sum()),
                "has_nan": 0,
                "has_inf": 0,
            }
        )
    pd.DataFrame(cf_sum_rows).to_csv(cf_root / "summary.csv", index=False)

    # 4. SQLite DB + normalization_stats + M2 provenance + handoffs + M2 OOF
    db_path = root / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)
    replace_patches_fn = upsert_patches
    replace_patches_fn(conn, patch_rows)

    norm_rows = []
    for f in range(5):
        for band, m_v, s_v in (("B12", 0.12, 0.05), ("B11", 0.11, 0.04), ("B8A", 0.10, 0.03)):
            upsert_normalization_stat(
                conn,
                {"fold_id": f, "stat_profile": "fusioka_3band", "band_name": band, "mean": m_v, "std": s_v, "min_val": 0.0, "max_val": 6.5, "computed_from_split": "outer_train"},
            )
            norm_rows.append({"fold_id": f, "stat_profile": "fusioka_3band", "band_name": band, "mean": m_v, "std": s_v, "min_val": 0.0, "max_val": 6.5, "computed_from_split": "outer_train"})
    pd.DataFrame(norm_rows).to_csv(tables_dir / "fusioka_3band_normalization_stats.csv", index=False)

    # Keep configs consistent with synthetic counts before Phase 3
    for cfg_name in ("base.yaml", "m1_tabular.yaml", "m2_unet.yaml", "m4_hybrid.yaml", "m5_uq_xai.yaml"):
        p_cfg = root / "configs" / cfg_name
        import yaml
        d_cfg = yaml.safe_load(p_cfg.read_text(encoding="utf-8"))
        if cfg_name == "base.yaml":
            d_cfg["datasets"]["fusioka_s2"]["expected_patches"] = len(tiles)
            d_cfg["datasets"]["fusioka_s2"]["expected_valid_patches"] = len(tiles)
            d_cfg["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(tiles)
            d_cfg["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(int(ann_by_pid[r["patch_id"]].sum()) for r in idx_rows)
            d_cfg["datasets"]["fusioka_seamlines"]["expected_patches"] = 2
            d_cfg["datasets"]["calfire_s2_25fires"]["expected_fires"] = 4
            d_cfg["datasets"]["calfire_s2_25fires"]["expected_chips"] = 4
            d_cfg["datasets"]["calfire_s2_25fires"]["human_reviewed_test_chips"] = 2
        elif cfg_name in ("m1_tabular.yaml", "m4_hybrid.yaml"):
            d_cfg["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 3
            d_cfg["cv_for_trees_and_threshold"]["grid_steps"] = 19
            for lb in ("lightgbm", "xgboost"):
                d_cfg["models"][lb]["n_estimators"] = 8
                d_cfg["models"][lb]["early_stopping_rounds"] = 2
                d_cfg["models"][lb]["min_child_samples" if lb == "lightgbm" else "min_child_weight"] = 2
        p_cfg.write_text(yaml.safe_dump(d_cfg, sort_keys=False), encoding="utf-8")

    cfg_m1_s = load_config(root / "configs" / "m1_tabular.yaml", root / "configs" / "base.yaml")
    cfg_m2_s = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    cfg_m4_s = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")
    m2_hash = compute_config_hash(cfg_m2_s)

    preds_dir = root / "outputs" / "predictions"
    handoff_dir = feat_dir / "m2_handoff"
    preds_dir.mkdir(parents=True, exist_ok=True)
    handoff_dir.mkdir(parents=True, exist_ok=True)

    m2_fold_rows = []
    m2_prov_folds: dict[str, Any] = {}
    for f in range(5):
        tr_recs = [r for r in idx_rows if int(r["outer_fold"]) != f]
        te_recs = [r for r in idx_rows if int(r["outer_fold"]) == f]
        plan = plan_d03_patch_samples(tr_recs, seed=42, outer_fold=f, background_ratio_per_pos=20)
        in_map = manifest["inner_4fold_splits"][str(f)]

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
                    oof_rows.append((pid, r["tile_id"], r["cluster_id"], f, inf_k, f"m2_i{inf_k}", ri, ci, 1, "fire_pos", 0.92, 2.4, 0.25, 0.70, 0.92))
            if pid in plan["hard_offsets_by_patch"]:
                hr, hc = np.nonzero(hard_m)
                for ri, ci in zip(hr[plan["hard_offsets_by_patch"][pid]].tolist(), hc[plan["hard_offsets_by_patch"][pid]].tolist()):
                    oof_rows.append((pid, r["tile_id"], r["cluster_id"], f, inf_k, f"m2_i{inf_k}", ri, ci, 0, "hard_swir_clutter", 0.15, -1.7, 0.4, 0.15, 0.25))
            if pid in plan["ord_offsets_by_patch"]:
                orr, orc = np.nonzero(ord_m)
                for ri, ci in zip(orr[plan["ord_offsets_by_patch"][pid]].tolist(), orc[plan["ord_offsets_by_patch"][pid]].tolist()):
                    oof_rows.append((pid, r["tile_id"], r["cluster_id"], f, inf_k, f"m2_i{inf_k}", ri, ci, 0, "ordinary_background", 0.02, -3.9, 0.08, 0.02, 0.04))

        oof_cols = ["patch_id", "tile_id", "cluster_id", "outer_fold", "inner_fold", "source_model_id", "row", "col", "label", "stratum", "p_dl", "dl_logit", "h_dl_entropy", "p_dl_3x3_mean", "p_dl_9x9_max"]
        pd.DataFrame(oof_rows, columns=oof_cols).to_parquet(preds_dir / f"m2_oof_dl_spatial_fold{f}.parquet", index=False)

        ot_pq = handoff_dir / f"outer_test_fold{f}_zdl_f16.parquet"
        ot_idx = handoff_dir / f"outer_test_fold{f}_zdl_index.json"
        save_handoff_logit_archive(
            ot_pq, ot_idx, [r["patch_id"] for r in te_recs],
            [np.where(ann_by_pid[r["patch_id"]] > 0, 2.4, -3.6).astype(np.float32) for r in te_recs],
        )
        sl_pq = handoff_dir / f"seamlines_fold{f}_zdl_f16.parquet"
        sl_idx = handoff_dir / f"seamlines_fold{f}_zdl_index.json"
        sl_bytes = save_handoff_logit_archive(
            sl_pq, sl_idx, sl_pids,
            [np.where(sl_arrays[pid][:, :, 0] > 10000, 2.2, -3.5).astype(np.float32) for pid in sl_pids],
        )
        cf_pq = handoff_dir / f"calfire_test_fold{f}_zdl_f16.parquet"
        cf_idx = handoff_dir / f"calfire_test_fold{f}_zdl_index.json"
        cf_pids = [Path(fn).stem for fn, _, _, _ in cf_specs]
        cf_bytes = save_handoff_logit_archive(
            cf_pq, cf_idx, cf_pids,
            [np.where(cf_arrays[pid][:, :, 0] > 200, 2.3, -3.5).astype(np.float32) for pid in cf_pids],
        )

        m2_rid = f"m2_resnet18_unet_3band_fold{f}_{m2_hash[:8]}"
        m2_csv = tables_dir / "m2_fold_metrics.csv"
        m2_fold_rows.append(
            {
                "run_id": m2_rid,
                "model_stage": "M2",
                "model_name": "resnet18_unet_3band",
                "outer_fold": f,
                "split_manifest_id": cfg_m2_s["splits"]["split_manifest_id"],
                "metric_contract_version": METRIC_CONTRACT_VERSION,
                "threshold": 0.50,
                "micro_f1": 0.90,
                "scene_macro_f1": 0.90,
                "pr_auc": 0.95,
            }
        )
        upsert_experiment_run(
            conn,
            {
                "run_id": m2_rid,
                "model_stage": "M2",
                "model_name": "resnet18_unet_3band",
                "outer_fold": f,
                "status": "completed",
                "config_hash": m2_hash,
                "seed": 42,
                "hardware_profile": "cpu_tabular_uq",
                "split_manifest_id": cfg_m2_s["splits"]["split_manifest_id"],
                "metric_contract_version": METRIC_CONTRACT_VERSION,
                "threshold": 0.50,
                "threshold_selection_method": "inner_cluster_4fold_oof_scene_macro_f1",
                "tuning_split": "outer_train",
                "micro_f1": 0.90,
                "scene_macro_f1": 0.90,
                "pr_auc": 0.95,
                "artifact_path": "outputs/tables/m2_fold_metrics.csv",
            },
        )
        m2_prov_folds[str(f)] = {
            "normalization_computed_from_split": "outer_train",
            "stat_profile": "fusioka_3band",
            "oof_export": {"tau_star": 0.50},
            "handoff_export": {
                "outer_test_parquet": str(ot_pq.relative_to(root)),
                "outer_test_index": str(ot_idx.relative_to(root)),
                "seamlines_parquet": str(sl_pq.relative_to(root)),
                "seamlines_index": str(sl_idx.relative_to(root)),
                "seamlines_count": len(sl_pids),
                "seamlines_bytes": int(sl_bytes),
                "calfire_test_parquet": str(cf_pq.relative_to(root)),
                "calfire_test_index": str(cf_idx.relative_to(root)),
                "calfire_test_count": len(cf_pids),
                "calfire_test_bytes": int(cf_bytes),
            },
        }
    conn.close()
    pd.DataFrame(m2_fold_rows).to_csv(tables_dir / "m2_fold_metrics.csv", index=False)
    (tables_dir / "m2_oof_provenance.json").write_text(
        json.dumps({"config_hash": m2_hash, "split_manifest_id": cfg_m2_s["splits"]["split_manifest_id"], "folds": m2_prov_folds}, indent=2),
        encoding="utf-8",
    )

    build_fold_feature_parquets(cfg_m4=cfg_m4_s, cfg_m1=cfg_m1_s, repo_root=root, num_workers=1, rebuild=True)
    run_phase3_tabular_pipeline(
        cfg_m1=cfg_m1_s, cfg_m4=cfg_m4_s, repo_root=root, eval_batch_size=8, use_cuda_median=False, xgb_fit_device="cpu", run_tag="synthp3"
    )
    return root


def test_verify_phase6_provenance_rejects_nested_v2_mixing(tmp_path: Path) -> None:
    root = _build_synthetic_phase6_repo(tmp_path)
    p3_path = root / "outputs" / "tables" / "phase3_provenance.json"
    p3 = json.loads(p3_path.read_text(encoding="utf-8"))
    # Tamper M4_lightgbm checkpoint path to mimic nested_v2 mixing -> must be rejected!
    orig_cp = Path(p3["folds"]["0"]["models"]["M4_lightgbm"]["checkpoint_path"])
    fake_v2 = root / "outputs" / "checkpoints" / "m5_clean_v2" / orig_cp.name
    fake_v2.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(orig_cp, fake_v2)
    p3["folds"]["0"]["models"]["M4_lightgbm"]["checkpoint_path"] = str(fake_v2)
    p3_path.write_text(json.dumps(p3, indent=2), encoding="utf-8")
    f0_p = root / "outputs" / "tables" / "phase3_fold0_provenance.json"
    f0 = json.loads(f0_p.read_text(encoding="utf-8"))
    f0["models"]["M4_lightgbm"]["checkpoint_path"] = str(fake_v2)
    f0_p.write_text(json.dumps(f0, indent=2), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Refusing non-Phase-3 checkpoint"):
        verify_phase6_provenance(
            root=root,
            expected_seamlines_count=2,
            expected_calfire_fires=("CALDWELL", "Hopkins", "Slater", "Windy"),
            expected_calfire_test_count=4,
            expected_calfire_review_count=2,
        )


def test_phase6_end_to_end_synthetic_pipeline(tmp_path: Path) -> None:
    root = _build_synthetic_phase6_repo(tmp_path)

    # Gate 1: Enforcing sample threshold > available synthetic pixels fails cleanly
    with pytest.raises(RuntimeError, match="Explanation sample count"):
        run_phase6_m5b(
            root=root,
            eval_batch_size=8,
            use_cuda=False,
            xgb_fit_device="cpu",
            min_samples_per_model=999_999,
            expected_seamlines_count=2,
            expected_calfire_test_count=4,
            expected_calfire_review_count=2,
            update_registry=False,
        )

    # Gate 2: Full synthetic Phase 6 M5b run
    res = run_phase6_m5b(
        root=root,
        eval_batch_size=8,
        use_cuda=False,
        xgb_fit_device="cpu",
        min_samples_per_model=200,
        additivity_atol=1e-4,
        expected_seamlines_count=2,
        expected_calfire_test_count=4,
        expected_calfire_review_count=2,
        update_registry=True,
    )
    assert res["status"] == "completed"
    assert res["global_max_abs_residual"] <= 1e-4
    assert res["registry_updates"]["treeshap_runs_logged"] == 20
    assert res["registry_updates"]["logo_runs_logged"] == 50

    tables_dir = root / "outputs" / "tables"
    add_df = pd.read_csv(tables_dir / "phase6_m5b_additivity_residuals.csv")
    assert add_df["passed_atol"].all()
    assert (add_df["max_abs_residual"] <= 1e-4).all()

    grp_df = pd.read_csv(tables_dir / "phase6_m5b_treeshap_group_summary.csv")
    m1_dl = grp_df[(grp_df["model_stage"] == "M1") & (grp_df["feature_group"] == "dl_spatial")]
    assert not m1_dl.empty
    assert (~m1_dl["applicable"].astype(bool)).all()
    assert m1_dl["mean_sum_abs_feat_shap_mean"].isna().all()
    assert m1_dl["share_of_total_abs_shap_pct_mean"].isna().all()

    m4_ov = grp_df[
        (grp_df["model_stage"] == "M4")
        & (grp_df["scope_type"] == "overall")
        & (grp_df["scope_value"] == "all_stratified_samples")
    ]
    for lib in ("lightgbm", "xgboost"):
        sub = m4_ov[m4_ov["gbdt_lib"] == lib]
        assert sub["share_of_total_abs_shap_pct_mean"].sum() == pytest.approx(100.0, abs=1e-6)

    logo_df = pd.read_csv(tables_dir / "phase6_m5b_logo_ablation_fold.csv")
    assert len(logo_df) == 50  # 5 folds * 10 specs
    assert (logo_df["tuning_split"] == "outer_train").all()
    assert np.allclose(logo_df["delta_pr_auc"], logo_df["ablated_pr_auc"] - logo_df["base_pr_auc"])

    logo_sum = pd.read_csv(tables_dir / "phase6_m5b_logo_ablation_summary.csv")
    m1_logo_na = logo_sum[(logo_sum["model_stage"] == "M1") & (logo_sum["dropped_group"] == "dl_spatial")]
    assert len(m1_logo_na) == 2
    assert (~m1_logo_na["applicable"].astype(bool)).all()

    col_r2 = pd.read_csv(tables_dir / "phase6_m5b_collinearity_r2_vif.csv")
    assert not col_r2.empty
    assert (col_r2["cross_group_vif"] >= 1.0).all()

    prov_out = json.loads((tables_dir / "phase6_m5b_provenance.json").read_text(encoding="utf-8"))
    assert prov_out["treeshap_protocol"]["all_additivity_checks_passed"] is True
    assert "4-model" in prov_out["m2_oof_vs_ensemble_distinction"]
    assert "nested_v2" in prov_out["m5a_model_package_distinction"]
    for fig_rel in prov_out["outputs"]["figures"]:
        assert (root / fig_rel).is_file() and (root / fig_rel).stat().st_size > 0

    conn = connect_registry(root / "data" / "active_fire_registry.db")
    try:
        reg = audit_registry(conn, repo_root=root, require_empty_normalization_stats=False)
        assert reg["running_experiment_runs"] == 0
    finally:
        conn.close()
