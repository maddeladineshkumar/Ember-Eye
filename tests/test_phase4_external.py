"""Unit and integration tests for Phase 4 Seamlines and CalFire external evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sklearn.metrics import average_precision_score
import tifffile
import xgboost as xgb

from src.data.registry import audit_registry, connect_registry, init_registry, upsert_experiment_run, upsert_normalization_stat, upsert_patches
from src.eval.phase4_external import (
    _compute_exact_pr_auc,
    evaluate_calfire_zero_shot,
    evaluate_seamlines_ood,
    finalize_phase4_from_existing_tables,
    run_phase4_external,
    update_registry_external_metrics,
    verify_phase4_provenance,
)
from src.features.build_parquet import file_identity, sha256_file
from src.features.swir_physics import resolve_feature_schema
from src.models.m2_unet import save_handoff_logit_archive
from src.models.tabular_gbdt import OOF_PROVENANCE_METADATA_KEY, OOF_PROVENANCE_SCHEMA_VERSION
from src.utils.config import REPO_ROOT, compute_config_hash, load_config


def _write_logit_archive(pq_path: Path, idx_path: Path, arrays: dict[str, np.ndarray]) -> int:
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    pids = sorted(arrays.keys())
    return save_handoff_logit_archive(pq_path, idx_path, pids, [arrays[pid] for pid in pids])


def _build_synthetic_repo(tmp_path: Path) -> Path:
    """Create a minimal valid ConformalFire repo layout covering Folds 0..4, Seamlines, and CalFire."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    for fname in ("base.yaml", "m1_tabular.yaml", "m2_unet.yaml", "m4_hybrid.yaml"):
        shutil.copy2(REPO_ROOT / "configs" / fname, root / "configs" / fname)

    cfg_base = load_config(root / "configs" / "base.yaml")
    cfg_m1 = load_config(root / "configs" / "m1_tabular.yaml", root / "configs" / "base.yaml")
    cfg_m2 = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    cfg_m4 = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")

    m1_hash = compute_config_hash(cfg_m1)
    m2_hash = compute_config_hash(cfg_m2)
    m4_hash = compute_config_hash(cfg_m4)
    split_id = str(cfg_base["splits"]["split_manifest_id"])
    schema = resolve_feature_schema(cfg_m4, cfg_m1)

    tables_dir = root / "outputs" / "tables"
    feats_dir = root / "data" / "features"
    preds_dir = root / "outputs" / "predictions"
    ckpt_dir = root / "outputs" / "checkpoints" / "phase3_gbdt"
    handoff_dir = feats_dir / "m2_handoff"
    for d in (tables_dir, feats_dir, preds_dir, ckpt_dir, handoff_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Raw Seamlines: 2 patches (16x16x3 uint16), patch 0 has bright fire-like clutter + 4x4 nodata corner
    sl_img_dir = root / "data" / "raw" / "fusioka_seamlines" / "gdal_patches_441"
    sl_alg_root = root / "data" / "raw" / "fusioka_seamlines" / "gdal_algorithms_441"
    sl_img_dir.mkdir(parents=True)
    for sub in ("KatoNakamura", "Liu", "Murphy"):
        (sl_alg_root / sub).mkdir(parents=True)

    sl_pids = ["T01AAA_20200801_b12b11b8a_p00001", "T01BBB_20200802_b12b11b8a_p00002"]
    sl_arrays: dict[str, np.ndarray] = {}
    for idx_p, pid in enumerate(sl_pids):
        arr = np.full((16, 16, 3), 1000, dtype=np.uint16)  # 0.10 reflectance
        if idx_p == 0:
            arr[0:4, 0:4, :] = 0  # NO_DATA corner
            arr[8:10, 8:10, 0] = 9500
            arr[8:10, 8:10, 1] = 4500
            arr[8:10, 8:10, 2] = 1500
        tifffile.imwrite(sl_img_dir / f"{pid}.tif", arr)
        sl_arrays[pid] = arr
        stem = pid.replace("_b12b11b8a_", "_mask_")
        k_m = np.zeros((16, 16), dtype=np.uint8)
        l_m = np.zeros((16, 16), dtype=np.uint8)
        m_m = np.zeros((16, 16), dtype=np.uint8)
        if idx_p == 0:
            k_m[8:10, 8:10] = 1
            k_m[0:2, 0:2] = 1  # tests valid_mask exclusion
            l_m[8:10, 8:10] = 1
        tifffile.imwrite(sl_alg_root / "KatoNakamura" / f"{stem}.tif", k_m)
        tifffile.imwrite(sl_alg_root / "Liu" / f"{stem}.tif", l_m)
        tifffile.imwrite(sl_alg_root / "Murphy" / f"{stem}.tif", m_m)

    # Raw CalFire: 4 test chips (16x16 uint8) across CALDWELL, Hopkins, Slater, Windy
    cf_root = root / "data" / "raw" / "calfire_s2_25fires"
    for d in ("images", "masks", "analyst_review/hand_masks"):
        (cf_root / d).mkdir(parents=True)

    pd.DataFrame(
        [
            {"fire": "Antelope", "split": "train", "chips": 1, "fire_chips": 1, "fire_px": 4},
            {"fire": "CALDWELL", "split": "test", "chips": 1, "fire_chips": 1, "fire_px": 4},
            {"fire": "Hopkins", "split": "test", "chips": 1, "fire_chips": 1, "fire_px": 4},
            {"fire": "Slater", "split": "test", "chips": 1, "fire_chips": 0, "fire_px": 0},
            {"fire": "Windy", "split": "test", "chips": 1, "fire_chips": 0, "fire_px": 0},
        ]
    ).to_csv(cf_root / "partitions.csv", index=False)

    cf_specs = [
        ("caldwell_2020-07-23_r0c0.png", "CALDWELL", True, True, False),   # rule+, hand+, has ignore+sat
        ("hopkins_2021-09-12_r0c0.png", "Hopkins", True, True, True),      # rule+, hand+, unsat
        ("slater_2020-09-19_r0c0.png", "Slater", False, False, False),     # rule-, hand- (no hand file)
        ("windy_2021-09-20_r0c0.png", "Windy", False, False, False),       # rule-, hand- (no hand file)
    ]
    cf_summary_rows = []
    cf_fire_pids: set[str] = set()
    cf_patch_ids: list[str] = []
    for fn, fire, has_rule_fire, has_hand, is_hopkins in cf_specs:
        img = np.full((16, 16, 3), 25, dtype=np.uint8)
        msk = np.zeros((16, 16), dtype=np.uint8)
        msk[0:2, 0:2] = 255  # ignore region must be masked out!
        if has_rule_fire:
            img[6:8, 6:8, 0] = 255 if not is_hopkins else 230
            img[6:8, 6:8, 1] = 255 if not is_hopkins else 180
            img[6:8, 6:8, 2] = 40
            msk[6:8, 6:8] = 1
            cf_fire_pids.add(Path(fn).stem)
            # Add an ignore=255 pixel inside saturated-bright region to verify exclusion
            img[0, 0, :] = 255
        Image.fromarray(img, mode="RGB").save(cf_root / "images" / fn)
        Image.fromarray(msk, mode="L").save(cf_root / "masks" / fn)
        if has_hand:
            hm = np.zeros((16, 16), dtype=np.uint8)
            hm[6:8, 6:8] = 1
            Image.fromarray(hm, mode="L").save(cf_root / "analyst_review" / "hand_masks" / fn)
        else:
            # Also add one negative reviewed chip (Windy) so we test both TP and TN
            if fire == "Windy":
                hm = np.zeros((16, 16), dtype=np.uint8)
                Image.fromarray(hm, mode="L").save(cf_root / "analyst_review" / "hand_masks" / fn)
        cf_summary_rows.append(
            {
                "file_name": fn,
                "fire": fire,
                "date": "2020-08-01",
                "day_of_burn": 1,
                "fire_px": int(np.count_nonzero(msk == 1)),
                "nodata_pct": 1.56,
            }
        )
        cf_patch_ids.append(Path(fn).stem)
    pd.DataFrame(cf_summary_rows).to_csv(cf_root / "summary.csv", index=False)

    # Split manifest + CSV artifacts
    (tables_dir / f"split_manifest_{split_id}.json").write_text(
        json.dumps({"split_manifest_id": split_id, "seed": 42}), encoding="utf-8"
    )
    pd.DataFrame(
        [
            {"fold_id": f, "stat_profile": "fusioka_3band", "band_name": b, "mean": m, "std": s}
            for f in range(5)
            for b, m, s in (("B12", 0.1, 0.05), ("B11", 0.12, 0.05), ("B8A", 0.15, 0.05))
        ]
    ).to_csv(tables_dir / "fusioka_3band_normalization_stats.csv", index=False)

    # Train one small LGBM and XGB model for M1 (13 feats) and M4 (18 feats) cleanly separating fire from background
    rng = np.random.default_rng(42)
    n_train = 120
    y_train = np.array([1] * 40 + [0] * 80, dtype=np.int64)
    X_m4_tr = rng.uniform(0.0, 0.15, size=(n_train, len(schema["M4"]))).astype(np.float32)
    X_m4_tr[:40, 0] = rng.uniform(0.85, 0.99, size=40)  # p_dl
    X_m4_tr[:40, 1] = rng.uniform(3.0, 6.0, size=40)    # dl_logit
    X_m4_tr[:40, 5] = rng.uniform(0.45, 0.90, size=40)  # b12_swir2
    X_m4_tr[:40, 9] = rng.uniform(4.0, 12.0, size=40)   # swir_nir_ratio_12_8a
    X_m1_tr = np.column_stack([X_m4_tr[:, schema["M4"].index(c)] for c in schema["M1"]]).astype(np.float32)

    lgb_m1 = lgb.LGBMClassifier(n_estimators=15, max_depth=3, num_leaves=7, learning_rate=0.2, random_state=42, verbose=-1)
    lgb_m1.fit(X_m1_tr, y_train)
    xgb_m1 = xgb.XGBClassifier(n_estimators=15, max_depth=3, learning_rate=0.2, random_state=42, eval_metric="logloss")
    xgb_m1.fit(X_m1_tr, y_train)
    lgb_m4 = lgb.LGBMClassifier(n_estimators=15, max_depth=3, num_leaves=7, learning_rate=0.2, random_state=42, verbose=-1)
    lgb_m4.fit(X_m4_tr, y_train)
    xgb_m4 = xgb.XGBClassifier(n_estimators=15, max_depth=3, learning_rate=0.2, random_state=42, eval_metric="logloss")
    xgb_m4.fit(X_m4_tr, y_train)

    db_path = root / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)

    # Populate patches table
    patch_rows = [
        {
            "patch_id": f"T12TUQ_s2_{f}",
            "dataset": "fusioka_s2",
            "tile_id": f"T12TU{f}",
            "cluster_id": f"C_{f}",
            "outer_fold": f,
            "fire_pixels": 5,
            "valid_pixels": 256,
            "sat_pixels": 0,
            "has_nan": 0,
            "has_inf": 0,
        }
        for f in range(5)
    ]
    patch_rows.extend(
        {
            "patch_id": pid,
            "dataset": "fusioka_seamlines",
            "tile_id": pid.split("_")[0],
            "cluster_id": None,
            "outer_fold": None,
            "fire_pixels": 0,
            "valid_pixels": 256 if i == 1 else 240,
            "sat_pixels": 0,
            "has_nan": 0,
            "has_inf": 0,
        }
        for i, pid in enumerate(sl_pids)
    )
    patch_rows.extend(
        {
            "patch_id": Path(fn).stem,
            "dataset": "calfire",
            "tile_id": fire,
            "cluster_id": None,
            "outer_fold": None,
            "fire_pixels": r["fire_px"],
            "valid_pixels": 252,
            "sat_pixels": 4 if fire == "CALDWELL" else 0,
            "has_nan": 0,
            "has_inf": 0,
        }
        for (fn, fire, *_), r in zip(cf_specs, cf_summary_rows)
    )
    upsert_patches(conn, patch_rows)

    for f in range(5):
        for b, m, s in (("B12", 0.1, 0.05), ("B11", 0.12, 0.05), ("B8A", 0.15, 0.05)):
            upsert_normalization_stat(
                conn,
                {
                    "fold_id": f,
                    "stat_profile": "fusioka_3band",
                    "band_name": b,
                    "mean": m,
                    "std": s,
                    "min_val": 0.0,
                    "max_val": 1.2,
                    "computed_from_split": "outer_train",
                },
            )

    p3_folds: dict[str, Any] = {}
    m2p_folds: dict[str, Any] = {}
    fsm_folds: dict[str, Any] = {}
    m1_csv_rows, m2_csv_rows, m4_csv_rows = [], [], []

    for f in range(5):
        f_str = str(f)
        # Save feature parquets
        df_m1 = pd.DataFrame(X_m1_tr, columns=list(schema["M1"]))
        df_m1["y"] = y_train
        m1_pq = feats_dir / f"m1_train_fold{f}.parquet"
        df_m1.to_parquet(m1_pq, index=False)

        df_m4 = pd.DataFrame(X_m4_tr, columns=list(schema["M4"]))
        df_m4["y"] = y_train
        m4_pq = feats_dir / f"m4_train_fold{f}.parquet"
        df_m4.to_parquet(m4_pq, index=False)

        fsm_folds[f_str] = {
            "m1": {"sha256": sha256_file(m1_pq)},
            "m4": {"sha256": sha256_file(m4_pq)},
            "cache_signatures": {
                "m1": {"inputs": {"feature_schema": {"M1": list(schema["M1"])}}},
                "m4": {"inputs": {"feature_schema": {"M4": list(schema["M4"])}}},
            },
        }

        # Checkpoints
        ckpt_paths = {
            "M1_lightgbm": ckpt_dir / f"m1_lgb_f{f}.txt",
            "M1_xgboost": ckpt_dir / f"m1_xgb_f{f}.ubj",
            "M4_lightgbm": ckpt_dir / f"m4_lgb_f{f}.txt",
            "M4_xgboost": ckpt_dir / f"m4_xgb_f{f}.ubj",
        }
        lgb_m1.booster_.save_model(str(ckpt_paths["M1_lightgbm"]))
        xgb_m1.save_model(str(ckpt_paths["M1_xgboost"]))
        lgb_m4.booster_.save_model(str(ckpt_paths["M4_lightgbm"]))
        xgb_m4.save_model(str(ckpt_paths["M4_xgboost"]))

        # Stage-2 OOF parquet + embedded provenance
        run_ids = {
            "M1_lightgbm": f"m1_lgb_f{f}",
            "M1_xgboost": f"m1_xgb_f{f}",
            "M4_lightgbm": f"m4_lgb_f{f}",
            "M4_xgboost": f"m4_xgb_f{f}",
        }
        col_sources = {
            "p_m1_lightgbm": {
                "model_stage": "M1",
                "library": "lightgbm",
                "run_id": run_ids["M1_lightgbm"],
                "effective_config_hash": m1_hash,
                "training_feature_table_identity": {"path": f"data/features/m1_train_fold{f}.parquet", "sha256": sha256_file(m1_pq)},
            },
            "p_m1_xgboost": {
                "model_stage": "M1",
                "library": "xgboost",
                "run_id": run_ids["M1_xgboost"],
                "effective_config_hash": m1_hash,
                "training_feature_table_identity": {"path": f"data/features/m1_train_fold{f}.parquet", "sha256": sha256_file(m1_pq)},
            },
            "p_m4_lightgbm": {
                "model_stage": "M4",
                "library": "lightgbm",
                "run_id": run_ids["M4_lightgbm"],
                "effective_config_hash": m4_hash,
                "training_feature_table_identity": {"path": f"data/features/m4_train_fold{f}.parquet", "sha256": sha256_file(m4_pq)},
            },
            "p_m4_xgboost": {
                "model_stage": "M4",
                "library": "xgboost",
                "run_id": run_ids["M4_xgboost"],
                "effective_config_hash": m4_hash,
                "training_feature_table_identity": {"path": f"data/features/m4_train_fold{f}.parquet", "sha256": sha256_file(m4_pq)},
            },
        }
        oof_prov = {
            "outer_fold": f,
            "schema_version": OOF_PROVENANCE_SCHEMA_VERSION,
            "seed": 42,
            "split_manifest_id": split_id,
            "written_at": "2026-12-09T12:13:03Z",
            "columns": col_sources,
        }
        oof_p = preds_dir / f"stage2_oof_probs_fold{f}.parquet"
        oof_tbl = pa.table(
            {
                "y": pa.array(y_train, type=pa.int8()),
                "p_m1_lightgbm": pa.array(np.full(n_train, 0.5, dtype=np.float32)),
                "p_m1_xgboost": pa.array(np.full(n_train, 0.5, dtype=np.float32)),
                "p_m4_lightgbm": pa.array(np.full(n_train, 0.5, dtype=np.float32)),
                "p_m4_xgboost": pa.array(np.full(n_train, 0.5, dtype=np.float32)),
            }
        )
        meta = dict(oof_tbl.schema.metadata or {})
        meta[OOF_PROVENANCE_METADATA_KEY] = json.dumps(oof_prov, sort_keys=True).encode("utf-8")
        pq.write_table(oof_tbl.replace_schema_metadata(meta), oof_p, compression="zstd")
        oof_prov_with_id = dict(oof_prov, artifact_identity=file_identity(oof_p, display_path=f"outputs/predictions/{oof_p.name}"))

        models_dict = {}
        for mkey, stage, mname, lib, cfg_h in (
            ("M1_lightgbm", "M1", "pure_physics_20m_lightgbm", "lightgbm", m1_hash),
            ("M1_xgboost", "M1", "pure_physics_20m_xgboost", "xgboost", m1_hash),
            ("M4_lightgbm", "M4", "hybrid_unet_20m_lightgbm", "lightgbm", m4_hash),
            ("M4_xgboost", "M4", "hybrid_unet_20m_xgboost", "xgboost", m4_hash),
        ):
            models_dict[mkey] = {
                "model_stage": stage,
                "model_name": mname,
                "gbdt_lib": lib,
                "run_id": run_ids[mkey],
                "tau_star": 0.5,
                "checkpoint_path": str(ckpt_paths[mkey]),
                "checkpoint_bytes": ckpt_paths[mkey].stat().st_size,
            }
            art = tables_dir / f"{stage.lower()}_fold_metrics.csv"
            row_dict = {
                "run_id": run_ids[mkey],
                "model_stage": stage,
                "model_name": mname,
                "outer_fold": f,
                "status": "completed",
                "config_hash": cfg_h,
                "seed": 42,
                "hardware_profile": "cpu_tabular_uq",
                "split_manifest_id": split_id,
                "metric_contract_version": "v1.0",
                "threshold": 0.5,
                "threshold_selection_method": "inner_cluster_oof_scene_macro_f1",
                "tuning_split": "outer_train",
                "micro_f1": 0.70,
                "micro_iou": 0.54,
                "scene_macro_f1": 0.65,
                "pr_auc": 0.85,
                "artifact_path": str(art.relative_to(root)),
            }
            if stage == "M1":
                m1_csv_rows.append(row_dict)
            else:
                m4_csv_rows.append(row_dict)
            upsert_experiment_run(conn, row_dict)

        f3_obj = {
            "outer_fold": f,
            "stage2_oof_probs_parquet": str(oof_p),
            "stage2_oof_prediction_provenance": oof_prov_with_id,
            "models": models_dict,
        }
        p3_folds[f_str] = f3_obj
        (tables_dir / f"phase3_fold{f}_provenance.json").write_text(json.dumps(f3_obj, indent=2), encoding="utf-8")

        # M2 handoff archives & DB row
        sl_z_map = {}
        for idx_p, pid in enumerate(sl_pids):
            z = np.full((16, 16), -8.0, dtype=np.float32)
            if idx_p == 0:
                z[8:10, 8:10] = 5.0
            sl_z_map[pid] = z
        sl_pq = handoff_dir / f"seamlines_fold{f}_zdl_f16.parquet"
        sl_idx = handoff_dir / f"seamlines_fold{f}_zdl_index.json"
        sl_bytes = _write_logit_archive(sl_pq, sl_idx, sl_z_map)

        cf_z_map = {}
        for pid in cf_patch_ids:
            z = np.full((16, 16), -8.0, dtype=np.float32)
            if pid in cf_fire_pids:
                z[6:8, 6:8] = 5.0
                z[0, 0] = 5.0  # ignore=255 pixel should still be masked out
            cf_z_map[pid] = z
        cf_pq = handoff_dir / f"calfire_test_fold{f}_zdl_f16.parquet"
        cf_idx = handoff_dir / f"calfire_test_fold{f}_zdl_index.json"
        cf_bytes = _write_logit_archive(cf_pq, cf_idx, cf_z_map)

        m2_run_id = f"m2_resnet18_unet_3band_fold{f}"
        m2_row = {
            "run_id": m2_run_id,
            "model_stage": "M2",
            "model_name": "resnet18_unet_3band",
            "outer_fold": f,
            "status": "completed",
            "config_hash": m2_hash,
            "seed": 42,
            "hardware_profile": "gpu_small_crop_fp16",
            "split_manifest_id": split_id,
            "metric_contract_version": "v1.0",
            "threshold": 0.5,
            "threshold_selection_method": "inner_oof",
            "tuning_split": "outer_train",
            "micro_f1": 0.72,
            "micro_iou": 0.56,
            "scene_macro_f1": 0.68,
            "pr_auc": 0.84,
            "artifact_path": "outputs/tables/m2_fold_metrics.csv",
        }
        m2_csv_rows.append(m2_row)
        upsert_experiment_run(conn, m2_row)

        m2p_folds[f_str] = {
            "outer_fold": f,
            "normalization_computed_from_split": "outer_train",
            "stat_profile": "fusioka_3band",
            "oof_export": {"tau_star": 0.5},
            "handoff_export": {
                "outer_test_parquet": str(cf_pq),  # unused in Phase 4 except format check in helper
                "outer_test_index": str(cf_idx),
                "outer_test_bytes": cf_bytes,
                "outer_test_count": len(cf_patch_ids),
                "seamlines_parquet": str(sl_pq),
                "seamlines_index": str(sl_idx),
                "seamlines_bytes": sl_bytes,
                "seamlines_count": len(sl_pids),
                "calfire_test_parquet": str(cf_pq),
                "calfire_test_index": str(cf_idx),
                "calfire_test_bytes": cf_bytes,
                "calfire_test_count": len(cf_patch_ids),
            },
        }

    # Add deterministic B_RULES rows in experiment_runs to mirror real DB
    b_rules_csv_path = tables_dir / "b_rules_summary.csv"
    b_rules_csv_path.write_text("model_stage,model_name,micro_f1_mean,micro_iou_mean,scene_macro_f1_mean,pr_auc_mean\n", encoding="utf-8")
    for rname in ("Kato", "Liu", "Murphy", "Voting", "Intersection"):
        for f in range(5):
            upsert_experiment_run(
                conn,
                {
                    "run_id": f"b_rules_{rname.lower()}_f{f}",
                    "model_stage": "B_RULES",
                    "model_name": rname,
                    "outer_fold": f,
                    "status": "completed",
                    "config_hash": compute_config_hash(cfg_base),
                    "seed": 42,
                    "hardware_profile": "cpu_tabular_uq",
                    "split_manifest_id": split_id,
                    "metric_contract_version": "v1.0",
                    "micro_f1": 0.4,
                    "scene_macro_f1": 0.4,
                    "artifact_path": "outputs/tables/b_rules_summary.csv",
                },
            )
    conn.commit()
    conn.close()

    pd.DataFrame(m1_csv_rows).to_csv(tables_dir / "m1_fold_metrics.csv", index=False)
    pd.DataFrame(m2_csv_rows).to_csv(tables_dir / "m2_fold_metrics.csv", index=False)
    pd.DataFrame(m4_csv_rows).to_csv(tables_dir / "m4_fold_metrics.csv", index=False)

    comp_rows = [
        {
            "model_stage": "M2",
            "model_name": "resnet18_unet_3band",
            "fold_mean_micro_f1": 0.72,
            "fold_mean_micro_iou": 0.56,
            "fold_mean_scene_macro_f1": 0.68,
            "fold_mean_pr_auc": 0.84,
            "pooled_micro_f1": 0.73,
            "pooled_micro_iou": 0.57,
            "fold_mean_zero_fire_tile_fp_rate": 0.0001,
        },
        {
            "model_stage": "M1",
            "model_name": "pure_physics_20m_lightgbm",
            "fold_mean_micro_f1": 0.70,
            "fold_mean_micro_iou": 0.54,
            "fold_mean_scene_macro_f1": 0.65,
            "fold_mean_pr_auc": 0.85,
            "pooled_micro_f1": 0.71,
            "pooled_micro_iou": 0.55,
            "fold_mean_zero_fire_tile_fp_rate": 0.0002,
        },
        {
            "model_stage": "M1",
            "model_name": "pure_physics_20m_xgboost",
            "fold_mean_micro_f1": 0.70,
            "fold_mean_micro_iou": 0.54,
            "fold_mean_scene_macro_f1": 0.65,
            "fold_mean_pr_auc": 0.85,
            "pooled_micro_f1": 0.71,
            "pooled_micro_iou": 0.55,
            "fold_mean_zero_fire_tile_fp_rate": 0.0002,
        },
        {
            "model_stage": "M4",
            "model_name": "hybrid_unet_20m_lightgbm",
            "fold_mean_micro_f1": 0.74,
            "fold_mean_micro_iou": 0.58,
            "fold_mean_scene_macro_f1": 0.70,
            "fold_mean_pr_auc": 0.88,
            "pooled_micro_f1": 0.75,
            "pooled_micro_iou": 0.59,
            "fold_mean_zero_fire_tile_fp_rate": 0.0001,
        },
        {
            "model_stage": "M4",
            "model_name": "hybrid_unet_20m_xgboost",
            "fold_mean_micro_f1": 0.74,
            "fold_mean_micro_iou": 0.58,
            "fold_mean_scene_macro_f1": 0.70,
            "fold_mean_pr_auc": 0.88,
            "pooled_micro_f1": 0.75,
            "pooled_micro_iou": 0.59,
            "fold_mean_zero_fire_tile_fp_rate": 0.0001,
        },
    ]
    pd.DataFrame(comp_rows).to_csv(tables_dir / "phase3_model_comparison_summary.csv", index=False)

    (tables_dir / "phase3_provenance.json").write_text(
        json.dumps(
            {
                "split_manifest_id": split_id,
                "config_hashes": {"M1": m1_hash, "M4": m4_hash},
                "folds": p3_folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (tables_dir / "m2_oof_provenance.json").write_text(
        json.dumps(
            {
                "split_manifest_id": split_id,
                "config_hash": m2_hash,
                "folds": m2p_folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (feats_dir / "feature_store_manifest.json").write_text(json.dumps({"folds": fsm_folds}, indent=2), encoding="utf-8")
    return root


def test_phase4_provenance_fails_fast_on_corruption(tmp_path: Path) -> None:
    root = _build_synthetic_repo(tmp_path)
    prov = verify_phase4_provenance(
        root=root,
        expected_seamlines_count=2,
        expected_calfire_test_count=4,
        expected_calfire_review_count=3,
    )
    assert prov["b_dafdm_status"] == "not_implemented_optional_baseline"
    assert len(prov["seamlines_samples"]) == 2
    assert len(prov["calfire_samples"]) == 4

    # 1. Corrupt config_hash in phase3_provenance -> fail fast
    p3_path = root / "outputs" / "tables" / "phase3_provenance.json"
    bad_p3 = json.loads(p3_path.read_text(encoding="utf-8"))
    orig_p3_text = p3_path.read_text(encoding="utf-8")
    bad_p3["config_hashes"]["M1"] = "deadbeefdeadbeef"
    p3_path.write_text(json.dumps(bad_p3), encoding="utf-8")
    with pytest.raises(RuntimeError, match="M1 config_hash mismatch"):
        verify_phase4_provenance(root=root, expected_seamlines_count=2, expected_calfire_test_count=4, expected_calfire_review_count=3)
    p3_path.write_text(orig_p3_text, encoding="utf-8")

    # 2. Missing checkpoint -> fail fast (no silent fallback)
    ckpt = root / "outputs" / "checkpoints" / "phase3_gbdt" / "m4_lgb_f0.txt"
    saved_bytes = ckpt.read_bytes()
    ckpt.unlink()
    with pytest.raises(RuntimeError, match="Missing Phase 3 checkpoint"):
        verify_phase4_provenance(root=root, expected_seamlines_count=2, expected_calfire_test_count=4, expected_calfire_review_count=3)
    ckpt.write_bytes(saved_bytes)

    # 3. Corrupted handoff byte count -> fail fast
    idx_p = root / "data" / "features" / "m2_handoff" / "calfire_test_fold0_zdl_index.json"
    orig_idx = idx_p.read_text(encoding="utf-8")
    idx_p.write_text(orig_idx + "   ", encoding="utf-8")
    with pytest.raises(RuntimeError, match="M2 handoff byte sum mismatch"):
        verify_phase4_provenance(root=root, expected_seamlines_count=2, expected_calfire_test_count=4, expected_calfire_review_count=3)
    idx_p.write_text(orig_idx, encoding="utf-8")


def test_phase4_seamlines_and_calfire_end_to_end(tmp_path: Path) -> None:
    root = _build_synthetic_repo(tmp_path)
    prov = verify_phase4_provenance(
        root=root,
        expected_seamlines_count=2,
        expected_calfire_test_count=4,
        expected_calfire_review_count=3,
    )

    sl_fold, sl_sum, sl_diag = evaluate_seamlines_ood(
        prov, root=root, batch_size=2, use_cuda=False, expected_shape=(16, 16, 3)
    )
    assert sl_diag["n_patches"] == 2
    # Patch 0 has 16x16 - 4x4 nodata = 240 valid pixels; Patch 1 has 256 valid -> total 496
    assert sl_diag["valid_pixels"] == 496
    assert sl_diag["nodata_pixels"] == 16
    assert sl_diag["nonfinite_prob_count"] == 0
    # Kato fired 2x2=4 valid px on patch 0 + 2x2 invalid corner px (must be excluded by valid_mask!)
    kato_row = sl_fold[(sl_fold["model_stage"] == "B_RULES") & (sl_fold["model_name"] == "Kato")].iloc[0]
    assert int(kato_row["predicted_fire_pixels"]) == 4
    assert int(kato_row["raw_pred_in_nodata_pixels"]) == 4
    assert pytest.approx(float(kato_row["seamline_fp_rate"])) == 4.0 / 496.0
    assert pd.isna(kato_row["micro_f1"]) and pd.isna(kato_row["pr_auc"])
    assert len(sl_fold) == 5 + 25  # 5 B_RULES + 5 models * 5 folds
    assert len(sl_sum) == 10

    cf_rule_fold, cf_rule_sum, cf_fire_sum, cf_rev_fold, cf_rev_sum, cf_rev_fire, cf_diag = evaluate_calfire_zero_shot(
        prov, root=root, batch_size=2, use_cuda=False, expected_shape=(16, 16, 3)
    )
    assert cf_diag["n_test_chips"] == 4
    assert cf_diag["n_reviewed_chips"] == 3
    # 4 chips * (256 - 4 ignore pixels) = 1008 valid px, 16 ignore px
    assert cf_diag["valid_pixels"] == 1008
    assert cf_diag["ignore_pixels"] == 16
    assert cf_diag["rule_fire_pixels"] == 8  # 4 px in CALDWELL + 4 px in Hopkins
    assert cf_diag["sat_rule_fire_pixels"] == 4  # CALDWELL fire has u8_B11=255, u8_B12=255

    # M2 predicts exact 4 px on CALDWELL + 4 px on Hopkins (ignore pixel at (0,0) must be excluded!)
    m2_rule = cf_rule_fold[cf_rule_fold["model_stage"] == "M2"].iloc[0]
    assert int(m2_rule["tp"]) == 8 and int(m2_rule["fp"]) == 0 and int(m2_rule["fn"]) == 0
    assert pytest.approx(float(m2_rule["calfire_rule_mask_f1"])) == 1.0
    assert pytest.approx(float(m2_rule["sat_rule_mask_recall"])) == 1.0

    # Strict separation: analyst review table has chip & 8-CC component overlap metrics only, NO pixel IoU columns
    assert "calfire_rule_mask_iou" not in cf_rev_fold.columns
    assert "micro_iou" not in cf_rev_fold.columns
    m2_rev = cf_rev_fold[cf_rev_fold["model_stage"] == "M2"].iloc[0]
    assert int(m2_rev["n_reviewed_chips"]) == 3
    assert pytest.approx(float(m2_rev["calfire_review_chip_agreement"])) == 1.0
    assert pytest.approx(float(m2_rev["calfire_review_component_agreement"])) == 1.0
    assert len(cf_rev_sum) == 6  # 5 models + CALFIRE_DISTRIBUTED_RULE_MASK

    # Verify DB external column update preserves Phase 1-3 metrics and passes audit_registry
    db_path = root / "data" / "active_fire_registry.db"
    upd = update_registry_external_metrics(
        db_path,
        root=root,
        seamlines_fold_df=sl_fold,
        calfire_rule_fold_df=cf_rule_fold,
        calfire_review_fold_df=cf_rev_fold,
    )
    assert upd["updated_active_model_runs"] == 25
    assert upd["updated_b_rules_runs"] == 25
    conn = connect_registry(db_path)
    try:
        reg_audit = audit_registry(conn, repo_root=root, require_empty_normalization_stats=False)
        assert reg_audit["running_experiment_runs"] == 0
        row_m2 = dict(conn.execute("SELECT * FROM experiment_runs WHERE run_id='m2_resnet18_unet_3band_fold0';").fetchone())
        assert pytest.approx(float(row_m2["micro_f1"])) == 0.72
        assert pytest.approx(float(row_m2["seamline_fp_rate"])) == float(
            sl_fold[(sl_fold["model_stage"] == "M2") & (sl_fold["outer_fold"] == 0)].iloc[0]["seamline_fp_rate"]
        )
        assert pytest.approx(float(row_m2["calfire_rule_mask_f1"])) == 1.0
        assert pytest.approx(float(row_m2["calfire_review_chip_agreement"])) == 1.0
    finally:
        conn.close()


def test_phase4_run_external_and_finalize_end_to_end(tmp_path: Path) -> None:
    root = _build_synthetic_repo(tmp_path)
    res = run_phase4_external(
        root=root,
        use_cuda=False,
        seamlines_batch_size=2,
        calfire_batch_size=2,
        expected_seamlines_count=2,
        expected_calfire_fires=("CALDWELL", "Hopkins", "Slater", "Windy"),
        expected_calfire_test_count=4,
        expected_calfire_review_count=3,
        expected_seamlines_shape=(16, 16, 3),
        expected_calfire_shape=(16, 16, 3),
    )
    assert res["registry_updates"]["updated_active_model_runs"] == 25
    assert res["registry_updates"]["updated_b_rules_runs"] == 25
    assert (root / "outputs" / "tables" / "phase4_external_vs_phase3_comparison.csv").is_file()
    assert (root / "outputs" / "tables" / "phase4_provenance.json").is_file()
    assert len(res["figures_written"]) == 2
    for fig_rel in res["figures_written"]:
        assert (root / fig_rel).is_file()

    # Also verify --finalize-from-tables path reproduces comparison and provenance cleanly
    fin = finalize_phase4_from_existing_tables(
        root=root,
        expected_seamlines_count=2,
        expected_calfire_fires=("CALDWELL", "Hopkins", "Slater", "Windy"),
        expected_calfire_test_count=4,
        expected_calfire_review_count=3,
    )
    assert fin["seamlines_diagnostics"]["n_patches"] == 2
    assert fin["calfire_diagnostics"]["n_test_chips"] == 4


def test_exact_pr_auc_matches_sklearn() -> None:
    rng = np.random.default_rng(7)
    y = (rng.random(5000) < 0.05).astype(np.uint8)
    p = rng.random(5000, dtype=np.float32)
    assert pytest.approx(_compute_exact_pr_auc(y, p), abs=1e-12) == float(average_precision_score(y, p))
