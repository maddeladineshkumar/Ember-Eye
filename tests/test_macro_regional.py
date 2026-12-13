"""Focused unit and synthetic integration tests for Phase D macro-regional holdout."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from src.data.registry import init_registry, replace_patches
from src.data.splits import build_fusioka_split_manifest, export_split_artifacts
from src.eval.macro_regional import (
    fit_macro_train_normalization,
    run_macro_regional_holdout,
    verify_macro_freeze_and_split,
)
from src.utils.config import load_config


def _setup_synthetic_macro_workspace(tmp_path: Path) -> tuple[dict[str, dict], dict, dict]:
    cfg_base = load_config("configs/base.yaml")
    cfg_m1 = load_config("configs/m1_tabular.yaml")
    cfg_m2 = load_config("configs/m2_unet.yaml")
    cfg_m4 = load_config("configs/m4_hybrid.yaml")

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    cropped = fusioka_dir / "gdal_croped_full"
    imgs_dir = cropped / "imgs_256_with_nodata"
    anns_dir = cropped / "annotations"
    kato_dir = cropped / "methods" / "KatoNakamura"
    liu_dir = cropped / "methods" / "Liu"
    murphy_dir = cropped / "methods" / "Murphy"
    for d in (imgs_dir, anns_dir, kato_dir, liu_dir, murphy_dir):
        d.mkdir(parents=True, exist_ok=True)

    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T21WXU", "T30PYB", "T43TGH"}
    sa_tiles = {"T19FDA", "T20JQR", "T21LVK", "T22MEA"}

    tile_stats = []
    scene_geo = {}
    for idx, t in enumerate(tiles):
        is_sa = t in sa_tiles
        tile_stats.append(
            {
                "tile_id": t,
                "total_patches": 2,
                "valid_patches": 2,
                "jointly_valid_patches": 2,
                "fire_patches": 0 if t in zero_fire else 1,
                "fire_pixels": 0 if t in zero_fire else 16,
                "valid_pixels": 2 * 64 * 64,
            }
        )
        scene_geo[t] = {
            "center_lat": (-15.0 - 0.5 * idx) if is_sa else (40.0 + 0.3 * idx),
            "center_lon": (-55.0 - 0.5 * idx) if is_sa else (20.0 + 0.3 * idx),
        }

    manifest = build_fusioka_split_manifest(tile_stats, cfg_base, scene_geo=scene_geo)
    tables_dir = tmp_path / "outputs" / "tables"
    audit = {
        "passed": True,
        "split_manifest_id": "fusioka_24c_5f_seed42_v1",
        "macro_holdout_min_haversine_km": float(manifest["macro_regional_holdout"]["min_haversine_km"]),
    }
    export_split_artifacts(manifest, audit, tables_dir)

    rng = np.random.default_rng(123)
    patch_rows = []
    for t in tiles:
        for p_num in (1, 2):
            arr = rng.integers(800, 1500, size=(64, 64, 6), dtype=np.uint16)
            ann = np.zeros((64, 64), dtype=np.uint8)
            kato = np.zeros((64, 64), dtype=np.uint16)
            liu = np.zeros((64, 64), dtype=np.uint16)
            murphy = np.zeros((64, 64), dtype=np.uint16)
            if p_num == 1 and t not in zero_fire:
                arr[8:12, 8:12, 5] = 24000
                arr[8:12, 8:12, 4] = 8000
                ann[8:12, 8:12] = 1
                murphy[8:12, 8:12] = 1
            else:
                arr[20:26, 20:26, 5] = 3500
                arr[20:26, 20:26, 3] = 2600
                liu[20, 20] = 1
            stem = f"{t}_20200801T000000_20m_stack_p0000{p_num}"
            tifffile.imwrite(imgs_dir / f"{stem}.tif", arr)
            tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p0000{p_num}.tif", ann)
            tifffile.imwrite(kato_dir / f"{t}_20200801T000000_20m_stack_kato_p0000{p_num}.tif", kato)
            tifffile.imwrite(liu_dir / f"{t}_20200801T000000_20m_stack_liu_p0000{p_num}.tif", liu)
            tifffile.imwrite(murphy_dir / f"{t}_20200801T000000_20m_stack_murphy_p0000{p_num}.tif", murphy)
            patch_rows.append(
                {
                    "patch_id": stem,
                    "dataset": "fusioka_s2",
                    "tile_id": t,
                    "cluster_id": manifest["tile_to_cluster"][t],
                    "outer_fold": manifest["tile_to_fold"][t],
                    "fire_pixels": int(ann.sum()),
                    "valid_pixels": 64 * 64,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            )

    db_path = tmp_path / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)
    replace_patches(conn, patch_rows)
    conn.close()

    cfgs: dict[str, dict] = {}
    for name, c in (("base", cfg_base), ("M1", cfg_m1), ("M2", cfg_m2), ("M4", cfg_m4)):
        cc = copy.deepcopy(c)
        cc["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
        cc["paths"]["registry_db"] = str(db_path)
        cc["paths"]["features_dir"] = str(tmp_path / "data" / "features")
        cc["paths"]["outputs_dir"] = str(tmp_path / "outputs")
        cc["paths"]["checkpoints_dir"] = str(tmp_path / "outputs" / "checkpoints")
        cc["paths"]["predictions_dir"] = str(tmp_path / "outputs" / "predictions")
        cc["paths"]["tables_dir"] = str(tables_dir)
        cc["paths"]["figures_dir"] = str(tmp_path / "outputs" / "figures")
        cc["paths"]["logs_dir"] = str(tmp_path / "outputs" / "logs")
        cc["datasets"]["fusioka_s2"]["expected_patches"] = len(patch_rows)
        cc["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(patch_rows)
        cc["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(
            r["fire_pixels"] for r in patch_rows
        )
        if name in ("M1", "M4"):
            cc["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"] = 5
            cc["cv_for_trees_and_threshold"]["threshold_grid_steps"] = 20
            for lib in ("lightgbm", "xgboost"):
                cc["models"][lib]["n_estimators"] = 12
                cc["models"][lib]["early_stopping_rounds"] = 3
                cc["models"][lib]["min_child_samples" if lib == "lightgbm" else "min_child_weight"] = 2
        cfgs[name] = cc

    return cfgs, manifest, {"patch_rows": patch_rows}


def test_verify_macro_freeze_and_split_guards_against_tampering(tmp_path: Path) -> None:
    cfgs, manifest, _ = _setup_synthetic_macro_workspace(tmp_path)
    res = verify_macro_freeze_and_split(
        cfg_base=cfgs["base"],
        cfg_m1=cfgs["M1"],
        cfg_m2=cfgs["M2"],
        cfg_m4=cfgs["M4"],
        manifest=manifest,
        verify_frozen_hashes=False,
    )
    assert len(res["train_tiles"]) == 22
    assert len(res["holdout_tiles"]) == 4
    assert res["min_haversine_km"] >= 1000.0
    assert set(res["train_clusters"]).isdisjoint(set(res["holdout_clusters"]))
    assert set(res["inner_cluster_map"]) == set(res["train_clusters"])

    # Enforcing frozen hashes on altered test configs must fail explicitly
    with pytest.raises(RuntimeError, match="hash mismatch"):
        verify_macro_freeze_and_split(
            cfg_base=cfgs["base"],
            cfg_m1=cfgs["M1"],
            cfg_m2=cfgs["M2"],
            cfg_m4=cfgs["M4"],
            manifest=manifest,
            verify_frozen_hashes=True,
        )


def test_fit_macro_train_normalization_rejects_holdout_leakage(tmp_path: Path) -> None:
    cfgs, manifest, _ = _setup_synthetic_macro_workspace(tmp_path)
    imgs_dir = Path(cfgs["base"]["paths"]["fusioka_s2_dir"]) / "gdal_croped_full" / "imgs_256_with_nodata"
    bad_img = imgs_dir / "T19FDA_20200801T000000_20m_stack_p00001.tif"
    with pytest.raises(RuntimeError, match="Holdout tiles leaked"):
        fit_macro_train_normalization(
            [{"tile_id": "T19FDA", "img_abs_path": str(bad_img)}],
            holdout_tiles=set(manifest["macro_regional_holdout"]["holdout_tiles"]),
            cfg_base=cfgs["base"],
        )


def test_run_macro_regional_holdout_end_to_end_synthetic(tmp_path: Path) -> None:
    cfgs, _, _ = _setup_synthetic_macro_workspace(tmp_path)
    prov = run_macro_regional_holdout(
        repo_root=tmp_path,
        cfg_base=cfgs["base"],
        cfg_m1=cfgs["M1"],
        cfg_m2=cfgs["M2"],
        cfg_m4=cfgs["M4"],
        verify_frozen_hashes=False,
        epochs_override=1,
        batch_size_override=8,
        num_workers_override=0,
        resume=False,
        keep_temp=False,
        update_registry=False,
        eval_batch_size=8,
        use_cuda_median=False,
        cooldown_inner_sec=0.0,
        encoder_weights=None,
        include_b_rules=True,
    )
    assert prov["normalization_computed_from_split"] == "macro_train_22tiles_only"
    assert not (tmp_path / "data" / "tmp_macro_regional").exists()
    summary = pd.read_csv(tmp_path / "outputs" / "tables" / "macro_regional_summary.csv")
    tiles = pd.read_csv(tmp_path / "outputs" / "tables" / "macro_regional_tile_metrics.csv")
    assert set(summary["model_stage"]) == {"M2", "M1", "M4", "B_RULES"}
    assert len(summary) == 10
    assert set(tiles["tile_id"]) == {"T19FDA", "T20JQR", "T21LVK", "T22MEA"}
    assert set(tiles["model_stage"]) == {"M2", "M1", "M4", "B_RULES"}
    assert np.isfinite(summary["micro_f1"]).all()
    assert summary[summary["model_stage"] != "B_RULES"]["pr_auc"].notna().all()
    fig_path = tmp_path / prov["outputs"]["figure"]
    assert fig_path.is_file() and fig_path.stat().st_size > 1000
