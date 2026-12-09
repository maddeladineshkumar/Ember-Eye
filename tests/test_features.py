"""Tests for native 20 m SWIR physics/texture features, GPU/CPU median parity, and Parquet builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import torch
from scipy.ndimage import median_filter

from src.data.radiometry import RadiometryResult, extract_core_bands, process_fusioka_l1c
from src.data.splits import build_fusioka_split_manifest, export_split_artifacts
from src.features.build_parquet import build_fold_feature_parquets, validate_feature_parquet
from src.features.swir_physics import (
    M1_FEATURE_NAMES,
    M4_FEATURE_NAMES,
    batch_median_2d,
    build_feature_matrix_at_mask,
    compute_batch_physics_and_texture_maps,
    compute_physics_and_texture_maps,
    extract_physics_and_texture_at_coords,
    fast_median_2d,
    resolve_feature_schema,
)
from src.utils.config import load_config


def test_feature_schema_matches_configs_exactly() -> None:
    schema = resolve_feature_schema()
    assert len(schema["dl_spatial"]) == 5
    assert len(schema["swir_physics"]) == 8
    assert len(schema["local_contrast_texture"]) == 5
    assert schema["M1"] == M1_FEATURE_NAMES
    assert schema["M4"] == M4_FEATURE_NAMES
    assert len(schema["M1"]) == 13
    assert len(schema["M4"]) == 18
    assert len(set(schema["M4"])) == 18


def test_median_cpu_gpu_parity_with_scipy_and_ties() -> None:
    rng = np.random.default_rng(17)
    arr1 = rng.uniform(0.0, 2.5, size=(32, 32)).astype(np.float32)
    arr2 = np.zeros((32, 32), dtype=np.float32)
    arr2[4:16, 4:16] = 0.35
    arr2[10, 10] = 1.9

    for arr in (arr1, arr2):
        ref = median_filter(arr, size=15, mode="reflect").astype(np.float32)
        cpu = fast_median_2d(arr, size=15)
        np.testing.assert_array_equal(cpu, ref)

    batch_cpu = batch_median_2d([arr1, arr2], size=15, use_cuda=False)
    for arr, got in zip((arr1, arr2), batch_cpu):
        ref = median_filter(arr, size=15, mode="reflect").astype(np.float32)
        np.testing.assert_array_equal(got, ref)

    if torch.cuda.is_available():
        batch_gpu = batch_median_2d([arr1, arr2], size=15, use_cuda=True, gpu_batch_size=1)
        for arr, got in zip((arr1, arr2), batch_gpu):
            ref = median_filter(arr, size=15, mode="reflect").astype(np.float32)
            np.testing.assert_array_equal(got, ref)


def test_physics_texture_formulas_nodata_isolation_and_sparse_parity() -> None:
    # Construct 32x32 uint16 [B12, B11, B8A] patch with:
    # - unclipped hot core R_B12 = 2.50 (DN=25000) & dual-SWIR saturation at (16, 16)
    # - ratio clip test at (18, 18): B12=50000 (R=5.0), B8A=1 (R=1e-4) -> 50000 clipped to 100.0
    # - invalid NO_DATA pixel at (10, 10) with B12=20000 (R=2.0), B11=1000, B8A=0 -> invalid!
    #   If NOT zeroed before spatial ops, invalid ratio=100.0 & B12=2.0 would poison neighbor (10, 11)!
    core = np.full((32, 32, 3), 1000, dtype=np.uint16)
    core[16, 16] = [25000, 12000, 2000]   # sat_swir=1 via R_B11>=1.0 & R_B12>=1.0; B12=2.5 (unclipped)
    core[18, 18] = [50000, 1000, 1]       # ratio 12/8a = 5.0 / 1e-4 = 50000 -> clipped to 100.0
    core[10, 10] = [20000, 1000, 0]       # NO_DATA because B8A == 0!

    rad = process_fusioka_l1c(core)
    assert not rad.valid_mask[10, 10]
    assert rad.sat_swir[16, 16]
    assert not rad.sat_swir[0, 0]

    maps = compute_physics_and_texture_maps(rad)
    assert set(maps.keys()) == set(M1_FEATURE_NAMES)
    for k, arr in maps.items():
        assert arr.shape == (32, 32)
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all(), f"Non-finite in {k}"

    # Unclipped reflectance, saturation, and ratio clipping
    assert maps["b12_swir2"][16, 16] == pytest.approx(2.5, abs=1e-6)
    assert maps["sat_swir"][16, 16] == 1.0
    assert maps["swir_nir_ratio_12_8a"][18, 18] == pytest.approx(100.0, abs=1e-6)
    assert maps["swir_diff_12_11"][16, 16] == pytest.approx(1.3, abs=1e-5)
    assert maps["swir_nir_diff_12_8a"][16, 16] == pytest.approx(2.3, abs=1e-5)

    # Neighbor (10, 11) must NOT see invalid B12=2.0 or ratio=100.0 from invalid (10, 10)
    assert maps["b12_3x3_max"][10, 11] == pytest.approx(0.1, abs=1e-6)
    assert maps["b12_local_contrast_15x15"][10, 11] == pytest.approx(0.0, abs=1e-6)
    assert maps["ratio_12_8a_local_contrast_15x15"][10, 11] == pytest.approx(0.0, abs=1e-6)

    # Hand-check central-diff gradient magnitude & 4-neighbor Laplacian around isolated spike (16, 16)
    # Surrounding valid background is 0.1; (16, 16) is 2.5.
    # At (16, 17): left=(16,16)=2.5, right=(16,18)=0.1 -> dx=0.5*(0.1-2.5)=-1.2, dy=0 -> grad=1.2
    # At (16, 16): up=down=left=right=0.1 -> lap = |4*0.1 - 4*2.5| = 9.6
    assert maps["b12_grad_energy"][16, 17] == pytest.approx(1.2, abs=1e-5)
    assert maps["b12_laplacian_energy"][16, 16] == pytest.approx(9.6, abs=1e-5)

    # Bit-for-bit parity between batch compute, single-map compute, and sparse coord extraction
    batch_maps = compute_batch_physics_and_texture_maps([rad], use_cuda=torch.cuda.is_available())[0]
    for fname in M1_FEATURE_NAMES:
        np.testing.assert_array_equal(batch_maps[fname], maps[fname])

    vr, vc = np.nonzero(rad.valid_mask)
    sub_idx = np.arange(0, len(vr), 7)  # sparse (< H*W/8) subset including fire & neighbor pixels
    rr = np.unique(np.concatenate([vr[sub_idx], np.array([16, 18, 10], dtype=np.int64)]))
    cc = np.unique(np.concatenate([vc[sub_idx], np.array([16, 18, 11], dtype=np.int64)]))
    # Filter to valid pairs
    pair_r, pair_c = [], []
    for r_i in rr:
        for c_i in cc:
            if rad.valid_mask[r_i, c_i] and len(pair_r) < 50:
                pair_r.append(r_i)
                pair_c.append(c_i)
    pr = np.asarray(pair_r, dtype=np.int64)
    pc = np.asarray(pair_c, dtype=np.int64)
    sparse = extract_physics_and_texture_at_coords(rad, pr, pc, require_valid=True)
    for fname in M1_FEATURE_NAMES:
        np.testing.assert_array_equal(sparse[fname], maps[fname][pr, pc])

    # Reject invalid NO_DATA coords and non-finite inputs
    with pytest.raises(ValueError, match="NO_DATA"):
        extract_physics_and_texture_at_coords(rad, np.array([10]), np.array([10]), require_valid=True)

    bad_rad = RadiometryResult(
        reflectance=np.full((8, 8, 3), np.nan, dtype=np.float32),
        valid_mask=np.ones((8, 8), dtype=bool),
        sat_swir=np.zeros((8, 8), dtype=bool),
        has_nan=True,
        has_inf=False,
    )
    with pytest.raises(ValueError, match="Non-finite"):
        compute_physics_and_texture_maps(bad_rad)

    mat = build_feature_matrix_at_mask(maps, rad.valid_mask, M1_FEATURE_NAMES)
    assert mat.shape == (int(rad.valid_mask.sum()), 13)
    assert mat.dtype == np.float32


def test_build_fold_feature_parquets_end_to_end_and_leakage_guards(tmp_path: Path) -> None:
    cfg = load_config("configs/m4_hybrid.yaml")
    cfg_m1 = load_config("configs/m1_tabular.yaml")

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
            "valid_pixels": 32 * 32,
        }
        for t in tiles
    ]
    manifest = build_fusioka_split_manifest(tile_stats, cfg)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    rng = np.random.default_rng(7)
    idx_rows = []
    for t in tiles:
        arr = rng.integers(800, 1500, size=(32, 32, 6), dtype=np.uint16)
        ann = np.zeros((32, 32), dtype=np.uint8)
        if t not in zero_fire:
            arr[10, 10:12, 5] = 22000
            ann[10, 10:12] = 1
        arr[20:25, 20:25, 5] = 3500
        arr[20:25, 20:25, 3] = 2500  # hard clutter
        stem = f"{t}_20200801T000000_20m_stack_p00001"
        img_p = imgs_dir / f"{stem}.tif"
        ann_p = anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p00001.tif"
        tifffile.imwrite(img_p, arr)
        tifffile.imwrite(ann_p, ann)

        rad = process_fusioka_l1c(extract_core_bands(arr))
        r12, r8a = rad.reflectance[:, :, 0], rad.reflectance[:, :, 2]
        hard_m = rad.valid_mask & (ann == 0) & (r12 >= 0.25) & ((r12 / (r8a + 1e-8)) < 2.0)
        hard_px = int(hard_m.sum())
        fire_px = int((ann == 1).sum())
        idx_rows.append(
            {
                "patch_id": stem,
                "tile_id": t,
                "cluster_id": manifest["tile_to_cluster"][t],
                "outer_fold": manifest["tile_to_fold"][t],
                "valid_pixels": 32 * 32,
                "fire_pixels": fire_px,
                "sat_pixels": 0,
                "hard_clutter_pixels": hard_px,
                "ordinary_bg_pixels": 32 * 32 - fire_px - hard_px,
                "img_rel_path": img_p.relative_to(tmp_path).as_posix(),
                "ann_rel_path": ann_p.relative_to(tmp_path).as_posix(),
            }
        )

    feat_dir = tmp_path / "data" / "features"
    feat_dir.mkdir(parents=True)
    pd.DataFrame(idx_rows).to_csv(feat_dir / "fusioka_patch_index.csv", index=False)

    # Create synthetic Phase 2 M2 OOF Parquet for fold 0 using exact D-03 sampling plan
    from src.models.m2_unet import plan_d03_patch_samples

    tr_recs = [r for r in idx_rows if int(r["outer_fold"]) != 0]
    plan0 = plan_d03_patch_samples(tr_recs, seed=42, outer_fold=0, background_ratio_per_pos=20)
    rec_by_pid = {r["patch_id"]: r for r in tr_recs}
    inner_map = manifest["inner_4fold_splits"]["0"]

    oof_rows = []
    for r in tr_recs:
        pid = r["patch_id"]
        arr = tifffile.imread(tmp_path / r["img_rel_path"])
        ann = tifffile.imread(tmp_path / r["ann_rel_path"])
        rad = process_fusioka_l1c(extract_core_bands(arr))
        r12, r8a = rad.reflectance[:, :, 0], rad.reflectance[:, :, 2]
        hard_m = rad.valid_mask & (ann == 0) & (r12 >= 0.25) & ((r12 / (r8a + 1e-8)) < 2.0)
        ord_m = rad.valid_mask & (ann == 0) & (~hard_m)
        inf_k = inner_map[r["cluster_id"]]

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
    preds_dir.mkdir(parents=True)
    oof_cols = [
        "patch_id", "tile_id", "cluster_id", "outer_fold", "inner_fold", "source_model_id",
        "row", "col", "label", "stratum", "p_dl", "dl_logit", "h_dl_entropy", "p_dl_3x3_mean", "p_dl_9x9_max",
    ]
    oof_df = pd.DataFrame(oof_rows, columns=oof_cols)
    oof_df.to_parquet(preds_dir / "m2_oof_dl_spatial_fold0.parquet", index=False)

    cfg_tmp = json.loads(json.dumps(cfg))
    cfg_tmp["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
    cfg_tmp["paths"]["tables_dir"] = str(tables_dir)
    cfg_tmp["paths"]["predictions_dir"] = str(preds_dir)
    cfg_tmp["paths"]["features_dir"] = str(feat_dir)
    cfg_tmp["datasets"]["fusioka_s2"]["expected_patches"] = len(tiles)
    cfg_tmp["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(tiles)
    cfg_tmp["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(r["fire_pixels"] for r in idx_rows)

    cfg_m1_tmp = json.loads(json.dumps(cfg_m1))
    res = build_fold_feature_parquets(
        folds=[0], cfg_m4=cfg_tmp, cfg_m1=cfg_m1_tmp, repo_root=tmp_path, num_workers=1, rebuild=True
    )
    assert res["total_features_dir_mb"] < 2048.0
    m1_audit = validate_feature_parquet(
        feat_dir / "m1_train_fold0.parquet",
        expected_features=M1_FEATURE_NAMES,
        outer_fold=0,
        manifest=manifest,
        require_source_model_id=False,
    )
    m4_audit = validate_feature_parquet(
        feat_dir / "m4_train_fold0.parquet",
        expected_features=M4_FEATURE_NAMES,
        outer_fold=0,
        manifest=manifest,
        require_source_model_id=True,
    )
    assert m1_audit["rows"] == m4_audit["rows"] == len(oof_df)

    # A verified input signature reuses both tables; a changed Phase 2 OOF input invalidates M4 only.
    warm_cache = build_fold_feature_parquets(
        folds=[0],
        cfg_m4=cfg_tmp,
        cfg_m1=cfg_m1_tmp,
        repo_root=tmp_path,
        num_workers=1,
        rebuild=False,
    )
    assert warm_cache["cache_decisions"]["0"] == {"m1": "reused", "m4": "reused"}

    oof_path = preds_dir / "m2_oof_dl_spatial_fold0.parquet"
    changed_oof = pd.read_parquet(oof_path)
    changed_oof.loc[0, "p_dl"] = float(changed_oof.loc[0, "p_dl"]) - 0.01
    changed_oof.to_parquet(oof_path, index=False)
    changed_input = build_fold_feature_parquets(
        folds=[0],
        cfg_m4=cfg_tmp,
        cfg_m1=cfg_m1_tmp,
        repo_root=tmp_path,
        num_workers=1,
        rebuild=False,
    )
    assert changed_input["cache_decisions"]["0"] == {"m1": "reused", "m4": "rebuilt"}

    feature_manifest_path = feat_dir / "feature_store_manifest.json"
    feature_manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    del feature_manifest["folds"]["0"]["cache_signatures"]["m1"]
    feature_manifest_path.write_text(json.dumps(feature_manifest), encoding="utf-8")
    missing_signature = build_fold_feature_parquets(
        folds=[0],
        cfg_m4=cfg_tmp,
        cfg_m1=cfg_m1_tmp,
        repo_root=tmp_path,
        num_workers=1,
        rebuild=False,
    )
    assert missing_signature["cache_decisions"]["0"] == {"m1": "rebuilt", "m4": "reused"}

    # Corrupt outer_test leakage in m1_train_fold0 -> validator must fail
    bad_df = pd.read_parquet(feat_dir / "m1_train_fold0.parquet")
    test_tile = next(t for t, f in manifest["tile_to_fold"].items() if int(f) == 0)
    bad_df.loc[0, "tile_id"] = test_tile
    bad_pq = tmp_path / "bad_leak.parquet"
    bad_df.to_parquet(bad_pq, index=False)
    with pytest.raises(ValueError, match="leaked outer_test"):
        validate_feature_parquet(
            bad_pq, expected_features=M1_FEATURE_NAMES, outer_fold=0, manifest=manifest
        )


def test_even_or_nonpositive_contrast_window_rejected() -> None:
    arr = np.full((16, 16), 0.1, dtype=np.float32)
    with pytest.raises(ValueError, match="positive odd integer"):
        fast_median_2d(arr, size=14)
    with pytest.raises(ValueError, match="positive odd integer"):
        fast_median_2d(arr, size=0)

    core_dn = np.full((16, 16, 3), 1000, dtype=np.uint16)
    rad = process_fusioka_l1c(core_dn)
    with pytest.raises(ValueError, match="positive odd integer"):
        compute_physics_and_texture_maps(rad, local_contrast_window=14)


def test_validate_feature_parquet_label_stratum_and_m1_skip_guard(tmp_path: Path) -> None:
    from src.models.m2_unet import plan_d03_patch_samples

    cfg = load_config("configs/m4_hybrid.yaml")
    cfg_m1 = load_config("configs/m1_tabular.yaml")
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
    manifest = build_fusioka_split_manifest(tile_stats, cfg)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    idx_rows = []
    for t in tiles:
        arr = np.full((16, 16, 6), 1000, dtype=np.uint16)
        ann = np.zeros((16, 16), dtype=np.uint8)
        if t not in zero_fire:
            arr[6, 6:8, 5] = 20000
            ann[6, 6:8] = 1
        arr[2:4, 2:4, 5] = 3500
        arr[2:4, 2:4, 3] = 2500
        stem = f"{t}_20200801T000000_20m_stack_p00001"
        img_p = imgs_dir / f"{stem}.tif"
        ann_p = anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p00001.tif"
        tifffile.imwrite(img_p, arr)
        tifffile.imwrite(ann_p, ann)
        rad = process_fusioka_l1c(extract_core_bands(arr))
        r12, r8a = rad.reflectance[:, :, 0], rad.reflectance[:, :, 2]
        hard_m = rad.valid_mask & (ann == 0) & (r12 >= 0.25) & ((r12 / (r8a + 1e-8)) < 2.0)
        hard_px = int(hard_m.sum())
        fire_px = int((ann == 1).sum())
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
                "img_rel_path": img_p.relative_to(tmp_path).as_posix(),
                "ann_rel_path": ann_p.relative_to(tmp_path).as_posix(),
            }
        )

    feat_dir = tmp_path / "data" / "features"
    feat_dir.mkdir(parents=True)
    pd.DataFrame(idx_rows).to_csv(feat_dir / "fusioka_patch_index.csv", index=False)

    tr_recs = [r for r in idx_rows if int(r["outer_fold"]) != 0]
    plan0 = plan_d03_patch_samples(tr_recs, seed=42, outer_fold=0, background_ratio_per_pos=20)
    in_map = manifest["inner_4fold_splits"]["0"]
    oof_rows = []
    for r in tr_recs:
        pid = r["patch_id"]
        arr = tifffile.imread(tmp_path / r["img_rel_path"])
        ann = tifffile.imread(tmp_path / r["ann_rel_path"])
        rad = process_fusioka_l1c(extract_core_bands(arr))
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
    preds_dir.mkdir(parents=True)
    oof_cols = [
        "patch_id", "tile_id", "cluster_id", "outer_fold", "inner_fold", "source_model_id",
        "row", "col", "label", "stratum", "p_dl", "dl_logit", "h_dl_entropy", "p_dl_3x3_mean", "p_dl_9x9_max",
    ]
    pd.DataFrame(oof_rows, columns=oof_cols).to_parquet(
        preds_dir / "m2_oof_dl_spatial_fold0.parquet", index=False
    )

    cfg_tmp = json.loads(json.dumps(cfg))
    cfg_tmp["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
    cfg_tmp["paths"]["tables_dir"] = str(tables_dir)
    cfg_tmp["paths"]["predictions_dir"] = str(preds_dir)
    cfg_tmp["paths"]["features_dir"] = str(feat_dir)
    cfg_tmp["datasets"]["fusioka_s2"]["expected_patches"] = len(tiles)
    cfg_tmp["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = len(tiles)
    cfg_tmp["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(r["fire_pixels"] for r in idx_rows)
    cfg_m1_tmp = json.loads(json.dumps(cfg_m1))

    build_fold_feature_parquets(
        folds=[0], cfg_m4=cfg_tmp, cfg_m1=cfg_m1_tmp, repo_root=tmp_path, num_workers=1, rebuild=True
    )
    m1_pq = feat_dir / "m1_train_fold0.parquet"
    m1_orig = pd.read_parquet(m1_pq)
    orig_len = len(m1_orig)

    # 1. Invalid label outside {0, 1}
    bad_lbl = m1_orig.copy()
    bad_lbl.loc[0, "label"] = 2
    bad_lbl.to_parquet(tmp_path / "bad_lbl.parquet", index=False)
    with pytest.raises(ValueError, match="invalid label"):
        validate_feature_parquet(
            tmp_path / "bad_lbl.parquet", expected_features=M1_FEATURE_NAMES, outer_fold=0, manifest=manifest
        )

    # 2. Unknown stratum
    bad_str = m1_orig.copy()
    bad_str.loc[0, "stratum"] = "bogus_stratum"
    bad_str.to_parquet(tmp_path / "bad_str.parquet", index=False)
    with pytest.raises(ValueError, match="unknown stratum"):
        validate_feature_parquet(
            tmp_path / "bad_str.parquet", expected_features=M1_FEATURE_NAMES, outer_fold=0, manifest=manifest
        )

    # 3. Label / stratum mismatch (fire_pos with label 0)
    bad_mix = m1_orig.copy()
    pos_mask = bad_mix["stratum"] == "fire_pos"
    assert pos_mask.any()
    bad_mix.loc[pos_mask, "label"] = 0
    bad_mix.to_parquet(tmp_path / "bad_mix.parquet", index=False)
    with pytest.raises(ValueError, match="fire_pos rows with label != 1"):
        validate_feature_parquet(
            tmp_path / "bad_mix.parquet", expected_features=M1_FEATURE_NAMES, outer_fold=0, manifest=manifest
        )

    # 4. Truncate m1_train_fold0 by 1 negative row while leaving m4_train_fold0 intact -> rebuild=False must NOT skip!
    bg_drop_idx = m1_orig.index[m1_orig["label"] == 0][-1]
    m1_orig.drop(index=bg_drop_idx).reset_index(drop=True).to_parquet(m1_pq, index=False)
    assert len(pd.read_parquet(m1_pq)) == orig_len - 1
    build_fold_feature_parquets(
        folds=[0], cfg_m4=cfg_tmp, cfg_m1=cfg_m1_tmp, repo_root=tmp_path, num_workers=1, rebuild=False
    )
    assert len(pd.read_parquet(m1_pq)) == orig_len
