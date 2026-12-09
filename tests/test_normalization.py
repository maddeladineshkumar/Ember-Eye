"""Tests for fold-isolated 3-band radiometric normalization and Chan float64 accumulation."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import tifffile

from src.data.normalization import (
    STAT_PROFILE_FUSIOKA_3BAND,
    _ChanBandAccumulator,
    apply_zscore_normalization,
    compute_all_fold_normalization_stats,
    compute_stats_from_patch_paths,
    load_fold_normalization_stats,
    persist_normalization_stats,
)
from src.data.splits import build_fusioka_split_manifest, export_split_artifacts
from src.utils.config import load_config


def test_chan_accumulator_matches_exact_float64_numpy() -> None:
    rng = np.random.default_rng(123)
    chunks = [rng.uniform(0.0, 5.5, size=(n, 3)).astype(np.float32) for n in (17, 1, 503, 128)]
    acc = _ChanBandAccumulator()
    for ch in chunks:
        acc.update_pixels(ch)
    res = acc.finalize(min_std_floor=1e-6)

    merged = np.concatenate(chunks, axis=0).astype(np.float64)
    exp_mean = merged.mean(axis=0)
    exp_std = np.maximum(merged.std(axis=0, ddof=0), 1e-6)
    exp_min = merged.min(axis=0)
    exp_max = merged.max(axis=0)

    for idx, band in enumerate(("B12", "B11", "B8A")):
        assert res[band]["mean"] == pytest.approx(exp_mean[idx], abs=1e-12)
        assert res[band]["std"] == pytest.approx(exp_std[idx], abs=1e-12)
        assert res[band]["min_val"] == pytest.approx(exp_min[idx], abs=1e-12)
        assert res[band]["max_val"] == pytest.approx(exp_max[idx], abs=1e-12)
        assert res[band]["valid_pixel_count"] == merged.shape[0]


def test_std_floor_nodata_exclusion_and_unclipped_reflectance(tmp_path: Path) -> None:
    # Patch 1: constant valid value R=[0.2, 0.2, 0.2] + partial NO_DATA [5000, 0, 3000]
    p1 = tmp_path / "p1.tif"
    arr1 = np.zeros((4, 4, 6), dtype=np.uint16)
    arr1[:, :, 5] = 2000  # B12 -> 0.2
    arr1[:, :, 4] = 2000  # B11 -> 0.2
    arr1[:, :, 3] = 2000  # B8A -> 0.2
    # Inject partial NO_DATA in corner (must be completely excluded!)
    arr1[0, 0, 5] = 50000
    arr1[0, 0, 4] = 0
    arr1[0, 0, 3] = 30000
    tifffile.imwrite(p1, arr1)

    stats_const = compute_stats_from_patch_paths([p1], min_std_floor=1e-6)
    for band in ("B12", "B11", "B8A"):
        assert stats_const[band]["valid_pixel_count"] == 15
        assert stats_const[band]["mean"] == pytest.approx(0.2, abs=1e-7)
        assert stats_const[band]["std"] == pytest.approx(1e-6, abs=1e-12)
        assert stats_const[band]["min_val"] == pytest.approx(0.2, abs=1e-7)
        assert stats_const[band]["max_val"] == pytest.approx(0.2, abs=1e-7)

    # Patch 2: unclipped intense fire core R_B12=2.5 (DN=25000 > 10000)
    p2 = tmp_path / "p2.tif"
    arr2 = np.full((2, 2, 6), 1000, dtype=np.uint16)
    arr2[0, 0, 5] = 25000  # B12 = 2.5 (unclipped!)
    tifffile.imwrite(p2, arr2)

    stats_unclipped = compute_stats_from_patch_paths([p2], min_std_floor=1e-6)
    assert stats_unclipped["B12"]["max_val"] == pytest.approx(2.5, abs=1e-6)
    assert stats_unclipped["B12"]["mean"] == pytest.approx((2.5 + 0.3) / 4.0, abs=1e-6)


def test_apply_zscore_normalization_and_validation() -> None:
    refl = np.array(
        [
            [[2.5, 0.5, 0.2], [0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    valid = np.array([[True, False]], dtype=bool)
    mean = np.array([0.5, 0.25, 0.1], dtype=np.float32)
    std = np.array([0.5, 0.25, 0.1], dtype=np.float32)

    norm = apply_zscore_normalization(refl, mean, std, valid_mask=valid)
    assert norm.dtype == np.float32
    # Unclipped R=2.5 preserved through z-score: (2.5 - 0.5)/0.5 = 4.0
    assert norm[0, 0, 0] == pytest.approx(4.0, abs=1e-5)
    assert norm[0, 0, 1] == pytest.approx(1.0, abs=1e-5)
    assert norm[0, 0, 2] == pytest.approx(1.0, abs=1e-5)
    # Invalid NO_DATA pixel zeroed
    assert np.all(norm[0, 1] == 0.0)

    with pytest.raises(ValueError, match="1e-6"):
        apply_zscore_normalization(refl, mean, np.array([0.5, 1e-8, 0.1]), valid_mask=valid)


def test_fold_isolation_excludes_outer_test_and_external_sets(tmp_path: Path) -> None:
    cfg = load_config()
    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T43TGH", "T21WXU", "T30PYB"}
    tile_stats = []
    for idx, t in enumerate(tiles):
        is_zf = t in zero_fire
        tile_stats.append(
            {
                "tile_id": t,
                "fire_pixels": 0 if is_zf else (idx + 1) * 10,
                "fire_patches": 0 if is_zf else 1,
                "total_patches": 1,
                "valid_patches": 1,
                "jointly_valid_patches": 1,
                "valid_pixels": 64,
            }
        )

    manifest = build_fusioka_split_manifest(tile_stats, cfg)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    # Fold 0 tiles get extreme DN=65535 (R=6.5535); folds 1..4 get constant DN=1000 (R=0.1)
    fold0_tiles = {t for t, f in manifest["tile_to_fold"].items() if int(f) == 0}
    for t in tiles:
        dn_val = 65535 if t in fold0_tiles else 1000
        img = np.full((8, 8, 6), dn_val, dtype=np.uint16)
        ann = np.zeros((8, 8), dtype=np.uint8)
        if t not in zero_fire:
            ann[0, 0] = 1
        tifffile.imwrite(imgs_dir / f"{t}_20200801T000000_20m_stack_p00001.tif", img)
        tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p00001.tif", ann)

    cfg_tmp = json.loads(json.dumps(cfg))
    cfg_tmp["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
    cfg_tmp["paths"]["tables_dir"] = str(tables_dir)
    cfg_tmp["paths"]["registry_db"] = str(tmp_path / "data" / "reg.db")
    cfg_tmp["datasets"]["fusioka_s2"]["expected_patches"] = len(tiles)

    rows, _ = compute_all_fold_normalization_stats(
        cfg_tmp,
        manifest=manifest,
        repo_root=tmp_path,
        write_patch_index=True,
        patch_index_path=tmp_path / "data" / "features" / "idx.csv",
    )
    assert len(rows) == 15

    # For fold_id == 0, outer_train is strictly folds 1..4 (all DN=1000 -> R=0.1)!
    # If ANY outer_test pixel from fold 0 leaked in, mean/max_val would jump >> 0.1!
    f0_rows = [r for r in rows if r["fold_id"] == 0]
    assert len(f0_rows) == 3
    for r in f0_rows:
        assert r["mean"] == pytest.approx(0.1, abs=1e-7)
        assert r["max_val"] == pytest.approx(0.1, abs=1e-7)
        assert r["std"] == pytest.approx(1e-6, abs=1e-12)
        assert r["computed_from_split"] == "outer_train"

    # For fold_id == 1, outer_train includes fold 0 (DN=65535) so max_val == 6.5535!
    f1_rows = [r for r in rows if r["fold_id"] == 1]
    assert all(r["max_val"] == pytest.approx(6.5535, abs=1e-4) for r in f1_rows)

    db_path = tmp_path / "data" / "reg.db"
    persist_normalization_stats(rows, db_path, repo_root=tmp_path)
    mean0, std0 = load_fold_normalization_stats(db_path, 0, stat_profile=STAT_PROFILE_FUSIOKA_3BAND)
    np.testing.assert_allclose(mean0, np.array([0.1, 0.1, 0.1], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(std0, np.array([1e-6, 1e-6, 1e-6], dtype=np.float32), atol=1e-9)

    with sqlite3.connect(db_path) as conn:
        assert int(conn.execute("SELECT COUNT(*) FROM normalization_stats;").fetchone()[0]) == 15
