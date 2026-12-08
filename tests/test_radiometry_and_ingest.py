"""Unit and integration tests for Phase 1 radiometry, saturation, masking, checksums, and ingestion."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from src.data.ingest import (
    ARCHIVE_SOURCE_STATE,
    _reconcile_counts,
    _verify_archive_downloads_absent,
    compute_aggregate_sha256,
    compute_file_sha256,
)
from src.data.radiometry import (
    extract_core_bands,
    process_calfire_l2a,
    process_fusioka_l1c,
    validate_label_values,
)
from src.utils.config import REPO_ROOT


def test_extract_core_bands_order_and_bounds() -> None:
    arr = np.arange(8 * 8 * 6, dtype=np.uint16).reshape(8, 8, 6)
    core = extract_core_bands(arr, (5, 4, 3))
    assert core.shape == (8, 8, 3)
    assert core.dtype == np.uint16
    assert np.array_equal(core[:, :, 0], arr[:, :, 5])  # B12
    assert np.array_equal(core[:, :, 1], arr[:, :, 4])  # B11
    assert np.array_equal(core[:, :, 2], arr[:, :, 3])  # B8A

    with pytest.raises(ValueError, match="Expected 3D"):
        extract_core_bands(np.zeros((8, 8), dtype=np.uint16))
    with pytest.raises(ValueError, match="out of bounds"):
        extract_core_bands(arr, (5, 4, 6))


def test_fusioka_l1c_prescaling_masks_unclipped_reflectance_and_saturation() -> None:
    core_dn = np.array(
        [
            [
                [1000, 1000, 1000],      # normal valid pixel: R = [0.1, 0.1, 0.1]
                [5000, 0, 3000],         # partial NO_DATA (B11 == 0): invalid!
                [0, 0, 0],               # full NO_DATA: invalid!
            ],
            [
                [25000, 8000, 2000],     # intense fire B12=2.5 (unclipped), B11=0.8 -> not dual-sat
                [10000, 10000, 1500],    # R_B11>=1.0 & R_B12>=1.0 -> dual sat_swir=True
                [65535, 500, 1000],      # B12 raw DN ceiling -> sat_swir=True
            ],
            [
                [500, 65535, 1000],      # B11 raw DN ceiling -> sat_swir=True
                [12000, 9999, 2000],     # B11=0.9999 < 1.0 -> sat_swir=False
                [9999, 12000, 2000],     # B12=0.9999 < 1.0 -> sat_swir=False
            ],
        ],
        dtype=np.uint16,
    )
    res = process_fusioka_l1c(core_dn)
    assert res.reflectance.dtype == np.float32
    assert not res.has_nan
    assert not res.has_inf

    expected_valid = np.array(
        [
            [True, False, False],
            [True, True, True],
            [True, True, True],
        ]
    )
    assert np.array_equal(res.valid_mask, expected_valid)

    # No upper clipping at 1.0
    assert res.reflectance[1, 0, 0] == pytest.approx(2.5, abs=1e-6)
    assert res.reflectance[1, 2, 0] == pytest.approx(6.5535, abs=1e-5)

    expected_sat = np.array(
        [
            [False, False, False],
            [False, True, True],
            [True, False, False],
        ]
    )
    assert np.array_equal(res.sat_swir, expected_sat)

    with pytest.raises(TypeError, match="uint16"):
        process_fusioka_l1c(core_dn.astype(np.float32))


def test_calfire_l2a_stretch_saturation_and_ignore_mask() -> None:
    u8_img = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [128, 254, 100]],
        ],
        dtype=np.uint8,
    )
    mask = np.array([[1, 0], [255, 0]], dtype=np.uint8)
    res = process_calfire_l2a(u8_img, mask)
    assert res.reflectance.dtype == np.float32
    assert not res.has_nan and not res.has_inf
    assert res.reflectance[0, 0, 0] == pytest.approx(0.60, abs=1e-6)
    assert res.reflectance[0, 1, 1] == pytest.approx(0.50, abs=1e-6)
    assert res.reflectance[1, 0, 2] == pytest.approx(0.45, abs=1e-6)
    assert np.array_equal(res.sat_swir, np.array([[True, True], [False, False]]))
    assert np.array_equal(res.valid_mask, np.array([[True, True], [False, True]]))

    bad_mask = np.array([[0, 2], [0, 1]], dtype=np.uint8)
    with pytest.raises(ValueError, match="invalid label values"):
        process_calfire_l2a(u8_img, bad_mask)


def test_validate_label_values_rejects_bad_dtype_or_domain() -> None:
    good = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    validate_label_values(good, {0, 1}, expected_dtype=np.uint8)

    with pytest.raises(TypeError, match="expected dtype"):
        validate_label_values(good, {0, 1}, expected_dtype=np.uint16)

    bad = np.array([[0, 2], [1, 0]], dtype=np.uint8)
    with pytest.raises(ValueError, match="invalid label values"):
        validate_label_values(bad, {0, 1}, expected_dtype=np.uint8)


def test_streaming_sha256_and_aggregate_digest(tmp_path: Path) -> None:
    payload = (b"ConformalFire-MLDL-ChunkCheck-" * 90000)  # > 2.5 MiB
    fpath = tmp_path / "sample.bin"
    fpath.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert compute_file_sha256(fpath, chunk_size=1024 * 1024) == expected

    r1 = [
        {"dataset_id": "ds", "relative_path": "a.tif", "size_bytes": 10, "sha256": "aa" * 32},
        {"dataset_id": "ds", "relative_path": "b.tif", "size_bytes": 20, "sha256": "bb" * 32},
    ]
    r2 = list(reversed(r1))
    assert compute_aggregate_sha256(r1) == compute_aggregate_sha256(r2)
    r3 = [r1[0], {"dataset_id": "ds", "relative_path": "b.tif", "size_bytes": 21, "sha256": "bb" * 32}]
    assert compute_aggregate_sha256(r1) != compute_aggregate_sha256(r3)


def test_archive_check_finds_nested_zip_files(tmp_path: Path) -> None:
    downloads = tmp_path / "downloads"
    nested_archive = downloads / "dataset" / "source.ZIP"
    nested_archive.parent.mkdir(parents=True)
    nested_archive.write_bytes(b"archive")

    assert _verify_archive_downloads_absent(downloads) == "unexpected_zips_present:1"

    nested_archive.unlink()
    assert _verify_archive_downloads_absent(downloads) == ARCHIVE_SOURCE_STATE


def test_phase1_ingested_manifests_and_spot_checksums() -> None:
    inv_path = REPO_ROOT / "data" / "file_inventory_sha256.csv"
    dm_path = REPO_ROOT / "outputs" / "tables" / "dataset_manifest.csv"
    ia_path = REPO_ROOT / "outputs" / "tables" / "ingestion_audit.csv"
    cf_path = REPO_ROOT / "outputs" / "tables" / "calfire_partition_audit.csv"

    assert inv_path.is_file()
    assert dm_path.is_file()
    assert ia_path.is_file()
    assert cf_path.is_file()

    audit_df = pd.read_csv(ia_path)
    assert (audit_df["status"] == "PASS").all(), f"Failed audit checks:\n{audit_df[audit_df['status'] != 'PASS']}"

    dm_df = pd.read_csv(dm_path).set_index("dataset_id")
    assert (dm_df["archive_source_state"] == ARCHIVE_SOURCE_STATE).all()
    assert (dm_df["nan_inf_count"] == 0).all()

    assert int(dm_df.loc["fusioka_s2", "observed_unit_count"]) == 12584
    assert int(dm_df.loc["fusioka_s2", "observed_valid_count"]) == 11983
    assert int(dm_df.loc["fusioka_s2", "observed_jointly_valid_count"]) == 11978
    assert int(dm_df.loc["fusioka_s2", "observed_fire_units"]) == 387
    assert int(dm_df.loc["fusioka_s2", "observed_fire_pixels"]) == 19274
    assert int(dm_df.loc["fusioka_s2", "sat_swir_pixel_count"]) == 2835

    assert int(dm_df.loc["fusioka_seamlines", "observed_unit_count"]) == 1278
    assert int(dm_df.loc["fusioka_seamlines", "sat_swir_pixel_count"]) == 716

    assert int(dm_df.loc["calfire_s2_25fires", "observed_unit_count"]) == 2148
    assert int(dm_df.loc["calfire_s2_25fires", "observed_fire_pixels"]) == 431427

    inv_df = pd.read_csv(inv_path)
    assert len(inv_df) == 62946 + 5112 + 4535

    # Recompute SHA-256 on concrete files from all 3 datasets against inventory.
    spot_files = [
        ("fusioka_s2", "gdal_croped_full/imgs_256_with_nodata/T12TUQ_20200813T181931_20m_stack_p00050.tif"),
        ("fusioka_s2", "scenes/stack_20m/T12TUQ_20200813T181931_20m_stack.tif"),
        ("fusioka_seamlines", "gdal_patches_441/T01UGT_20200801T224541_b12b11b8a_p00065.tif"),
        ("calfire_s2_25fires", "images/antelope_2021-08-02_r0c1.png"),
        ("calfire_s2_25fires", "analyst_review/hand_masks/caldwell_2020-07-23_r0c0.png"),
    ]
    inv_idx = inv_df.set_index(["dataset_id", "relative_path"])
    for ds_id, rel in spot_files:
        row = inv_idx.loc[(ds_id, rel)]
        fpath = REPO_ROOT / "data" / "raw" / ds_id / rel
        assert fpath.stat().st_size == int(row["size_bytes"])
        assert compute_file_sha256(fpath) == str(row["sha256"])

    # Verify independent hand-checked sat_swir counts on p00028, p00049, p00050
    for suffix, exp_sat in (("p00028", 18), ("p00049", 18), ("p00050", 11)):
        p = (
            REPO_ROOT
            / "data"
            / "raw"
            / "fusioka_s2"
            / "gdal_croped_full"
            / "imgs_256_with_nodata"
            / f"T12TUQ_20200813T181931_20m_stack_{suffix}.tif"
        )
        core = extract_core_bands(tifffile.imread(p))
        rad = process_fusioka_l1c(core)
        assert int(rad.sat_swir.sum()) == exp_sat

    # Verify full 26-check audit coverage including CalFire partitions and Seamlines valid counts
    assert len(audit_df) == 26
    assert (
        audit_df.set_index(["dataset_id", "check_name"]).loc[("calfire_s2_25fires", "partition_chip_counts"), "observed_value"]
        == "1470/246/432"
    )


def test_reconcile_counts_stops_on_mismatch() -> None:
    from src.utils.config import load_config

    cfg = load_config()
    good_f = {
        "observed_tiles": 26,
        "observed_fire_tiles": 22,
        "observed_zero_fire_tiles": ["T19FDA", "T21WXU", "T30PYB", "T43TGH"],
        "observed_unit_count": 12584,
        "observed_valid_count": 11983,
        "observed_jointly_valid_count": 11978,
        "observed_fire_units": 387,
        "observed_fire_pixels": 19274,
        "nan_inf_count": 0,
    }
    good_s = {
        "observed_unit_count": 1278,
        "observed_valid_count": 1278,
        "observed_jointly_valid_count": 1278,
        "observed_fire_units": 0,
        "nan_inf_count": 0,
    }
    good_c = {
        "observed_fires": 25,
        "partition_fire_counts": {"train": 18, "val": 3, "test": 4},
        "observed_unit_count": 2148,
        "partition_chip_counts": {"train": 1470, "val": 246, "test": 432},
        "observed_fire_units": 841,
        "observed_fire_pixels": 431427,
        "test_incidents": ["CALDWELL", "Hopkins", "Slater", "Windy"],
        "test_chips_count": 432,
        "human_reviewed_test_chips": 233,
        "analyst_nonempty_masks_count": 55,
        "nan_inf_count": 0,
    }
    rows = _reconcile_counts(cfg, good_f, good_s, good_c)
    assert len(rows) == 26
    assert all(r["status"] == "PASS" for r in rows)

    bad_c = dict(good_c, partition_chip_counts={"train": 1400, "val": 316, "test": 432})
    with pytest.raises(RuntimeError, match="partition_chip_counts"):
        _reconcile_counts(cfg, good_f, good_s, bad_c)
