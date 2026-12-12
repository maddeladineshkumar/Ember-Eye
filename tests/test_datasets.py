"""Tests for native 20 m PyTorch datasets, discrete D4 transforms, and balanced sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.datasets import (
    CalFireTestDataset,
    FusiokaS2Dataset,
    SeamlinesDataset,
    apply_d4_transform,
    sample_balanced_epoch_patches,
)
from src.utils.config import load_config


def test_d4_transforms_preserve_exact_pixels_and_alignment() -> None:
    rng = np.random.default_rng(7)
    img = rng.normal(size=(8, 8, 3)).astype(np.float32)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[1, 2] = 1
    mask[2, 3] = 1  # 2-px diagonal tiny fire
    valid = np.ones((8, 8), dtype=bool)
    valid[0, 7] = False
    img[0, 7, :] = 0.0

    orig_sorted_b12 = np.sort(img[:, :, 0].ravel())
    orig_fire_vals = np.sort(img[mask == 1, 0])

    for fh in (False, True):
        for fv in (False, True):
            for rk in (0, 1, 2, 3):
                im_t, m_t, v_t = apply_d4_transform(
                    img, mask, valid, flip_h=fh, flip_v=fv, rot_k=rk, channel_first=False
                )
                assert m_t is not None and v_t is not None
                assert im_t.flags["C_CONTIGUOUS"]
                assert int(m_t.sum()) == 2
                assert int((~v_t).sum()) == 1
                # Exact pixel value conservation (zero interpolation smearing!)
                np.testing.assert_array_equal(np.sort(im_t[:, :, 0].ravel()), orig_sorted_b12)
                np.testing.assert_array_equal(np.sort(im_t[m_t == 1, 0]), orig_fire_vals)
                # Invalid zeroed pixel stays aligned with ~v_t
                assert np.all(im_t[~v_t] == 0.0)

    with pytest.raises(ValueError, match="rot_k"):
        apply_d4_transform(img, mask, valid, rot_k=4)


def test_balanced_epoch_sampling_ratios_determinism_and_fallback() -> None:
    records = []
    # 4 valid fire patches, 10 clutter bg patches, 10 ordinary bg patches, 2 zero-valid patches
    for i in range(4):
        records.append(
            {
                "patch_id": f"pos_{i:02d}",
                "valid_pixels": 64,
                "fire_pixels": 2,
                "hard_clutter_pixels": 0,
            }
        )
    for i in range(10):
        records.append(
            {
                "patch_id": f"clut_{i:02d}",
                "valid_pixels": 64,
                "fire_pixels": 0,
                "hard_clutter_pixels": 5,
            }
        )
    for i in range(10):
        records.append(
            {
                "patch_id": f"ord_{i:02d}",
                "valid_pixels": 64,
                "fire_pixels": 0,
                "hard_clutter_pixels": 0,
            }
        )
    records.append({"patch_id": "invalid_0", "valid_pixels": 0, "fire_pixels": 0, "hard_clutter_pixels": 0})

    ep0_a = sample_balanced_epoch_patches(records, neg_ratio=3, hard_clutter_fraction=0.5, seed=42, epoch=0)
    ep0_b = sample_balanced_epoch_patches(records, neg_ratio=3, hard_clutter_fraction=0.5, seed=42, epoch=0)
    ep1 = sample_balanced_epoch_patches(records, neg_ratio=3, hard_clutter_fraction=0.5, seed=42, epoch=1)

    assert [r["patch_id"] for r in ep0_a] == [r["patch_id"] for r in ep0_b]
    assert [r["patch_id"] for r in ep0_a] != [r["patch_id"] for r in ep1]
    assert len(ep0_a) == 4 + 12  # 1pos + 3bg
    assert all(int(r["valid_pixels"]) > 0 for r in ep0_a)
    assert sum(1 for r in ep0_a if int(r["fire_pixels"]) > 0) == 4
    assert sum(1 for r in ep0_a if int(r["fire_pixels"]) == 0 and int(r["hard_clutter_pixels"]) > 0) == 6
    assert sum(1 for r in ep0_a if int(r["fire_pixels"]) == 0 and int(r["hard_clutter_pixels"]) == 0) == 6

    # Fallback when ordinary_bg has fewer than half quota (only 2 ordinary_bg vs 6 needed)
    skewed = [r for r in records if not r["patch_id"].startswith("ord_")] + [
        r for r in records if r["patch_id"] in {"ord_00", "ord_01"}
    ]
    ep_skew = sample_balanced_epoch_patches(skewed, neg_ratio=3, hard_clutter_fraction=0.5, seed=42, epoch=0)
    assert len(ep_skew) == 4 + 12
    assert sum(1 for r in ep_skew if int(r["hard_clutter_pixels"]) > 0) == 10
    assert sum(1 for r in ep_skew if int(r["fire_pixels"]) == 0 and int(r["hard_clutter_pixels"]) == 0) == 2


def test_fusioka_seamlines_and_calfire_datasets(tmp_path: Path) -> None:
    cfg = load_config()
    mean = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    std = np.array([0.05, 0.05, 0.05], dtype=np.float32)

    # 1. Fusioka S2 synthetic dataset
    f_img_p = tmp_path / "fusioka_img.tif"
    f_ann_p = tmp_path / "fusioka_ann.tif"
    f_arr = np.full((16, 16, 6), 1000, dtype=np.uint16)
    f_arr[2, 3, 5] = 25000  # fire core B12=2.5 (unclipped)
    f_arr[0, 0, 4] = 0      # partial NO_DATA
    f_ann = np.zeros((16, 16), dtype=np.uint8)
    f_ann[2, 3] = 1
    tifffile.imwrite(f_img_p, f_arr)
    tifffile.imwrite(f_ann_p, f_ann)

    recs = [
        {
            "patch_id": "T12TUQ_p1",
            "tile_id": "T12TUQ",
            "cluster_id": "C_T12TUQ",
            "outer_fold": 0,
            "valid_pixels": 255,
            "fire_pixels": 1,
            "hard_clutter_pixels": 0,
            "img_path": str(f_img_p),
            "ann_path": str(f_ann_p),
        }
    ]
    fds = FusiokaS2Dataset(recs, mean, std, cfg=cfg, augment=True, seed=42, return_aux=True)
    s0 = fds[0]
    assert tuple(s0["image"].shape) == (3, 16, 16)
    assert int(s0["mask"].sum().item()) == 1
    assert int((~s0["valid_mask"]).sum().item()) == 1
    assert torch.isfinite(s0["image"]).all()
    # Unaugmented eval preserves exact fire coordinate & unclipped z-score (2.5 - 0.1)/0.05 = 48.0
    fds_eval = FusiokaS2Dataset(recs, mean, std, cfg=cfg, augment=False, return_aux=True)
    se = fds_eval[0]
    assert se["image"][0, 2, 3].item() == pytest.approx(48.0, abs=1e-4)
    assert torch.all(se["image"][:, 0, 0] == 0.0)
    assert not bool(se["valid_mask"][0, 0].item())

    # 2. Seamlines synthetic dataset (3-band uint16)
    s_img_p = tmp_path / "T01UGT_20200801T224541_b12b11b8a_p00001.tif"
    s_arr = np.full((16, 16, 3), 2000, dtype=np.uint16)
    s_arr[1, 1, 0] = 65535
    tifffile.imwrite(s_img_p, s_arr)
    sds = SeamlinesDataset(mean, std, cfg=cfg, patch_paths=[s_img_p])
    ss = sds[0]
    assert tuple(ss["image"].shape) == (3, 16, 16)
    assert ss["tile_id"] == "T01UGT"
    assert bool(ss["sat_swir"][1, 1].item())
    assert float(ss["mask"].sum().item()) == 0.0

    # 3. CalFire test dataset (stretch [0.60, 0.50, 0.45], ignore==255 preserved, train/val rejected)
    cf_dir = tmp_path / "calfire"
    (cf_dir / "images").mkdir(parents=True)
    (cf_dir / "masks").mkdir(parents=True)
    pd.DataFrame(
        [
            {"fire": "Antelope", "split": "train", "chips": 1, "fire_chips": 0, "fire_px": 0},
            {"fire": "Slater", "split": "test", "chips": 1, "fire_chips": 1, "fire_px": 1},
        ]
    ).to_csv(cf_dir / "partitions.csv", index=False)
    pd.DataFrame(
        [
            {"file_name": "antelope_0.png", "fire": "Antelope", "date": "2021-08-02", "day_of_burn": 1, "fire_px": 0, "nodata_pct": 0.0},
            {"file_name": "slater_0.png", "fire": "Slater", "date": "2020-09-09", "day_of_burn": 1, "fire_px": 1, "nodata_pct": 50.0},
        ]
    ).to_csv(cf_dir / "summary.csv", index=False)

    cf_img = np.zeros((16, 16, 3), dtype=np.uint8)
    cf_img[0, 0] = [255, 128, 0]
    cf_msk = np.zeros((16, 16), dtype=np.uint8)
    cf_msk[0, 0] = 1
    cf_msk[1, 1] = 255  # ignore label
    Image.fromarray(cf_img).save(cf_dir / "images" / "slater_0.png")
    Image.fromarray(cf_msk).save(cf_dir / "masks" / "slater_0.png")
    Image.fromarray(cf_img).save(cf_dir / "images" / "antelope_0.png")
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(cf_dir / "masks" / "antelope_0.png")

    with pytest.raises(ValueError, match="Anti-leakage"):
        CalFireTestDataset(mean, std, cfg=cfg, calfire_dir=cf_dir, split="train")

    cds = CalFireTestDataset(mean, std, cfg=cfg, calfire_dir=cf_dir, split="test")
    assert len(cds) == 1
    cs = cds[0]
    assert cs["tile_id"] == "Slater"
    assert cs["image"][0, 0, 0].item() == pytest.approx((0.60 - 0.1) / 0.05, abs=1e-4)
    assert bool(cs["sat_swir"][0, 0].item())
    assert not bool(cs["valid_mask"][1, 1].item())
    assert float(cs["mask"][1, 1].item()) == 0.0
    assert int(cs["raw_mask"][1, 1].item()) == 255
    assert torch.all(cs["image"][:, 1, 1] == 0.0)


def test_fusioka_dataset_num_workers_determinism(tmp_path: Path) -> None:
    cfg = load_config()
    mean = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    std = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    recs = []
    rng = np.random.default_rng(11)
    for i in range(4):
        ip = tmp_path / f"p{i}.tif"
        ap = tmp_path / f"a{i}.tif"
        tifffile.imwrite(ip, rng.integers(500, 2000, size=(16, 16, 6), dtype=np.uint16))
        ann = np.zeros((16, 16), dtype=np.uint8)
        ann[i, i + 1] = 1
        tifffile.imwrite(ap, ann)
        recs.append(
            {
                "patch_id": f"T12TUQ_p{i}",
                "tile_id": "T12TUQ",
                "valid_pixels": 256,
                "fire_pixels": 1,
                "hard_clutter_pixels": 0,
                "img_path": str(ip),
                "ann_path": str(ap),
            }
        )

    ds0 = FusiokaS2Dataset(recs, mean, std, cfg=cfg, augment=True, seed=42)
    ds2 = FusiokaS2Dataset(recs, mean, std, cfg=cfg, augment=True, seed=42)
    ds0.set_epoch(3)
    ds2.set_epoch(3)
    b0 = next(iter(DataLoader(ds0, batch_size=4, shuffle=False, num_workers=0)))
    b2 = next(iter(DataLoader(ds2, batch_size=4, shuffle=False, num_workers=2)))
    torch.testing.assert_close(b0["image"], b2["image"])
    torch.testing.assert_close(b0["mask"], b2["mask"])


def test_fusioka_negative_indexing_and_d4_aux_alignment(tmp_path: Path) -> None:
    cfg = load_config()
    mean = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    std = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    ip = tmp_path / "p_aux.tif"
    ap = tmp_path / "a_aux.tif"
    arr = np.full((16, 16, 6), 1000, dtype=np.uint16)
    arr[2, 5, 5] = 65535  # saturated fire core
    arr[2, 5, 4] = 65535
    arr[11, 3, 5] = 3500  # hard SWIR clutter (R12=0.35, R8A=0.1 -> wait ratio=3.5 >=2; set B8A=2500 -> 1.4 < 2.0)
    arr[11, 3, 3] = 2500
    ann = np.zeros((16, 16), dtype=np.uint8)
    ann[2, 5] = 1
    tifffile.imwrite(ip, arr)
    tifffile.imwrite(ap, ann)

    recs = [
        {
            "patch_id": "T12TUQ_p_aux",
            "tile_id": "T12TUQ",
            "cluster_id": "C_T12TUQ",
            "outer_fold": 0,
            "valid_pixels": 256,
            "fire_pixels": 1,
            "hard_clutter_pixels": 1,
            "img_path": str(ip),
            "ann_path": str(ap),
        }
    ]
    fds = FusiokaS2Dataset(recs, mean, std, cfg=cfg, augment=True, seed=42, return_aux=True)
    # Negative index ds[-1] must work identically to ds[0] without SeedSequence ValueError
    s_neg = fds[-1]
    s_pos = fds[0]
    torch.testing.assert_close(s_neg["image"], s_pos["image"])
    torch.testing.assert_close(s_neg["mask"], s_pos["mask"])
    assert torch.equal(s_neg["sat_swir"], s_pos["sat_swir"])
    assert torch.equal(s_neg["hard_clutter_mask"], s_pos["hard_clutter_mask"])

    # Verify sat_swir aligns with fire mask (at (2,5)) and hard_clutter aligns with high-SWIR pixel across D4 epochs
    for ep in range(8):
        fds.set_epoch(ep)
        s = fds[0]
        assert int(s["sat_swir"].sum().item()) == 1
        assert bool(s["sat_swir"][s["mask"] > 0.5].all().item())
        assert int(s["hard_clutter_mask"].sum().item()) == 1
        clut_b12_z = float(s["image"][0][s["hard_clutter_mask"]].item())
        assert clut_b12_z == pytest.approx((0.35 - 0.1) / 0.05, abs=1e-4)


def test_tiny_fire_oversampling_preserves_balance_and_natural_val() -> None:
    recs = (
        [{"patch_id": f"tiny_{i}", "valid_pixels": 1000, "fire_pixels": 2, "hard_clutter_pixels": 0} for i in range(4)]
        + [{"patch_id": f"large_{i}", "valid_pixels": 1000, "fire_pixels": 50, "hard_clutter_pixels": 0} for i in range(6)]
        + [{"patch_id": f"clut_{i}", "valid_pixels": 1000, "fire_pixels": 0, "hard_clutter_pixels": 10} for i in range(40)]
        + [{"patch_id": f"ord_{i}", "valid_pixels": 1000, "fire_pixels": 0, "hard_clutter_pixels": 0} for i in range(40)]
    )
    tiny_ids = {f"tiny_{i}" for i in range(4)}

    # Factor=1 must match default sampling verbatim
    s1 = sample_balanced_epoch_patches(recs, seed=42, epoch=0)
    s1_t = sample_balanced_epoch_patches(
        recs, seed=42, epoch=0, tiny_fire_patch_ids=tiny_ids, tiny_fire_oversample_factor=1
    )
    assert [r["patch_id"] for r in s1] == [r["patch_id"] for r in s1_t]

    # Factor=2 doubles tiny patches (4 -> 8, +6 large = 14 pos) and scales bg by 3x (42)
    s2 = sample_balanced_epoch_patches(
        recs, seed=42, epoch=0, tiny_fire_patch_ids=tiny_ids, tiny_fire_oversample_factor=2
    )
    pos_pids = [r["patch_id"] for r in s2 if r["fire_pixels"] > 0]
    neg_pids = [r["patch_id"] for r in s2 if r["fire_pixels"] == 0]
    assert len(pos_pids) == 14
    assert sum(1 for p in pos_pids if p.startswith("tiny_")) == 8
    assert sum(1 for p in pos_pids if p.startswith("large_")) == 6
    assert len(neg_pids) == 42
