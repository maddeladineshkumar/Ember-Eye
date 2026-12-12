"""Native 20 m PyTorch datasets, discrete D4 dihedral augmentations, and epoch samplers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import tifffile
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.normalization import apply_zscore_normalization
from src.data.radiometry import (
    CALFIRE_STRETCH_MAX,
    FUSIOKA_CORE_INDICES,
    extract_core_bands,
    process_calfire_l2a,
    process_fusioka_l1c,
    validate_label_values,
)
from src.utils.config import REPO_ROOT, load_config, resolve_repo_path


def apply_d4_transform(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    *,
    flip_h: bool = False,
    flip_v: bool = False,
    rot_k: int = 0,
    channel_first: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Apply an exact discrete D4 dihedral transformation without any pixel interpolation.

    Args:
        image: 3D array `(H, W, C)` when `channel_first=False` or `(C, H, W)` when `True`.
        mask: Optional 2D label array `(H, W)`.
        valid_mask: Optional 2D boolean mask `(H, W)`.
        flip_h: Mirror horizontally along width axis.
        flip_v: Mirror vertically along height axis.
        rot_k: Number of 90-degree counterclockwise rotations in `{0, 1, 2, 3}`.
        channel_first: Whether `image` is `(C, H, W)` instead of `(H, W, C)`.
    """
    if image.ndim != 3:
        raise ValueError(f"Expected 3D image array, got shape {image.shape}")
    if rot_k not in (0, 1, 2, 3):
        raise ValueError(f"rot_k must be in {{0, 1, 2, 3}}, got {rot_k}")

    h_axis, w_axis = (1, 2) if channel_first else (0, 1)
    expected_hw = (image.shape[h_axis], image.shape[w_axis])

    img_out = image
    msk_out = mask
    val_out = valid_mask

    if msk_out is not None and msk_out.shape != expected_hw:
        raise ValueError(f"mask shape {msk_out.shape} != expected {expected_hw}")
    if val_out is not None and val_out.shape != expected_hw:
        raise ValueError(f"valid_mask shape {val_out.shape} != expected {expected_hw}")

    if flip_h:
        img_out = np.flip(img_out, axis=w_axis)
        if msk_out is not None:
            msk_out = np.flip(msk_out, axis=1)
        if val_out is not None:
            val_out = np.flip(val_out, axis=1)

    if flip_v:
        img_out = np.flip(img_out, axis=h_axis)
        if msk_out is not None:
            msk_out = np.flip(msk_out, axis=0)
        if val_out is not None:
            val_out = np.flip(val_out, axis=0)

    if rot_k != 0:
        img_out = np.rot90(img_out, k=rot_k, axes=(h_axis, w_axis))
        if msk_out is not None:
            msk_out = np.rot90(msk_out, k=rot_k, axes=(0, 1))
        if val_out is not None:
            val_out = np.rot90(val_out, k=rot_k, axes=(0, 1))

    return (
        np.ascontiguousarray(img_out),
        np.ascontiguousarray(msk_out) if msk_out is not None else None,
        np.ascontiguousarray(val_out) if val_out is not None else None,
    )


def sample_d4_params(
    rng: np.random.Generator,
    *,
    random_horizontal_flip: bool = True,
    random_vertical_flip: bool = True,
    random_rot90: bool = True,
) -> tuple[bool, bool, int]:
    """Sample discrete D4 augmentation flags using `rng`."""
    flip_h = bool(rng.integers(0, 2)) if random_horizontal_flip else False
    flip_v = bool(rng.integers(0, 2)) if random_vertical_flip else False
    rot_k = int(rng.integers(0, 4)) if random_rot90 else 0
    return flip_h, flip_v, rot_k


def sample_balanced_epoch_patches(
    patch_records: Sequence[dict[str, Any]],
    *,
    neg_ratio: int = 3,
    hard_clutter_fraction: float = 0.50,
    seed: int = 42,
    epoch: int = 0,
    tiny_fire_patch_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
    tiny_fire_oversample_factor: int = 1,
) -> list[dict[str, Any]]:
    """Sample `100%` valid fire patches (with optional tiny-fire oversampling) + `3x` bg patches.

    Deterministic given `(patch_records, neg_ratio, hard_clutter_fraction, seed + epoch)`.
    """
    if neg_ratio < 0:
        raise ValueError(f"neg_ratio must be >= 0, got {neg_ratio}")
    if not (0.0 <= hard_clutter_fraction <= 1.0):
        raise ValueError(f"hard_clutter_fraction must be in [0, 1], got {hard_clutter_fraction}")
    if tiny_fire_oversample_factor < 1:
        raise ValueError(f"tiny_fire_oversample_factor must be >= 1, got {tiny_fire_oversample_factor}")

    valid_records = sorted(
        (r for r in patch_records if int(r["valid_pixels"]) > 0),
        key=lambda r: str(r["patch_id"]),
    )
    pos_records = [r for r in valid_records if int(r["fire_pixels"]) > 0]
    neg_records = [r for r in valid_records if int(r["fire_pixels"]) == 0]

    if not pos_records:
        raise ValueError("Cannot build balanced_1pos_to_3bg_clutter epoch with zero valid fire patches")

    pos_sampled: list[dict[str, Any]] = list(pos_records)
    if tiny_fire_oversample_factor > 1 and tiny_fire_patch_ids:
        tiny_set = {str(pid) for pid in tiny_fire_patch_ids}
        tiny_extras = [r for r in pos_records if str(r["patch_id"]) in tiny_set]
        for _ in range(int(tiny_fire_oversample_factor) - 1):
            pos_sampled.extend(tiny_extras)

    clutter_bg = [r for r in neg_records if int(r.get("hard_clutter_pixels", 0)) > 0]
    ordinary_bg = [r for r in neg_records if int(r.get("hard_clutter_pixels", 0)) == 0]

    n_neg_target = min(int(neg_ratio) * len(pos_sampled), len(neg_records))
    n_clut_target = int(round(hard_clutter_fraction * n_neg_target))
    n_ord_target = n_neg_target - n_clut_target

    if len(clutter_bg) < n_clut_target:
        n_clut = len(clutter_bg)
        n_ord = min(n_neg_target - n_clut, len(ordinary_bg))
    elif len(ordinary_bg) < n_ord_target:
        n_ord = len(ordinary_bg)
        n_clut = min(n_neg_target - n_ord, len(clutter_bg))
    else:
        n_clut = n_clut_target
        n_ord = n_ord_target

    rng = np.random.default_rng(int(seed) + int(epoch))
    sampled: list[dict[str, Any]] = list(pos_sampled)

    if n_clut > 0:
        clut_idx = rng.choice(len(clutter_bg), size=n_clut, replace=False)
        sampled.extend(clutter_bg[int(i)] for i in np.sort(clut_idx))
    if n_ord > 0:
        ord_idx = rng.choice(len(ordinary_bg), size=n_ord, replace=False)
        sampled.extend(ordinary_bg[int(i)] for i in np.sort(ord_idx))

    perm = rng.permutation(len(sampled))
    return [sampled[int(i)] for i in perm]


class FusiokaS2Dataset(Dataset):
    """Native 20 m (256x256) Fusioka Sentinel-2 L1C dataset with fold z-score and discrete D4."""

    def __init__(
        self,
        patch_records: Sequence[dict[str, Any]],
        mean: Sequence[float] | np.ndarray,
        std: Sequence[float] | np.ndarray,
        *,
        cfg: dict[str, Any] | None = None,
        repo_root: Path = REPO_ROOT,
        augment: bool = False,
        random_horizontal_flip: bool = True,
        random_vertical_flip: bool = True,
        random_rot90: bool = True,
        balanced_sampling: bool = False,
        neg_ratio: int = 3,
        hard_clutter_fraction: float = 0.50,
        seed: int = 42,
        return_aux: bool = False,
        tiny_fire_patch_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
        tiny_fire_oversample_factor: int = 1,
    ) -> None:
        if cfg is None:
            cfg = load_config()
        bands_cfg = cfg["bands"]

        self.all_records = [dict(r) for r in patch_records if int(r.get("valid_pixels", 1)) > 0]
        if not self.all_records:
            raise ValueError("FusiokaS2Dataset received zero jointly valid patch records")

        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        if self.mean.shape != (3,) or self.std.shape != (3,):
            raise ValueError(f"Expected 3-band mean/std shapes (3,), got {self.mean.shape}, {self.std.shape}")

        self.repo_root = Path(repo_root)
        self.core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
        self.scale = float(bands_cfg["l1c_reflectance_scale"])
        self.r_floor = float(bands_cfg["reflectance_floor"])
        self.nodata_dn = int(bands_cfg["nodata_dn"])
        self.sat_dn = int(bands_cfg["l1c_saturation_dn"])
        self.eps = float(bands_cfg["eps"])

        self.augment = bool(augment)
        self.random_horizontal_flip = bool(random_horizontal_flip)
        self.random_vertical_flip = bool(random_vertical_flip)
        self.random_rot90 = bool(random_rot90)
        self.balanced_sampling = bool(balanced_sampling)
        self.neg_ratio = int(neg_ratio)
        self.hard_clutter_fraction = float(hard_clutter_fraction)
        self.seed = int(seed)
        self.return_aux = bool(return_aux)
        self.tiny_fire_patch_ids = frozenset(str(p) for p in tiny_fire_patch_ids) if tiny_fire_patch_ids else None
        self.tiny_fire_oversample_factor = int(tiny_fire_oversample_factor)
        self.epoch = 0

        if self.balanced_sampling:
            self.active_records = sample_balanced_epoch_patches(
                self.all_records,
                neg_ratio=self.neg_ratio,
                hard_clutter_fraction=self.hard_clutter_fraction,
                seed=self.seed,
                epoch=0,
                tiny_fire_patch_ids=self.tiny_fire_patch_ids,
                tiny_fire_oversample_factor=self.tiny_fire_oversample_factor,
            )
        else:
            self.active_records = list(self.all_records)

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch for deterministic balanced patch sampling and worker-safe D4 RNG."""
        self.epoch = int(epoch)
        if self.balanced_sampling:
            self.active_records = sample_balanced_epoch_patches(
                self.all_records,
                neg_ratio=self.neg_ratio,
                hard_clutter_fraction=self.hard_clutter_fraction,
                seed=self.seed,
                epoch=self.epoch,
                tiny_fire_patch_ids=self.tiny_fire_patch_ids,
                tiny_fire_oversample_factor=self.tiny_fire_oversample_factor,
            )

    def __len__(self) -> int:
        return len(self.active_records)

    def _resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.repo_root / p)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        n_items = len(self.active_records)
        norm_idx = int(idx) if int(idx) >= 0 else (n_items + int(idx))
        if not (0 <= norm_idx < n_items):
            raise IndexError(f"Dataset index {idx} out of range [0, {n_items})")
        rec = self.active_records[norm_idx]
        img_path = self._resolve_path(rec.get("img_path") or rec["img_rel_path"])
        ann_path = self._resolve_path(rec.get("ann_path") or rec["ann_rel_path"])

        raw_img = tifffile.imread(img_path)
        core_dn = extract_core_bands(raw_img, self.core_indices) if raw_img.shape[-1] != 3 else raw_img
        rad = process_fusioka_l1c(
            core_dn,
            scale=self.scale,
            reflectance_floor=self.r_floor,
            nodata_dn=self.nodata_dn,
            saturation_dn=self.sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            raise ValueError(f"Non-finite reflectance in {img_path}")

        ann_arr = tifffile.imread(ann_path)
        validate_label_values(ann_arr, {0, 1}, expected_dtype=np.uint8, context=str(ann_path.name))

        norm_img = apply_zscore_normalization(
            rad.reflectance,
            self.mean,
            self.std,
            valid_mask=rad.valid_mask,
        )
        mask_arr = ann_arr
        valid_arr = rad.valid_mask

        sat_swir_arr: np.ndarray | None = None
        hard_clutter_arr: np.ndarray | None = None
        if self.return_aux:
            r12 = rad.reflectance[:, :, 0]
            r8a = rad.reflectance[:, :, 2]
            sat_swir_arr = rad.sat_swir
            hard_clutter_arr = (
                rad.valid_mask
                & (ann_arr == 0)
                & (r12 >= np.float32(0.25))
                & ((r12 / (r8a + np.float32(self.eps))) < np.float32(2.0))
            )

        if self.augment:
            item_rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, norm_idx]))
            fh, fv, rk = sample_d4_params(
                item_rng,
                random_horizontal_flip=self.random_horizontal_flip,
                random_vertical_flip=self.random_vertical_flip,
                random_rot90=self.random_rot90,
            )
            norm_img, mask_arr, valid_arr = apply_d4_transform(
                norm_img,
                mask_arr,
                valid_arr,
                flip_h=fh,
                flip_v=fv,
                rot_k=rk,
                channel_first=False,
            )
            assert mask_arr is not None and valid_arr is not None
            if self.return_aux:
                assert sat_swir_arr is not None and hard_clutter_arr is not None
                _, sat_swir_arr, hard_clutter_arr = apply_d4_transform(
                    norm_img,
                    sat_swir_arr,
                    hard_clutter_arr,
                    flip_h=fh,
                    flip_v=fv,
                    rot_k=rk,
                    channel_first=False,
                )

        chw = np.ascontiguousarray(np.transpose(norm_img, (2, 0, 1)), dtype=np.float32)
        out: dict[str, Any] = {
            "image": torch.from_numpy(chw),
            "mask": torch.from_numpy(mask_arr.astype(np.float32)),
            "valid_mask": torch.from_numpy(valid_arr.astype(bool)),
            "patch_id": str(rec["patch_id"]),
            "tile_id": str(rec["tile_id"]),
        }
        if self.return_aux:
            assert sat_swir_arr is not None and hard_clutter_arr is not None
            out["sat_swir"] = torch.from_numpy(np.ascontiguousarray(sat_swir_arr, dtype=bool))
            out["hard_clutter_mask"] = torch.from_numpy(np.ascontiguousarray(hard_clutter_arr, dtype=bool))
            out["cluster_id"] = str(rec.get("cluster_id", ""))
            out["outer_fold"] = int(rec.get("outer_fold", -1))
        return out


class SeamlinesDataset(Dataset):
    """Held-out OOD 20 m (256x256) Fusioka Seamlines dataset normalized by Fusioka fold stats."""

    def __init__(
        self,
        mean: Sequence[float] | np.ndarray,
        std: Sequence[float] | np.ndarray,
        *,
        cfg: dict[str, Any] | None = None,
        repo_root: Path = REPO_ROOT,
        patch_paths: Sequence[Path] | None = None,
    ) -> None:
        if cfg is None:
            cfg = load_config()
        bands_cfg = cfg["bands"]
        paths_cfg = cfg["paths"]
        ds_cfg = cfg["datasets"]["fusioka_seamlines"]

        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.scale = float(bands_cfg["l1c_reflectance_scale"])
        self.r_floor = float(bands_cfg["reflectance_floor"])
        self.nodata_dn = int(bands_cfg["nodata_dn"])
        self.sat_dn = int(bands_cfg["l1c_saturation_dn"])

        if patch_paths is not None:
            self.patch_paths = [Path(p) for p in patch_paths]
        else:
            seam_dir = resolve_repo_path(paths_cfg["seamlines_dir"], repo_root=repo_root)
            self.patch_paths = sorted((seam_dir / "gdal_patches_441").glob("*.tif"))
            expected = int(ds_cfg["expected_patches"])
            if len(self.patch_paths) != expected:
                raise RuntimeError(
                    f"Expected {expected} Seamlines patches, found {len(self.patch_paths)}"
                )

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        p = self.patch_paths[idx]
        arr = tifffile.imread(p)
        core_dn = extract_core_bands(arr, FUSIOKA_CORE_INDICES) if arr.shape[-1] == 6 else arr
        rad = process_fusioka_l1c(
            core_dn,
            scale=self.scale,
            reflectance_floor=self.r_floor,
            nodata_dn=self.nodata_dn,
            saturation_dn=self.sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            raise ValueError(f"Non-finite reflectance in Seamlines {p}")
        norm_img = apply_zscore_normalization(
            rad.reflectance,
            self.mean,
            self.std,
            valid_mask=rad.valid_mask,
        )
        chw = np.ascontiguousarray(np.transpose(norm_img, (2, 0, 1)), dtype=np.float32)
        return {
            "image": torch.from_numpy(chw),
            "mask": torch.zeros(rad.valid_mask.shape, dtype=torch.float32),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(rad.valid_mask, dtype=bool)),
            "sat_swir": torch.from_numpy(np.ascontiguousarray(rad.sat_swir, dtype=bool)),
            "patch_id": p.stem,
            "tile_id": p.stem.split("_")[0],
        }


class CalFireTestDataset(Dataset):
    """Held-out zero-shot CalFire S2-25Fires test dataset (`512x512`, `ignore==255` preserved)."""

    def __init__(
        self,
        mean: Sequence[float] | np.ndarray,
        std: Sequence[float] | np.ndarray,
        *,
        cfg: dict[str, Any] | None = None,
        repo_root: Path = REPO_ROOT,
        calfire_dir: Path | None = None,
        split: str = "test",
    ) -> None:
        if split != "test":
            raise ValueError(
                f"Anti-leakage policy forbids loading CalFire split={split!r}; only 'test' is allowed."
            )
        if cfg is None:
            cfg = load_config()

        paths_cfg = cfg["paths"]
        bands_cfg = cfg["bands"]
        ds_cfg = cfg["datasets"]["calfire_s2_25fires"]
        stretch_cfg = ds_cfg["stretch_max_reflectance"]

        self.calfire_dir = (
            Path(calfire_dir)
            if calfire_dir is not None
            else resolve_repo_path(paths_cfg["calfire_dir"], repo_root=repo_root)
        )
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.stretch_max = (
            float(stretch_cfg["B12"]),
            float(stretch_cfg["B11"]),
            float(stretch_cfg["B8A"]),
        ) if stretch_cfg else CALFIRE_STRETCH_MAX
        self.sat_u8 = int(bands_cfg["calfire_saturation_uint8"])
        self.ignore_label = 255

        partitions_df = pd.read_csv(self.calfire_dir / "partitions.csv")
        summary_df = pd.read_csv(self.calfire_dir / "summary.csv")
        test_fires = sorted(partitions_df.loc[partitions_df["split"] == "test", "fire"].tolist())
        test_df = summary_df.loc[summary_df["fire"].isin(test_fires)].sort_values("file_name")
        self.records = test_df.to_dict(orient="records")
        if not self.records:
            raise RuntimeError(f"Zero test chips found in {self.calfire_dir}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        fname = str(rec["file_name"])
        img_path = self.calfire_dir / "images" / fname
        msk_path = self.calfire_dir / "masks" / fname

        with Image.open(img_path) as im_h:
            u8_img = np.asarray(im_h)
        with Image.open(msk_path) as mk_h:
            msk_arr = np.asarray(mk_h)

        rad = process_calfire_l2a(
            u8_img,
            msk_arr,
            stretch_max=self.stretch_max,
            saturation_u8=self.sat_u8,
            ignore_label=self.ignore_label,
        )
        if rad.has_nan or rad.has_inf:
            raise ValueError(f"Non-finite reflectance in CalFire {fname}")

        norm_img = apply_zscore_normalization(
            rad.reflectance,
            self.mean,
            self.std,
            valid_mask=rad.valid_mask,
        )
        chw = np.ascontiguousarray(np.transpose(norm_img, (2, 0, 1)), dtype=np.float32)
        bin_mask = (msk_arr == 1).astype(np.float32)

        return {
            "image": torch.from_numpy(chw),
            "mask": torch.from_numpy(np.ascontiguousarray(bin_mask, dtype=np.float32)),
            "raw_mask": torch.from_numpy(np.array(msk_arr, dtype=np.uint8, copy=True)),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(rad.valid_mask, dtype=bool)),
            "sat_swir": torch.from_numpy(np.ascontiguousarray(rad.sat_swir, dtype=bool)),
            "patch_id": Path(fname).stem,
            "file_name": fname,
            "tile_id": str(rec["fire"]),
        }
