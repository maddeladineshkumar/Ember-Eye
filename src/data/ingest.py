"""Phase 1 dataset inventory, streaming SHA-256, radiometric/label audit, splits & registry ingestion."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

from src.data.radiometry import (
    extract_core_bands,
    process_calfire_l2a,
    process_fusioka_l1c,
    validate_label_values,
)
from src.data.registry import (
    audit_registry,
    init_registry,
    replace_patches,
    utc_now_iso,
)
from src.data.splits import (
    audit_split_manifest,
    build_fusioka_split_manifest,
    export_split_artifacts,
    extract_scene_geo_centers,
)
from src.utils.config import REPO_ROOT, load_config, resolve_repo_path

ARCHIVE_SOURCE_STATE = "preextracted_original_zips_absent"
CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MiB streaming read chunks per D-01


def compute_file_sha256(path: Path, chunk_size: int = CHUNK_SIZE_BYTES) -> str:
    """Compute lowercase 64-char SHA-256 hex digest using streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_and_hash_small_file(path: Path, chunk_size: int = CHUNK_SIZE_BYTES) -> tuple[bytes, int, str]:
    """Read a patch/mask/metadata file once in chunks while computing SHA-256 and byte size."""
    h = hashlib.sha256()
    buf = bytearray()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            buf.extend(chunk)
    raw = bytes(buf)
    return raw, len(raw), h.hexdigest()


def compute_aggregate_sha256(rows: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over sorted `(dataset_id, relative_path, size_bytes, sha256)` rows."""
    h = hashlib.sha256()
    ordered = sorted(rows, key=lambda r: (str(r["dataset_id"]), str(r["relative_path"])))
    for row in ordered:
        line = f"{row['dataset_id']}|{row['relative_path']}|{int(row['size_bytes'])}|{row['sha256']}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _is_hidden_relative(rel_path: Path) -> bool:
    return any(part.startswith(".") for part in rel_path.parts)


def _classify_fusioka_s2_role(rel_path: Path) -> str:
    parts = rel_path.parts
    if parts[:2] == ("gdal_croped_full", "imgs_256_with_nodata"):
        return "patch_image"
    if parts[:2] == ("gdal_croped_full", "annotations"):
        return "annotation_mask1"
    if parts[:3] == ("gdal_croped_full", "methods", "KatoNakamura"):
        return "rule_mask_kato"
    if parts[:3] == ("gdal_croped_full", "methods", "Liu"):
        return "rule_mask_liu"
    if parts[:3] == ("gdal_croped_full", "methods", "Murphy"):
        return "rule_mask_murphy"
    if parts[:2] == ("scenes", "stack_20m"):
        return "scene_stack_20m"
    return "other"


def _classify_seamlines_role(rel_path: Path) -> str:
    parts = rel_path.parts
    if parts[:1] == ("gdal_patches_441",):
        return "patch_image"
    if parts[:2] == ("gdal_algorithms_441", "KatoNakamura"):
        return "rule_mask_kato"
    if parts[:2] == ("gdal_algorithms_441", "Liu"):
        return "rule_mask_liu"
    if parts[:2] == ("gdal_algorithms_441", "Murphy"):
        return "rule_mask_murphy"
    return "other"


def _classify_calfire_role(rel_path: Path) -> str:
    parts = rel_path.parts
    if parts[:1] == ("images",):
        return "chip_image"
    if parts[:1] == ("masks",):
        return "rule_mask"
    if parts[:2] == ("analyst_review", "hand_masks"):
        return "analyst_hand_mask"
    return "metadata"


def _fusioka_patch_key(path: Path) -> str:
    parts = path.stem.split("_")
    return f"{parts[0]}_{parts[1]}_{parts[-1]}"


def _verify_archive_downloads_absent(downloads_dir: Path) -> str:
    if downloads_dir.exists():
        # Archives can be left in a nested download/extraction folder, so inspect
        # the complete downloads tree before recording the pre-extracted state.
        zips = [p for p in downloads_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".zip"]
        if zips:
            return f"unexpected_zips_present:{len(zips)}"
    return ARCHIVE_SOURCE_STATE


def _audit_fusioka_s2(
    fusioka_dir: Path,
    cfg: dict[str, Any],
    verified_at: str,
) -> dict[str, Any]:
    """Stream-hash, radiometrically audit, and summarize all Fusioka S2 files."""
    bands_cfg = cfg["bands"]
    ds_cfg = cfg["datasets"]["fusioka_s2"]
    core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])
    expected_h = int(ds_cfg["patch_height"])
    expected_w = int(ds_cfg["patch_width"])

    inventory_rows: list[dict[str, Any]] = []
    imgs_by_key: dict[str, Path] = {}
    anns_by_key: dict[str, Path] = {}
    kato_by_key: dict[str, Path] = {}
    liu_by_key: dict[str, Path] = {}
    murphy_by_key: dict[str, Path] = {}
    scene_paths: list[Path] = []

    for fpath in sorted(fusioka_dir.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(fusioka_dir)
        if _is_hidden_relative(rel):
            continue
        role = _classify_fusioka_s2_role(rel)
        if role == "patch_image":
            k = _fusioka_patch_key(fpath)
            if k in imgs_by_key:
                raise RuntimeError(f"Duplicate Fusioka S2 patch_image key {k}: {fpath}")
            imgs_by_key[k] = fpath
        elif role == "annotation_mask1":
            k = _fusioka_patch_key(fpath)
            if k in anns_by_key:
                raise RuntimeError(f"Duplicate Fusioka S2 annotation_mask1 key {k}: {fpath}")
            anns_by_key[k] = fpath
        elif role == "rule_mask_kato":
            k = _fusioka_patch_key(fpath)
            if k in kato_by_key:
                raise RuntimeError(f"Duplicate Fusioka S2 rule_mask_kato key {k}: {fpath}")
            kato_by_key[k] = fpath
        elif role == "rule_mask_liu":
            k = _fusioka_patch_key(fpath)
            if k in liu_by_key:
                raise RuntimeError(f"Duplicate Fusioka S2 rule_mask_liu key {k}: {fpath}")
            liu_by_key[k] = fpath
        elif role == "rule_mask_murphy":
            k = _fusioka_patch_key(fpath)
            if k in murphy_by_key:
                raise RuntimeError(f"Duplicate Fusioka S2 rule_mask_murphy key {k}: {fpath}")
            murphy_by_key[k] = fpath
        elif role == "scene_stack_20m":
            scene_paths.append(fpath)
        else:
            raw, size_b, digest = _read_and_hash_small_file(fpath)
            del raw
            inventory_rows.append(
                {
                    "dataset_id": "fusioka_s2",
                    "relative_path": rel.as_posix(),
                    "role": role,
                    "size_bytes": size_b,
                    "sha256": digest,
                }
            )

    if len(scene_paths) != int(ds_cfg["expected_tiles"]):
        raise RuntimeError(
            f"Fusioka S2 scene count mismatch: expected {ds_cfg['expected_tiles']}, got {len(scene_paths)}"
        )

    # Stream SHA-256 and decode-verify full pixel buffers on all 26 full scenes (5490x5490x6 uint16).
    for spath in sorted(scene_paths):
        rel = spath.relative_to(fusioka_dir)
        digest = compute_file_sha256(spath)
        size_b = spath.stat().st_size
        with tifffile.TiffFile(spath) as tif:
            page = tif.pages[0]
            if tuple(page.shape) != (5490, 5490, 6) or np.dtype(page.dtype) != np.uint16:
                raise RuntimeError(
                    f"Scene {spath.name} invalid shape/dtype: {page.shape} / {page.dtype}"
                )
            scene_arr = page.asarray()
            if scene_arr.shape != (5490, 5490, 6) or scene_arr.dtype != np.uint16:
                raise RuntimeError(
                    f"Scene {spath.name} decoded invalid shape/dtype: {scene_arr.shape} / {scene_arr.dtype}"
                )
            if int(scene_arr.max()) == 0:
                raise RuntimeError(f"Scene {spath.name} decoded all-zero pixel buffer")
            del scene_arr
        inventory_rows.append(
            {
                "dataset_id": "fusioka_s2",
                "relative_path": rel.as_posix(),
                "role": "scene_stack_20m",
                "size_bytes": size_b,
                "sha256": digest,
            }
        )

    scene_geo = extract_scene_geo_centers(fusioka_dir / "scenes" / "stack_20m")

    all_keys = sorted(imgs_by_key.keys())
    if not (
        set(all_keys)
        == set(anns_by_key.keys())
        == set(kato_by_key.keys())
        == set(liu_by_key.keys())
        == set(murphy_by_key.keys())
    ):
        raise RuntimeError("Fusioka S2 key mismatch across imgs/annotations/methods")

    tile_acc: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total_patches": 0,
            "valid_patches": 0,
            "jointly_valid_patches": 0,
            "fire_patches": 0,
            "fire_pixels": 0,
            "valid_pixels": 0,
            "nodata_pixels": 0,
            "sat_pixels": 0,
        }
    )
    patch_rows: list[dict[str, Any]] = []
    valid_patches = 0
    jointly_valid_patches = 0
    fire_patches = 0
    total_fire_pixels = 0
    total_valid_pixels = 0
    total_nodata_pixels = 0
    total_sat_pixels = 0
    nan_inf_count = 0

    for key in all_keys:
        img_p = imgs_by_key[key]
        ann_p = anns_by_key[key]
        kato_p = kato_by_key[key]
        liu_p = liu_by_key[key]
        murphy_p = murphy_by_key[key]

        # Read + hash image
        img_bytes, img_size, img_sha = _read_and_hash_small_file(img_p)
        inventory_rows.append(
            {
                "dataset_id": "fusioka_s2",
                "relative_path": img_p.relative_to(fusioka_dir).as_posix(),
                "role": "patch_image",
                "size_bytes": img_size,
                "sha256": img_sha,
            }
        )
        img_arr = tifffile.imread(io.BytesIO(img_bytes))
        if img_arr.shape != (expected_h, expected_w, 6) or img_arr.dtype != np.uint16:
            raise RuntimeError(f"Invalid Fusioka patch {img_p.name}: {img_arr.shape} / {img_arr.dtype}")
        core_dn = extract_core_bands(img_arr, core_indices)
        rad = process_fusioka_l1c(
            core_dn,
            scale=scale,
            reflectance_floor=r_floor,
            nodata_dn=nodata_dn,
            saturation_dn=sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            nan_inf_count += 1
            raise RuntimeError(f"Non-finite reflectance detected in {img_p.name}")

        # Read + hash annotation mask1
        ann_bytes, ann_size, ann_sha = _read_and_hash_small_file(ann_p)
        inventory_rows.append(
            {
                "dataset_id": "fusioka_s2",
                "relative_path": ann_p.relative_to(fusioka_dir).as_posix(),
                "role": "annotation_mask1",
                "size_bytes": ann_size,
                "sha256": ann_sha,
            }
        )
        ann_arr = tifffile.imread(io.BytesIO(ann_bytes))
        if ann_arr.shape != (expected_h, expected_w):
            raise RuntimeError(f"Invalid annotation shape {ann_p.name}: {ann_arr.shape}")
        validate_label_values(ann_arr, {0, 1}, expected_dtype=np.uint8, context=ann_p.name)

        # Read + hash rule masks
        for role_name, rp in (
            ("rule_mask_kato", kato_p),
            ("rule_mask_liu", liu_p),
            ("rule_mask_murphy", murphy_p),
        ):
            r_bytes, r_size, r_sha = _read_and_hash_small_file(rp)
            inventory_rows.append(
                {
                    "dataset_id": "fusioka_s2",
                    "relative_path": rp.relative_to(fusioka_dir).as_posix(),
                    "role": role_name,
                    "size_bytes": r_size,
                    "sha256": r_sha,
                }
            )
            r_arr = tifffile.imread(io.BytesIO(r_bytes))
            if r_arr.shape != (expected_h, expected_w):
                raise RuntimeError(f"Invalid rule mask shape {rp.name}: {r_arr.shape}")
            validate_label_values(r_arr, {0, 1}, expected_dtype=np.uint16, context=rp.name)

        fire_on_nodata = int(np.count_nonzero((ann_arr == 1) & (~rad.valid_mask)))
        if fire_on_nodata != 0:
            raise RuntimeError(f"Found {fire_on_nodata} fire pixels on NO_DATA in {ann_p.name}")

        tile_id = img_p.stem.split("_")[0]
        any_core_nz = bool(np.any(core_dn > nodata_dn))
        joint_valid = bool(np.any(rad.valid_mask))
        v_px = int(np.count_nonzero(rad.valid_mask))
        nd_px = expected_h * expected_w - v_px
        s_px = int(np.count_nonzero(rad.sat_swir))
        f_px = int(np.count_nonzero(ann_arr == 1))

        if any_core_nz:
            valid_patches += 1
        if joint_valid:
            jointly_valid_patches += 1
        if f_px > 0:
            fire_patches += 1

        total_fire_pixels += f_px
        total_valid_pixels += v_px
        total_nodata_pixels += nd_px
        total_sat_pixels += s_px

        trow = tile_acc[tile_id]
        trow["total_patches"] += 1
        trow["valid_patches"] += int(any_core_nz)
        trow["jointly_valid_patches"] += int(joint_valid)
        trow["fire_patches"] += int(f_px > 0)
        trow["fire_pixels"] += f_px
        trow["valid_pixels"] += v_px
        trow["nodata_pixels"] += nd_px
        trow["sat_pixels"] += s_px

        patch_rows.append(
            {
                "patch_id": img_p.stem,
                "dataset": "fusioka_s2",
                "tile_id": tile_id,
                "cluster_id": None,
                "outer_fold": None,
                "fire_pixels": f_px,
                "valid_pixels": v_px,
                "sat_pixels": s_px,
                "has_nan": int(rad.has_nan),
                "has_inf": int(rad.has_inf),
                "verified_at": verified_at,
            }
        )

    tile_stats = [
        {"tile_id": tid, **vals} for tid, vals in sorted(tile_acc.items())
    ]
    fire_tiles_count = sum(1 for r in tile_stats if r["fire_pixels"] > 0)
    zero_fire_tiles_actual = sorted(r["tile_id"] for r in tile_stats if r["fire_pixels"] == 0)

    agg_sha = compute_aggregate_sha256(inventory_rows)
    return {
        "inventory_rows": inventory_rows,
        "aggregate_sha256": agg_sha,
        "patch_rows": patch_rows,
        "tile_stats": tile_stats,
        "scene_geo": scene_geo,
        "observed_tiles": len(tile_stats),
        "observed_fire_tiles": fire_tiles_count,
        "observed_zero_fire_tiles": zero_fire_tiles_actual,
        "observed_unit_count": len(all_keys),
        "observed_valid_count": valid_patches,
        "observed_jointly_valid_count": jointly_valid_patches,
        "observed_fire_units": fire_patches,
        "observed_fire_pixels": total_fire_pixels,
        "valid_pixel_count": total_valid_pixels,
        "nodata_pixel_count": total_nodata_pixels,
        "sat_swir_pixel_count": total_sat_pixels,
        "nan_inf_count": nan_inf_count,
    }


def _audit_fusioka_seamlines(
    seamlines_dir: Path,
    cfg: dict[str, Any],
    verified_at: str,
) -> dict[str, Any]:
    """Stream-hash and radiometrically audit all Fusioka Seamlines files."""
    bands_cfg = cfg["bands"]
    ds_cfg = cfg["datasets"]["fusioka_seamlines"]
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])
    expected_h = int(ds_cfg["patch_height"])
    expected_w = int(ds_cfg["patch_width"])

    inventory_rows: list[dict[str, Any]] = []
    imgs_by_key: dict[str, Path] = {}
    kato_by_key: dict[str, Path] = {}
    liu_by_key: dict[str, Path] = {}
    murphy_by_key: dict[str, Path] = {}

    for fpath in sorted(seamlines_dir.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(seamlines_dir)
        if _is_hidden_relative(rel):
            continue
        role = _classify_seamlines_role(rel)
        if role == "patch_image":
            k = _fusioka_patch_key(fpath)
            if k in imgs_by_key:
                raise RuntimeError(f"Duplicate Seamlines patch_image key {k}: {fpath}")
            imgs_by_key[k] = fpath
        elif role == "rule_mask_kato":
            k = _fusioka_patch_key(fpath)
            if k in kato_by_key:
                raise RuntimeError(f"Duplicate Seamlines rule_mask_kato key {k}: {fpath}")
            kato_by_key[k] = fpath
        elif role == "rule_mask_liu":
            k = _fusioka_patch_key(fpath)
            if k in liu_by_key:
                raise RuntimeError(f"Duplicate Seamlines rule_mask_liu key {k}: {fpath}")
            liu_by_key[k] = fpath
        elif role == "rule_mask_murphy":
            k = _fusioka_patch_key(fpath)
            if k in murphy_by_key:
                raise RuntimeError(f"Duplicate Seamlines rule_mask_murphy key {k}: {fpath}")
            murphy_by_key[k] = fpath
        else:
            raw, size_b, digest = _read_and_hash_small_file(fpath)
            del raw
            inventory_rows.append(
                {
                    "dataset_id": "fusioka_seamlines",
                    "relative_path": rel.as_posix(),
                    "role": role,
                    "size_bytes": size_b,
                    "sha256": digest,
                }
            )

    all_keys = sorted(imgs_by_key.keys())
    if not (
        set(all_keys)
        == set(kato_by_key.keys())
        == set(liu_by_key.keys())
        == set(murphy_by_key.keys())
    ):
        raise RuntimeError("Fusioka Seamlines key mismatch across patches and algorithm masks")

    patch_rows: list[dict[str, Any]] = []
    valid_patches = 0
    jointly_valid_patches = 0
    total_valid_pixels = 0
    total_nodata_pixels = 0
    total_sat_pixels = 0
    nan_inf_count = 0

    for key in all_keys:
        img_p = imgs_by_key[key]
        img_bytes, img_size, img_sha = _read_and_hash_small_file(img_p)
        inventory_rows.append(
            {
                "dataset_id": "fusioka_seamlines",
                "relative_path": img_p.relative_to(seamlines_dir).as_posix(),
                "role": "patch_image",
                "size_bytes": img_size,
                "sha256": img_sha,
            }
        )
        img_arr = tifffile.imread(io.BytesIO(img_bytes))
        if img_arr.shape != (expected_h, expected_w, 3) or img_arr.dtype != np.uint16:
            raise RuntimeError(
                f"Invalid Seamlines patch {img_p.name}: {img_arr.shape} / {img_arr.dtype}"
            )
        rad = process_fusioka_l1c(
            img_arr,
            scale=scale,
            reflectance_floor=r_floor,
            nodata_dn=nodata_dn,
            saturation_dn=sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            nan_inf_count += 1
            raise RuntimeError(f"Non-finite reflectance detected in Seamlines {img_p.name}")

        for role_name, rp in (
            ("rule_mask_kato", kato_by_key[key]),
            ("rule_mask_liu", liu_by_key[key]),
            ("rule_mask_murphy", murphy_by_key[key]),
        ):
            r_bytes, r_size, r_sha = _read_and_hash_small_file(rp)
            inventory_rows.append(
                {
                    "dataset_id": "fusioka_seamlines",
                    "relative_path": rp.relative_to(seamlines_dir).as_posix(),
                    "role": role_name,
                    "size_bytes": r_size,
                    "sha256": r_sha,
                }
            )
            r_arr = tifffile.imread(io.BytesIO(r_bytes))
            if r_arr.shape != (expected_h, expected_w):
                raise RuntimeError(f"Invalid Seamlines rule mask {rp.name}: {r_arr.shape}")
            validate_label_values(r_arr, {0, 1}, expected_dtype=np.uint16, context=rp.name)

        any_core_nz = bool(np.any(img_arr > nodata_dn))
        joint_valid = bool(np.any(rad.valid_mask))
        v_px = int(np.count_nonzero(rad.valid_mask))
        nd_px = expected_h * expected_w - v_px
        s_px = int(np.count_nonzero(rad.sat_swir))

        if any_core_nz:
            valid_patches += 1
        if joint_valid:
            jointly_valid_patches += 1
        total_valid_pixels += v_px
        total_nodata_pixels += nd_px
        total_sat_pixels += s_px

        tile_id = img_p.stem.split("_")[0]
        patch_rows.append(
            {
                "patch_id": img_p.stem,
                "dataset": "fusioka_seamlines",
                "tile_id": tile_id,
                "cluster_id": None,
                "outer_fold": None,
                "fire_pixels": 0,
                "valid_pixels": v_px,
                "sat_pixels": s_px,
                "has_nan": int(rad.has_nan),
                "has_inf": int(rad.has_inf),
                "verified_at": verified_at,
            }
        )

    agg_sha = compute_aggregate_sha256(inventory_rows)
    return {
        "inventory_rows": inventory_rows,
        "aggregate_sha256": agg_sha,
        "patch_rows": patch_rows,
        "observed_unit_count": len(all_keys),
        "observed_valid_count": valid_patches,
        "observed_jointly_valid_count": jointly_valid_patches,
        "observed_fire_units": 0,
        "observed_fire_pixels": 0,
        "valid_pixel_count": total_valid_pixels,
        "nodata_pixel_count": total_nodata_pixels,
        "sat_swir_pixel_count": total_sat_pixels,
        "nan_inf_count": nan_inf_count,
    }


def _audit_calfire(
    calfire_dir: Path,
    cfg: dict[str, Any],
    verified_at: str,
) -> dict[str, Any]:
    """Stream-hash and radiometrically audit all CalFire S2-25Fires chips, masks, and review PNGs."""
    bands_cfg = cfg["bands"]
    ds_cfg = cfg["datasets"]["calfire_s2_25fires"]
    stretch_cfg = ds_cfg["stretch_max_reflectance"]
    stretch_max = (float(stretch_cfg["B12"]), float(stretch_cfg["B11"]), float(stretch_cfg["B8A"]))
    sat_u8 = int(bands_cfg["calfire_saturation_uint8"])
    expected_h = int(ds_cfg["patch_height"])
    expected_w = int(ds_cfg["patch_width"])

    inventory_rows: list[dict[str, Any]] = []
    imgs_by_name: dict[str, Path] = {}
    masks_by_name: dict[str, Path] = {}
    hand_by_name: dict[str, Path] = {}

    for fpath in sorted(calfire_dir.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(calfire_dir)
        if _is_hidden_relative(rel):
            continue
        role = _classify_calfire_role(rel)
        if role == "chip_image":
            imgs_by_name[fpath.name] = fpath
        elif role == "rule_mask":
            masks_by_name[fpath.name] = fpath
        elif role == "analyst_hand_mask":
            hand_by_name[fpath.name] = fpath
        else:
            raw, size_b, digest = _read_and_hash_small_file(fpath)
            del raw
            inventory_rows.append(
                {
                    "dataset_id": "calfire_s2_25fires",
                    "relative_path": rel.as_posix(),
                    "role": role,
                    "size_bytes": size_b,
                    "sha256": digest,
                }
            )

    partitions_df = pd.read_csv(calfire_dir / "partitions.csv")
    summary_df = pd.read_csv(calfire_dir / "summary.csv")
    fire_to_split = dict(zip(partitions_df["fire"], partitions_df["split"]))

    if set(imgs_by_name.keys()) != set(masks_by_name.keys()) or set(imgs_by_name.keys()) != set(
        summary_df["file_name"]
    ):
        raise RuntimeError("CalFire filename mismatch across images/, masks/, and summary.csv")

    summary_map = summary_df.set_index("file_name").to_dict(orient="index")
    test_fires = sorted(partitions_df.loc[partitions_df["split"] == "test", "fire"].tolist())
    test_chip_names = set(summary_df.loc[summary_df["fire"].isin(test_fires), "file_name"].tolist())
    if not set(hand_by_name.keys()).issubset(test_chip_names):
        extra = sorted(set(hand_by_name.keys()) - test_chip_names)
        raise RuntimeError(f"Analyst hand masks found outside test chips: {extra[:5]}")

    patch_rows: list[dict[str, Any]] = []
    valid_chips = 0
    fire_chips = 0
    total_fire_pixels = 0
    total_valid_pixels = 0
    total_ignore_pixels = 0
    total_sat_pixels = 0
    nan_inf_count = 0

    for fname in sorted(imgs_by_name.keys()):
        img_p = imgs_by_name[fname]
        msk_p = masks_by_name[fname]

        img_bytes, img_size, img_sha = _read_and_hash_small_file(img_p)
        inventory_rows.append(
            {
                "dataset_id": "calfire_s2_25fires",
                "relative_path": img_p.relative_to(calfire_dir).as_posix(),
                "role": "chip_image",
                "size_bytes": img_size,
                "sha256": img_sha,
            }
        )
        with Image.open(io.BytesIO(img_bytes)) as im_handle:
            img_arr = np.asarray(im_handle)

        msk_bytes, msk_size, msk_sha = _read_and_hash_small_file(msk_p)
        inventory_rows.append(
            {
                "dataset_id": "calfire_s2_25fires",
                "relative_path": msk_p.relative_to(calfire_dir).as_posix(),
                "role": "rule_mask",
                "size_bytes": msk_size,
                "sha256": msk_sha,
            }
        )
        with Image.open(io.BytesIO(msk_bytes)) as msk_handle:
            msk_arr = np.asarray(msk_handle)

        if img_arr.shape != (expected_h, expected_w, 3) or msk_arr.shape != (expected_h, expected_w):
            raise RuntimeError(f"Invalid CalFire chip shape {fname}: {img_arr.shape} / {msk_arr.shape}")

        rad = process_calfire_l2a(
            img_arr,
            msk_arr,
            stretch_max=stretch_max,
            saturation_u8=sat_u8,
            ignore_label=255,
        )
        if rad.has_nan or rad.has_inf:
            nan_inf_count += 1
            raise RuntimeError(f"Non-finite reflectance detected in CalFire {fname}")

        v_px = int(np.count_nonzero(rad.valid_mask))
        ig_px = expected_h * expected_w - v_px
        s_px = int(np.count_nonzero(rad.sat_swir))
        f_px = int(np.count_nonzero(msk_arr == 1))

        expected_row_fp = int(summary_map[fname]["fire_px"])
        if f_px != expected_row_fp:
            raise RuntimeError(
                f"CalFire summary.csv fire_px mismatch on {fname}: mask={f_px} vs csv={expected_row_fp}"
            )

        if v_px > 0:
            valid_chips += 1
        if f_px > 0:
            fire_chips += 1
        total_fire_pixels += f_px
        total_valid_pixels += v_px
        total_ignore_pixels += ig_px
        total_sat_pixels += s_px

        fire_name = str(summary_map[fname]["fire"])
        patch_rows.append(
            {
                "patch_id": img_p.stem,
                "dataset": "calfire",
                "tile_id": fire_name,
                "cluster_id": None,
                "outer_fold": None,
                "fire_pixels": f_px,
                "valid_pixels": v_px,
                "sat_pixels": s_px,
                "has_nan": int(rad.has_nan),
                "has_inf": int(rad.has_inf),
                "verified_at": verified_at,
            }
        )

    analyst_nonempty = 0
    for fname in sorted(hand_by_name.keys()):
        hp = hand_by_name[fname]
        h_bytes, h_size, h_sha = _read_and_hash_small_file(hp)
        inventory_rows.append(
            {
                "dataset_id": "calfire_s2_25fires",
                "relative_path": hp.relative_to(calfire_dir).as_posix(),
                "role": "analyst_hand_mask",
                "size_bytes": h_size,
                "sha256": h_sha,
            }
        )
        with Image.open(io.BytesIO(h_bytes)) as h_handle:
            h_arr = np.asarray(h_handle)
        if h_arr.shape != (expected_h, expected_w):
            raise RuntimeError(f"Invalid analyst hand mask shape {fname}: {h_arr.shape}")
        validate_label_values(h_arr, {0, 1}, expected_dtype=np.uint8, context=f"analyst:{fname}")
        if np.any(h_arr == 1):
            analyst_nonempty += 1

    # Reconcile partitions.csv totals against observed chip/mask pixel totals.
    if int(partitions_df["chips"].sum()) != len(imgs_by_name):
        raise RuntimeError(
            f"CalFire partitions.csv chips sum {int(partitions_df['chips'].sum())} != {len(imgs_by_name)}"
        )
    if int(partitions_df["fire_chips"].sum()) != fire_chips:
        raise RuntimeError(
            f"CalFire partitions.csv fire_chips sum {int(partitions_df['fire_chips'].sum())} != {fire_chips}"
        )
    if int(partitions_df["fire_px"].sum()) != total_fire_pixels:
        raise RuntimeError(
            f"CalFire partitions.csv fire_px sum {int(partitions_df['fire_px'].sum())} != {total_fire_pixels}"
        )

    split_summary = []
    for split_name in ("train", "val", "test"):
        sub_p = partitions_df.loc[partitions_df["split"] == split_name]
        split_summary.append(
            {
                "partition": split_name,
                "fires_count": int(len(sub_p)),
                "fire_names": ";".join(sorted(sub_p["fire"].tolist())),
                "chips_count": int(sub_p["chips"].sum()),
                "rule_fire_chips_count": int(sub_p["fire_chips"].sum()),
                "rule_fire_pixels": int(sub_p["fire_px"].sum()),
                "analyst_hand_masks_count": len(hand_by_name) if split_name == "test" else 0,
                "analyst_nonempty_masks_count": analyst_nonempty if split_name == "test" else 0,
            }
        )

    agg_sha = compute_aggregate_sha256(inventory_rows)
    return {
        "inventory_rows": inventory_rows,
        "aggregate_sha256": agg_sha,
        "patch_rows": patch_rows,
        "observed_fires": int(len(partitions_df)),
        "partition_fire_counts": {
            s: int((partitions_df["split"] == s).sum()) for s in ("train", "val", "test")
        },
        "partition_chip_counts": {
            s: int(partitions_df.loc[partitions_df["split"] == s, "chips"].sum())
            for s in ("train", "val", "test")
        },
        "test_incidents": sorted(test_fires),
        "test_chips_count": len(test_chip_names),
        "human_reviewed_test_chips": len(hand_by_name),
        "analyst_nonempty_masks_count": analyst_nonempty,
        "split_summary": split_summary,
        "fire_to_split": fire_to_split,
        "observed_unit_count": len(imgs_by_name),
        "observed_valid_count": valid_chips,
        "observed_jointly_valid_count": valid_chips,
        "observed_fire_units": fire_chips,
        "observed_fire_pixels": total_fire_pixels,
        "valid_pixel_count": total_valid_pixels,
        "nodata_pixel_count": total_ignore_pixels,
        "sat_swir_pixel_count": total_sat_pixels,
        "nan_inf_count": nan_inf_count,
    }


def _reconcile_counts(
    cfg: dict[str, Any],
    fusioka_res: dict[str, Any],
    seamlines_res: dict[str, Any],
    calfire_res: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build expected-vs-observed ingestion audit rows and stop immediately on any mismatch."""
    ds_cfg = cfg["datasets"]
    f_exp = ds_cfg["fusioka_s2"]
    s_exp = ds_cfg["fusioka_seamlines"]
    c_exp = ds_cfg["calfire_s2_25fires"]
    exp_zero_tiles = sorted(cfg["splits"]["zero_fire_tiles"])

    p_fires = calfire_res["partition_fire_counts"]
    p_chips = calfire_res["partition_chip_counts"]
    checks: list[tuple[str, str, Any, Any, str]] = [
        ("fusioka_s2", "tiles_count", int(f_exp["expected_tiles"]), fusioka_res["observed_tiles"], "26 MGRS scenes"),
        ("fusioka_s2", "fire_tiles_count", int(f_exp["expected_fire_tiles"]), fusioka_res["observed_fire_tiles"], "22 fire-bearing tiles"),
        ("fusioka_s2", "zero_fire_tiles_count", int(f_exp["expected_zero_fire_tiles"]), len(fusioka_res["observed_zero_fire_tiles"]), "4 zero-fire tiles"),
        ("fusioka_s2", "zero_fire_tile_ids", ",".join(exp_zero_tiles), ",".join(fusioka_res["observed_zero_fire_tiles"]), "exact tile IDs"),
        ("fusioka_s2", "total_patches", int(f_exp["expected_patches"]), fusioka_res["observed_unit_count"], "256x256 L1C patches"),
        ("fusioka_s2", "valid_patches_max_core_gt_0", int(f_exp["expected_valid_patches"]), fusioka_res["observed_valid_count"], "max(B12, B11, B8A) > 0"),
        ("fusioka_s2", "jointly_valid_patches_all_core_gt_0", int(f_exp["expected_jointly_valid_patches"]), fusioka_res["observed_jointly_valid_count"], "any(all((B12,B11,B8A) > 0))"),
        ("fusioka_s2", "fire_patches", int(f_exp["expected_fire_patches"]), fusioka_res["observed_fire_units"], "patches with mask1==1 > 0"),
        ("fusioka_s2", "mask1_fire_pixels", int(f_exp["expected_mask1_fire_pixels"]), fusioka_res["observed_fire_pixels"], "total mask1 fire pixels"),
        ("fusioka_s2", "nan_inf_count", 0, fusioka_res["nan_inf_count"], "zero non-finite scaled values"),
        ("fusioka_seamlines", "total_patches", int(s_exp["expected_patches"]), seamlines_res["observed_unit_count"], "gdal_patches_441/ patches"),
        ("fusioka_seamlines", "valid_patches_max_core_gt_0", int(s_exp["expected_patches"]), seamlines_res["observed_valid_count"], "max(B12, B11, B8A) > 0"),
        ("fusioka_seamlines", "jointly_valid_patches_all_core_gt_0", int(s_exp["expected_patches"]), seamlines_res["observed_jointly_valid_count"], "any(all((B12,B11,B8A) > 0))"),
        ("fusioka_seamlines", "fire_patches", 0, seamlines_res["observed_fire_units"], "no manual fire labels"),
        ("fusioka_seamlines", "nan_inf_count", 0, seamlines_res["nan_inf_count"], "zero non-finite scaled values"),
        ("calfire_s2_25fires", "total_fires", int(c_exp["expected_fires"]), calfire_res["observed_fires"], "18 train / 3 val / 4 test"),
        ("calfire_s2_25fires", "partition_fire_counts", "18/3/4", f"{p_fires['train']}/{p_fires['val']}/{p_fires['test']}", "train/val/test incident counts"),
        ("calfire_s2_25fires", "total_chips", int(c_exp["expected_chips"]), calfire_res["observed_unit_count"], "1470 train / 246 val / 432 test"),
        ("calfire_s2_25fires", "partition_chip_counts", "1470/246/432", f"{p_chips['train']}/{p_chips['val']}/{p_chips['test']}", "train/val/test chip counts"),
        ("calfire_s2_25fires", "rule_fire_chips", 841, calfire_res["observed_fire_units"], "chips with SWIR rule fire_px > 0"),
        ("calfire_s2_25fires", "rule_fire_pixels", 431427, calfire_res["observed_fire_pixels"], "total SWIR rule fire pixels"),
        ("calfire_s2_25fires", "test_incident_ids", "CALDWELL,Hopkins,Slater,Windy", ",".join(calfire_res["test_incidents"]), "pinned v1.0.0 test fires"),
        ("calfire_s2_25fires", "test_chips_count", 432, calfire_res["test_chips_count"], "test split chips"),
        ("calfire_s2_25fires", "human_reviewed_test_chips", int(c_exp["human_reviewed_test_chips"]), calfire_res["human_reviewed_test_chips"], "analyst_review/hand_masks PNGs"),
        ("calfire_s2_25fires", "analyst_nonempty_masks", 55, calfire_res["analyst_nonempty_masks_count"], "non-empty analyst hand masks"),
        ("calfire_s2_25fires", "nan_inf_count", 0, calfire_res["nan_inf_count"], "zero non-finite scaled values"),
    ]

    audit_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for ds_id, name, exp_v, obs_v, notes in checks:
        ok = exp_v == obs_v
        audit_rows.append(
            {
                "dataset_id": ds_id,
                "check_name": name,
                "expected_value": exp_v,
                "observed_value": obs_v,
                "status": "PASS" if ok else "FAIL",
                "notes": notes,
            }
        )
        if not ok:
            failures.append(f"{ds_id}.{name}: expected={exp_v!r} vs observed={obs_v!r}")

    if failures:
        raise RuntimeError("Phase 1 ingestion reconciliation failed:\n  - " + "\n  - ".join(failures))
    return audit_rows


def ingest_and_audit_all(
    cfg: dict[str, Any] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run full Phase 1 ingestion, checksum inventory, radiometry audit, split manifest & SQLite DB."""
    if cfg is None:
        cfg = load_config()

    paths_cfg = cfg["paths"]
    fusioka_dir = resolve_repo_path(paths_cfg["fusioka_s2_dir"], repo_root=repo_root)
    seamlines_dir = resolve_repo_path(paths_cfg["seamlines_dir"], repo_root=repo_root)
    calfire_dir = resolve_repo_path(paths_cfg["calfire_dir"], repo_root=repo_root)
    downloads_dir = resolve_repo_path(paths_cfg["downloads_dir"], repo_root=repo_root)
    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    registry_db_path = resolve_repo_path(paths_cfg["registry_db"], repo_root=repo_root)
    inventory_csv_path = repo_root / "data" / "file_inventory_sha256.csv"

    tables_dir.mkdir(parents=True, exist_ok=True)
    inventory_csv_path.parent.mkdir(parents=True, exist_ok=True)

    archive_state = _verify_archive_downloads_absent(downloads_dir)
    if archive_state != ARCHIVE_SOURCE_STATE:
        raise RuntimeError(f"Unexpected downloads directory state: {archive_state}")

    verified_at = utc_now_iso()

    fusioka_res = _audit_fusioka_s2(fusioka_dir, cfg, verified_at)
    seamlines_res = _audit_fusioka_seamlines(seamlines_dir, cfg, verified_at)
    calfire_res = _audit_calfire(calfire_dir, cfg, verified_at)

    audit_rows = _reconcile_counts(cfg, fusioka_res, seamlines_res, calfire_res)

    # Write full raw file SHA-256 inventory (git-ignored under data/).
    all_inv_rows = sorted(
        fusioka_res["inventory_rows"] + seamlines_res["inventory_rows"] + calfire_res["inventory_rows"],
        key=lambda r: (r["dataset_id"], r["relative_path"]),
    )
    with inventory_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset_id", "relative_path", "role", "size_bytes", "sha256"],
        )
        writer.writeheader()
        writer.writerows(all_inv_rows)

    # Construct and verify deterministic 24-cluster 5-fold split manifest + re-run check.
    manifest = build_fusioka_split_manifest(
        fusioka_res["tile_stats"],
        cfg,
        scene_geo=fusioka_res["scene_geo"],
    )
    manifest_repeat = build_fusioka_split_manifest(
        fusioka_res["tile_stats"],
        cfg,
        scene_geo=fusioka_res["scene_geo"],
    )
    if (
        manifest["cluster_to_fold"] != manifest_repeat["cluster_to_fold"]
        or manifest["tile_to_fold"] != manifest_repeat["tile_to_fold"]
        or manifest["inner_4fold_splits"] != manifest_repeat["inner_4fold_splits"]
    ):
        raise RuntimeError("Split manifest construction failed deterministic reproducibility check!")

    expected_tiles = {r["tile_id"] for r in fusioka_res["tile_stats"]}
    split_audit = audit_split_manifest(
        manifest,
        expected_tiles=expected_tiles,
        locked_pairs=cfg["splits"]["locked_close_pairs"],
        expected_num_clusters=int(cfg["splits"]["num_clusters"]),
        expected_num_folds=int(cfg["splits"]["num_folds"]),
        min_macro_holdout_km=float(cfg["splits"]["macro_regional_holdout_km"]),
    )
    split_audit["deterministic_rerun_identical"] = True
    split_paths = export_split_artifacts(manifest, split_audit, tables_dir)

    # Populate cluster_id & outer_fold onto Fusioka S2 patch rows and write SQLite registry.
    for row in fusioka_res["patch_rows"]:
        tid = row["tile_id"]
        row["cluster_id"] = manifest["tile_to_cluster"][tid]
        row["outer_fold"] = manifest["tile_to_fold"][tid]

    all_patch_rows = (
        fusioka_res["patch_rows"] + seamlines_res["patch_rows"] + calfire_res["patch_rows"]
    )
    conn = init_registry(registry_db_path)
    try:
        # Atomically replace Phase 1 patch rows so stale rows never survive re-ingestion.
        replace_patches(conn, all_patch_rows)
        reg_audit = audit_registry(
            conn,
            repo_root=repo_root,
            require_empty_normalization_stats=True,
        )
    finally:
        conn.close()

    # Write dataset_manifest.csv (D-01 exact columns)
    ds_cfg = cfg["datasets"]
    manifest_rows = [
        {
            "dataset_id": "fusioka_s2",
            "source_pin": f"{ds_cfg['fusioka_s2']['citation']} ({ds_cfg['fusioka_s2']['doi']})",
            "archive_source_state": archive_state,
            "expected_unit_count": int(ds_cfg["fusioka_s2"]["expected_patches"]),
            "observed_unit_count": fusioka_res["observed_unit_count"],
            "expected_valid_count": int(ds_cfg["fusioka_s2"]["expected_valid_patches"]),
            "observed_valid_count": fusioka_res["observed_valid_count"],
            "expected_jointly_valid_count": int(ds_cfg["fusioka_s2"]["expected_jointly_valid_patches"]),
            "observed_jointly_valid_count": fusioka_res["observed_jointly_valid_count"],
            "expected_fire_units": int(ds_cfg["fusioka_s2"]["expected_fire_patches"]),
            "observed_fire_units": fusioka_res["observed_fire_units"],
            "expected_fire_pixels": int(ds_cfg["fusioka_s2"]["expected_mask1_fire_pixels"]),
            "observed_fire_pixels": fusioka_res["observed_fire_pixels"],
            "radiometry_dtype": "uint16",
            "label_dtype": "uint8",
            "band_order": "B12,B11,B8A (indices [5,4,3] of 6-band stack)",
            "valid_pixel_count": fusioka_res["valid_pixel_count"],
            "nodata_pixel_count": fusioka_res["nodata_pixel_count"],
            "sat_swir_pixel_count": fusioka_res["sat_swir_pixel_count"],
            "nan_inf_count": fusioka_res["nan_inf_count"],
            "aggregate_sha256": fusioka_res["aggregate_sha256"],
            "verified_at": verified_at,
        },
        {
            "dataset_id": "fusioka_seamlines",
            "source_pin": f"{ds_cfg['fusioka_seamlines']['citation']} ({ds_cfg['fusioka_seamlines']['doi']})",
            "archive_source_state": archive_state,
            "expected_unit_count": int(ds_cfg["fusioka_seamlines"]["expected_patches"]),
            "observed_unit_count": seamlines_res["observed_unit_count"],
            "expected_valid_count": int(ds_cfg["fusioka_seamlines"]["expected_patches"]),
            "observed_valid_count": seamlines_res["observed_valid_count"],
            "expected_jointly_valid_count": int(ds_cfg["fusioka_seamlines"]["expected_patches"]),
            "observed_jointly_valid_count": seamlines_res["observed_jointly_valid_count"],
            "expected_fire_units": 0,
            "observed_fire_units": 0,
            "expected_fire_pixels": 0,
            "observed_fire_pixels": 0,
            "radiometry_dtype": "uint16",
            "label_dtype": "uint16_rule_only",
            "band_order": "B12,B11,B8A",
            "valid_pixel_count": seamlines_res["valid_pixel_count"],
            "nodata_pixel_count": seamlines_res["nodata_pixel_count"],
            "sat_swir_pixel_count": seamlines_res["sat_swir_pixel_count"],
            "nan_inf_count": seamlines_res["nan_inf_count"],
            "aggregate_sha256": seamlines_res["aggregate_sha256"],
            "verified_at": verified_at,
        },
        {
            "dataset_id": "calfire_s2_25fires",
            "source_pin": f"{ds_cfg['calfire_s2_25fires']['citation']} (Zenodo v1.0.0 {ds_cfg['calfire_s2_25fires']['zenodo_record_id']})",
            "archive_source_state": archive_state,
            "expected_unit_count": int(ds_cfg["calfire_s2_25fires"]["expected_chips"]),
            "observed_unit_count": calfire_res["observed_unit_count"],
            "expected_valid_count": int(ds_cfg["calfire_s2_25fires"]["expected_chips"]),
            "observed_valid_count": calfire_res["observed_valid_count"],
            "expected_jointly_valid_count": int(ds_cfg["calfire_s2_25fires"]["expected_chips"]),
            "observed_jointly_valid_count": calfire_res["observed_jointly_valid_count"],
            "expected_fire_units": 841,
            "observed_fire_units": calfire_res["observed_fire_units"],
            "expected_fire_pixels": 431427,
            "observed_fire_pixels": calfire_res["observed_fire_pixels"],
            "radiometry_dtype": "uint8",
            "label_dtype": "uint8",
            "band_order": "R=B12,G=B11,B=B8A (stretch [0.60,0.50,0.45])",
            "valid_pixel_count": calfire_res["valid_pixel_count"],
            "nodata_pixel_count": calfire_res["nodata_pixel_count"],
            "sat_swir_pixel_count": calfire_res["sat_swir_pixel_count"],
            "nan_inf_count": calfire_res["nan_inf_count"],
            "aggregate_sha256": calfire_res["aggregate_sha256"],
            "verified_at": verified_at,
        },
    ]

    dataset_manifest_csv = tables_dir / "dataset_manifest.csv"
    ingestion_audit_csv = tables_dir / "ingestion_audit.csv"
    calfire_audit_csv = tables_dir / "calfire_partition_audit.csv"
    fusioka_tiles_csv = tables_dir / "fusioka_tile_summary.csv"

    pd.DataFrame(manifest_rows).to_csv(dataset_manifest_csv, index=False)
    pd.DataFrame(audit_rows).to_csv(ingestion_audit_csv, index=False)
    pd.DataFrame(calfire_res["split_summary"]).to_csv(calfire_audit_csv, index=False)

    tile_summary_rows = []
    for t in fusioka_res["tile_stats"]:
        tid = t["tile_id"]
        tile_summary_rows.append(
            {
                **t,
                "cluster_id": manifest["tile_to_cluster"][tid],
                "outer_fold": manifest["tile_to_fold"][tid],
                "is_zero_fire": t["fire_pixels"] == 0,
            }
        )
    pd.DataFrame(tile_summary_rows).to_csv(fusioka_tiles_csv, index=False)

    return {
        "archive_source_state": archive_state,
        "inventory_file_count": len(all_inv_rows),
        "inventory_csv": str(inventory_csv_path),
        "dataset_manifest_csv": str(dataset_manifest_csv),
        "ingestion_audit_csv": str(ingestion_audit_csv),
        "calfire_partition_audit_csv": str(calfire_audit_csv),
        "fusioka_tile_summary_csv": str(fusioka_tiles_csv),
        "split_paths": {k: str(v) for k, v in split_paths.items()},
        "split_audit": split_audit,
        "registry_audit": reg_audit,
    }


def main() -> int:
    """CLI entrypoint for Phase 1 ingestion, audit, splits, and registry population."""
    import json

    summary = ingest_and_audit_all()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
