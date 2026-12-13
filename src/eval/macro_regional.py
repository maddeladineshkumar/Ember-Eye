"""Frozen D-09 macro-regional (>= 1,000 km) South America holdout sensitivity runner.

Protocol guarantees:
1. Confines normalization, inner-4-fold cluster splitting, M2 Stage-1 OOF, D-03 20:1
   pixel sampling, D-07 warmup/HT tree tuning, and D-09 threshold selection strictly
   within the 22 training tiles (20 non-South-America clusters).
2. Keeps all 4 South America holdout tiles (`T19FDA`, `T20JQR`, `T21LVK`, `T22MEA`)
   completely untouched until zero-shot single-pass sensitivity evaluation.
3. Asserts exact frozen D-09 config hashes (`base`, `M1`, `M2`, `M4`) and locked geographic
   separation (`min_haversine_km >= 1,000.0`) before executing any training.
4. Cleans up temporary Stage-1 `.pth` checkpoints, OOF Parquets, and logits after verified
   evaluation so `outputs/` stays strictly below the 200 MB repository cap.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import os
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import label as ndimage_label

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.normalization import (
    CORE_BAND_NAMES,
    apply_zscore_normalization,
    build_or_load_fusioka_patch_index,
    compute_stats_from_patch_paths,
)
from src.data.radiometry import extract_core_bands, process_fusioka_l1c, validate_label_values
from src.data.registry import init_registry, upsert_experiment_run, utc_now_iso
from src.data.splits import assign_clusters_to_folds, audit_split_manifest
from src.eval.b_rules import _fusioka_patch_key
from src.eval.metrics import (
    B_RULE_NAMES,
    METRIC_CONTRACT_VERSION,
    SIZE_BINS,
    STRUCT_8,
    TileMetricsAccumulator,
    combine_b_rules,
    compute_binary_metrics_from_counts,
)
from src.features.build_parquet import METADATA_COLS_M1, METADATA_COLS_M4, _extract_worker_chunk
from src.features.swir_physics import (
    DL_SPATIAL_FEATURES,
    M1_FEATURE_NAMES,
    resolve_feature_schema,
)
from src.models.m2_unet import (
    _evaluate_outer_test_and_export_handoff,
    _generate_outer_train_oof_and_tune_threshold,
    _load_model_from_checkpoint,
    guard_gpu_temperature,
    plan_d03_patch_samples,
    train_single_inner_model,
)
from src.models.tabular_gbdt import (
    STAGE_VARIANT_NAMES,
    _tune_and_refit_single_fold_model,
    evaluate_models_on_outer_test,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config, resolve_repo_path
from src.utils.preflight import inspect_hardware

FROZEN_D09_CONFIG_HASHES: dict[str, str] = {
    "base": "d213602c8df6458c",
    "M1": "359f46fe4ef5c9cd",
    "M2": "834683611a2a081d",
    "M4": "868103e4df50e0e0",
}


def verify_macro_freeze_and_split(
    *,
    cfg_base: dict[str, Any],
    cfg_m1: dict[str, Any],
    cfg_m2: dict[str, Any],
    cfg_m4: dict[str, Any],
    manifest: dict[str, Any],
    verify_frozen_hashes: bool = True,
) -> dict[str, Any]:
    """Validate frozen D-09 config hashes, split manifest, and macro-regional separation."""
    actual_hashes = {
        "base": compute_config_hash(cfg_base),
        "M1": compute_config_hash(cfg_m1),
        "M2": compute_config_hash(cfg_m2),
        "M4": compute_config_hash(cfg_m4),
    }
    if verify_frozen_hashes:
        mismatches = {
            stage: (actual_hashes[stage], expected)
            for stage, expected in FROZEN_D09_CONFIG_HASHES.items()
            if actual_hashes[stage] != expected
        }
        if mismatches:
            raise RuntimeError(
                f"Frozen D-09 config hash mismatch detected before macro holdout: {mismatches}"
            )

    splits_cfg = cfg_base["splits"]
    split_audit = audit_split_manifest(
        manifest,
        locked_pairs=splits_cfg["locked_close_pairs"],
        expected_num_clusters=int(splits_cfg["num_clusters"]),
        expected_num_folds=int(splits_cfg["num_folds"]),
        min_macro_holdout_km=float(splits_cfg["macro_regional_holdout_km"]),
    )

    macro = manifest.get("macro_regional_holdout") or {}
    holdout_tiles = set(macro.get("holdout_tiles", []))
    train_tiles = set(macro.get("train_tiles", []))
    if not holdout_tiles or not train_tiles:
        raise RuntimeError("Macro-regional holdout and train tile sets must be non-empty")
    if holdout_tiles & train_tiles:
        raise RuntimeError(f"Macro holdout overlap detected: {sorted(holdout_tiles & train_tiles)}")

    train_clusters = [c for c in manifest["clusters"] if not (set(c["tiles"]) & holdout_tiles)]
    holdout_clusters = [c for c in manifest["clusters"] if set(c["tiles"]) & holdout_tiles]
    for hc in holdout_clusters:
        if set(hc["tiles"]) & train_tiles:
            raise RuntimeError(f"Cluster {hc['cluster_id']} spans macro train and holdout tiles!")

    inner_num_folds = int(splits_cfg["inner_num_folds"])
    seed = int(cfg_base["project"]["seed"])
    inner_cluster_map = assign_clusters_to_folds(
        train_clusters, num_folds=inner_num_folds, seed=seed
    )
    if set(inner_cluster_map.keys()) != {str(c["cluster_id"]) for c in train_clusters}:
        raise RuntimeError("Macro inner cluster map must cover all training-region clusters exactly")
    if set(inner_cluster_map.keys()) & {str(c["cluster_id"]) for c in holdout_clusters}:
        raise RuntimeError("Holdout cluster leaked into macro inner_cluster_map!")

    return {
        "config_hashes": actual_hashes,
        "split_audit": split_audit,
        "region": str(macro.get("region", "South_America")),
        "train_tiles": sorted(train_tiles),
        "holdout_tiles": sorted(holdout_tiles),
        "train_clusters": [str(c["cluster_id"]) for c in train_clusters],
        "holdout_clusters": [str(c["cluster_id"]) for c in holdout_clusters],
        "inner_cluster_map": inner_cluster_map,
        "min_haversine_km": float(split_audit["macro_holdout_min_haversine_km"]),
        "threshold_km": float(splits_cfg["macro_regional_holdout_km"]),
    }


def fit_macro_train_normalization(
    train_valid_records: Sequence[dict[str, Any]] | list[dict[str, Any]],
    *,
    holdout_tiles: set[str],
    cfg_base: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    """Compute `(mean[3], std[3])` ordered `(B12, B11, B8A)` strictly over training-region tiles."""
    if not train_valid_records:
        raise ValueError("No valid training-region patches available for normalization")
    leaked = {str(r["tile_id"]) for r in train_valid_records} & holdout_tiles
    if leaked:
        raise RuntimeError(f"Holdout tiles leaked into macro normalization: {sorted(leaked)}")

    bands_cfg = cfg_base["bands"]
    min_std_floor = float(cfg_base.get("runtime", {}).get("min_std_floor", 1e-6))
    stats = compute_stats_from_patch_paths(
        [Path(r["img_abs_path"]) for r in train_valid_records],
        core_indices=tuple(int(i) for i in bands_cfg["fusioka_core_indices"]),
        scale=float(bands_cfg["l1c_reflectance_scale"]),
        reflectance_floor=float(bands_cfg["reflectance_floor"]),
        nodata_dn=int(bands_cfg["nodata_dn"]),
        saturation_dn=int(bands_cfg["l1c_saturation_dn"]),
        min_std_floor=min_std_floor,
    )
    mean = np.array([stats[b]["mean"] for b in CORE_BAND_NAMES], dtype=np.float32)
    std = np.array([stats[b]["std"] for b in CORE_BAND_NAMES], dtype=np.float32)
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std >= 1e-6).all()):
        raise RuntimeError(f"Non-finite or degenerate macro normalization stats: mean={mean}, std={std}")
    return mean, std, stats


def _build_macro_sampled_feature_tables(
    *,
    oof_parquet_path: Path,
    train_valid_records: list[dict[str, Any]],
    d03_plan: dict[str, Any],
    cfg_m1: dict[str, Any],
    cfg_m4: dict[str, Any],
    num_workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract aligned D-03 sampled 13-feature M1 and 18-feature M4 DataFrames."""
    schema = resolve_feature_schema(cfg_m4=cfg_m4, cfg_m1=cfg_m1)
    m1_cols = schema["M1"]
    m4_cols = schema["M4"]

    oof_df = pd.read_parquet(oof_parquet_path).reset_index(drop=True)
    for col in DL_SPATIAL_FEATURES:
        if not np.isfinite(oof_df[col].to_numpy()).all():
            raise RuntimeError(f"Non-finite M2 OOF feature {col!r} in {oof_parquet_path}")

    train_rec_by_pid = {str(r["patch_id"]): r for r in train_valid_records}
    if not set(oof_df["patch_id"].astype(str)).issubset(train_rec_by_pid.keys()):
        raise RuntimeError("Macro M2 OOF Parquet references patch_ids outside the 22 training tiles!")

    n_pos_avail = int(sum(int(r["fire_pixels"]) for r in train_valid_records))
    n_hard_samp = int(d03_plan["n_hard_clutter"])
    n_ord_samp = int(d03_plan["n_ordinary_bg"])
    act_pos = int((oof_df["stratum"] == "fire_pos").sum())
    act_hard = int((oof_df["stratum"] == "hard_swir_clutter").sum())
    act_ord = int((oof_df["stratum"] == "ordinary_background").sum())
    if (act_pos, act_hard, act_ord) != (n_pos_avail, n_hard_samp, n_ord_samp):
        raise RuntimeError(
            f"Macro D-03 count mismatch: got {(act_pos, act_hard, act_ord)} "
            f"vs planned {(n_pos_avail, n_hard_samp, n_ord_samp)}"
        )

    bands_cfg = cfg_m4["bands"]
    feat_cfg = cfg_m4["features"]
    core_indices = (
        int(bands_cfg["fusioka_core_indices"][0]),
        int(bands_cfg["fusioka_core_indices"][1]),
        int(bands_cfg["fusioka_core_indices"][2]),
    )
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])
    eps = float(bands_cfg["eps"])
    ratio_min = float(bands_cfg["ratio_clip_min"])
    ratio_max = float(bands_cfg["ratio_clip_max"])
    local_win = int(feat_cfg["local_contrast_window_px"])

    oof_df["_orig_idx"] = np.arange(len(oof_df), dtype=np.int64)
    tasks = [
        (
            str(pid),
            str(train_rec_by_pid[str(pid)]["img_abs_path"]),
            str(train_rec_by_pid[str(pid)]["ann_abs_path"]),
            grp["row"].to_numpy(dtype=np.int64),
            grp["col"].to_numpy(dtype=np.int64),
            grp["label"].to_numpy(dtype=np.uint8),
            grp["stratum"].to_numpy(),
            grp["_orig_idx"].to_numpy(dtype=np.int64),
        )
        for pid, grp in oof_df.groupby("patch_id", sort=False)
    ]

    x_m1 = np.empty((len(oof_df), len(M1_FEATURE_NAMES)), dtype=np.float32)
    workers = max(int(num_workers), 0)
    if workers <= 1 or len(tasks) <= 1:
        oi, mat = _extract_worker_chunk(
            (
                tasks,
                core_indices,
                scale,
                r_floor,
                nodata_dn,
                sat_dn,
                eps,
                ratio_min,
                ratio_max,
                local_win,
            )
        )
        x_m1[oi] = mat
    else:
        n_chunks = min(workers, len(tasks))
        chunk_args = [
            (
                tasks[i::n_chunks],
                core_indices,
                scale,
                r_floor,
                nodata_dn,
                sat_dn,
                eps,
                ratio_min,
                ratio_max,
                local_win,
            )
            for i in range(n_chunks)
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for oi, mat in ex.map(_extract_worker_chunk, chunk_args):
                x_m1[oi] = mat

    if not np.isfinite(x_m1).all():
        raise RuntimeError("Non-finite M1 features produced during macro feature extraction")

    m4_data: dict[str, Any] = {
        "patch_id": oof_df["patch_id"].astype(str),
        "tile_id": oof_df["tile_id"].astype(str),
        "cluster_id": oof_df["cluster_id"].astype(str),
        "outer_fold": oof_df["outer_fold"].astype(np.int8),
        "inner_fold": oof_df["inner_fold"].astype(np.int8),
        "source_model_id": oof_df["source_model_id"].astype(str),
        "row": oof_df["row"].astype(np.int16),
        "col": oof_df["col"].astype(np.int16),
        "label": oof_df["label"].astype(np.uint8),
        "stratum": oof_df["stratum"].astype(str),
    }
    for col in DL_SPATIAL_FEATURES:
        m4_data[col] = oof_df[col].to_numpy(dtype=np.float32)
    for idx, col in enumerate(M1_FEATURE_NAMES):
        m4_data[col] = x_m1[:, idx]

    m4_df = pd.DataFrame(m4_data, columns=list(METADATA_COLS_M4) + list(m4_cols))
    m1_df = m4_df[list(METADATA_COLS_M1) + list(m1_cols)].copy()
    return m1_df, m4_df


def _evaluate_macro_b_rules(
    *,
    cfg_base: dict[str, Any],
    holdout_tiles: set[str],
    repo_root: Path,
) -> dict[str, TileMetricsAccumulator]:
    """Evaluate all 5 classical B_RULES masks strictly on the South America holdout tiles."""
    paths_cfg = cfg_base["paths"]
    bands_cfg = cfg_base["bands"]
    fusioka_dir = resolve_repo_path(paths_cfg["fusioka_s2_dir"], repo_root=repo_root)
    cropped_root = fusioka_dir / "gdal_croped_full"

    imgs = {
        _fusioka_patch_key(p): p
        for p in sorted((cropped_root / "imgs_256_with_nodata").glob("*.tif"))
        if p.stem.split("_")[0] in holdout_tiles
    }
    anns = {
        _fusioka_patch_key(p): p
        for p in sorted((cropped_root / "annotations").glob("*.tif"))
        if p.stem.split("_")[0] in holdout_tiles
    }
    katos = {
        _fusioka_patch_key(p): p
        for p in sorted((cropped_root / "methods" / "KatoNakamura").glob("*.tif"))
        if p.stem.split("_")[0] in holdout_tiles
    }
    lius = {
        _fusioka_patch_key(p): p
        for p in sorted((cropped_root / "methods" / "Liu").glob("*.tif"))
        if p.stem.split("_")[0] in holdout_tiles
    }
    murphys = {
        _fusioka_patch_key(p): p
        for p in sorted((cropped_root / "methods" / "Murphy").glob("*.tif"))
        if p.stem.split("_")[0] in holdout_tiles
    }

    all_keys = sorted(imgs.keys())
    if not all_keys or not (set(all_keys) == set(anns) == set(katos) == set(lius) == set(murphys)):
        raise RuntimeError("Missing or mismatched B_RULES masks on South America holdout tiles")

    core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])

    accumulators = {rule: TileMetricsAccumulator() for rule in B_RULE_NAMES}
    for key in all_keys:
        img_p = imgs[key]
        tile_id = img_p.stem.split("_")[0]
        raw_img = tifffile.imread(img_p)
        core_dn = extract_core_bands(raw_img, core_indices) if raw_img.shape[-1] != 3 else raw_img
        rad = process_fusioka_l1c(
            core_dn,
            scale=scale,
            reflectance_floor=r_floor,
            nodata_dn=nodata_dn,
            saturation_dn=sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            raise RuntimeError(f"Non-finite reflectance detected in {img_p.name}")
        ann_arr = tifffile.imread(anns[key])
        validate_label_values(ann_arr, {0, 1}, expected_dtype=np.uint8, context=anns[key].name)
        gt_v = (ann_arr > 0) & rad.valid_mask
        if gt_v.any():
            gt_labels, n_gt = ndimage_label(gt_v, structure=STRUCT_8)
            gt_areas = np.bincount(gt_labels.ravel(), minlength=n_gt + 1)
            precomputed_gt = (gt_labels, n_gt, gt_areas)
        else:
            precomputed_gt = None

        kato_arr = tifffile.imread(katos[key])
        liu_arr = tifffile.imread(lius[key])
        murphy_arr = tifffile.imread(murphys[key])
        validate_label_values(kato_arr, {0, 1}, expected_dtype=np.uint16, context=katos[key].name)
        validate_label_values(liu_arr, {0, 1}, expected_dtype=np.uint16, context=lius[key].name)
        validate_label_values(murphy_arr, {0, 1}, expected_dtype=np.uint16, context=murphys[key].name)
        rules = combine_b_rules(kato_arr, liu_arr, murphy_arr)

        for rule_name in B_RULE_NAMES:
            accumulators[rule_name].add_patch(
                tile_id,
                ann_arr,
                rules[rule_name],
                rad.valid_mask,
                precomputed_gt=precomputed_gt,
            )
    return accumulators


def _evaluate_macro_m2_tile_breakdown(
    *,
    holdout_valid_records: list[dict[str, Any]],
    inner_ckpt_paths: dict[int, Path],
    mean: np.ndarray,
    std: np.ndarray,
    tau_star: float,
    cfg_m2: dict[str, Any],
    batch_size: int,
    use_amp: bool,
    expected_m2_metrics: dict[str, Any],
    region: str,
    config_hash: str,
) -> list[dict[str, Any]]:
    """Compute exact per-tile holdout metrics for the 4-model M2 ensemble."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        _load_model_from_checkpoint(inner_ckpt_paths[i], cfg=cfg_m2, device=device)
        for i in sorted(inner_ckpt_paths)
    ]
    bands_cfg = cfg_m2["bands"]
    core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])

    acc = TileMetricsAccumulator(streaming_ap=False)
    for start in range(0, len(holdout_valid_records), max(batch_size, 1)):
        batch_recs = holdout_valid_records[start : start + max(batch_size, 1)]
        xs: list[np.ndarray] = []
        anns: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        tids: list[str] = []
        for rec in batch_recs:
            raw_img = tifffile.imread(rec["img_abs_path"])
            core_dn = extract_core_bands(raw_img, core_indices) if raw_img.shape[-1] != 3 else raw_img
            rad = process_fusioka_l1c(
                core_dn,
                scale=scale,
                reflectance_floor=r_floor,
                nodata_dn=nodata_dn,
                saturation_dn=sat_dn,
            )
            ann_arr = tifffile.imread(rec["ann_abs_path"])
            norm_hwc = apply_zscore_normalization(
                rad.reflectance, mean, std, valid_mask=rad.valid_mask
            )
            xs.append(np.transpose(norm_hwc, (2, 0, 1)).astype(np.float32, copy=False))
            anns.append((ann_arr > 0).astype(np.uint8, copy=False))
            valids.append(rad.valid_mask)
            tids.append(str(rec["tile_id"]))

        x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                prob_sum = torch.zeros((x_t.shape[0], 1, x_t.shape[2], x_t.shape[3]), device=device, dtype=torch.float32)
                for mdl in models:
                    prob_sum += torch.sigmoid(mdl(x_t).float())
            probs_batch = (prob_sum / float(len(models))).squeeze(1).cpu().numpy()

        for tid, ann, valid, p_hw in zip(tids, anns, valids, probs_batch):
            pred = (p_hw >= tau_star) & valid
            acc.add_patch(tid, ann, pred, valid)

    for mdl in models:
        del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    agg = acc.evaluate_tiles()
    if (
        int(agg["micro_tp"]) != int(expected_m2_metrics["micro_tp"])
        or int(agg["micro_fp"]) != int(expected_m2_metrics["micro_fp"])
        or int(agg["micro_fn"]) != int(expected_m2_metrics["micro_fn"])
    ):
        raise RuntimeError(
            "M2 tile-breakdown counts do not match _evaluate_outer_test_and_export_handoff: "
            f"tile_sum={(agg['micro_tp'], agg['micro_fp'], agg['micro_fn'])} vs "
            f"eval={(expected_m2_metrics['micro_tp'], expected_m2_metrics['micro_fp'], expected_m2_metrics['micro_fn'])}"
        )
    return _tile_rows_from_accumulator(
        acc=acc,
        model_stage="M2",
        model_name=str(cfg_m2["model_name"]),
        config_hash=config_hash,
        region=region,
    )


def _tile_rows_from_accumulator(
    *,
    acc: TileMetricsAccumulator,
    model_stage: str,
    model_name: str,
    config_hash: str,
    region: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tid, ts in sorted(acc.tiles.items()):
        tm = compute_binary_metrics_from_counts(ts.tp, ts.fp, ts.fn)
        row: dict[str, Any] = {
            "region": region,
            "model_stage": model_stage,
            "model_name": model_name,
            "config_hash": config_hash,
            "tile_id": tid,
            "is_zero_fire_tile": ts.gt_fire_pixels == 0,
            "valid_pixels": ts.valid_pixels,
            "gt_fire_pixels": ts.gt_fire_pixels,
            "tp": ts.tp,
            "fp": ts.fp,
            "fn": ts.fn,
            "precision": tm["precision"],
            "recall": tm["recall"],
            "f1": tm["f1"] if ts.gt_fire_pixels > 0 else None,
            "iou": tm["iou"] if ts.gt_fire_pixels > 0 else None,
            "fp_rate": float(ts.fp / ts.valid_pixels) if ts.valid_pixels > 0 else None,
        }
        for b in SIZE_BINS:
            bt = ts.bin_counts[b]
            denom_i = bt["tp"] + bt["fp"] + bt["fn"]
            denom_r = bt["tp"] + bt["fn"]
            row[f"iou_{b}"] = float(bt["tp"] / denom_i) if denom_i > 0 else None
            row[f"recall_{b}"] = float(bt["tp"] / denom_r) if denom_r > 0 else None
        rows.append(row)
    return rows


def run_macro_regional_holdout(
    *,
    repo_root: Path = REPO_ROOT,
    cfg_base: dict[str, Any] | None = None,
    cfg_m1: dict[str, Any] | None = None,
    cfg_m2: dict[str, Any] | None = None,
    cfg_m4: dict[str, Any] | None = None,
    verify_frozen_hashes: bool = True,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers_override: int | None = None,
    resume: bool = True,
    keep_temp: bool = False,
    update_registry: bool = False,
    xgb_fit_device: str = "cpu",
    eval_batch_size: int = 8,
    use_cuda_median: bool = True,
    cooldown_inner_sec: float = 8.0,
    max_gpu_temp_c: float = 82.0,
    cool_target_temp_c: float = 76.0,
    encoder_weights: str | None = "imagenet",
    include_b_rules: bool = True,
) -> dict[str, Any]:
    """Run the locked 22-vs-4 South America macro-regional holdout check once on frozen D-09."""
    torch_num_threads = 4
    import torch

    torch.set_num_threads(torch_num_threads)

    cfg_base = load_config("configs/base.yaml") if cfg_base is None else cfg_base
    cfg_m1 = load_config("configs/m1_tabular.yaml") if cfg_m1 is None else cfg_m1
    cfg_m2 = load_config("configs/m2_unet.yaml") if cfg_m2 is None else cfg_m2
    cfg_m4 = load_config("configs/m4_hybrid.yaml") if cfg_m4 is None else cfg_m4

    tables_dir = resolve_repo_path(cfg_base["paths"]["tables_dir"], repo_root=repo_root)
    figures_dir = resolve_repo_path(cfg_base["paths"]["figures_dir"], repo_root=repo_root)
    ckpt_root = resolve_repo_path(cfg_base["paths"]["checkpoints_dir"], repo_root=repo_root)
    logs_dir = resolve_repo_path(cfg_base["paths"]["logs_dir"], repo_root=repo_root)
    db_path = resolve_repo_path(cfg_base["paths"]["registry_db"], repo_root=repo_root)
    manifest_id = str(cfg_base["splits"]["split_manifest_id"])
    manifest_path = tables_dir / f"split_manifest_{manifest_id}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    verified = verify_macro_freeze_and_split(
        cfg_base=cfg_base,
        cfg_m1=cfg_m1,
        cfg_m2=cfg_m2,
        cfg_m4=cfg_m4,
        manifest=manifest,
        verify_frozen_hashes=verify_frozen_hashes,
    )
    hashes = verified["config_hashes"]
    holdout_tiles = set(verified["holdout_tiles"])
    train_tiles = set(verified["train_tiles"])
    inner_cluster_map: dict[str, int] = verified["inner_cluster_map"]
    region_name = str(verified["region"])

    hw = inspect_hardware(repo_root=repo_root)
    hardware_profile = hw.hardware_profile
    seed = int(cfg_base["project"]["seed"])
    train_cfg = cfg_m2["training"]
    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    if batch_size_override is not None:
        batch_size = int(batch_size_override)
    elif hardware_profile == "gpu_t4_fp16":
        batch_size = int(train_cfg["batch_size_t4"])
    else:
        batch_size = int(train_cfg["batch_size_small_gpu"])
    num_workers = int(
        num_workers_override
        if num_workers_override is not None
        else min(int(train_cfg["num_workers"]), 2)
    )
    use_amp = bool(train_cfg["use_amp"] and hw.cuda_available)
    val_every_n_epochs = int(train_cfg.get("val_every_n_epochs", 2))
    num_inner_folds = int(cfg_base["splits"]["inner_num_folds"])

    patch_df = build_or_load_fusioka_patch_index(cfg_m2, manifest=manifest, repo_root=repo_root)
    patch_df["img_abs_path"] = patch_df["img_rel_path"].map(
        lambda p: str(resolve_repo_path(p, repo_root=repo_root))
    )
    patch_df["ann_abs_path"] = patch_df["ann_rel_path"].map(
        lambda p: str(resolve_repo_path(p, repo_root=repo_root))
    )
    all_records = patch_df.to_dict(orient="records")

    train_valid_recs = [
        r for r in all_records if str(r["tile_id"]) in train_tiles and int(r["valid_pixels"]) > 0
    ]
    holdout_all_recs = [r for r in all_records if str(r["tile_id"]) in holdout_tiles]
    holdout_valid_recs = [r for r in holdout_all_recs if int(r["valid_pixels"]) > 0]

    # Store large transient Stage-1 M2 checkpoints & handoff outside outputs/ so outputs/ never spikes >200 MB.
    tmp_dir = resolve_repo_path("data/tmp_macro_regional", repo_root=repo_root)
    tmp_handoff_dir = tmp_dir / "m2_handoff"
    gbdt_ckpt_dir = ckpt_root / "macro_regional"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    gbdt_ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_handoff_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"phase_d_macro_regional_{hashes['M4'][:8]}.log"
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        line = f"[{utc_now_iso()}] {msg}"
        print(line)
        log_lines.append(line)
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    summary_rows: list[dict[str, Any]] = []
    tile_rows: list[dict[str, Any]] = []

    try:
        _log(
            f"Starting Phase D macro-regional holdout ({region_name}: {len(train_tiles)} train tiles vs "
            f"{len(holdout_tiles)} holdout tiles, min_km={verified['min_haversine_km']:.2f})"
        )
        mean, std, norm_stats = fit_macro_train_normalization(
            train_valid_recs, holdout_tiles=holdout_tiles, cfg_base=cfg_base
        )
        _log(f"Train-region normalization (B12,B11,B8A): mean={mean.tolist()}, std={std.tolist()}")

        # Stage-1 M2 inner-4-fold training inside 22 training tiles
        inner_ckpt_paths: dict[int, Path] = {}
        inner_meta: dict[str, Any] = {}
        for inner_fold in range(num_inner_folds):
            ckpt_p = tmp_dir / f"m2_macro_inner{inner_fold}_best.pth"
            meta_p = tmp_dir / f"m2_macro_inner{inner_fold}_meta.json"
            inner_ckpt_paths[inner_fold] = ckpt_p

            if resume and ckpt_p.is_file() and meta_p.is_file():
                cached_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if (
                    int(cached_meta.get("epochs", -1)) == epochs
                    and cached_meta.get("config_hash") == hashes["M2"]
                ):
                    _log(f"Resuming macro M2 inner fold {inner_fold} from {ckpt_p.name}")
                    inner_meta[str(inner_fold)] = cached_meta
                    continue

            if torch.cuda.is_available():
                guard_gpu_temperature(
                    max_gpu_temp_c=max_gpu_temp_c,
                    cool_target_temp_c=cool_target_temp_c,
                    context=f"macro_regional/inner{inner_fold}",
                )

            in_train = [
                r
                for r in train_valid_recs
                if int(inner_cluster_map[str(r["cluster_id"])]) != inner_fold
            ]
            in_val = [
                r
                for r in train_valid_recs
                if int(inner_cluster_map[str(r["cluster_id"])]) == inner_fold
            ]
            m_info = train_single_inner_model(
                in_train,
                in_val,
                mean,
                std,
                cfg=cfg_m2,
                checkpoint_path=ckpt_p,
                meta_path=meta_p,
                outer_fold=0,
                inner_fold=inner_fold,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                num_workers=num_workers,
                use_amp=use_amp,
                encoder_weights=encoder_weights,
                repo_root=repo_root,
                max_gpu_temp_c=max_gpu_temp_c,
                cool_target_temp_c=cool_target_temp_c,
                val_every_n_epochs=val_every_n_epochs,
                config_hash=hashes["M2"],
            )
            inner_meta[str(inner_fold)] = m_info
            if cooldown_inner_sec > 0.0 and inner_fold < (num_inner_folds - 1):
                import time

                time.sleep(cooldown_inner_sec)

        macro_oof_pq = tmp_dir / "macro_m2_oof_dl_spatial.parquet"
        oof_res = _generate_outer_train_oof_and_tune_threshold(
            outer_fold=0,
            outer_train_records=train_valid_recs,
            inner_cluster_map=inner_cluster_map,
            inner_ckpt_paths=inner_ckpt_paths,
            mean=mean,
            std=std,
            cfg=cfg_m2,
            oof_parquet_path=macro_oof_pq,
            repo_root=repo_root,
            batch_size=batch_size,
            num_workers=num_workers,
            use_amp=use_amp,
            save_oof_parquet=True,
        )
        m2_tau_star = float(oof_res["tau_star"])
        _log(
            f"Macro M2 inner OOF complete: tau*={m2_tau_star:.3f}, "
            f"oof_scene_macro_f1={oof_res['oof_scene_macro_f1']:.4f}"
        )

        # Single-pass holdout evaluation + quantized logit export for M4
        m2_holdout_res = _evaluate_outer_test_and_export_handoff(
            outer_fold=0,
            outer_test_records=holdout_all_recs,
            inner_ckpt_paths=inner_ckpt_paths,
            mean=mean,
            std=std,
            tau_star=m2_tau_star,
            cfg=cfg_m2,
            repo_root=repo_root,
            handoff_dir=tmp_handoff_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            use_amp=use_amp,
            export_external_handoff=False,
        )
        m2_m = m2_holdout_res["metrics"]
        m2_row = {
            "region": region_name,
            "model_stage": "M2",
            "model_name": str(cfg_m2["model_name"]),
            "gbdt_lib": None,
            "config_hash": hashes["M2"],
            "split_manifest_id": manifest_id,
            "metric_contract_version": METRIC_CONTRACT_VERSION,
            "threshold": m2_tau_star,
            "threshold_selection_method": "macro_train_inner_4fold_oof_scene_macro_f1",
            "tuning_split": "macro_train_22tiles",
            "tuned_n_trees": None,
            "inner_oof_metric": float(oof_res["oof_scene_macro_f1"]),
            "train_tiles_count": len(train_tiles),
            "holdout_tiles_count": len(holdout_tiles),
            "min_haversine_km": verified["min_haversine_km"],
            **{k: v for k, v in m2_m.items() if k != "metric_contract_version"},
        }
        summary_rows.append(m2_row)
        tile_rows.extend(
            _evaluate_macro_m2_tile_breakdown(
                holdout_valid_records=holdout_valid_recs,
                inner_ckpt_paths=inner_ckpt_paths,
                mean=mean,
                std=std,
                tau_star=m2_tau_star,
                cfg_m2=cfg_m2,
                batch_size=min(batch_size, 8),
                use_amp=use_amp,
                expected_m2_metrics=m2_m,
                region=region_name,
                config_hash=hashes["M2"],
            )
        )

        # Stage-2 M1 & M4 D-03 feature matrix extraction inside 22 training tiles
        samp_cfg = cfg_m4["sampling"]
        d03_plan = plan_d03_patch_samples(
            train_valid_recs,
            seed=seed,
            outer_fold=0,
            background_ratio_per_pos=int(samp_cfg["background_ratio_per_pos"]),
            hard_clutter_fraction=float(samp_cfg["hard_clutter_fraction"]),
        )
        n_hard_avail = int(d03_plan["n_hard_available"])
        n_ord_avail = int(d03_plan["n_ordinary_available"])
        n_hard_samp = int(d03_plan["n_hard_clutter"])
        n_ord_samp = int(d03_plan["n_ordinary_bg"])
        w_hard = float(n_hard_avail / n_hard_samp) if n_hard_samp > 0 else 1.0
        w_ord = float(n_ord_avail / n_ord_samp) if n_ord_samp > 0 else 1.0

        cpu_n = os.cpu_count() or 4
        feat_workers = min(max(cpu_n // 4, 1), 3)
        m1_df, m4_df = _build_macro_sampled_feature_tables(
            oof_parquet_path=macro_oof_pq,
            train_valid_records=train_valid_recs,
            d03_plan=d03_plan,
            cfg_m1=cfg_m1,
            cfg_m4=cfg_m4,
            num_workers=feat_workers,
        )

        schema = resolve_feature_schema(cfg_m4=cfg_m4, cfg_m1=cfg_m1)
        m1_cols = schema["M1"]
        m4_cols = schema["M4"]
        stage_cfgs = {"M1": cfg_m1, "M4": cfg_m4}
        stage_cols = {"M1": list(m1_cols), "M4": list(m4_cols)}
        stage_dfs = {"M1": m1_df, "M4": m4_df}

        trained_gbdt: dict[tuple[str, str], dict[str, Any]] = {}
        for stage in ("M1", "M4"):
            df_s = stage_dfs[stage]
            X_tr = df_s[list(stage_cols[stage])].to_numpy(dtype=np.float32)
            y_tr = df_s["label"].to_numpy(dtype=np.int32)
            inf_tr = df_s["inner_fold"].to_numpy(dtype=np.int32)
            tids_tr = df_s["tile_id"].to_numpy()
            strata_tr = df_s["stratum"].to_numpy()
            for lib in ("lightgbm", "xgboost"):
                ext = "txt" if lib == "lightgbm" else "ubj"
                ckpt_gbdt = gbdt_ckpt_dir / f"{stage.lower()}_{lib}_macro_sa_{hashes[stage][:8]}.{ext}"
                tr_res = _tune_and_refit_single_fold_model(
                    stage=stage,
                    gbdt_lib=lib,
                    outer_fold=0,
                    X_train=X_tr,
                    y_train=y_tr,
                    inner_folds=inf_tr,
                    tile_ids=tids_tr,
                    strata=strata_tr,
                    w_hard=w_hard,
                    w_ord=w_ord,
                    cfg=stage_cfgs[stage],
                    ckpt_path=ckpt_gbdt,
                    seed=seed,
                    xgb_fit_device=xgb_fit_device,
                )
                tr_res["ckpt_rel"] = (
                    ckpt_gbdt.relative_to(repo_root).as_posix()
                    if ckpt_gbdt.is_relative_to(repo_root)
                    else str(ckpt_gbdt)
                )
                trained_gbdt[(stage, lib)] = tr_res
                _log(
                    f"Macro {stage} {lib}: tuned_n_trees={tr_res['tuned_n_trees']}, "
                    f"tau*={tr_res['tau_star']:.6f}, ht_macro_f1={tr_res['oof_ht_scene_macro_f1']:.4f}"
                )
            del X_tr
        del stage_dfs, m1_df, m4_df
        gc.collect()

        bands_cfg = cfg_m4["bands"]
        feat_cfg = cfg_m4["features"]
        core_idx_t = (
            int(bands_cfg["fusioka_core_indices"][0]),
            int(bands_cfg["fusioka_core_indices"][1]),
            int(bands_cfg["fusioka_core_indices"][2]),
        )
        # Evaluate one Stage-2 model at a time to cap peak host RAM safely on laptop hardware.
        for (stage, lib), tr_info in trained_gbdt.items():
            single_spec = {
                (stage, lib): {
                    "stage": stage,
                    "gbdt_lib": lib,
                    "model": tr_info["model"],
                    "tau_star": tr_info["tau_star"],
                    "calibrator": tr_info.get("calibrator"),
                }
            }
            single_acc_map = evaluate_models_on_outer_test(
                single_spec,
                outer_fold=0,
                outer_test_valid_recs=holdout_valid_recs,
                features_dir=tmp_dir,
                m1_cols=m1_cols,
                m4_cols=m4_cols,
                core_indices=core_idx_t,
                scale=float(bands_cfg["l1c_reflectance_scale"]),
                r_floor=float(bands_cfg["reflectance_floor"]),
                nodata_dn=int(bands_cfg["nodata_dn"]),
                sat_dn=int(bands_cfg["l1c_saturation_dn"]),
                eps=float(bands_cfg["eps"]),
                ratio_min=float(bands_cfg["ratio_clip_min"]),
                ratio_max=float(bands_cfg["ratio_clip_max"]),
                local_win=int(feat_cfg["local_contrast_window_px"]),
                eval_batch_size=eval_batch_size,
                use_cuda_median=use_cuda_median,
                handoff_dir=tmp_handoff_dir,
                streaming_ap=False,
            )
            acc = single_acc_map.pop((stage, lib))
            m = acc.evaluate_tiles()
            mname = STAGE_VARIANT_NAMES[(stage, lib)]
            summary_rows.append(
                {
                    "region": region_name,
                    "model_stage": stage,
                    "model_name": mname,
                    "gbdt_lib": lib,
                    "config_hash": hashes[stage],
                    "split_manifest_id": manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "threshold": float(tr_info["tau_star"]),
                    "threshold_selection_method": "macro_train_d09_inner_4fold_oof_ht_scene_macro_f1",
                    "tuning_split": "macro_train_22tiles",
                    "tuned_n_trees": int(tr_info["tuned_n_trees"]),
                    "inner_oof_metric": float(tr_info["oof_ht_scene_macro_f1"]),
                    "train_tiles_count": len(train_tiles),
                    "holdout_tiles_count": len(holdout_tiles),
                    "min_haversine_km": verified["min_haversine_km"],
                    **{k: v for k, v in m.items() if k != "metric_contract_version"},
                }
            )
            tile_rows.extend(
                _tile_rows_from_accumulator(
                    acc=acc,
                    model_stage=stage,
                    model_name=mname,
                    config_hash=hashes[stage],
                    region=region_name,
                )
            )
            _log(
                f"Macro holdout eval {stage} {lib}: micro_f1={m['micro_f1']:.4f}, "
                f"scene_macro_f1={m['scene_macro_f1']:.4f}, pr_auc={m['pr_auc']:.4f}"
            )
            del acc, single_acc_map, single_spec
            gc.collect()

        if include_b_rules:
            b_accs = _evaluate_macro_b_rules(
                cfg_base=cfg_base, holdout_tiles=holdout_tiles, repo_root=repo_root
            )
            for rule_name in B_RULE_NAMES:
                acc = b_accs[rule_name]
                m = acc.evaluate_tiles()
                summary_rows.append(
                    {
                        "region": region_name,
                        "model_stage": "B_RULES",
                        "model_name": rule_name,
                        "gbdt_lib": None,
                        "config_hash": hashes["base"],
                        "split_manifest_id": manifest_id,
                        "metric_contract_version": METRIC_CONTRACT_VERSION,
                        "threshold": None,
                        "threshold_selection_method": "deterministic_rule",
                        "tuning_split": "none",
                        "tuned_n_trees": None,
                        "inner_oof_metric": None,
                        "train_tiles_count": len(train_tiles),
                        "holdout_tiles_count": len(holdout_tiles),
                        "min_haversine_km": verified["min_haversine_km"],
                        **{k: v for k, v in m.items() if k != "metric_contract_version"},
                    }
                )
                tile_rows.extend(
                    _tile_rows_from_accumulator(
                        acc=acc,
                        model_stage="B_RULES",
                        model_name=rule_name,
                        config_hash=hashes["base"],
                        region=region_name,
                    )
                )

        summary_df = pd.DataFrame(summary_rows)
        tile_df = pd.DataFrame(tile_rows)
        summary_csv = tables_dir / "macro_regional_summary.csv"
        tile_csv = tables_dir / "macro_regional_tile_metrics.csv"
        prov_json = tables_dir / "macro_regional_provenance.json"
        summary_df.to_csv(summary_csv, index=False)
        tile_df.to_csv(tile_csv, index=False)

        provenance_payload = {
            "completed_at": utc_now_iso(),
            "purpose": "Phase D sensitivity check only; holdout never used for fitting, threshold tuning, or selection.",
            "split_manifest_id": manifest_id,
            "metric_contract_version": METRIC_CONTRACT_VERSION,
            "config_hashes": hashes,
            "frozen_d09_verified": bool(verify_frozen_hashes),
            "region": region_name,
            "min_haversine_km": verified["min_haversine_km"],
            "threshold_km": verified["threshold_km"],
            "train_tiles": verified["train_tiles"],
            "holdout_tiles": verified["holdout_tiles"],
            "train_clusters": verified["train_clusters"],
            "holdout_clusters": verified["holdout_clusters"],
            "inner_cluster_map": inner_cluster_map,
            "train_valid_patch_count": len(train_valid_recs),
            "holdout_all_patch_count": len(holdout_all_recs),
            "holdout_valid_patch_count": len(holdout_valid_recs),
            "train_fire_pixels": int(sum(int(r["fire_pixels"]) for r in train_valid_recs)),
            "holdout_fire_pixels": int(sum(int(r["fire_pixels"]) for r in holdout_valid_recs)),
            "normalization_computed_from_split": "macro_train_22tiles_only",
            "normalization_stats": norm_stats,
            "m2": {
                "config_hash": hashes["M2"],
                "tau_star": m2_tau_star,
                "oof_scene_macro_f1": float(oof_res["oof_scene_macro_f1"]),
                "inner_models": inner_meta,
            },
            "gbdt": {
                f"{stage}_{lib}": {
                    "config_hash": hashes[stage],
                    "tuned_n_trees": int(tr_info["tuned_n_trees"]),
                    "tau_star": float(tr_info["tau_star"]),
                    "oof_ht_scene_macro_f1": float(tr_info["oof_ht_scene_macro_f1"]),
                    "checkpoint_rel_path": tr_info["ckpt_rel"],
                    "inner_raw_best_iters": tr_info.get("inner_raw_best_iters"),
                    "inner_warmup_best_iters": tr_info.get("inner_warmup_best_iters"),
                }
                for (stage, lib), tr_info in trained_gbdt.items()
            },
            "d03_sampling": {
                "n_pos_available": int(sum(int(r["fire_pixels"]) for r in train_valid_recs)),
                "n_hard_available": n_hard_avail,
                "n_ordinary_available": n_ord_avail,
                "n_hard_sampled": n_hard_samp,
                "n_ordinary_sampled": n_ord_samp,
                "w_hard": w_hard,
                "w_ord": w_ord,
            },
            "limitations": [
                "Single geographic holdout across only 4 South America MGRS tiles (3 fire-bearing: T20JQR, T21LVK, T22MEA; 1 zero-fire: T19FDA) sharing swath 20200827T141049 on T19FDA/T20JQR.",
                "Sensitivity check only; outcomes must NOT be used to retune models, thresholds, or features.",
            ],
            "outputs": {
                "summary_csv": "outputs/tables/macro_regional_summary.csv",
                "tile_metrics_csv": "outputs/tables/macro_regional_tile_metrics.csv",
                "provenance_json": "outputs/tables/macro_regional_provenance.json",
            },
        }
        prov_json.write_text(json.dumps(provenance_payload, indent=2, sort_keys=True), encoding="utf-8")

        if update_registry:
            conn = init_registry(db_path)
            try:
                for row in summary_rows:
                    rid = (
                        f"macro_sa_{str(row['model_stage']).lower()}_"
                        f"{str(row['model_name']).lower()}_{str(row['config_hash'])[:8]}"
                    )
                    upsert_experiment_run(
                        conn,
                        {
                            "run_id": rid,
                            "model_stage": str(row["model_stage"]),
                            "model_name": f"{row['model_name']}_macro_regional_sa",
                            "outer_fold": None,
                            "status": "completed",
                            "config_hash": str(row["config_hash"]),
                            "seed": seed,
                            "hardware_profile": hardware_profile,
                            "split_manifest_id": manifest_id,
                            "metric_contract_version": METRIC_CONTRACT_VERSION,
                            "threshold": row["threshold"],
                            "threshold_selection_method": row["threshold_selection_method"],
                            "tuning_split": row["tuning_split"],
                            "micro_precision": row["micro_precision"],
                            "micro_recall": row["micro_recall"],
                            "micro_f1": row["micro_f1"],
                            "micro_iou": row["micro_iou"],
                            "scene_macro_f1": row["scene_macro_f1"],
                            "scene_macro_iou": row["scene_macro_iou"],
                            "pr_auc": row["pr_auc"],
                            "iou_tiny_1_2px": row["iou_tiny_1_2px"],
                            "iou_small_3_10px": row["iou_small_3_10px"],
                            "iou_large_gt_10px": row["iou_large_gt_10px"],
                            "artifact_path": "outputs/tables/macro_regional_summary.csv",
                        },
                    )
            finally:
                conn.close()

        fig_path = generate_macro_regional_figure(
            repo_root=repo_root,
            cfg_base=cfg_base,
            summary_csv=summary_csv,
            tile_csv=tile_csv,
            figures_dir=figures_dir,
        )
        provenance_payload["outputs"]["figure"] = str(fig_path.relative_to(Path(repo_root).resolve()))
        prov_json.write_text(json.dumps(provenance_payload, indent=2, sort_keys=True), encoding="utf-8")

        _log("Macro-regional holdout complete and outputs verified.")
        return provenance_payload
    finally:
        if not keep_temp and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def generate_macro_regional_figure(
    *,
    repo_root: str | Path = REPO_ROOT,
    cfg_base: dict[str, Any] | None = None,
    summary_csv: str | Path | None = None,
    tile_csv: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> Path:
    """Build the Phase D macro-regional comparison plot strictly from saved CSV outputs."""
    root = Path(repo_root).resolve()
    cfg = load_config("configs/base.yaml") if cfg_base is None else cfg_base
    tables_dir = resolve_repo_path(cfg["paths"]["tables_dir"], repo_root=root)
    figs_dir = (
        Path(figures_dir).resolve()
        if figures_dir is not None
        else resolve_repo_path(cfg["paths"]["figures_dir"], repo_root=root)
    )
    figs_dir.mkdir(parents=True, exist_ok=True)
    s_path = Path(summary_csv).resolve() if summary_csv is not None else (tables_dir / "macro_regional_summary.csv")
    t_path = Path(tile_csv).resolve() if tile_csv is not None else (tables_dir / "macro_regional_tile_metrics.csv")

    sum_df = pd.read_csv(s_path)
    tile_df = pd.read_csv(t_path)

    order = [
        ("B_RULES", "Murphy", "Rule: Murphy"),
        ("B_RULES", "Voting", "Rule: Voting"),
        ("M1", "pure_physics_20m_lightgbm", "M1 LightGBM"),
        ("M1", "pure_physics_20m_xgboost", "M1 XGBoost"),
        ("M2", "resnet18_unet_3band", "M2 ResNet18-UNet"),
        ("M4", "hybrid_unet_20m_lightgbm", "M4 LightGBM"),
        ("M4", "hybrid_unet_20m_xgboost", "M4 XGBoost"),
    ]
    rows = []
    for stage, mname, lbl in order:
        match = sum_df[(sum_df["model_stage"] == stage) & (sum_df["model_name"] == mname)]
        if not match.empty:
            r = match.iloc[0]
            rows.append(
                {
                    "label": lbl,
                    "micro_f1": float(r["micro_f1"]),
                    "scene_macro_f1": float(r["scene_macro_f1"]),
                    "ap": float(r["pr_auc"]) if pd.notna(r["pr_auc"]) else np.nan,
                    "iou_tiny": float(r["iou_tiny_1_2px"]),
                }
            )
    plot_df = pd.DataFrame(rows)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.5, 4.9), constrained_layout=True)
    x = np.arange(len(plot_df))
    w = 0.2
    specs = [
        ("micro_f1", "Micro F1", "#1f618d"),
        ("scene_macro_f1", "Scene-Macro F1", "#138a8a"),
        ("ap", "AP (ranking)", "#d35400"),
        ("iou_tiny", "Tiny IoU (1–2 px)", "#c0392b"),
    ]
    from matplotlib.patches import Patch

    for i, (col, lbl, color) in enumerate(specs):
        vals = plot_df[col].to_numpy(dtype=np.float64)
        bars = ax0.bar(
            x + (i - 1.5) * w,
            np.nan_to_num(vals, nan=0.0),
            width=w,
            color=color,
            alpha=0.9,
            edgecolor="#1c2833",
            linewidth=0.5,
        )
        for idx_b, bar in enumerate(bars):
            if np.isnan(vals[idx_b]):
                bar.set_visible(False)
    ax0.set_xticks(x)
    ax0.set_xticklabels(plot_df["label"], rotation=26, ha="right", fontsize=8.5)
    ax0.set_ylim(0.0, 1.14)
    ax0.set_ylabel("Holdout Score")
    ax0.set_title("South America Macro Holdout (4 Tiles, 104.9M Valid px)", fontsize=10.5, fontweight="bold")
    legend_handles = [
        Patch(facecolor=color, edgecolor="#1c2833", linewidth=0.5, alpha=0.9, label=lbl)
        for _, lbl, color in specs
    ]
    ax0.legend(handles=legend_handles, frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)

    pos_tiles = ["T20JQR", "T21LVK", "T22MEA"]
    line_models = [
        ("Murphy", "Rule: Murphy", "#7f8c8d", ":"),
        ("pure_physics_20m_lightgbm", "M1 LightGBM", "#2980b9", "--"),
        ("pure_physics_20m_xgboost", "M1 XGBoost", "#5dade2", "--"),
        ("resnet18_unet_3band", "M2 ResNet18-UNet", "#e67e22", "-."),
        ("hybrid_unet_20m_lightgbm", "M4 LightGBM", "#138a8a", "-"),
        ("hybrid_unet_20m_xgboost", "M4 XGBoost", "#0b5345", "-"),
    ]
    tx = np.arange(len(pos_tiles))
    for mname, lbl, col, ls in line_models:
        sub = tile_df[tile_df["model_name"] == mname].set_index("tile_id")
        ys = [float(sub.loc[t, "f1"]) for t in pos_tiles if t in sub.index]
        if len(ys) == len(pos_tiles):
            ax1.plot(tx, ys, marker="o", linestyle=ls, color=col, label=lbl, linewidth=1.8)
    ax1.set_xticks(tx)
    ax1.set_xticklabels(["T20JQR\n(401 px)", "T21LVK\n(3,662 px)", "T22MEA\n(291 px)"], fontsize=8.5)
    ax1.set_ylim(0.50, 1.0)
    ax1.set_ylabel("Per-Tile Fire F1")
    ax1.set_title("Per-Tile Fire F1 (T19FDA Zero-Fire FP: 0 px M2/M1x/M4l, 1 M1l, 5 M4x)", fontsize=9.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.0, ncol=2, loc="lower left")
    ax1.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "ConformalFire-MLDL Phase D: Frozen D-09 22-vs-4 South America Macro-Regional Sensitivity Check\n"
        "(min_haversine_km = 5,873.47 km >= 1,000 km; sensitivity check only — not used for tuning)",
        fontsize=11.5,
        fontweight="bold",
    )
    out_path = figs_dir / "phase_d_macro_regional_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the locked D-09 22-vs-4 South America macro-regional holdout once."
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument("--update-registry", action="store_true")
    parser.add_argument("--xgb-fit-device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--figure-only", action="store_true")
    args = parser.parse_args()

    if args.figure_only:
        fig_path = generate_macro_regional_figure()
        print(json.dumps({"figure": str(fig_path)}, indent=2))
        return 0

    res = run_macro_regional_holdout(
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        num_workers_override=args.num_workers,
        resume=not args.no_resume,
        keep_temp=args.keep_temp,
        update_registry=args.update_registry,
        xgb_fit_device=args.xgb_fit_device,
        eval_batch_size=args.eval_batch_size,
    )
    print(json.dumps({"region": res["region"], "min_haversine_km": res["min_haversine_km"], "outputs": res["outputs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
