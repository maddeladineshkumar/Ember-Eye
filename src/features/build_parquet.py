"""Fold-isolated native 20 m Parquet feature store builder for M1 (13) and M4 (18)."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tifffile

from src.data.normalization import build_or_load_fusioka_patch_index
from src.data.radiometry import extract_core_bands, process_fusioka_l1c, validate_label_values
from src.data.registry import utc_now_iso
from src.data.splits import audit_split_manifest
from src.features.swir_physics import (
    DL_SPATIAL_FEATURES,
    M1_FEATURE_NAMES,
    M4_FEATURE_NAMES,
    extract_physics_and_texture_at_coords,
    resolve_feature_schema,
)
from src.models.m2_unet import plan_d03_patch_samples
from src.utils.config import REPO_ROOT, load_config, resolve_repo_path

METADATA_COLS_M4: tuple[str, ...] = (
    "patch_id",
    "tile_id",
    "cluster_id",
    "outer_fold",
    "inner_fold",
    "source_model_id",
    "row",
    "col",
    "label",
    "stratum",
)

METADATA_COLS_M1: tuple[str, ...] = (
    "patch_id",
    "tile_id",
    "cluster_id",
    "outer_fold",
    "inner_fold",
    "row",
    "col",
    "label",
    "stratum",
)


def _extract_worker_chunk(
    args: tuple[
        list[tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        tuple[int, int, int],
        float,
        float,
        int,
        int,
        float,
        float,
        float,
        int,
    ],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract and validate 13 M1 features for a chunk of patches in one worker process."""
    (
        items,
        core_indices,
        scale,
        r_floor,
        nodata_dn,
        sat_dn,
        eps,
        ratio_min,
        ratio_max,
        local_win,
    ) = args

    out_indices: list[np.ndarray] = []
    out_feats: list[np.ndarray] = []
    eps32 = np.float32(eps)

    for pid, img_path_s, ann_path_s, rr, cc, labels, strata, orig_idx in items:
        raw_img = tifffile.imread(img_path_s)
        core_dn = extract_core_bands(raw_img, core_indices) if raw_img.shape[-1] != 3 else raw_img
        rad = process_fusioka_l1c(
            core_dn,
            scale=scale,
            reflectance_floor=r_floor,
            nodata_dn=nodata_dn,
            saturation_dn=sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            raise RuntimeError(f"Non-finite reflectance detected in {pid}")

        ann_arr = tifffile.imread(ann_path_s)
        validate_label_values(ann_arr, {0, 1}, expected_dtype=np.uint8, context=pid)

        # Verify 100% alignment with Phase 2 OOF labels, valid_mask, and D-03 strata.
        if not bool(rad.valid_mask[rr, cc].all()):
            raise RuntimeError(f"Invalid NO_DATA coordinates present in OOF rows for {pid}")
        expected_labels = (ann_arr[rr, cc] > 0).astype(np.uint8)
        if not np.array_equal(expected_labels, labels.astype(np.uint8, copy=False)):
            raise RuntimeError(f"Annotation label mismatch in OOF rows for {pid}")

        r12 = rad.reflectance[:, :, 0]
        r8a = rad.reflectance[:, :, 2]
        hard_mask = (
            rad.valid_mask
            & (ann_arr == 0)
            & (r12 >= np.float32(0.25))
            & ((r12 / (r8a + eps32)) < np.float32(2.0))
        )
        is_fire = strata == "fire_pos"
        is_hard = strata == "hard_swir_clutter"
        is_ord = strata == "ordinary_background"
        if not bool((is_fire | is_hard | is_ord).all()):
            raise RuntimeError(f"Unknown stratum label in OOF rows for {pid}")
        if is_fire.any() and not bool((expected_labels[is_fire] == 1).all()):
            raise RuntimeError(f"fire_pos stratum mismatch on {pid}")
        if is_hard.any() and not bool(hard_mask[rr[is_hard], cc[is_hard]].all()):
            raise RuntimeError(f"hard_swir_clutter stratum mismatch on {pid}")
        if is_ord.any() and (
            bool(hard_mask[rr[is_ord], cc[is_ord]].any())
            or bool((expected_labels[is_ord] != 0).any())
        ):
            raise RuntimeError(f"ordinary_background stratum mismatch on {pid}")

        fmap = extract_physics_and_texture_at_coords(
            rad,
            rr,
            cc,
            eps=eps,
            ratio_clip_min=ratio_min,
            ratio_clip_max=ratio_max,
            local_contrast_window=local_win,
            require_valid=True,
        )
        mat = np.column_stack([fmap[col] for col in M1_FEATURE_NAMES]).astype(np.float32)
        if not np.isfinite(mat).all():
            raise RuntimeError(f"Non-finite extracted M1 features on {pid}")

        out_indices.append(orig_idx)
        out_feats.append(mat)

    if not out_indices:
        return np.empty(0, dtype=np.int64), np.empty((0, len(M1_FEATURE_NAMES)), dtype=np.float32)
    return np.concatenate(out_indices), np.vstack(out_feats)


def validate_feature_parquet(
    parquet_path: Path,
    *,
    expected_features: Sequence[str],
    outer_fold: int,
    manifest: dict[str, Any],
    require_source_model_id: bool = False,
) -> dict[str, Any]:
    """Audit a fold-isolated Parquet table for exact schema, zero NaN/Inf, and zero leakage."""
    pf = pq.read_table(parquet_path)
    df = pf.to_pandas()

    expected_meta = METADATA_COLS_M4 if require_source_model_id else METADATA_COLS_M1
    expected_cols = list(expected_meta) + list(expected_features)
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"{parquet_path.name} column order mismatch:\n  got={list(df.columns)}\n  exp={expected_cols}"
        )
    if df.empty:
        raise ValueError(f"{parquet_path.name} is empty")
    if not (df["outer_fold"].astype(int) == int(outer_fold)).all():
        raise ValueError(f"{parquet_path.name} contains unexpected outer_fold values")

    test_clusters = {
        str(cid) for cid, f in manifest["cluster_to_fold"].items() if int(f) == int(outer_fold)
    }
    test_tiles = {
        str(tid) for tid, f in manifest["tile_to_fold"].items() if int(f) == int(outer_fold)
    }
    if not set(df["cluster_id"].astype(str)).isdisjoint(test_clusters):
        raise ValueError(f"{parquet_path.name} leaked outer_test clusters!")
    if not set(df["tile_id"].astype(str)).isdisjoint(test_tiles):
        raise ValueError(f"{parquet_path.name} leaked outer_test tiles!")

    inner_map = {
        str(k): int(v) for k, v in manifest["inner_4fold_splits"][str(outer_fold)].items()
    }
    for cid, in_f in df[["cluster_id", "inner_fold"]].drop_duplicates().itertuples(index=False):
        if inner_map.get(str(cid)) != int(in_f):
            raise ValueError(
                f"{parquet_path.name} inner_fold mismatch for cluster {cid}: {in_f} vs {inner_map.get(str(cid))}"
            )

    for col in expected_features:
        arr = df[col].to_numpy()
        if not np.isfinite(arr).all():
            raise ValueError(f"{parquet_path.name} has NaN/Inf in feature {col!r}")

    labels_int = df["label"].to_numpy(dtype=np.int64)
    if not np.isin(labels_int, (0, 1)).all():
        raise ValueError(f"{parquet_path.name} contains invalid label values outside {{0, 1}}")
    strata_arr = df["stratum"].astype(str).to_numpy()
    valid_strata = ("fire_pos", "hard_swir_clutter", "ordinary_background")
    if not np.isin(strata_arr, valid_strata).all():
        raise ValueError(f"{parquet_path.name} contains unknown stratum values")
    if not bool((labels_int[strata_arr == "fire_pos"] == 1).all()):
        raise ValueError(f"{parquet_path.name} has fire_pos rows with label != 1")
    if not bool((labels_int[strata_arr != "fire_pos"] == 0).all()):
        raise ValueError(f"{parquet_path.name} has background rows with label != 0")

    return {
        "path": str(parquet_path),
        "rows": int(len(df)),
        "size_bytes": int(parquet_path.stat().st_size),
        "n_pos": int((df["label"] == 1).sum()),
        "n_hard_clutter": int((df["stratum"] == "hard_swir_clutter").sum()),
        "n_ordinary_bg": int((df["stratum"] == "ordinary_background").sum()),
    }


def _write_parquet_atomic(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp_path, compression="zstd", compression_level=6)
    os.replace(tmp_path, out_path)


def build_fold_feature_parquets(
    *,
    folds: Sequence[int] | None = None,
    cfg_m4: dict[str, Any] | None = None,
    cfg_m1: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
    num_workers: int | None = None,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Build fold-isolated `m1_train_fold{f}.parquet` and `m4_train_fold{f}.parquet` stores."""
    if cfg_m4 is None:
        cfg_m4 = load_config("configs/m4_hybrid.yaml")
    if cfg_m1 is None:
        cfg_m1 = load_config("configs/m1_tabular.yaml")

    schema = resolve_feature_schema(cfg_m4=cfg_m4, cfg_m1=cfg_m1)
    m1_cols = schema["M1"]
    m4_cols = schema["M4"]

    paths_cfg = cfg_m4["paths"]
    bands_cfg = cfg_m4["bands"]
    splits_cfg = cfg_m4["splits"]
    feat_cfg = cfg_m4["features"]
    samp_cfg = cfg_m4["sampling"]

    seed = int(cfg_m4["project"]["seed"])
    num_folds = int(splits_cfg["num_folds"])
    manifest_id = str(splits_cfg["split_manifest_id"])
    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    preds_dir = resolve_repo_path(paths_cfg["predictions_dir"], repo_root=repo_root)
    features_dir = resolve_repo_path(paths_cfg["features_dir"], repo_root=repo_root)
    features_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = tables_dir / f"split_manifest_{manifest_id}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit_split_manifest(
        manifest,
        locked_pairs=splits_cfg["locked_close_pairs"],
        expected_num_clusters=int(splits_cfg["num_clusters"]),
        expected_num_folds=num_folds,
        min_macro_holdout_km=float(splits_cfg["macro_regional_holdout_km"]),
    )

    patch_df = build_or_load_fusioka_patch_index(cfg_m4, manifest=manifest, repo_root=repo_root)
    patch_df["img_abs_path"] = patch_df["img_rel_path"].map(
        lambda p: str(resolve_repo_path(p, repo_root=repo_root))
    )
    patch_df["ann_abs_path"] = patch_df["ann_rel_path"].map(
        lambda p: str(resolve_repo_path(p, repo_root=repo_root))
    )
    all_records = patch_df.to_dict(orient="records")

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

    bg_ratio = int(samp_cfg["background_ratio_per_pos"])
    hard_frac = float(samp_cfg["hard_clutter_fraction"])

    if num_workers is None:
        cpu_n = os.cpu_count() or 4
        workers = min(max(cpu_n - 2, 1), 12)
    else:
        workers = max(int(num_workers), 0)

    target_folds = list(range(num_folds)) if folds is None else [int(f) for f in folds]
    for f in target_folds:
        if not (0 <= f < num_folds):
            raise ValueError(f"Invalid outer_fold {f}")

    manifest_out_path = features_dir / "feature_store_manifest.json"
    fold_summaries: dict[str, Any] = {}
    if manifest_out_path.is_file() and not rebuild:
        try:
            existing_manifest = json.loads(manifest_out_path.read_text(encoding="utf-8"))
            if existing_manifest.get("split_manifest_id") == manifest_id:
                fold_summaries = dict(existing_manifest.get("folds", {}))
        except Exception:
            fold_summaries = {}

    for outer_fold in target_folds:
        m1_pq = features_dir / f"m1_train_fold{outer_fold}.parquet"
        m4_pq = features_dir / f"m4_train_fold{outer_fold}.parquet"
        oof_pq = preds_dir / f"m2_oof_dl_spatial_fold{outer_fold}.parquet"
        if not oof_pq.is_file():
            raise FileNotFoundError(
                f"Missing Phase 2 M2 OOF Parquet for outer fold {outer_fold}: {oof_pq}"
            )

        outer_train_recs = [
            r
            for r in all_records
            if int(r["outer_fold"]) != outer_fold and int(r["valid_pixels"]) > 0
        ]
        d03_plan = plan_d03_patch_samples(
            outer_train_recs,
            seed=seed,
            outer_fold=outer_fold,
            background_ratio_per_pos=bg_ratio,
            hard_clutter_fraction=hard_frac,
        )
        n_pos_avail = int(sum(int(r["fire_pixels"]) for r in outer_train_recs))
        n_hard_avail = int(d03_plan["n_hard_available"])
        n_ord_avail = int(d03_plan["n_ordinary_available"])
        n_hard_samp = int(d03_plan["n_hard_clutter"])
        n_ord_samp = int(d03_plan["n_ordinary_bg"])
        ht_w_hard = float(n_hard_avail / n_hard_samp) if n_hard_samp > 0 else 1.0
        ht_w_ord = float(n_ord_avail / n_ord_samp) if n_ord_samp > 0 else 1.0

        if not rebuild and m1_pq.is_file() and m4_pq.is_file() and str(outer_fold) in fold_summaries:
            m1_audit = validate_feature_parquet(
                m1_pq,
                expected_features=m1_cols,
                outer_fold=outer_fold,
                manifest=manifest,
                require_source_model_id=False,
            )
            m4_audit = validate_feature_parquet(
                m4_pq,
                expected_features=m4_cols,
                outer_fold=outer_fold,
                manifest=manifest,
                require_source_model_id=True,
            )
            if (
                m1_audit["rows"] == m4_audit["rows"]
                and m1_audit["n_pos"] == n_pos_avail
                and m1_audit["n_hard_clutter"] == n_hard_samp
                and m1_audit["n_ordinary_bg"] == n_ord_samp
                and m4_audit["n_pos"] == n_pos_avail
                and m4_audit["n_hard_clutter"] == n_hard_samp
                and m4_audit["n_ordinary_bg"] == n_ord_samp
            ):
                fold_summaries[str(outer_fold)] = {
                    **fold_summaries[str(outer_fold)],
                    "m1": m1_audit,
                    "m4": m4_audit,
                }
                continue

        oof_df = pd.read_parquet(oof_pq).reset_index(drop=True)
        if not (oof_df["outer_fold"].astype(int) == outer_fold).all():
            raise RuntimeError(f"M2 OOF file {oof_pq} outer_fold column mismatch")
        for col in DL_SPATIAL_FEATURES:
            if not np.isfinite(oof_df[col].to_numpy()).all():
                raise RuntimeError(f"Non-finite M2 OOF feature {col!r} in {oof_pq}")

        # Cross-check exact D-03 counts and zero outer-test cluster/tile leakage
        train_rec_by_pid = {str(r["patch_id"]): r for r in outer_train_recs}
        if not set(oof_df["patch_id"].astype(str)).issubset(train_rec_by_pid.keys()):
            raise RuntimeError(
                f"M2 OOF file {oof_pq} references patch_ids outside outer_train fold {outer_fold}!"
            )

        act_pos = int((oof_df["stratum"] == "fire_pos").sum())
        act_hard = int((oof_df["stratum"] == "hard_swir_clutter").sum())
        act_ord = int((oof_df["stratum"] == "ordinary_background").sum())
        if (act_pos, act_hard, act_ord) != (n_pos_avail, n_hard_samp, n_ord_samp):
            raise RuntimeError(
                f"D-03 count mismatch in {oof_pq}: got {(act_pos, act_hard, act_ord)} "
                f"vs planned {(n_pos_avail, n_hard_samp, n_ord_samp)}"
            )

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
        if workers <= 1:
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
            raise RuntimeError(f"Non-finite M1 features produced for fold {outer_fold}")

        # Build exact-schema M4 and M1 DataFrames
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

        _write_parquet_atomic(m1_df, m1_pq)
        _write_parquet_atomic(m4_df, m4_pq)

        m1_audit = validate_feature_parquet(
            m1_pq,
            expected_features=m1_cols,
            outer_fold=outer_fold,
            manifest=manifest,
            require_source_model_id=False,
        )
        m4_audit = validate_feature_parquet(
            m4_pq,
            expected_features=m4_cols,
            outer_fold=outer_fold,
            manifest=manifest,
            require_source_model_id=True,
        )

        fold_summaries[str(outer_fold)] = {
            "outer_fold": outer_fold,
            "sampling_seed": int(d03_plan["sampling_seed"]),
            "population_counts_outer_train": {
                "n_pos": n_pos_avail,
                "n_hard_clutter_avail": n_hard_avail,
                "n_ordinary_bg_avail": n_ord_avail,
                "ht_weight_hard_clutter": ht_w_hard,
                "ht_weight_ordinary_bg": ht_w_ord,
            },
            "sampled_counts": {
                "n_pos": act_pos,
                "n_hard_clutter": act_hard,
                "n_ordinary_bg": act_ord,
                "total_rows": len(m4_df),
            },
            "m1": m1_audit,
            "m4": m4_audit,
            "verified_at": utc_now_iso(),
        }

    total_features_bytes = sum(
        p.stat().st_size for p in features_dir.rglob("*") if p.is_file()
    )
    total_features_mb = round(total_features_bytes / (1024 * 1024), 3)
    if total_features_mb >= 2048.0:
        raise RuntimeError(
            f"Feature store size {total_features_mb:.2f} MB violates < 2048 MB (2 GB) cap!"
        )

    payload = {
        "split_manifest_id": manifest_id,
        "seed": seed,
        "grid_mode": str(feat_cfg["grid_mode"]),
        "m1_features": list(m1_cols),
        "m4_features": list(m4_cols),
        "feature_groups": {
            "dl_spatial": list(schema["dl_spatial"]),
            "swir_physics": list(schema["swir_physics"]),
            "local_contrast_texture": list(schema["local_contrast_texture"]),
        },
        "total_features_dir_mb": total_features_mb,
        "folds": fold_summaries,
        "updated_at": utc_now_iso(),
    }
    tmp_manifest_out = manifest_out_path.with_suffix(".json.tmp")
    tmp_manifest_out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_manifest_out, manifest_out_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build fold-isolated native 20 m M1 (13) and M4 (18) Parquet feature tables."
    )
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--rebuild", action="store_true", default=False)
    args = parser.parse_args()
    res = build_fold_feature_parquets(
        folds=args.folds,
        num_workers=args.workers,
        rebuild=args.rebuild,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
