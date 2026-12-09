"""Fold-isolated native 20 m Parquet feature store builder for M1 (13) and M4 (18)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import warnings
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

FEATURE_SCHEMA_VERSION = "native_20m_fusioka_dl_ml_v1"
FEATURE_CACHE_SIGNATURE_VERSION = "phase3_feature_cache_v1"
SOURCE_IDENTITY_METHOD = "patch_index_sha256_plus_raw_path_size_mtime_ns_inventory_v1"
SOURCE_IDENTITY_LIMITATION = (
    "Raw files are identified by a SHA-256 of the patch index plus a sorted inventory of each "
    "referenced image/mask path, byte size, and nanosecond mtime. This is practical for the "
    "12,584-patch source, but a content edit that preserves both size and mtime can evade the "
    "stat inventory; rerun the Phase 1 full-content checksum audit after suspected source edits."
)


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path, *, display_path: str | None = None) -> dict[str, Any]:
    """Return an exact file identity suitable for provenance and cache integrity checks."""
    stat = path.stat()
    return {
        "path": display_path or path.name,
        "size_bytes": int(stat.st_size),
        "sha256": sha256_file(path),
    }


def _canonical_sha256(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def feature_cache_signature_matches(stored: Any, expected: dict[str, Any]) -> bool:
    """Check the versioned input signature; table integrity and data audits are separate."""
    return bool(
        isinstance(stored, dict)
        and stored.get("signature_version") == FEATURE_CACHE_SIGNATURE_VERSION
        and stored.get("signature")
        and stored.get("signature") == expected.get("signature")
    )


def _feature_cache_signature(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "signature_version": FEATURE_CACHE_SIGNATURE_VERSION,
        "signature": _canonical_sha256(inputs),
        "inputs": inputs,
    }


def _phase1_fusioka_aggregate_sha256(tables_dir: Path) -> str | None:
    """Return the already-recorded Phase 1 full-content aggregate, when available."""
    manifest_csv = tables_dir / "dataset_manifest.csv"
    if not manifest_csv.is_file():
        return None
    with manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("dataset_id") == "fusioka_s2":
                value = row.get("aggregate_sha256")
                return str(value) if value else None
    return None


def _source_data_identity(
    *,
    patch_index_path: Path,
    records: Sequence[dict[str, Any]],
    repo_root: Path,
    phase1_aggregate_sha256: str | None,
) -> dict[str, Any]:
    """Identify patch index and raw inputs without rereading multi-GB TIFF contents.

    The Phase 1 aggregate SHA records a full-content audit. The per-file stat inventory detects
    ordinary post-ingestion changes while keeping cache checks to metadata reads rather than a
    second full read of the source corpus.
    """
    try:
        patch_index_display = patch_index_path.relative_to(repo_root).as_posix()
    except ValueError:
        patch_index_display = patch_index_path.name
    patch_index_identity = file_identity(patch_index_path, display_path=patch_index_display)

    inventory: dict[str, tuple[int, int]] = {}
    repo_resolved = repo_root.resolve()
    for record in records:
        for path_key in ("img_abs_path", "ann_abs_path"):
            raw_path = Path(str(record[path_key])).resolve()
            stat = raw_path.stat()
            try:
                display_path = raw_path.relative_to(repo_resolved).as_posix()
            except ValueError:
                display_path = raw_path.as_posix()
            inventory[display_path] = (int(stat.st_size), int(stat.st_mtime_ns))
    inventory_rows = [
        {"path": name, "size_bytes": size, "mtime_ns": mtime_ns}
        for name, (size, mtime_ns) in sorted(inventory.items())
    ]
    return {
        "method": SOURCE_IDENTITY_METHOD,
        "patch_index": patch_index_identity,
        "phase1_aggregate_sha256": phase1_aggregate_sha256,
        "raw_file_count": len(inventory_rows),
        "raw_inventory_sha256": _canonical_sha256(inventory_rows),
        "limitations": SOURCE_IDENTITY_LIMITATION,
    }


def compute_feature_source_identities(
    *,
    patch_index_path: Path,
    records: Sequence[dict[str, Any]],
    repo_root: Path,
    tables_dir: Path,
    split_manifest_path: Path,
) -> dict[str, dict[str, Any]]:
    """Compute the shared split-manifest and source-data identities used by Phase 3 caches."""
    try:
        split_path_display = split_manifest_path.relative_to(repo_root).as_posix()
    except ValueError:
        split_path_display = split_manifest_path.name
    return {
        "source_data_identity": _source_data_identity(
            patch_index_path=patch_index_path,
            records=records,
            repo_root=repo_root,
            phase1_aggregate_sha256=_phase1_fusioka_aggregate_sha256(tables_dir),
        ),
        "split_manifest_identity": file_identity(
            split_manifest_path,
            display_path=split_path_display,
        ),
    }


def compute_expected_feature_cache_signatures(
    *,
    outer_fold: int,
    cfg_m1: dict[str, Any],
    cfg_m4: dict[str, Any],
    schema: dict[str, Any],
    manifest_id: str,
    source_data_identity: dict[str, Any],
    split_manifest_identity: dict[str, Any],
    sampling_seed: int,
    oof_parquet_path: Path,
    repo_root: Path,
) -> dict[str, dict[str, Any]]:
    """Compute current M1/M4 signatures from the exact inputs used by the feature builder."""
    feature_cfg = cfg_m4["features"]
    bands_cfg = cfg_m4["bands"]
    seed = int(cfg_m4["project"]["seed"])
    oof_identity = file_identity(
        oof_parquet_path,
        display_path=oof_parquet_path.relative_to(repo_root).as_posix()
        if oof_parquet_path.is_relative_to(repo_root)
        else oof_parquet_path.name,
    )
    schema_identity = {
        "version": FEATURE_SCHEMA_VERSION,
        "M1": list(schema["M1"]),
        "M4": list(schema["M4"]),
        "groups": {
            "dl_spatial": list(schema["dl_spatial"]),
            "swir_physics": list(schema["swir_physics"]),
            "local_contrast_texture": list(schema["local_contrast_texture"]),
        },
    }
    common_inputs = {
        "outer_fold": int(outer_fold),
        "split_manifest_id": str(manifest_id),
        "split_manifest_identity": split_manifest_identity,
        "effective_feature_configuration": {
            "bands": bands_cfg,
            "m4_features": feature_cfg,
            "m1_grid": cfg_m1.get("grid", {}),
            "m1_feature_schema_source": cfg_m1.get("feature_schema_source"),
        },
        "effective_sampling_configuration": {
            "m1": cfg_m1.get("sampling", {}),
            "m4": cfg_m4["sampling"],
            "seed": seed,
            "fold_sampling_seed": int(sampling_seed),
        },
        "feature_schema": schema_identity,
        "source_data_identity": source_data_identity,
    }
    return {
        "m1": _feature_cache_signature(
            {**common_inputs, "table_stage": "M1", "phase2_oof_input_identity": None}
        ),
        "m4": _feature_cache_signature(
            {
                **common_inputs,
                "table_stage": "M4",
                "phase2_oof_input_identity": oof_identity,
            }
        ),
    }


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
        "sha256": sha256_file(parquet_path),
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
            if (
                isinstance(existing_manifest, dict)
                and existing_manifest.get("split_manifest_id") == manifest_id
                and isinstance(existing_manifest.get("folds"), dict)
            ):
                fold_summaries = dict(existing_manifest.get("folds", {}))
        except (OSError, json.JSONDecodeError, TypeError, ValueError, AttributeError) as exc:
            warnings.warn(
                f"Cannot read existing feature-store manifest {manifest_out_path}: {exc}. "
                "Existing Parquet tables will be treated as unverified and rebuilt.",
                RuntimeWarning,
                stacklevel=2,
            )
            fold_summaries = {}

    input_identities = compute_feature_source_identities(
        patch_index_path=features_dir / "fusioka_patch_index.csv",
        records=all_records,
        repo_root=repo_root,
        tables_dir=tables_dir,
        split_manifest_path=manifest_path,
    )
    source_identity = input_identities["source_data_identity"]
    split_manifest_identity = input_identities["split_manifest_identity"]
    cache_decisions: dict[str, dict[str, str]] = {}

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

        cache_signatures = compute_expected_feature_cache_signatures(
            outer_fold=outer_fold,
            cfg_m1=cfg_m1,
            cfg_m4=cfg_m4,
            schema=schema,
            manifest_id=manifest_id,
            source_data_identity=source_identity,
            split_manifest_identity=split_manifest_identity,
            sampling_seed=int(d03_plan["sampling_seed"]),
            oof_parquet_path=oof_pq,
            repo_root=repo_root,
        )
        old_fold_summary = fold_summaries.get(str(outer_fold), {})
        if not isinstance(old_fold_summary, dict):
            old_fold_summary = {}
        cached_audits: dict[str, dict[str, Any] | None] = {"m1": None, "m4": None}
        cache_ok = {"m1": False, "m4": False}

        def _check_cached_table(
            stage_key: str,
            parquet_path: Path,
            expected_features: Sequence[str],
            *,
            require_source_model_id: bool,
            expected_rows: int,
        ) -> None:
            if rebuild:
                return
            if not parquet_path.is_file():
                return
            stored_signatures = old_fold_summary.get("cache_signatures", {})
            stored_sig = stored_signatures.get(stage_key) if isinstance(stored_signatures, dict) else None
            if not feature_cache_signature_matches(stored_sig, cache_signatures[stage_key]):
                warnings.warn(
                    f"Treating {parquet_path} as an unverified/stale cache: its {stage_key.upper()} "
                    "input signature is absent or differs from current inputs; rebuilding it.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            try:
                audit = validate_feature_parquet(
                    parquet_path,
                    expected_features=expected_features,
                    outer_fold=outer_fold,
                    manifest=manifest,
                    require_source_model_id=require_source_model_id,
                )
            except Exception as exc:
                warnings.warn(
                    f"Cached table {parquet_path} failed its structural/data audit ({exc}); rebuilding it.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return

            stored_audit = old_fold_summary.get(stage_key, {})
            stored_sha = stored_audit.get("sha256") if isinstance(stored_audit, dict) else None
            if (
                not stored_sha
                or str(stored_sha) != str(audit["sha256"])
                or int(stored_audit.get("size_bytes", -1)) != int(audit["size_bytes"])
            ):
                warnings.warn(
                    f"Cached table {parquet_path} does not match the recorded output identity; rebuilding it.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            if (
                int(audit["rows"]) != int(expected_rows)
                or int(audit["n_pos"]) != n_pos_avail
                or int(audit["n_hard_clutter"]) != n_hard_samp
                or int(audit["n_ordinary_bg"]) != n_ord_samp
            ):
                warnings.warn(
                    f"Cached table {parquet_path} has row/stratum counts inconsistent with the current "
                    "sampling plan; rebuilding it.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            cached_audits[stage_key] = audit
            cache_ok[stage_key] = True

        expected_rows = n_pos_avail + n_hard_samp + n_ord_samp
        _check_cached_table(
            "m1", m1_pq, m1_cols, require_source_model_id=False, expected_rows=expected_rows
        )
        _check_cached_table(
            "m4", m4_pq, m4_cols, require_source_model_id=True, expected_rows=expected_rows
        )

        if cache_ok["m1"] and cache_ok["m4"]:
            m1_ids = pd.read_parquet(m1_pq, columns=list(METADATA_COLS_M1))
            m4_ids = pd.read_parquet(m4_pq, columns=list(METADATA_COLS_M1))
            if not m1_ids.equals(m4_ids):
                warnings.warn(
                    f"M1/M4 cached row identities differ on fold {outer_fold}; rebuilding both tables.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                cache_ok = {"m1": False, "m4": False}
                cached_audits = {"m1": None, "m4": None}

        cache_decisions[str(outer_fold)] = {
            "m1": "reused" if cache_ok["m1"] else "rebuilt",
            "m4": "reused" if cache_ok["m4"] else "rebuilt",
        }
        if cache_ok["m1"] and cache_ok["m4"]:
            fold_summaries[str(outer_fold)] = {
                **old_fold_summary,
                "outer_fold": outer_fold,
                "sampling_seed": int(d03_plan["sampling_seed"]),
                "cache_signatures": cache_signatures,
                "m1": cached_audits["m1"],
                "m4": cached_audits["m4"],
                "verified_at": utc_now_iso(),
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

        for stage_key, parquet_path, frame in (
            ("m1", m1_pq, m1_df),
            ("m4", m4_pq, m4_df),
        ):
            if not cache_ok[stage_key]:
                continue
            try:
                cached_ids = pd.read_parquet(parquet_path, columns=list(METADATA_COLS_M1))
                expected_ids = frame[list(METADATA_COLS_M1)].reset_index(drop=True)
                if not cached_ids.reset_index(drop=True).equals(expected_ids):
                    warnings.warn(
                        f"Cached {stage_key.upper()} rows do not align with the current Phase 2/patch "
                        f"index on fold {outer_fold}; rebuilding that table.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    cache_ok[stage_key] = False
                    cached_audits[stage_key] = None
            except Exception as exc:
                warnings.warn(
                    f"Cannot verify cached {stage_key.upper()} row alignment on fold {outer_fold} "
                    f"({exc}); rebuilding that table.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                cache_ok[stage_key] = False
                cached_audits[stage_key] = None

        if not cache_ok["m1"]:
            _write_parquet_atomic(m1_df, m1_pq)
        if not cache_ok["m4"]:
            _write_parquet_atomic(m4_df, m4_pq)

        m1_audit = cached_audits["m1"] or validate_feature_parquet(
            m1_pq,
            expected_features=m1_cols,
            outer_fold=outer_fold,
            manifest=manifest,
            require_source_model_id=False,
        )
        m4_audit = cached_audits["m4"] or validate_feature_parquet(
            m4_pq,
            expected_features=m4_cols,
            outer_fold=outer_fold,
            manifest=manifest,
            require_source_model_id=True,
        )
        if m1_audit["rows"] != m4_audit["rows"]:
            raise RuntimeError(f"M1/M4 row count mismatch after fold {outer_fold} feature build")
        if int(m1_audit["rows"]) != expected_rows:
            raise RuntimeError(
                f"Fold {outer_fold} feature row count {m1_audit['rows']} does not match "
                f"the current D-03 sample plan ({expected_rows})"
            )

        cache_decisions[str(outer_fold)] = {
            "m1": "reused" if cache_ok["m1"] else "rebuilt",
            "m4": "reused" if cache_ok["m4"] else "rebuilt",
        }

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
            "cache_signatures": cache_signatures,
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
        "cache_signature_version": FEATURE_CACHE_SIGNATURE_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "source_identity_method": SOURCE_IDENTITY_METHOD,
        "source_identity_limitations": SOURCE_IDENTITY_LIMITATION,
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
        "cache_decisions": cache_decisions,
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
