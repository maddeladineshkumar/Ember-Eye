"""Fold-level B_RULES evaluation (Kato, Liu, Murphy, Voting, Intersection) under Metric Contract v1.0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import label as ndimage_label

from src.data.radiometry import extract_core_bands, process_fusioka_l1c, validate_label_values
from src.data.registry import (
    audit_registry,
    init_registry,
    upsert_experiment_run,
    utc_now_iso,
)
from src.data.splits import audit_split_manifest
from src.eval.metrics import (
    B_RULE_NAMES,
    METRIC_CONTRACT_VERSION,
    STRUCT_8,
    TileMetricsAccumulator,
    combine_b_rules,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config, resolve_repo_path
from src.utils.preflight import inspect_hardware


def _fusioka_patch_key(path: Path) -> str:
    parts = path.stem.split("_")
    return f"{parts[0]}_{parts[1]}_{parts[-1]}"


def evaluate_b_rules_over_folds(
    cfg: dict[str, Any] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Evaluate all 5 classical B_RULES masks per outer fold against `mask1` and log to SQLite."""
    if cfg is None:
        cfg = load_config()

    paths_cfg = cfg["paths"]
    bands_cfg = cfg["bands"]
    splits_cfg = cfg["splits"]
    seed = int(cfg["project"]["seed"])
    manifest_id = str(splits_cfg["split_manifest_id"])
    config_hash = compute_config_hash(cfg)
    hardware_profile = inspect_hardware(repo_root=repo_root).hardware_profile

    fusioka_dir = resolve_repo_path(paths_cfg["fusioka_s2_dir"], repo_root=repo_root)
    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    registry_db_path = resolve_repo_path(paths_cfg["registry_db"], repo_root=repo_root)

    manifest_path = tables_dir / f"split_manifest_{manifest_id}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found at {manifest_path}. Run Phase 1 ingestion first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit_split_manifest(
        manifest,
        locked_pairs=splits_cfg["locked_close_pairs"],
        expected_num_clusters=int(splits_cfg["num_clusters"]),
        expected_num_folds=int(splits_cfg["num_folds"]),
        min_macro_holdout_km=float(splits_cfg["macro_regional_holdout_km"]),
    )

    core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])

    cropped_root = fusioka_dir / "gdal_croped_full"
    imgs = {_fusioka_patch_key(p): p for p in sorted((cropped_root / "imgs_256_with_nodata").glob("*.tif"))}
    anns = {_fusioka_patch_key(p): p for p in sorted((cropped_root / "annotations").glob("*.tif"))}
    katos = {_fusioka_patch_key(p): p for p in sorted((cropped_root / "methods" / "KatoNakamura").glob("*.tif"))}
    lius = {_fusioka_patch_key(p): p for p in sorted((cropped_root / "methods" / "Liu").glob("*.tif"))}
    murphys = {_fusioka_patch_key(p): p for p in sorted((cropped_root / "methods" / "Murphy").glob("*.tif"))}

    all_keys = sorted(imgs.keys())
    if not (
        len(all_keys) == int(cfg["datasets"]["fusioka_s2"]["expected_patches"])
        and set(all_keys) == set(anns) == set(katos) == set(lius) == set(murphys)
    ):
        raise RuntimeError("Fusioka S2 patch/mask key mismatch during B_RULES evaluation")

    accumulators: dict[str, TileMetricsAccumulator] = {
        rule: TileMetricsAccumulator() for rule in B_RULE_NAMES
    }

    for key in all_keys:
        img_p = imgs[key]
        tile_id = img_p.stem.split("_")[0]

        img_arr = tifffile.imread(img_p)
        core_dn = extract_core_bands(img_arr, core_indices)
        rad = process_fusioka_l1c(
            core_dn,
            scale=scale,
            reflectance_floor=r_floor,
            nodata_dn=nodata_dn,
            saturation_dn=sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            raise RuntimeError(f"Non-finite reflectance detected in {img_p.name}")
        valid_mask = rad.valid_mask
        ann_arr = tifffile.imread(anns[key])
        validate_label_values(ann_arr, {0, 1}, expected_dtype=np.uint8, context=anns[key].name)

        gt_v = (ann_arr > 0) & valid_mask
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
                valid_mask,
                precomputed_gt=precomputed_gt,
            )

    tile_to_fold: dict[str, int] = manifest["tile_to_fold"]
    num_folds = int(splits_cfg["num_folds"])
    fold_metrics_rel = "outputs/tables/b_rules_fold_metrics.csv"
    fold_metrics_path = resolve_repo_path(fold_metrics_rel, repo_root=repo_root)
    summary_path = tables_dir / "b_rules_summary.csv"

    fold_rows: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []
    created_at = utc_now_iso()

    for rule_name in B_RULE_NAMES:
        acc = accumulators[rule_name]
        for fold in range(num_folds):
            test_tiles = {tid for tid, f in tile_to_fold.items() if int(f) == fold}
            m = acc.evaluate_tiles(test_tiles)
            run_id = f"b_rules_{rule_name.lower()}_fold{fold}_{config_hash[:8]}"

            fold_rows.append(
                {
                    "run_id": run_id,
                    "model_stage": "B_RULES",
                    "model_name": rule_name,
                    "outer_fold": fold,
                    "split_manifest_id": manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "threshold_selection_method": "deterministic_rule",
                    **{k: v for k, v in m.items() if k != "metric_contract_version"},
                }
            )

            run_records.append(
                {
                    "run_id": run_id,
                    "model_stage": "B_RULES",
                    "model_name": rule_name,
                    "outer_fold": fold,
                    "status": "completed",
                    "config_hash": config_hash,
                    "seed": seed,
                    "hardware_profile": hardware_profile,
                    "split_manifest_id": manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "threshold": None,
                    "threshold_selection_method": "deterministic_rule",
                    "tuning_split": None,
                    "micro_precision": m["micro_precision"],
                    "micro_recall": m["micro_recall"],
                    "micro_f1": m["micro_f1"],
                    "micro_iou": m["micro_iou"],
                    "scene_macro_f1": m["scene_macro_f1"],
                    "scene_macro_iou": m["scene_macro_iou"],
                    "pr_auc": None,
                    "iou_tiny_1_2px": m["iou_tiny_1_2px"],
                    "iou_small_3_10px": m["iou_small_3_10px"],
                    "iou_large_gt_10px": m["iou_large_gt_10px"],
                    "seamline_fp_rate": None,
                    "calfire_rule_mask_f1": None,
                    "calfire_rule_mask_iou": None,
                    "calfire_review_chip_agreement": None,
                    "calfire_review_component_agreement": None,
                    "artifact_path": fold_metrics_rel,
                    "created_at": created_at,
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(fold_metrics_path, index=False)

    # Summary across 5 outer folds + pooled all-26-tile micro metrics
    summary_rows: list[dict[str, Any]] = []
    for rule_name in B_RULE_NAMES:
        sub = fold_df.loc[fold_df["model_name"] == rule_name]
        pooled = accumulators[rule_name].evaluate_tiles()
        zf_rates = sub["zero_fire_tile_fp_rate"].dropna()
        summary_rows.append(
            {
                "model_stage": "B_RULES",
                "model_name": rule_name,
                "split_manifest_id": manifest_id,
                "metric_contract_version": METRIC_CONTRACT_VERSION,
                "n_folds": num_folds,
                "fold_mean_micro_precision": float(sub["micro_precision"].mean()),
                "fold_std_micro_precision": float(sub["micro_precision"].std(ddof=1)),
                "fold_mean_micro_recall": float(sub["micro_recall"].mean()),
                "fold_std_micro_recall": float(sub["micro_recall"].std(ddof=1)),
                "fold_mean_micro_f1": float(sub["micro_f1"].mean()),
                "fold_std_micro_f1": float(sub["micro_f1"].std(ddof=1)),
                "fold_mean_micro_iou": float(sub["micro_iou"].mean()),
                "fold_std_micro_iou": float(sub["micro_iou"].std(ddof=1)),
                "fold_mean_scene_macro_f1": float(sub["scene_macro_f1"].mean()),
                "fold_std_scene_macro_f1": float(sub["scene_macro_f1"].std(ddof=1)),
                "fold_mean_scene_macro_iou": float(sub["scene_macro_iou"].mean()),
                "fold_std_scene_macro_iou": float(sub["scene_macro_iou"].std(ddof=1)),
                "fold_mean_iou_tiny_1_2px": float(sub["iou_tiny_1_2px"].dropna().mean()),
                "fold_mean_iou_small_3_10px": float(sub["iou_small_3_10px"].dropna().mean()),
                "fold_mean_iou_large_gt_10px": float(sub["iou_large_gt_10px"].dropna().mean()),
                "fold_mean_zero_fire_tile_fp_rate": float(zf_rates.mean()) if len(zf_rates) else None,
                "pooled_micro_precision": pooled["micro_precision"],
                "pooled_micro_recall": pooled["micro_recall"],
                "pooled_micro_f1": pooled["micro_f1"],
                "pooled_micro_iou": pooled["micro_iou"],
                "pooled_scene_macro_f1": pooled["scene_macro_f1"],
                "pooled_scene_macro_iou": pooled["scene_macro_iou"],
                "pooled_iou_tiny_1_2px": pooled["iou_tiny_1_2px"],
                "pooled_iou_small_3_10px": pooled["iou_small_3_10px"],
                "pooled_iou_large_gt_10px": pooled["iou_large_gt_10px"],
                "pooled_zero_fire_tile_fp_rate": pooled["zero_fire_tile_fp_rate"],
                "pooled_tp": pooled["micro_tp"],
                "pooled_fp": pooled["micro_fp"],
                "pooled_fn": pooled["micro_fn"],
            }
        )
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    conn = init_registry(registry_db_path)
    try:
        for rec in run_records:
            upsert_experiment_run(conn, rec)
        reg_audit = audit_registry(
            conn,
            repo_root=repo_root,
            require_empty_normalization_stats=True,
        )
    finally:
        conn.close()

    return {
        "fold_metrics_csv": str(fold_metrics_path),
        "summary_csv": str(summary_path),
        "runs_logged": len(run_records),
        "registry_audit": reg_audit,
        "summary": summary_rows,
    }


def main() -> int:
    """CLI entrypoint for Phase 1 B_RULES fold evaluation."""
    summary = evaluate_b_rules_over_folds()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
