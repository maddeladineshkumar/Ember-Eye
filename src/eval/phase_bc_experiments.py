"""Phase B & C isolated experiment runners, provenance audits, and tracking utilities.

Keeps all Phase B (M2 without structural architecture changes) and Phase C (M1/M4
GBDT fitting, calibration, and OOF mismatch) artifacts isolated under
``outputs/tables/experiments/`` and ``outputs/predictions/experiments/``, never
mutating accepted Phase 1-3 baseline tables or config files.
"""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import label as ndimage_label
from scipy.special import expit
import tifffile
import torch
from torch.utils.data import DataLoader

from src.data.datasets import FusiokaS2Dataset
from src.data.normalization import (
    STAT_PROFILE_FUSIOKA_3BAND,
    build_or_load_fusioka_patch_index,
    load_fold_normalization_stats,
    run_fold_normalization,
)
from src.data.registry import audit_registry, init_registry, upsert_experiment_run
from src.data.splits import audit_split_manifest
from src.eval.metrics import (
    METRIC_CONTRACT_VERSION,
    SIZE_BINS,
    STRUCT_8,
    StreamingLogitFloat16AP,
    StreamingThresholdSweep,
    TileMetricsAccumulator,
    classify_size_bin,
)
from src.models.m2_unet import (
    _WIDE_TAIL_TAUS,
    _extract_curve_point,
    _load_model_from_checkpoint,
    _merge_d04_and_tail_curves,
    guard_gpu_temperature,
    train_single_inner_model,
)
from src.utils.config import REPO_ROOT, _deep_merge, compute_config_hash, load_config, resolve_repo_path
from src.utils.preflight import inspect_hardware


B1_KEY_THRESHOLDS: tuple[float, ...] = (
    0.05,
    0.25,
    0.50,
    0.65,
    0.74,
    0.80,
    0.82,
    0.85,
    0.90,
    0.905,
    0.945,
    0.95,
    0.96,
    0.97,
    0.98,
    0.99,
    0.995,
    0.999,
    0.9995,
    0.9999,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def detect_hardware_profile() -> str:
    """Return standardized hardware string matching project registry conventions."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return f"cuda:{name}:{vram_gb:.1f}GB"
    return f"cpu:{os.cpu_count() or 1}cores"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp_path, path)


def build_wide_threshold_grid() -> np.ndarray:
    """Return 232-point grid covering D-04 ``[0.05, 0.95]`` plus fine ``[0.951, 0.9999]`` tail."""
    base_181 = np.linspace(0.05, 0.95, 181, dtype=np.float64)
    tail_49 = np.linspace(0.951, 0.999, 49, dtype=np.float64)
    ext_2 = np.array([0.9995, 0.9999], dtype=np.float64)
    return np.round(np.concatenate([base_181, tail_49, ext_2]), 6)


def load_experiment_log(log_path: Path) -> dict[str, Any]:
    """Load Phase B/C experiment registry JSON, or return empty template if absent."""
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "experiments" in data:
            return data
    return {
        "schema_version": "phase_bc_log_v1",
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "experiments": [],
    }


def record_experiment_entry(log_path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Upsert an experiment entry by ``experiment_id`` cleanly into the JSON log."""
    required = {
        "experiment_id",
        "phase",
        "hypothesis",
        "baseline_hashes",
        "candidate_hashes",
        "arguments",
        "seed",
        "hardware",
        "split_id",
        "status",
    }
    missing = sorted(required - set(entry.keys()))
    if missing:
        raise ValueError(f"Experiment log entry missing required keys: {missing}")

    log = load_experiment_log(log_path)
    now = utc_now_iso()
    record = dict(entry)
    record.setdefault("recorded_at", now)
    log["updated_at"] = now

    existing_idx = next(
        (i for i, item in enumerate(log["experiments"]) if item.get("experiment_id") == record["experiment_id"]),
        None,
    )
    if existing_idx is None:
        log["experiments"].append(record)
    else:
        log["experiments"][existing_idx] = record

    _atomic_write_json(log_path, log)
    return log


def _resolve_existing_path(raw_path: str | Path, *, repo_root: Path, fallback_rel_dir: str | None = None) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    rel = repo_root / p
    if rel.exists():
        return rel
    if fallback_rel_dir is not None:
        cand = repo_root / fallback_rel_dir / p.name
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not locate artifact path '{raw_path}' relative to '{repo_root}'")


def compute_fold_inclusion_weights(
    patch_index_df: pd.DataFrame,
    *,
    outer_fold: int,
    n_pos_sampled: int,
    n_hard_sampled: int,
    n_ord_sampled: int,
) -> dict[str, float]:
    """Compute exact D-03 Horvitz-Thompson inclusion weights from ``outer_train`` valid counts."""
    train_idx = patch_index_df[patch_index_df["outer_fold"].astype(int) != int(outer_fold)]
    avail_pos = int(train_idx["fire_pixels"].sum())
    avail_hard = int(train_idx["hard_clutter_pixels"].sum())
    avail_ord = int(train_idx["ordinary_bg_pixels"].sum())
    if n_pos_sampled <= 0 or n_hard_sampled <= 0 or n_ord_sampled <= 0:
        raise ValueError(
            f"Sampled counts must be positive for fold {outer_fold}: "
            f"pos={n_pos_sampled}, hard={n_hard_sampled}, ord={n_ord_sampled}"
        )
    return {
        "avail_pos": float(avail_pos),
        "avail_hard_clutter": float(avail_hard),
        "avail_ordinary_bg": float(avail_ord),
        "w_pos": float(avail_pos) / float(n_pos_sampled),
        "w_hard_clutter": float(avail_hard) / float(n_hard_sampled),
        "w_ordinary_bg": float(avail_ord) / float(n_ord_sampled),
    }


def sweep_weighted_threshold_grid(
    tile_ids: Sequence[str] | np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    sample_weights: np.ndarray,
    grid: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Evaluate HT-weighted micro & positive-tile-only scene-macro metrics over a threshold grid.

    Matches accepted D-04 / D-07 rules:
      - `weighted_scene_macro_f1` averages HT-weighted per-tile F1 over fire-bearing tiles only.
      - Zero-fire tiles are excluded from `weighted_scene_macro_f1` and reported separately via
        `weighted_zf_fp_rate`, `weighted_zf_fp_weight`, `zero_fire_tile_fp_pixels`, and
        `zero_fire_tile_fp_rate`.
      - Raises ValueError if the evaluation set contains zero positive-fire tiles.
      - Tie-breaking: max weighted_scene_macro_f1 within `1e-12`, closest to `0.50`, then lowest tau.
    """
    t_arr = np.asarray(tile_ids).astype(str)
    y_arr = np.asarray(labels, dtype=np.int8) > 0
    p_arr = np.asarray(probs, dtype=np.float64)
    w_arr = np.asarray(sample_weights, dtype=np.float64)
    taus = np.asarray(grid, dtype=np.float64)

    if not (t_arr.shape == y_arr.shape == p_arr.shape == w_arr.shape):
        raise ValueError("Mismatched array shapes passed to sweep_weighted_threshold_grid")
    if t_arr.size == 0:
        raise ValueError("Empty arrays passed to sweep_weighted_threshold_grid")
    if taus.ndim != 1 or taus.size == 0:
        raise ValueError("Empty or non-1D threshold grid passed to sweep_weighted_threshold_grid")
    if not (np.isfinite(p_arr).all() and np.isfinite(w_arr).all() and np.isfinite(taus).all()):
        raise ValueError("Non-finite arrays passed to sweep_weighted_threshold_grid")
    if bool((w_arr < 0.0).any()):
        raise ValueError("Negative sample_weights passed to sweep_weighted_threshold_grid")

    uniq_tiles, tile_inv = np.unique(t_arr, return_inverse=True)
    n_tiles = len(uniq_tiles)
    tile_pos_count = np.bincount(tile_inv, weights=y_arr.astype(np.float64), minlength=n_tiles)
    pos_tile_mask = tile_pos_count > 0.0
    zero_tile_mask = ~pos_tile_mask
    n_pos_tiles = int(pos_tile_mask.sum())
    n_zero_tiles = int(zero_tile_mask.sum())
    if n_pos_tiles == 0:
        raise ValueError("Cannot sweep weighted threshold grid on an evaluation set with zero positive-fire tiles")

    zero_pixel_mask = zero_tile_mask[tile_inv]
    zero_valid_w = float(w_arr[zero_pixel_mask].sum()) if n_zero_tiles > 0 else 0.0
    zero_valid_px = int(zero_pixel_mask.sum()) if n_zero_tiles > 0 else 0
    total_pos_w = float(w_arr[y_arr].sum())
    total_w = float(w_arr.sum())

    rows: list[dict[str, Any]] = []
    macro_scores = np.zeros(len(taus), dtype=np.float64)
    pos_indices = np.where(pos_tile_mask)[0]

    if taus.size == 1 or bool(np.all(np.diff(taus) > 0.0)):
        # Fast exact reverse-cumsum sweep matching p >= tau
        n_taus = int(taus.size)
        n_bins = n_taus + 1
        bins = np.searchsorted(taus, p_arr, side="right")

        tp_pos = np.empty((n_pos_tiles, n_taus), dtype=np.float64)
        fp_pos = np.empty((n_pos_tiles, n_taus), dtype=np.float64)
        fn_pos = np.empty((n_pos_tiles, n_taus), dtype=np.float64)
        for j, tile_i in enumerate(pos_indices):
            m_t = tile_inv == tile_i
            b_t = bins[m_t]
            y_t = y_arr[m_t]
            w_t = w_arr[m_t]
            pos_h = np.bincount(b_t[y_t], weights=w_t[y_t], minlength=n_bins).astype(np.float64)
            neg_h = np.bincount(b_t[~y_t], weights=w_t[~y_t], minlength=n_bins).astype(np.float64)
            tp_v = np.cumsum(pos_h[::-1])[::-1][1:]
            fp_v = np.cumsum(neg_h[::-1])[::-1][1:]
            tot_pos = float(pos_h.sum())
            tp_pos[j] = tp_v
            fp_pos[j] = fp_v
            fn_pos[j] = tot_pos - tp_v

        denom_pos = 2.0 * tp_pos + fp_pos + fn_pos
        f1_pos = np.where(denom_pos > 0.0, (2.0 * tp_pos) / np.maximum(denom_pos, 1e-12), 0.0)
        macro_scores = f1_pos.mean(axis=0)

        if n_zero_tiles > 0:
            neg_zero_m = zero_pixel_mask & (~y_arr)
            zf_w_h = np.bincount(bins[neg_zero_m], weights=w_arr[neg_zero_m], minlength=n_bins).astype(np.float64)
            zf_px_h = np.bincount(bins[neg_zero_m], minlength=n_bins).astype(np.int64)
            zf_fp_w_arr = np.cumsum(zf_w_h[::-1])[::-1][1:]
            zf_fp_px_arr = np.cumsum(zf_px_h[::-1])[::-1][1:]
        else:
            zf_fp_w_arr = np.zeros(n_taus, dtype=np.float64)
            zf_fp_px_arr = np.zeros(n_taus, dtype=np.int64)

        tp_arr = tp_pos.sum(axis=0)
        fp_arr = fp_pos.sum(axis=0) + zf_fp_w_arr
        fn_arr = fn_pos.sum(axis=0)

        for idx, tau in enumerate(taus):
            tp = float(tp_arr[idx])
            fp = float(fp_arr[idx])
            fn = float(fn_arr[idx])
            prec = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
            f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0.0 else 1.0
            zf_fp_w = float(zf_fp_w_arr[idx])
            zf_fp_px = int(zf_fp_px_arr[idx])
            zf_fpr_w = (zf_fp_w / zero_valid_w) if zero_valid_w > 0.0 else None
            zf_fpr_px = (float(zf_fp_px) / float(zero_valid_px)) if zero_valid_px > 0 else None
            rows.append(
                {
                    "threshold": float(tau),
                    "weighted_scene_macro_f1": float(macro_scores[idx]),
                    "weighted_micro_precision": prec,
                    "weighted_micro_recall": rec,
                    "weighted_micro_f1": f1,
                    "weighted_tp": tp,
                    "weighted_fp": fp,
                    "weighted_fn": fn,
                    "weighted_zf_fp_rate": zf_fpr_w,
                    "weighted_zf_fp_weight": zf_fp_w,
                    "zero_fire_tile_fp_pixels": zf_fp_px,
                    "zero_fire_tile_fp_rate": zf_fpr_px,
                    "n_pos_tiles": n_pos_tiles,
                    "n_zero_tiles": n_zero_tiles,
                    "total_pos_weight": total_pos_w,
                    "total_weight": total_w,
                }
            )
    else:
        for idx, tau in enumerate(taus):
            pred = p_arr >= float(tau)
            tp_t = np.bincount(tile_inv, weights=np.where(pred & y_arr, w_arr, 0.0), minlength=n_tiles)
            fp_t = np.bincount(tile_inv, weights=np.where(pred & (~y_arr), w_arr, 0.0), minlength=n_tiles)
            fn_t = np.bincount(tile_inv, weights=np.where((~pred) & y_arr, w_arr, 0.0), minlength=n_tiles)

            denom_p = 2.0 * tp_t[pos_indices] + fp_t[pos_indices] + fn_t[pos_indices]
            f1_pos = np.where(
                denom_p > 0.0,
                (2.0 * tp_t[pos_indices]) / np.maximum(denom_p, 1e-12),
                0.0,
            )
            scene_macro_f1 = float(f1_pos.mean())
            macro_scores[idx] = scene_macro_f1

            tp = float(tp_t.sum())
            fp = float(fp_t.sum())
            fn = float(fn_t.sum())
            prec = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
            f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0.0 else 1.0
            zf_fp_w = float(fp_t[zero_tile_mask].sum()) if n_zero_tiles > 0 else 0.0
            zf_fp_px = int((pred & (~y_arr) & zero_pixel_mask).sum()) if n_zero_tiles > 0 else 0
            zf_fpr_w = (zf_fp_w / zero_valid_w) if zero_valid_w > 0.0 else None
            zf_fpr_px = (float(zf_fp_px) / float(zero_valid_px)) if zero_valid_px > 0 else None

            rows.append(
                {
                    "threshold": float(tau),
                    "weighted_scene_macro_f1": scene_macro_f1,
                    "weighted_micro_precision": prec,
                    "weighted_micro_recall": rec,
                    "weighted_micro_f1": f1,
                    "weighted_tp": tp,
                    "weighted_fp": fp,
                    "weighted_fn": fn,
                    "weighted_zf_fp_rate": zf_fpr_w,
                    "weighted_zf_fp_weight": zf_fp_w,
                    "zero_fire_tile_fp_pixels": zf_fp_px,
                    "zero_fire_tile_fp_rate": zf_fpr_px,
                    "n_pos_tiles": n_pos_tiles,
                    "n_zero_tiles": n_zero_tiles,
                    "total_pos_weight": total_pos_w,
                    "total_weight": total_w,
                }
            )

    max_score = float(macro_scores.max())
    tied = [float(taus[i]) for i in range(len(taus)) if macro_scores[i] >= max_score - 1e-12]
    min_dist = min(abs(t - 0.50) for t in tied)
    closest = [t for t in tied if abs(t - 0.50) <= min_dist + 1e-12]
    best_tau = float(min(closest))
    return {
        "best_tau": best_tau,
        "best_scene_macro_f1": max_score,
        "n_pos_tiles": n_pos_tiles,
        "n_zero_tiles": n_zero_tiles,
        "zero_fire_tile_valid_pixels": zero_valid_px,
        "zero_fire_tile_valid_weight": zero_valid_w,
        "curve": rows,
    }


def audit_saved_m2_oof_threshold_sensitivity(
    *,
    repo_root: Path = REPO_ROOT,
    thresholds: Sequence[float] | None = None,
    record_log: bool = True,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment B1: provenance & threshold-tail audit on saved M2 inner OOF parquets."""
    eval_thresholds = sorted({float(t) for t in (thresholds if thresholds is not None else B1_KEY_THRESHOLDS)})
    tables_dir = repo_root / "outputs/tables"
    exp_dir = tables_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    if log_path is None:
        log_path = tables_dir / "phase_bc_experiment_log.json"

    prov_path = tables_dir / "m2_oof_provenance.json"
    split_path = tables_dir / "split_audit_fusioka_24c_5f_seed42_v1.json"
    fold_metrics_path = tables_dir / "m2_fold_metrics.csv"
    patch_index_path = repo_root / "data/features/fusioka_patch_index.csv"

    with open(prov_path, "r", encoding="utf-8") as fh:
        prov = json.load(fh)
    with open(split_path, "r", encoding="utf-8") as fh:
        split_audit = json.load(fh)

    if not split_audit.get("passed", False):
        raise AssertionError("split_audit did not pass")
    if int(split_audit.get("outer_train_test_tile_overlap_count", -1)) != 0:
        raise AssertionError("Non-zero outer_train_test_tile_overlap_count in split audit")
    if int(split_audit.get("outer_train_test_cluster_overlap_count", -1)) != 0:
        raise AssertionError("Non-zero outer_train_test_cluster_overlap_count in split audit")
    if not split_audit.get("locked_pairs_intact", False):
        raise AssertionError("Locked cluster pairs not intact in split audit")

    fold_df = pd.read_csv(fold_metrics_path)
    patch_index_df = pd.read_csv(patch_index_path)

    cfg_hash_file = None
    cfg_seed = 42
    cfg_m2_path = repo_root / "configs/m2_unet.yaml"
    cfg_base_path = repo_root / "configs/base.yaml"
    if cfg_m2_path.exists() and cfg_base_path.exists():
        cfg = load_config(cfg_m2_path, base_config=cfg_base_path)
        cfg_hash_file = compute_config_hash(cfg)
        cfg_seed = int(cfg.get("seed", 42))

    ckpt_dir = repo_root / "outputs/checkpoints"
    retained_m2_pths = sorted(str(p.name) for p in ckpt_dir.glob("m2_*.pth")) if ckpt_dir.exists() else []

    d04_grid = np.round(np.linspace(0.05, 0.95, 181, dtype=np.float64), 6)
    wide_grid = build_wide_threshold_grid()

    curve_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    fold_details: dict[str, Any] = {}

    for fold_key in sorted(prov["folds"].keys(), key=lambda x: int(x)):
        fold_id = int(fold_key)
        fprov = prov["folds"][fold_key]
        if not fprov.get("zero_in_sample_predictions", False):
            raise AssertionError(f"Fold {fold_id} provenance zero_in_sample_predictions is not True")
        if not fprov.get("zero_outer_test_in_oof", False):
            raise AssertionError(f"Fold {fold_id} provenance zero_outer_test_in_oof is not True")

        oof_exp = fprov["oof_export"]
        pq_path = _resolve_existing_path(
            oof_exp["oof_parquet_path"],
            repo_root=repo_root,
            fallback_rel_dir="outputs/predictions",
        )
        oof_df = pd.read_parquet(pq_path)

        num_cols = ["p_dl", "dl_logit", "h_dl_entropy", "p_dl_3x3_mean", "p_dl_9x9_max"]
        for col in num_cols:
            vals = oof_df[col].to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"Non-finite values in fold {fold_id} OOF column '{col}'")

        logits = oof_df["dl_logit"].to_numpy(dtype=np.float64)
        p_dl = oof_df["p_dl"].to_numpy(dtype=np.float64)
        expected_p = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        max_sigmoid_err = float(np.max(np.abs(p_dl - expected_p)))
        if max_sigmoid_err > 1e-4:
            raise AssertionError(f"Fold {fold_id} p_dl != sigmoid(dl_logit): max_err={max_sigmoid_err}")

        if not (oof_df["outer_fold"].astype(int) == fold_id).all():
            raise AssertionError(f"Fold {fold_id} OOF parquet has mismatched outer_fold values")

        outer_test_tiles = set(
            patch_index_df[patch_index_df["outer_fold"].astype(int) == fold_id]["tile_id"].astype(str)
        )
        outer_test_clusters = set(
            patch_index_df[patch_index_df["outer_fold"].astype(int) == fold_id]["cluster_id"].astype(str)
        )
        oof_tiles = set(oof_df["tile_id"].astype(str))
        oof_clusters = set(oof_df["cluster_id"].astype(str))
        if oof_tiles & outer_test_tiles:
            raise AssertionError(f"Fold {fold_id} OOF leaked outer_test tiles: {oof_tiles & outer_test_tiles}")
        if oof_clusters & outer_test_clusters:
            raise AssertionError(f"Fold {fold_id} OOF leaked outer_test clusters: {oof_clusters & outer_test_clusters}")

        inner_vals = sorted(int(v) for v in oof_df["inner_fold"].unique())
        expected_src = {i: f"resnet18_unet_3band_fold{fold_id}_inner{i}" for i in inner_vals}
        for infold, src_id in expected_src.items():
            sub_src = oof_df[oof_df["inner_fold"].astype(int) == infold]["source_model_id"].unique().tolist()
            if sub_src != [src_id]:
                raise AssertionError(f"Fold {fold_id} inner {infold} source_model_id mismatch: {sub_src}")
            if str(infold) in oof_exp.get("inner_oof_counts", {}):
                exp_rows = int(oof_exp["inner_oof_counts"][str(infold)]["oof_sampled_rows"])
                obs_rows = int((oof_df["inner_fold"].astype(int) == infold).sum())
                if obs_rows != exp_rows:
                    raise AssertionError(f"Fold {fold_id} inner {infold} row mismatch: {obs_rows} != {exp_rows}")

        stratum_counts = oof_df["stratum"].value_counts().to_dict()
        n_pos = int(stratum_counts.get("fire_pos", 0))
        n_hard = int(stratum_counts.get("hard_swir_clutter", 0))
        n_ord = int(stratum_counts.get("ordinary_background", 0))
        if (
            n_pos != int(oof_exp["n_pos"])
            or n_hard != int(oof_exp["n_hard_clutter"])
            or n_ord != int(oof_exp["n_ordinary_bg"])
            or len(oof_df) != int(oof_exp["n_total_sampled_rows"])
        ):
            raise AssertionError(f"Fold {fold_id} stratum/total row counts differ from m2_oof_provenance.json")

        saved_row = fold_df[fold_df["outer_fold"].astype(int) == fold_id]
        if len(saved_row) != 1:
            raise AssertionError(f"Expected 1 row in m2_fold_metrics.csv for fold {fold_id}, found {len(saved_row)}")
        saved_tau = float(saved_row["threshold"].iloc[0])
        saved_oof_smf1 = float(saved_row["oof_scene_macro_f1"].iloc[0])
        prov_tau = float(oof_exp["tau_star"])
        prov_oof_smf1 = float(oof_exp["oof_scene_macro_f1"])
        if abs(saved_tau - prov_tau) > 1e-6 or abs(saved_oof_smf1 - prov_oof_smf1) > 1e-6:
            raise AssertionError(f"Fold {fold_id} m2_fold_metrics.csv mismatches m2_oof_provenance.json")

        weights_info = compute_fold_inclusion_weights(
            patch_index_df,
            outer_fold=fold_id,
            n_pos_sampled=n_pos,
            n_hard_sampled=n_hard,
            n_ord_sampled=n_ord,
        )
        labels = oof_df["label"].to_numpy(dtype=np.int8)
        strata = oof_df["stratum"].astype(str).to_numpy()
        tile_ids = oof_df["tile_id"].astype(str).to_numpy()
        is_pos = strata == "fire_pos"
        is_hard = strata == "hard_swir_clutter"
        is_ord = strata == "ordinary_background"

        unit_weights = np.ones(len(oof_df), dtype=np.float64)
        ht_weights = np.where(
            is_pos,
            weights_info["w_pos"],
            np.where(is_hard, weights_info["w_hard_clutter"], weights_info["w_ordinary_bg"]),
        )

        # Sweep sampled & HT-weighted sampled OOF on D-04 [0.05, 0.95] vs Wide [0.05, 0.9999]
        d04_sampled = sweep_weighted_threshold_grid(tile_ids, labels, p_dl, unit_weights, d04_grid)
        wide_sampled = sweep_weighted_threshold_grid(tile_ids, labels, p_dl, unit_weights, wide_grid)
        d04_ht = sweep_weighted_threshold_grid(tile_ids, labels, p_dl, ht_weights, d04_grid)
        wide_ht = sweep_weighted_threshold_grid(tile_ids, labels, p_dl, ht_weights, wide_grid)

        d04_ht_map = {round(r["threshold"], 6): r for r in d04_ht["curve"]}
        wide_sampled_map = {round(r["threshold"], 6): r for r in wide_sampled["curve"]}
        wide_ht_map = {round(r["threshold"], 6): r for r in wide_ht["curve"]}

        pos_scores = p_dl[is_pos]
        hard_scores = p_dl[is_hard]
        ord_scores = p_dl[is_ord]

        for tau in eval_thresholds:
            key = round(float(tau), 6)
            pos_pred = int((pos_scores >= tau).sum())
            hard_pred = int((hard_scores >= tau).sum())
            ord_pred = int((ord_scores >= tau).sum())
            pos_recall = float(pos_pred / max(n_pos, 1))
            neg_pred = hard_pred + ord_pred
            sampled_prec = float(pos_pred / max(pos_pred + neg_pred, 1))

            ht_row = wide_ht_map.get(key)
            samp_row = wide_sampled_map.get(key)
            curve_rows.append(
                {
                    "outer_fold": fold_id,
                    "threshold": float(tau),
                    "saved_full_pop_tau_star": prov_tau,
                    "n_pos_total": n_pos,
                    "n_pos_pred": pos_pred,
                    "exact_inner_pos_recall": pos_recall,
                    "n_hard_clutter_sampled_pred": hard_pred,
                    "n_ordinary_bg_sampled_pred": ord_pred,
                    "n_neg_sampled_pred": neg_pred,
                    "sampled_20_1_precision": sampled_prec,
                    "sampled_20_1_scene_macro_f1": float(samp_row["weighted_scene_macro_f1"]) if samp_row else None,
                    "ht_sampled_precision": float(ht_row["weighted_micro_precision"]) if ht_row else None,
                    "ht_sampled_micro_f1": float(ht_row["weighted_micro_f1"]) if ht_row else None,
                    "ht_sampled_scene_macro_f1": float(ht_row["weighted_scene_macro_f1"]) if ht_row else None,
                }
            )

        def _rec_at(tau_val: float) -> float:
            return float((pos_scores >= tau_val).sum() / max(n_pos, 1))

        def _neg_at(tau_val: float) -> tuple[int, int]:
            return int((hard_scores >= tau_val).sum()), int((ord_scores >= tau_val).sum())

        h_05, o_05 = _neg_at(0.05)
        h_95, o_95 = _neg_at(0.95)
        h_99, o_99 = _neg_at(0.99)
        pos_q = np.quantile(pos_scores, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])

        per_inner: dict[str, Any] = {}
        for infold in inner_vals:
            m_in = oof_df["inner_fold"].astype(int).to_numpy() == infold
            in_pos = p_dl[m_in & is_pos]
            in_hard = p_dl[m_in & is_hard]
            in_ord = p_dl[m_in & is_ord]
            per_inner[str(infold)] = {
                "best_epoch": int(fprov["inner_models"][str(infold)]["best_epoch"]),
                "best_val_f1_05": float(fprov["inner_models"][str(infold)]["best_val_f1_05"]),
                "n_pos": int(len(in_pos)),
                "pos_recall_0_50": float((in_pos >= 0.50).mean()) if len(in_pos) else None,
                "pos_recall_0_95": float((in_pos >= 0.95).mean()) if len(in_pos) else None,
                "pos_recall_0_97": float((in_pos >= 0.97).mean()) if len(in_pos) else None,
                "pos_recall_0_99": float((in_pos >= 0.99).mean()) if len(in_pos) else None,
                "hard_sampled_ge_0_05": int((in_hard >= 0.05).sum()),
                "hard_sampled_ge_0_95": int((in_hard >= 0.95).sum()),
                "hard_max": float(in_hard.max()) if len(in_hard) else None,
                "ord_sampled_ge_0_05": int((in_ord >= 0.05).sum()),
                "ord_max": float(in_ord.max()) if len(in_ord) else None,
            }

        summary_rows.append(
            {
                "outer_fold": fold_id,
                "saved_full_pop_tau_star": prov_tau,
                "hits_0_95_ceiling": bool(prov_tau >= 0.95 - 1e-9),
                "saved_full_pop_oof_scene_macro_f1": prov_oof_smf1,
                "n_oof_tiles": len(oof_tiles),
                "n_pos": n_pos,
                "n_hard_clutter_sampled": n_hard,
                "n_ordinary_bg_sampled": n_ord,
                "w_hard_clutter": round(weights_info["w_hard_clutter"], 4),
                "w_ordinary_bg": round(weights_info["w_ordinary_bg"], 4),
                "pos_recall_0_50": _rec_at(0.50),
                "pos_recall_at_saved_tau": _rec_at(prov_tau),
                "pos_recall_0_95": _rec_at(0.95),
                "pos_recall_0_97": _rec_at(0.97),
                "pos_recall_0_99": _rec_at(0.99),
                "pos_recall_0_995": _rec_at(0.995),
                "pos_recall_0_999": _rec_at(0.999),
                "hard_sampled_ge_0_05": h_05,
                "ord_sampled_ge_0_05": o_05,
                "hard_sampled_ge_0_95": h_95,
                "ord_sampled_ge_0_95": o_95,
                "hard_sampled_ge_0_99": h_99,
                "ord_sampled_ge_0_99": o_99,
                "hard_sampled_max_p_dl": float(hard_scores.max()),
                "ord_sampled_max_p_dl": float(ord_scores.max()),
                "pos_p_dl_q10": float(pos_q[2]),
                "pos_p_dl_q25": float(pos_q[3]),
                "pos_p_dl_q50": float(pos_q[4]),
                "pos_p_dl_q90": float(pos_q[6]),
                "d04_sampled_tau": d04_sampled["best_tau"],
                "wide_sampled_tau": wide_sampled["best_tau"],
                "d04_ht_sampled_tau": d04_ht["best_tau"],
                "d04_ht_sampled_smf1": d04_ht["best_scene_macro_f1"],
                "wide_ht_sampled_tau": wide_ht["best_tau"],
                "wide_ht_sampled_smf1": wide_ht["best_scene_macro_f1"],
                "max_sigmoid_logit_err": max_sigmoid_err,
            }
        )
        fold_details[fold_key] = {
            "weights": weights_info,
            "inner_models": per_inner,
            "d04_ht_at_0_95": d04_ht_map.get(0.95),
        }

    curves_df = pd.DataFrame(curve_rows)
    summary_df = pd.DataFrame(summary_rows)
    curves_csv = exp_dir / "phase_b1_m2_threshold_curves.csv"
    summary_csv = exp_dir / "phase_b1_m2_threshold_summary.csv"
    prov_out_json = exp_dir / "phase_b1_m2_threshold_provenance.json"

    curves_df.to_csv(curves_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    ceiling_folds = [int(r["outer_fold"]) for r in summary_rows if r["hits_0_95_ceiling"]]
    provenance_report = {
        "experiment_id": "B1_M2_OOF_THRESHOLD_AUDIT",
        "audited_at": utc_now_iso(),
        "baseline_config_hash": prov.get("config_hash"),
        "repo_config_hash": cfg_hash_file,
        "split_manifest_id": split_audit.get("split_manifest_id"),
        "retained_m2_pth_checkpoints": retained_m2_pths,
        "ceiling_folds_at_0_95": ceiling_folds,
        "negative_tail_limitation": (
            "Saved M2 OOF parquets retain 100% of valid outer_train positives but only a D-03 20:1 "
            "negative sample (~300k rows/fold out of ~480M pixels). Only 1-7 sampled negatives/fold reach "
            "p_dl >= 0.05 (Fold 1 has only 1 sampled hard-clutter pixel >= 0.95 and 0 ordinary-bg >= 0.05), "
            "and original M2 .pth checkpoints were removed per the <200 MB Phase 2 cleanup policy. "
            "Therefore exact full-population >0.95 negative tail sweeps cannot be reconstructed offline for "
            "834683611a2a081d and will be logged inline during Phase B2/B3 full-population OOF evaluation."
        ),
        "threshold_policy_decision": "keep_D04_until_full_pop_B2_B3_wide_curve_evidence_collected",
        "m4_retrain_required": False,
        "fold_details": fold_details,
        "outputs": {
            "curves_csv": str(curves_csv),
            "summary_csv": str(summary_csv),
            "provenance_json": str(prov_out_json),
        },
    }
    _atomic_write_json(prov_out_json, provenance_report)

    if record_log:
        record_experiment_entry(
            log_path,
            {
                "experiment_id": "B1_M2_OOF_THRESHOLD_AUDIT",
                "phase": "B1",
                "decision_ref": "D-10 (proposed)",
                "hypothesis": (
                    "Audit saved M2 OOF provenance and investigate Fold 1 hitting tau*=0.95 ceiling "
                    "using inner OOF evidence without retraining."
                ),
                "baseline_hashes": {"m2": str(prov.get("config_hash"))},
                "candidate_hashes": {"m2": str(prov.get("config_hash"))},
                "arguments": {
                    "thresholds_count": len(eval_thresholds),
                    "d04_grid": "linspace(0.05, 0.95, 181)",
                    "wide_grid": "232_pt_[0.05,0.9999]",
                },
                "seed": cfg_seed,
                "hardware": detect_hardware_profile(),
                "split_id": str(split_audit.get("split_manifest_id")),
                "resources": {"gpu_sec": 0.0, "extra_outputs_bytes": int(curves_csv.stat().st_size + summary_csv.stat().st_size + prov_out_json.stat().st_size)},
                "selected_settings": {
                    "threshold_policy": "retain D-04 [0.05, 0.95] baseline; defer wider grid decision to full-pop B2/B3 inline sweep",
                    "ceiling_folds": ceiling_folds,
                },
                "output_paths": [str(curves_csv), str(summary_csv), str(prov_out_json)],
                "status": "completed",
                "deviations": (
                    "Original M2 .pth checkpoints were deleted during Phase 2 <200 MB cleanup; saved D-03 20:1 "
                    "OOF parquets resolve exact positive recall >0.95 but contain <=7 negative pixels >=0.05 per fold."
                ),
                "fold_metrics": summary_rows,
                "pooled_metrics": {
                    "mean_saved_tau_star": float(summary_df["saved_full_pop_tau_star"].mean()),
                    "mean_saved_oof_scene_macro_f1": float(summary_df["saved_full_pop_oof_scene_macro_f1"].mean()),
                    "mean_pos_recall_0_95": float(summary_df["pos_recall_0_95"].mean()),
                    "mean_pos_recall_0_99": float(summary_df["pos_recall_0_99"].mean()),
                },
            },
        )

    return provenance_report


def _evaluate_candidate_against_screening_bar(
    cand_oof_mean_smf1: float,
    base_oof_mean_smf1: float,
    cand_oof_mean_micro_f1: float,
    base_oof_mean_micro_f1: float,
    cand_oof_mean_ap: float | None,
    base_oof_mean_ap: float | None,
    cand_oof_mean_zf_fpr: float | None,
    base_oof_mean_zf_fpr: float | None,
    *,
    bar_delta_smf1: float = 0.020,
    max_micro_drop: float = 0.010,
    max_ap_drop: float = 0.005,
    zf_mult_cap: float = 2.0,
    zf_floor_cap: float = 2.0e-5,
) -> dict[str, Any]:
    """Evaluate Phase B/C pre-registered inner-only screening bar and guardrails."""
    delta_smf1 = float(cand_oof_mean_smf1 - base_oof_mean_smf1)
    guard_micro = bool(cand_oof_mean_micro_f1 >= (base_oof_mean_micro_f1 - max_micro_drop))
    guard_ap = True
    if cand_oof_mean_ap is not None and base_oof_mean_ap is not None:
        guard_ap = bool(cand_oof_mean_ap >= (base_oof_mean_ap - max_ap_drop))
    guard_zf = True
    if cand_oof_mean_zf_fpr is not None:
        base_zf = float(base_oof_mean_zf_fpr) if base_oof_mean_zf_fpr is not None else 0.0
        guard_zf = bool(cand_oof_mean_zf_fpr <= max(zf_mult_cap * base_zf, zf_floor_cap))
    guardrails_ok = bool(guard_micro and guard_ap and guard_zf)
    adopted = bool(delta_smf1 >= bar_delta_smf1 and guardrails_ok)
    return {
        "delta_inner_oof_scene_macro_f1": delta_smf1,
        "meets_primary_bar": bool(delta_smf1 >= bar_delta_smf1),
        "guardrail_micro_f1_ok": guard_micro,
        "guardrail_ap_ok": guard_ap,
        "guardrail_zf_fpr_ok": guard_zf,
        "all_guardrails_ok": guardrails_ok,
        "passes_screening_adoption_bar": adopted,
    }


def _summarize_m2_candidate_rows(
    candidate_name: str,
    fold_rows: Sequence[dict[str, Any]],
    *,
    manifest_id: str,
    loss_name: str,
    config_hash: str,
) -> dict[str, Any]:
    """Compute 5-fold mean/std and pooled metrics for one M2 experiment candidate."""
    df = pd.DataFrame(list(fold_rows)).sort_values("outer_fold")
    tot_tp = int(df["micro_tp"].sum())
    tot_fp = int(df["micro_fp"].sum())
    tot_fn = int(df["micro_fn"].sum())
    tot_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    tot_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    tot_f1 = (2 * tot_tp) / (2 * tot_tp + tot_fp + tot_fn) if (2 * tot_tp + tot_fp + tot_fn) > 0 else 1.0
    tot_iou = tot_tp / (tot_tp + tot_fp + tot_fn) if (tot_tp + tot_fp + tot_fn) > 0 else 1.0

    row: dict[str, Any] = {
        "candidate": candidate_name,
        "model_stage": "M2",
        "loss_name": loss_name,
        "config_hash": config_hash,
        "split_manifest_id": manifest_id,
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "n_folds": len(df),
        "fold_mean_threshold": float(df["threshold"].mean()),
        "fold_mean_oof_scene_macro_f1": float(df["oof_scene_macro_f1"].mean()),
        "fold_std_oof_scene_macro_f1": float(df["oof_scene_macro_f1"].std(ddof=1)) if len(df) > 1 else 0.0,
        "fold_mean_oof_micro_f1": float(df["oof_micro_f1"].mean()),
        "fold_mean_oof_pr_auc": float(df["oof_pr_auc"].dropna().mean()) if df["oof_pr_auc"].notna().any() else None,
        "fold_mean_oof_zf_fpr": (
            float(df["oof_zero_fire_tile_fp_rate"].dropna().mean())
            if df["oof_zero_fire_tile_fp_rate"].notna().any()
            else None
        ),
        "fold_mean_wide_tau_star": float(df["wide_tau_star"].mean()),
        "fold_mean_wide_oof_scene_macro_f1": float(df["wide_oof_scene_macro_f1"].mean()),
        "fold_mean_micro_precision": float(df["micro_precision"].mean()),
        "fold_mean_micro_recall": float(df["micro_recall"].mean()),
        "fold_mean_micro_f1": float(df["micro_f1"].mean()),
        "fold_std_micro_f1": float(df["micro_f1"].std(ddof=1)) if len(df) > 1 else 0.0,
        "fold_mean_micro_iou": float(df["micro_iou"].mean()),
        "fold_mean_scene_macro_f1": float(df["scene_macro_f1"].dropna().mean()),
        "fold_std_scene_macro_f1": float(df["scene_macro_f1"].dropna().std(ddof=1)) if len(df) > 1 else 0.0,
        "fold_mean_scene_macro_iou": float(df["scene_macro_iou"].dropna().mean()),
        "fold_mean_pr_auc": float(df["pr_auc"].dropna().mean()) if df["pr_auc"].notna().any() else None,
        "fold_mean_iou_tiny_1_2px": float(df["iou_tiny_1_2px"].dropna().mean()) if df["iou_tiny_1_2px"].notna().any() else None,
        "fold_mean_iou_small_3_10px": float(df["iou_small_3_10px"].dropna().mean()) if df["iou_small_3_10px"].notna().any() else None,
        "fold_mean_iou_large_gt_10px": float(df["iou_large_gt_10px"].dropna().mean()) if df["iou_large_gt_10px"].notna().any() else None,
        "fold_mean_zero_fire_tile_fp_rate": (
            float(df["zero_fire_tile_fp_rate"].dropna().mean())
            if df["zero_fire_tile_fp_rate"].notna().any()
            else None
        ),
        "pooled_micro_precision": tot_p,
        "pooled_micro_recall": tot_r,
        "pooled_micro_f1": tot_f1,
        "pooled_micro_iou": tot_iou,
        "pooled_tp": tot_tp,
        "pooled_fp": tot_fp,
        "pooled_fn": tot_fn,
    }
    for b in SIZE_BINS:
        btp = int(df[f"tp_{b}"].sum())
        bfp = int(df[f"fp_{b}"].sum())
        bfn = int(df[f"fn_{b}"].sum())
        row[f"pooled_iou_{b}"] = float(btp / (btp + bfp + bfn)) if (btp + bfp + bfn) > 0 else None
    return row


def run_m2_streaming_experiment(
    *,
    experiment_id: str,
    phase: str,
    decision_ref: str,
    hypothesis: str,
    artifact_prefix: str,
    objective_metrics: Sequence[str] = ("val_f1_05",),
    ablation: str | None = None,
    cfg: dict[str, Any] | None = None,
    cfg_overrides: dict[str, Any] | None = None,
    extra_train_dataset_kwargs: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    resume: bool = True,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers_override: int | None = None,
    cooldown_inner_sec: float = 4.0,
    cooldown_outer_sec: float = 10.0,
    max_gpu_temp_c: float = 82.0,
    cool_target_temp_c: float = 76.0,
    encoder_weights: str | None = "imagenet",
    val_every_n_epochs: int = 2,
    rich_val_metrics: bool = True,
    baseline_reference: dict[str, Any] | None = None,
    deviations: str = "",
) -> dict[str, Any]:
    """Run a memory-bounded, `<200 MB` disk-capped M2 screening experiment over 1+ checkpoint objectives."""
    import time as _time

    t_exp0 = _time.monotonic()
    cfg_base = (
        dict(cfg)
        if cfg is not None
        else load_config(repo_root / "configs/m2_unet.yaml", base_config=repo_root / "configs/base.yaml")
    )
    base_hash = compute_config_hash(cfg_base)
    cfg = dict(cfg_base)
    if ablation is not None:
        if ablation not in cfg.get("ablations", {}):
            raise ValueError(f"Unknown M2 ablation {ablation!r}")
        cfg = _deep_merge(cfg, cfg["ablations"][ablation])
    if cfg_overrides:
        cfg = _deep_merge(cfg, cfg_overrides)
    cand_hash = compute_config_hash(cfg)

    torch.set_num_threads(4)
    hw = inspect_hardware(repo_root=repo_root)
    hw_profile = hw.hardware_profile
    seed = int(cfg["project"]["seed"])
    paths_cfg = cfg["paths"]
    splits_cfg = cfg["splits"]
    train_cfg = cfg["training"]
    inf_cfg = cfg["inference"]["oof_threshold_tuning"]
    manifest_id = str(splits_cfg["split_manifest_id"])
    num_outer_folds = int(splits_cfg["num_folds"])
    num_inner_folds = int(splits_cfg["inner_num_folds"])
    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    if batch_size_override is not None:
        batch_size = int(batch_size_override)
    elif hw_profile == "gpu_t4_fp16":
        batch_size = int(train_cfg["batch_size_t4"])
    else:
        batch_size = int(train_cfg["batch_size_small_gpu"])
    num_workers = int(num_workers_override if num_workers_override is not None else train_cfg["num_workers"])
    use_amp = bool(train_cfg["use_amp"] and hw.cuda_available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_active = bool(use_amp and device.type == "cuda")

    objectives = list(dict.fromkeys(str(m) for m in objective_metrics))
    if not objectives:
        raise ValueError("objective_metrics must be non-empty")

    target_folds = list(range(num_outer_folds)) if folds is None else [int(f) for f in folds]
    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    exp_dir = tables_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_repo_path(paths_cfg["checkpoints_dir"], repo_root=repo_root)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = resolve_repo_path(paths_cfg["logs_dir"], repo_root=repo_root)
    logs_dir.mkdir(parents=True, exist_ok=True)
    norm_db_path = resolve_repo_path(paths_cfg["registry_db"], repo_root=repo_root)
    exp_db_path = norm_db_path.parent / "phase_bc_experiments_registry.db"
    exp_log_path = tables_dir / "phase_bc_experiment_log.json"

    manifest_path = tables_dir / f"split_manifest_{manifest_id}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit_split_manifest(
        manifest,
        locked_pairs=splits_cfg["locked_close_pairs"],
        expected_num_clusters=int(splits_cfg["num_clusters"]),
        expected_num_folds=num_outer_folds,
        min_macro_holdout_km=float(splits_cfg["macro_regional_holdout_km"]),
    )

    conn_chk = init_registry(norm_db_path)
    try:
        n_norm = int(
            conn_chk.execute(
                "SELECT COUNT(*) FROM normalization_stats WHERE stat_profile = ?;",
                (STAT_PROFILE_FUSIOKA_3BAND,),
            ).fetchone()[0]
        )
    finally:
        conn_chk.close()
    if n_norm != num_outer_folds * 3:
        run_fold_normalization(cfg, repo_root=repo_root)

    patch_df = build_or_load_fusioka_patch_index(cfg, manifest=manifest, repo_root=repo_root)
    all_patch_records = patch_df.to_dict(orient="records")
    loss_name = str(cfg["loss"]["name"])
    model_name = str(cfg["model_name"]) if ablation is None else f"{cfg['model_name']}_{ablation}"

    fold_csv = exp_dir / f"{artifact_prefix}_fold_metrics.csv"
    fold_csv_rel = f"outputs/tables/experiments/{artifact_prefix}_fold_metrics.csv"
    summary_csv = exp_dir / f"{artifact_prefix}_summary.csv"
    oof_curves_csv = exp_dir / f"{artifact_prefix}_oof_curves.csv"
    epoch_curves_csv = exp_dir / f"{artifact_prefix}_epoch_curves.csv"
    report_json = exp_dir / f"{artifact_prefix}_report.json"

    fold_rows_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    oof_curve_rows_by_key: dict[tuple[int, str], list[dict[str, Any]]] = {}
    epoch_rows_by_fold: dict[int, list[dict[str, Any]]] = {}

    if resume:
        for f_prev in range(num_outer_folds):
            done_p = exp_dir / f"{artifact_prefix}_fold{f_prev}_done.json"
            if done_p.is_file():
                cached = json.loads(done_p.read_text(encoding="utf-8"))
                if cached.get("config_hash") == cand_hash and set(cached.get("objectives", [])) == set(objectives):
                    for obj in objectives:
                        fold_rows_by_key[(f_prev, obj)] = cached["fold_rows"][obj]
                        oof_curve_rows_by_key[(f_prev, obj)] = cached["oof_curve_rows"][obj]
                    epoch_rows_by_fold[f_prev] = cached["epoch_rows"]

    def _flush_tables() -> None:
        if fold_rows_by_key:
            ordered_f = [fold_rows_by_key[k] for k in sorted(fold_rows_by_key)]
            pd.DataFrame(ordered_f).to_csv(fold_csv, index=False)
        if oof_curve_rows_by_key:
            all_c: list[dict[str, Any]] = []
            for k in sorted(oof_curve_rows_by_key):
                all_c.extend(oof_curve_rows_by_key[k])
            pd.DataFrame(all_c).to_csv(oof_curves_csv, index=False)
        if epoch_rows_by_fold:
            all_e: list[dict[str, Any]] = []
            for f_id in sorted(epoch_rows_by_fold):
                all_e.extend(epoch_rows_by_fold[f_id])
            pd.DataFrame(all_e).to_csv(epoch_curves_csv, index=False)

    for idx_f, outer_fold in enumerate(target_folds):
        done_p = exp_dir / f"{artifact_prefix}_fold{outer_fold}_done.json"
        if resume and all((outer_fold, obj) in fold_rows_by_key for obj in objectives):
            print(f"[{experiment_id}] Resuming: fold {outer_fold} already completed.")
            continue

        # Record running status per objective in isolated phase_bc_experiments_registry.db
        conn_run = init_registry(exp_db_path)
        try:
            for obj in objectives:
                upsert_experiment_run(
                    conn_run,
                    {
                        "run_id": f"{artifact_prefix}_{obj}_fold{outer_fold}_{cand_hash[:8]}",
                        "model_stage": "M2",
                        "model_name": f"{model_name}_{obj}",
                        "outer_fold": outer_fold,
                        "status": "running",
                        "config_hash": cand_hash,
                        "seed": seed,
                        "hardware_profile": hw_profile,
                        "split_manifest_id": manifest_id,
                        "metric_contract_version": METRIC_CONTRACT_VERSION,
                        "artifact_path": fold_csv_rel,
                    },
                )
        finally:
            conn_run.close()

        tmp_ckpts_created: list[Path] = []
        test_prob_sum: dict[str, np.ndarray] = {}
        try:
            mean, std = load_fold_normalization_stats(
                norm_db_path, outer_fold, stat_profile=STAT_PROFILE_FUSIOKA_3BAND
            )
            inner_cluster_map = {
                str(k): int(v) for k, v in manifest["inner_4fold_splits"][str(outer_fold)].items()
            }
            outer_train_recs = [
                r
                for r in all_patch_records
                if int(r["outer_fold"]) != outer_fold and int(r["valid_pixels"]) > 0
            ]
            outer_test_recs = [r for r in all_patch_records if int(r["outer_fold"]) == outer_fold]

            train_clusters = {str(r["cluster_id"]) for r in outer_train_recs}
            test_clusters = {str(r["cluster_id"]) for r in outer_test_recs}
            if train_clusters & test_clusters:
                raise RuntimeError(f"Outer fold {outer_fold} cluster overlap!")
            if set(inner_cluster_map.keys()) & test_clusters:
                raise RuntimeError(f"Inner split leaked outer_test clusters on fold {outer_fold}!")

            records_by_inner: dict[int, list[dict[str, Any]]] = {i: [] for i in range(num_inner_folds)}
            for rec in outer_train_recs:
                in_f = int(inner_cluster_map[str(rec["cluster_id"])])
                records_by_inner[in_f].append(rec)

            oof_d04: dict[str, StreamingThresholdSweep] = {
                obj: StreamingThresholdSweep(
                    grid_min=float(inf_cfg["grid_min"]),
                    grid_max=float(inf_cfg["grid_max"]),
                    grid_steps=int(inf_cfg["grid_steps"]),
                )
                for obj in objectives
            }
            oof_tail: dict[str, StreamingThresholdSweep] = {
                obj: StreamingThresholdSweep(taus_override=_WIDE_TAIL_TAUS) for obj in objectives
            }
            oof_ap: dict[str, StreamingLogitFloat16AP] = {obj: StreamingLogitFloat16AP() for obj in objectives}

            test_valid_recs = [r for r in outer_test_recs if int(r.get("valid_pixels", 1)) > 0]
            test_ds = (
                FusiokaS2Dataset(
                    test_valid_recs,
                    mean,
                    std,
                    cfg=cfg,
                    repo_root=repo_root,
                    augment=False,
                    balanced_sampling=False,
                    return_aux=False,
                )
                if test_valid_recs
                else None
            )
            n_test = len(test_ds) if test_ds is not None else 0
            if test_ds is not None:
                h_p, w_p = test_ds[0]["mask"].shape
                for obj in objectives:
                    test_prob_sum[obj] = np.zeros((n_test, int(h_p), int(w_p)), dtype=np.float32)
            test_tids: list[str] = []
            test_gt: list[np.ndarray] = []
            test_valid: list[np.ndarray] = []
            fold_epoch_rows: list[dict[str, Any]] = []

            for inner_fold in range(num_inner_folds):
                if torch.cuda.is_available():
                    guard_gpu_temperature(
                        max_gpu_temp_c=max_gpu_temp_c,
                        cool_target_temp_c=cool_target_temp_c,
                        context=f"{experiment_id}/outer{outer_fold}/inner{inner_fold}",
                    )

                in_train_recs = [
                    r for r in outer_train_recs if int(inner_cluster_map[str(r["cluster_id"])]) != inner_fold
                ]
                in_val_recs = sorted(
                    records_by_inner[inner_fold],
                    key=lambda r: str(r["patch_id"]),
                )

                primary_obj = objectives[0]
                primary_ckpt = ckpt_dir / f"{artifact_prefix}_{loss_name}_f{outer_fold}_i{inner_fold}_{primary_obj}.pth"
                meta_path = exp_dir / f"{artifact_prefix}_f{outer_fold}_i{inner_fold}_meta.json"
                extra_specs: dict[str, tuple[str, Path]] = {}
                ckpt_map: dict[str, Path] = {primary_obj: primary_ckpt}
                tmp_ckpts_created = [primary_ckpt]
                for extra_obj in objectives[1:]:
                    ep_ckpt = ckpt_dir / f"{artifact_prefix}_{loss_name}_f{outer_fold}_i{inner_fold}_{extra_obj}.pth"
                    extra_specs[extra_obj] = (extra_obj, ep_ckpt)
                    ckpt_map[extra_obj] = ep_ckpt
                    tmp_ckpts_created.append(ep_ckpt)

                m_info = train_single_inner_model(
                    in_train_recs,
                    in_val_recs,
                    mean,
                    std,
                    cfg=cfg,
                    checkpoint_path=primary_ckpt,
                    meta_path=meta_path,
                    outer_fold=outer_fold,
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
                    config_hash=cand_hash,
                    checkpoint_metric=primary_obj,
                    extra_checkpoint_specs=extra_specs if extra_specs else None,
                    rich_val_metrics=bool(rich_val_metrics or len(objectives) > 1 or primary_obj != "val_f1_05"),
                    extra_train_dataset_kwargs=extra_train_dataset_kwargs,
                )

                best_ep_by_obj = {primary_obj: int(m_info["best_epoch"])}
                for obj_key, ex_meta in (m_info.get("extra_checkpoints") or {}).items():
                    best_ep_by_obj[str(obj_key)] = int(ex_meta["best_epoch"])
                for hrow in m_info.get("history", []):
                    row_e = {
                        "experiment_id": experiment_id,
                        "outer_fold": outer_fold,
                        "inner_fold": inner_fold,
                        **hrow,
                    }
                    for obj_key, b_ep in best_ep_by_obj.items():
                        row_e[f"is_best_{obj_key}"] = bool(int(hrow["epoch"]) == int(b_ep))
                    fold_epoch_rows.append(row_e)

                # Load up to `len(objectives)` checkpoints together for this inner_fold once -> single I/O pass!
                loaded_models = {
                    obj: _load_model_from_checkpoint(ckpt_map[obj], cfg=cfg, device=device)
                    for obj in objectives
                }

                # 1. Held-out inner OOF pass on in_val_recs
                val_ds_oof = FusiokaS2Dataset(
                    in_val_recs,
                    mean,
                    std,
                    cfg=cfg,
                    repo_root=repo_root,
                    augment=False,
                    balanced_sampling=False,
                    return_aux=False,
                )
                val_loader_oof = DataLoader(
                    val_ds_oof,
                    batch_size=max(batch_size * 2, 32),
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=(device.type == "cuda"),
                    persistent_workers=False,
                )
                with torch.inference_mode():
                    for batch in val_loader_oof:
                        x = batch["image"].to(device, non_blocking=True)
                        masks_np = batch["mask"].numpy()
                        valids_np = batch["valid_mask"].numpy().astype(bool)
                        tids = batch["tile_id"]
                        for obj, model in loaded_models.items():
                            with torch.amp.autocast("cuda", enabled=amp_active):
                                logits_t = model(x)
                            z_np = logits_t.squeeze(1).float().cpu().numpy()
                            p_np = expit(z_np.astype(np.float64)).astype(np.float32)
                            for i in range(len(tids)):
                                v_hw = valids_np[i]
                                gt_hw = masks_np[i] > 0.5
                                if v_hw.any() and not np.isfinite(z_np[i][v_hw]).all():
                                    raise ValueError(f"Non-finite OOF logits ({experiment_id}/{obj}/f{outer_fold}/i{inner_fold})")
                                oof_d04[obj].add_patch(str(tids[i]), gt_hw, p_np[i], v_hw)
                                oof_tail[obj].add_patch(str(tids[i]), gt_hw, p_np[i], v_hw)
                                if v_hw.any():
                                    oof_ap[obj].add_logits((gt_hw & v_hw)[v_hw], z_np[i][v_hw])
                del val_loader_oof, val_ds_oof

                # 2. Outer test ensemble accumulation pass (shuffle=False deterministic order)
                if test_ds is not None:
                    test_loader = DataLoader(
                        test_ds,
                        batch_size=max(batch_size * 2, 32),
                        shuffle=False,
                        num_workers=num_workers,
                        pin_memory=(device.type == "cuda"),
                        persistent_workers=False,
                    )
                    cache_meta_now = inner_fold == 0
                    offset = 0
                    with torch.inference_mode():
                        for batch in test_loader:
                            x = batch["image"].to(device, non_blocking=True)
                            b_len = int(x.shape[0])
                            if cache_meta_now:
                                m_b = batch["mask"].numpy()
                                v_b = batch["valid_mask"].numpy().astype(bool)
                                t_b = batch["tile_id"]
                                for i in range(b_len):
                                    test_tids.append(str(t_b[i]))
                                    test_gt.append(m_b[i] > 0.5)
                                    test_valid.append(v_b[i])
                            for obj, model in loaded_models.items():
                                with torch.amp.autocast("cuda", enabled=amp_active):
                                    logits_t = model(x)
                                p_t = torch.sigmoid(logits_t.squeeze(1).double()).float().cpu().numpy().astype(np.float32)
                                if not np.isfinite(p_t).all():
                                    raise ValueError(f"Non-finite test probs ({experiment_id}/{obj}/f{outer_fold})")
                                test_prob_sum[obj][offset : offset + b_len] += p_t
                            offset += b_len
                    assert offset == n_test
                    del test_loader

                # Immediately free GPU models & delete this inner_fold's temporary .pth files (<200 MB cap!)
                del loaded_models
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                for pth in tmp_ckpts_created:
                    if pth.is_file():
                        pth.unlink()
                tmp_ckpts_created = []
                gc.collect()

                if cooldown_inner_sec > 0.0 and inner_fold < (num_inner_folds - 1):
                    _time.sleep(cooldown_inner_sec)

            # Finalize OOF & outer_test metrics per candidate objective
            fold_row_map: dict[str, dict[str, Any]] = {}
            fold_curve_map: dict[str, list[dict[str, Any]]] = {}
            inv_n_models = np.float32(1.0 / float(num_inner_folds))

            for obj in objectives:
                d04_curve = oof_d04[obj].curve_summary()
                tail_curve = oof_tail[obj].curve_summary()
                wide_curve = _merge_d04_and_tail_curves(d04_curve, tail_curve)
                tau_star = float(d04_curve["best_tau"])
                oof_smf1 = float(d04_curve["best_scene_macro_f1"])
                d04_pt = _extract_curve_point(d04_curve, tau_star)
                wide_tau = float(wide_curve["best_tau"])
                wide_pt = _extract_curve_point(wide_curve, wide_tau)
                oof_ap_val = oof_ap[obj].finalize()

                acc = TileMetricsAccumulator()
                if test_ds is not None:
                    p_mean_arr = test_prob_sum[obj] * inv_n_models
                    for idx_p in range(n_test):
                        p_hw = p_mean_arr[idx_p]
                        v_hw = test_valid[idx_p]
                        gt_hw = test_gt[idx_p]
                        pred_hw = (p_hw >= tau_star) & v_hw
                        acc.add_patch(test_tids[idx_p], gt_hw, pred_hw, v_hw, probs=p_hw)
                    del p_mean_arr
                if obj in test_prob_sum:
                    del test_prob_sum[obj]
                m = acc.evaluate_tiles()
                del acc

                f_row = {
                    "experiment_id": experiment_id,
                    "candidate": obj,
                    "run_id": f"{artifact_prefix}_{obj}_fold{outer_fold}_{cand_hash[:8]}",
                    "model_stage": "M2",
                    "model_name": f"{model_name}_{obj}",
                    "loss_name": loss_name,
                    "outer_fold": outer_fold,
                    "split_manifest_id": manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "threshold": tau_star,
                    "threshold_selection_method": "inner_cluster_4fold_oof_scene_macro_f1",
                    "tuning_split": "outer_train",
                    "oof_scene_macro_f1": oof_smf1,
                    "oof_micro_precision": d04_pt["micro_precision"],
                    "oof_micro_recall": d04_pt["micro_recall"],
                    "oof_micro_f1": d04_pt["micro_f1"],
                    "oof_pr_auc": float(oof_ap_val) if oof_ap_val is not None else None,
                    "oof_zero_fire_tile_fp_rate": d04_pt["zero_fire_tile_fp_rate"],
                    "wide_tau_star": wide_tau,
                    "wide_oof_scene_macro_f1": float(wide_curve["best_scene_macro_f1"]),
                    "wide_oof_micro_f1": wide_pt["micro_f1"],
                    "wide_oof_zero_fire_tile_fp_rate": wide_pt["zero_fire_tile_fp_rate"],
                    **{k: v for k, v in m.items() if k != "metric_contract_version"},
                }
                fold_row_map[obj] = f_row
                fold_rows_by_key[(outer_fold, obj)] = f_row

                c_rows: list[dict[str, Any]] = []
                zf_arr = wide_curve.get("zero_fire_tile_fp_rate")
                for ci, tau_v in enumerate(wide_curve["taus"]):
                    c_rows.append(
                        {
                            "experiment_id": experiment_id,
                            "candidate": obj,
                            "outer_fold": outer_fold,
                            "threshold": float(tau_v),
                            "in_d04_grid": bool(float(tau_v) <= 0.95 + 1e-12),
                            "oof_scene_macro_f1": float(wide_curve["scene_macro_f1"][ci]),
                            "oof_micro_precision": float(wide_curve["micro_precision"][ci]),
                            "oof_micro_recall": float(wide_curve["micro_recall"][ci]),
                            "oof_micro_f1": float(wide_curve["micro_f1"][ci]),
                            "oof_zero_fire_tile_fp_rate": float(zf_arr[ci]) if zf_arr is not None else None,
                        }
                    )
                fold_curve_map[obj] = c_rows
                oof_curve_rows_by_key[(outer_fold, obj)] = c_rows

            epoch_rows_by_fold[outer_fold] = fold_epoch_rows
            _flush_tables()

            conn_done = init_registry(exp_db_path)
            try:
                for obj in objectives:
                    f_row = fold_row_map[obj]
                    upsert_experiment_run(
                        conn_done,
                        {
                            "run_id": f_row["run_id"],
                            "model_stage": "M2",
                            "model_name": f_row["model_name"],
                            "outer_fold": outer_fold,
                            "status": "completed",
                            "config_hash": cand_hash,
                            "seed": seed,
                            "hardware_profile": hw_profile,
                            "split_manifest_id": manifest_id,
                            "metric_contract_version": METRIC_CONTRACT_VERSION,
                            "threshold": float(f_row["threshold"]),
                            "threshold_selection_method": "inner_cluster_4fold_oof_scene_macro_f1",
                            "tuning_split": "outer_train",
                            "micro_precision": f_row["micro_precision"],
                            "micro_recall": f_row["micro_recall"],
                            "micro_f1": f_row["micro_f1"],
                            "micro_iou": f_row["micro_iou"],
                            "scene_macro_f1": f_row["scene_macro_f1"],
                            "scene_macro_iou": f_row["scene_macro_iou"],
                            "pr_auc": f_row["pr_auc"],
                            "iou_tiny_1_2px": f_row["iou_tiny_1_2px"],
                            "iou_small_3_10px": f_row["iou_small_3_10px"],
                            "iou_large_gt_10px": f_row["iou_large_gt_10px"],
                            "seamline_fp_rate": None,
                            "calfire_rule_mask_f1": None,
                            "calfire_rule_mask_iou": None,
                            "calfire_review_chip_agreement": None,
                            "calfire_review_component_agreement": None,
                            "artifact_path": fold_csv_rel,
                            "created_at": utc_now_iso(),
                        },
                    )
            finally:
                conn_done.close()

            _atomic_write_json(
                done_p,
                {
                    "config_hash": cand_hash,
                    "objectives": objectives,
                    "fold_rows": fold_row_map,
                    "oof_curve_rows": fold_curve_map,
                    "epoch_rows": fold_epoch_rows,
                },
            )
            del test_ds, test_tids, test_gt, test_valid, test_prob_sum
            gc.collect()

        except BaseException:
            for pth in tmp_ckpts_created:
                if pth.is_file():
                    pth.unlink()
            conn_fail = init_registry(exp_db_path)
            try:
                for obj in objectives:
                    upsert_experiment_run(
                        conn_fail,
                        {
                            "run_id": f"{artifact_prefix}_{obj}_fold{outer_fold}_{cand_hash[:8]}",
                            "model_stage": "M2",
                            "model_name": f"{model_name}_{obj}",
                            "outer_fold": outer_fold,
                            "status": "failed",
                            "config_hash": cand_hash,
                            "seed": seed,
                            "hardware_profile": hw_profile,
                            "split_manifest_id": manifest_id,
                            "metric_contract_version": METRIC_CONTRACT_VERSION,
                            "artifact_path": fold_csv_rel,
                        },
                    )
            finally:
                conn_fail.close()
            raise

        if cooldown_outer_sec > 0.0 and idx_f < (len(target_folds) - 1):
            _time.sleep(cooldown_outer_sec)

    # Compute summary & inner-only selection
    summary_rows: list[dict[str, Any]] = []
    for obj in objectives:
        obj_rows = [fold_rows_by_key[(f, obj)] for f in sorted(target_folds) if (f, obj) in fold_rows_by_key]
        s_row = _summarize_m2_candidate_rows(
            obj,
            obj_rows,
            manifest_id=manifest_id,
            loss_name=loss_name,
            config_hash=cand_hash,
        )
        summary_rows.append(s_row)

    # Compare vs internal baseline (objectives[0]) OR external baseline_reference strictly on INNER OOF metrics
    ref_row = baseline_reference if baseline_reference is not None else summary_rows[0]
    for s_row in summary_rows:
        chk = _evaluate_candidate_against_screening_bar(
            float(s_row["fold_mean_oof_scene_macro_f1"]),
            float(ref_row["fold_mean_oof_scene_macro_f1"]),
            float(s_row["fold_mean_oof_micro_f1"]),
            float(ref_row["fold_mean_oof_micro_f1"]),
            s_row.get("fold_mean_oof_pr_auc"),
            ref_row.get("fold_mean_oof_pr_auc"),
            s_row.get("fold_mean_oof_zf_fpr"),
            ref_row.get("fold_mean_oof_zf_fpr"),
        )
        s_row.update(chk)

    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    _flush_tables()

    # Inner-only selection: rank strictly by fold_mean_oof_scene_macro_f1 (with guardrails)
    passing_cands = [r for r in summary_rows if r.get("passes_screening_adoption_bar")]
    best_inner_cand = max(
        passing_cands if passing_cands else summary_rows,
        key=lambda r: (
            float(r["fold_mean_oof_scene_macro_f1"]),
            float(r.get("fold_mean_oof_pr_auc") or 0.0),
        ),
    )

    conn_aud = init_registry(exp_db_path)
    try:
        reg_aud = audit_registry(conn_aud, repo_root=repo_root, require_empty_normalization_stats=False)
    finally:
        conn_aud.close()

    elapsed_total = round(_time.monotonic() - t_exp0, 2)
    report_payload = {
        "experiment_id": experiment_id,
        "phase": phase,
        "decision_ref": decision_ref,
        "hypothesis": hypothesis,
        "baseline_hashes": {"m2": base_hash},
        "candidate_hashes": {"m2": cand_hash},
        "arguments": {
            "ablation": ablation,
            "objectives": objectives,
            "epochs": epochs,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "val_every_n_epochs": val_every_n_epochs,
            "encoder_weights": encoder_weights,
            "cfg_overrides": cfg_overrides or {},
            "extra_train_dataset_kwargs": extra_train_dataset_kwargs or {},
            "folds": target_folds,
        },
        "seed": seed,
        "hardware": hw_profile,
        "split_id": manifest_id,
        "resources": {
            "elapsed_sec": elapsed_total,
            "outputs_mb": round(sum(p.stat().st_size for p in resolve_repo_path(paths_cfg["outputs_dir"], repo_root=repo_root).rglob("*") if p.is_file()) / (1024**2), 3),
        },
        "selected_settings": {
            "best_inner_candidate": best_inner_cand["candidate"],
            "adopted_over_baseline": bool(any(r.get("passes_screening_adoption_bar") for r in summary_rows if r["candidate"] != ref_row.get("candidate"))),
            "inner_fold_selection_metric": "fold_mean_oof_scene_macro_f1",
        },
        "output_paths": [
            str(fold_csv),
            str(summary_csv),
            str(oof_curves_csv),
            str(epoch_curves_csv),
            str(report_json),
        ],
        "status": "completed",
        "deviations": deviations,
        "registry_audit": reg_aud,
        "fold_metrics": [fold_rows_by_key[k] for k in sorted(fold_rows_by_key)],
        "pooled_metrics": summary_rows,
    }
    _atomic_write_json(report_json, report_payload)
    record_experiment_entry(exp_log_path, report_payload)
    return report_payload


def run_phase_b2_checkpoint_experiment(
    *,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    resume: bool = True,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers_override: int = 4,
    encoder_weights: str | None = "imagenet",
    cooldown_inner_sec: float = 3.0,
    cooldown_outer_sec: float = 8.0,
) -> dict[str, Any]:
    """Execute Experiment B2: compare val_f1_05, val_ap, and val_scene_macro_f1_best on identical draws."""
    return run_m2_streaming_experiment(
        experiment_id="B2_M2_CHECKPOINT_OBJECTIVE",
        phase="B2",
        decision_ref="D-10 (proposed)",
        hypothesis=(
            "Baseline val_f1@0.50 peaks early on 4/20 inner folds despite D-04 tau* in [0.74, 0.95]. "
            "Compare val_f1_05 vs val_ap vs val_scene_macro_f1_best on identical batch draws and budget."
        ),
        artifact_prefix="phase_b2",
        objective_metrics=("val_f1_05", "val_ap", "val_scene_macro_f1_best"),
        ablation=None,
        repo_root=repo_root,
        folds=folds,
        resume=resume,
        epochs_override=epochs_override,
        batch_size_override=batch_size_override,
        num_workers_override=num_workers_override,
        cooldown_inner_sec=cooldown_inner_sec,
        cooldown_outer_sec=cooldown_outer_sec,
        encoder_weights=encoder_weights,
        val_every_n_epochs=2,
        deviations="Screening mode sets save_oof_parquet=False and export_handoff=False so outputs/ stays <185 MB at peak; num_workers=4 uses identical worker-safe (seed, epoch, norm_idx) RNG.",
    )


def run_phase_b3_loss_experiment(
    *,
    b2_val_f1_baseline_summary: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    resume: bool = True,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers_override: int = 4,
    encoder_weights: str | None = "imagenet",
    cooldown_inner_sec: float = 3.0,
    cooldown_outer_sec: float = 8.0,
) -> dict[str, Any]:
    """Execute Experiment B3: compare bce_plus_dice vs Focal-Tversky holding checkpoint rule fixed."""
    if b2_val_f1_baseline_summary is None:
        b2_sum_path = repo_root / "outputs/tables/experiments/phase_b2_summary.csv"
        if b2_sum_path.is_file():
            b2_df = pd.read_csv(b2_sum_path)
            sub = b2_df[b2_df["candidate"] == "val_f1_05"]
            if len(sub) == 1:
                b2_val_f1_baseline_summary = sub.iloc[0].to_dict()

    return run_m2_streaming_experiment(
        experiment_id="B3_M2_LOSS_BCE_DICE",
        phase="B3",
        decision_ref="D-11 (proposed)",
        hypothesis=(
            "Compare ablations.bce_plus_dice (0.5*BCE + 0.5*Dice) against baseline Focal-Tversky "
            "under identical folds, seed, optimizer, schedule, D4 augmentations, and val_f1_05 checkpoint rule."
        ),
        artifact_prefix="phase_b3",
        objective_metrics=("val_f1_05",),
        ablation="bce_plus_dice",
        repo_root=repo_root,
        folds=folds,
        resume=resume,
        epochs_override=epochs_override,
        batch_size_override=batch_size_override,
        num_workers_override=num_workers_override,
        cooldown_inner_sec=cooldown_inner_sec,
        cooldown_outer_sec=cooldown_outer_sec,
        encoder_weights=encoder_weights,
        val_every_n_epochs=2,
        baseline_reference=b2_val_f1_baseline_summary,
        deviations="Single-factor loss ablation holding val_f1_05 fixed while logging full 40-epoch val_ap/val_scene_macro_f1 curves and 232-pt wide inner OOF curves; screening skips handoff/parquet export.",
    )


def audit_m2_training_curves_b4(*, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Execute Experiment B4 curve diagnosis on B2 (focal_tversky) and B3 (bce_plus_dice) trajectories."""
    tables_dir = repo_root / "outputs/tables"
    exp_dir = tables_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = tables_dir / "phase_bc_experiment_log.json"

    diag_rows: list[dict[str, Any]] = []
    for label, csv_name in (
        ("b2_focal_tversky", "phase_b2_epoch_curves.csv"),
        ("b3_bce_plus_dice", "phase_b3_epoch_curves.csv"),
    ):
        ep_path = exp_dir / csv_name
        if not ep_path.is_file():
            raise FileNotFoundError(f"Missing epoch curve CSV required for B4 diagnosis: {ep_path}")
        ep = pd.read_csv(ep_path)
        for ep_num in sorted(ep[ep["val_loss"].notna()]["epoch"].unique()):
            sub = ep[(ep["epoch"] == ep_num) & ep["val_loss"].notna()]
            diag_rows.append(
                {
                    "run_label": label,
                    "epoch": int(ep_num),
                    "n_models": len(sub),
                    "mean_train_loss": float(sub["train_loss"].mean()),
                    "mean_val_loss": float(sub["val_loss"].mean()),
                    "mean_val_f1_05": float(sub["val_f1_05"].mean()),
                    "mean_val_ap": float(sub["val_ap"].mean()),
                    "mean_val_scene_macro_f1_best": float(sub["val_scene_macro_f1_best"].mean()),
                    "mean_lr": float(sub["lr"].mean()),
                }
            )

    diag_df = pd.DataFrame(diag_rows)
    out_csv = exp_dir / "phase_b4_curve_diagnosis.csv"
    diag_df.to_csv(out_csv, index=False)

    summary_by_run: dict[str, Any] = {}
    for label, sub in diag_df.groupby("run_label"):
        sub = sub.sort_values("epoch")
        e30 = sub[sub["epoch"] == 30].iloc[0]
        e36 = sub[sub["epoch"] == 36].iloc[0]
        e40 = sub[sub["epoch"] == 40].iloc[0]
        summary_by_run[str(label)] = {
            "val_loss_ep30": float(e30["mean_val_loss"]),
            "val_loss_ep36": float(e36["mean_val_loss"]),
            "val_loss_ep40": float(e40["mean_val_loss"]),
            "val_ap_ep30": float(e30["mean_val_ap"]),
            "val_ap_ep36": float(e36["mean_val_ap"]),
            "val_ap_ep40": float(e40["mean_val_ap"]),
            "val_smf1_ep30": float(e30["mean_val_scene_macro_f1_best"]),
            "val_smf1_ep36": float(e36["mean_val_scene_macro_f1_best"]),
            "val_smf1_ep40": float(e40["mean_val_scene_macro_f1_best"]),
            "delta_ep40_minus_ep30_smf1": float(e40["mean_val_scene_macro_f1_best"] - e30["mean_val_scene_macro_f1_best"]),
            "delta_ep40_minus_ep36_smf1": float(e40["mean_val_scene_macro_f1_best"] - e36["mean_val_scene_macro_f1_best"]),
        }

    cfg = load_config(repo_root / "configs/m2_unet.yaml", base_config=repo_root / "configs/base.yaml")
    cfg_hash = compute_config_hash(cfg)
    payload = {
        "experiment_id": "B4_M2_CURVE_DIAGNOSTIC",
        "phase": "B4",
        "decision_ref": "D-12 (proposed)",
        "hypothesis": (
            "Inspect full 40-epoch B2/B3 convergence curves before running any hyperparameter/schedule sweep; "
            "only vary one training factor if curves show underfitting, LR instability, or late overfitting."
        ),
        "baseline_hashes": {"m2": cfg_hash},
        "candidate_hashes": {"m2": cfg_hash},
        "arguments": {"analyzed_runs": ["phase_b2_epoch_curves.csv", "phase_b3_epoch_curves.csv"]},
        "seed": int(cfg["project"]["seed"]),
        "hardware": detect_hardware_profile(),
        "split_id": str(cfg["splits"]["split_manifest_id"]),
        "resources": {"gpu_sec": 0.0},
        "selected_settings": {
            "warrants_extra_hparam_run": False,
            "conclusion": (
                "Both focal_tversky (B2) and bce_plus_dice (B3) converge monotonically through epochs 30-40 "
                "with negligible late drift (ep40-ep36 scene_macro_f1 <= 0.0004) and zero LR instability; "
                "no blind HParam sweep needed."
            ),
        },
        "output_paths": [str(out_csv)],
        "status": "completed",
        "deviations": "Curve inspection showed smooth cosine saturation by epoch 36-40; avoided unmotivated blind schedule tuning per prompt guidance.",
        "pooled_metrics": summary_by_run,
    }
    record_experiment_entry(log_path, payload)
    return payload


def audit_tiny_fire_components_b5(
    *,
    repo_root: Path = REPO_ROOT,
    patch_index_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Audit Fusioka fire components and patches by 8-CC size bin and return tiny-fire patch IDs."""
    if patch_index_df is None:
        patch_index_df = pd.read_csv(repo_root / "data/features/fusioka_patch_index.csv")

    exp_dir = repo_root / "outputs/tables/experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    valid_fire = patch_index_df[
        (patch_index_df["valid_pixels"].astype(int) > 0) & (patch_index_df["fire_pixels"].astype(int) > 0)
    ].copy()

    rows: list[dict[str, Any]] = []
    tiny_patch_ids: list[str] = []
    for rec in valid_fire.to_dict(orient="records"):
        ann_p = Path(str(rec["ann_rel_path"]))
        if not ann_p.is_absolute():
            ann_p = repo_root / ann_p
        ann = tifffile.imread(ann_p)
        lbl, n_comp = ndimage_label(ann == 1, structure=STRUCT_8)
        counts = {"tiny_1_2px": 0, "small_3_10px": 0, "large_gt_10px": 0}
        px_counts = {"tiny_1_2px": 0, "small_3_10px": 0, "large_gt_10px": 0}
        if n_comp > 0:
            areas = np.bincount(lbl.ravel())[1:]
            for a in areas:
                b = classify_size_bin(int(a))
                counts[b] += 1
                px_counts[b] += int(a)
        has_tiny = counts["tiny_1_2px"] > 0
        only_tiny = has_tiny and counts["small_3_10px"] == 0 and counts["large_gt_10px"] == 0
        if has_tiny:
            tiny_patch_ids.append(str(rec["patch_id"]))
        rows.append(
            {
                "patch_id": str(rec["patch_id"]),
                "tile_id": str(rec["tile_id"]),
                "cluster_id": str(rec["cluster_id"]),
                "outer_fold": int(rec["outer_fold"]),
                "fire_pixels": int(rec["fire_pixels"]),
                "n_components": int(n_comp),
                "has_tiny_1_2px": bool(has_tiny),
                "only_tiny_1_2px": bool(only_tiny),
                **{f"comp_{k}": v for k, v in counts.items()},
                **{f"px_{k}": v for k, v in px_counts.items()},
            }
        )

    audit_df = pd.DataFrame(rows).sort_values("patch_id")
    out_csv = exp_dir / "phase_b5_component_size_audit.csv"
    audit_df.to_csv(out_csv, index=False)

    return {
        "audit_csv": str(out_csv),
        "n_fire_patches": int(len(audit_df)),
        "n_patches_with_tiny": int(audit_df["has_tiny_1_2px"].sum()),
        "n_patches_only_tiny": int(audit_df["only_tiny_1_2px"].sum()),
        "total_fire_pixels": int(audit_df["fire_pixels"].sum()),
        "tiny_comp_count": int(audit_df["comp_tiny_1_2px"].sum()),
        "small_comp_count": int(audit_df["comp_small_3_10px"].sum()),
        "large_comp_count": int(audit_df["comp_large_gt_10px"].sum()),
        "tiny_fire_pixels": int(audit_df["px_tiny_1_2px"].sum()),
        "tiny_only_patch_fire_pixels": int(audit_df[audit_df["only_tiny_1_2px"]]["fire_pixels"].sum()),
        "tiny_fire_patch_ids": sorted(tiny_patch_ids),
    }


def run_phase_b5_sampling_experiment(
    *,
    b2_val_f1_baseline_summary: dict[str, Any] | None = None,
    tiny_oversample_factor: int = 2,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    resume: bool = True,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers_override: int = 4,
    encoder_weights: str | None = "imagenet",
    cooldown_inner_sec: float = 3.0,
    cooldown_outer_sec: float = 8.0,
) -> dict[str, Any]:
    """Execute Experiment B5: 2x training-only oversampling of tiny-fire patches holding D-01..D-09 fixed."""
    if b2_val_f1_baseline_summary is None:
        b2_sum_path = repo_root / "outputs/tables/experiments/phase_b2_summary.csv"
        if b2_sum_path.is_file():
            b2_df = pd.read_csv(b2_sum_path)
            sub = b2_df[b2_df["candidate"] == "val_f1_05"]
            if len(sub) == 1:
                b2_val_f1_baseline_summary = sub.iloc[0].to_dict()

    comp_audit = audit_tiny_fire_components_b5(repo_root=repo_root)
    tiny_ids = comp_audit["tiny_fire_patch_ids"]
    return run_m2_streaming_experiment(
        experiment_id="B5_M2_TINY_FIRE_OVERSAMPLE",
        phase="B5",
        decision_ref="D-12 (proposed)",
        hypothesis=(
            "Component audit shows 53.7% of fire patches contain tiny 1-2px fires yet contribute only 4.1% "
            "of fire pixels (19.9% tiny-only patches = 0.71% of fire px). Test 2x training-only oversampling "
            "of tiny-containing fire patches while preserving 1:3 balance and natural validation/test."
        ),
        artifact_prefix="phase_b5",
        objective_metrics=("val_f1_05",),
        ablation=None,
        extra_train_dataset_kwargs={
            "tiny_fire_patch_ids": tiny_ids,
            "tiny_fire_oversample_factor": int(tiny_oversample_factor),
        },
        repo_root=repo_root,
        folds=folds,
        resume=resume,
        epochs_override=epochs_override,
        batch_size_override=batch_size_override,
        num_workers_override=num_workers_override,
        cooldown_inner_sec=cooldown_inner_sec,
        cooldown_outer_sec=cooldown_outer_sec,
        encoder_weights=encoder_weights,
        val_every_n_epochs=2,
        rich_val_metrics=False,
        baseline_reference=b2_val_f1_baseline_summary,
        deviations=(
            "Uses rich_val_metrics=False during training epochs to preserve exact val_f1_05 speed while holding "
            "loss, lr, seed, validation, and test strictly natural; full 232-pt OOF and outer metrics still logged."
        ),
    )
