"""Clean nested Stage-1 (M2) + Stage-2 (M4) rebuild and full-population streaming Phase 5 runner.

Guarantees strict anti-leakage for every calibration group ``k in {0, 1, 2, 3}`` inside each
outer fold ``f in {0, 1, 2, 3, 4}`` without modifying or overwriting preserved Phase 2-4
baseline artifacts:

1. Per-cluster reflectance normalization is aggregated once so each model ``M2_{f, -S}`` uses
   ``(mean, std)`` computed strictly outside ``outer_test`` and excluded inner group(s) ``S``.
2. All Stage-1 ``ResNet18-UNet`` models train for fixed ``epochs`` (40 in production) with
   discrete D4 dihedral symmetries only and **zero validation selection** on any excluded fold.
3. For each calibration group ``k``, pairwise models ``M2_{f, -{k, j}}`` generate OOF Stage-1
   ``dl_spatial`` features strictly inside ``D_{-k}`` (neither ``j`` nor ``k`` seen by Stage 1),
   ``D-03`` sampling quotas and Horvitz-Thompson weights are computed strictly inside ``D_{-k}``,
   and Stage-2 ``M4_{-k}`` tree counts are tuned strictly inside ``D_{-k}`` (3-fold inner CV)
   before predicting full-population calibration scores on ``inner_fold == k`` via the blind
   3-model ensemble ``{M2_{f, -{k, j}} : j != k}``.
4. Full-population ``outer_train`` nonconformity scores (~597M pixels/fold) stream through
   :class:`~src.uq_xai.conformal.StreamingRadixQuantileCalibrator` in bounded RAM (< 64 MB),
   and temporary per-fold ``.pth`` and score scratch files are cleaned immediately after fold
   verification so disk stays well within storage budgets.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image
import tifffile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import xgboost as xgb

from src.data.datasets import FusiokaS2Dataset
from src.data.normalization import _ChanBandAccumulator, build_or_load_fusioka_patch_index
from src.data.radiometry import (
    extract_core_bands,
    process_calfire_l2a,
    process_fusioka_l1c,
    validate_label_values,
)
from src.data.splits import audit_split_manifest
from src.eval.metrics import METRIC_CONTRACT_VERSION, TileMetricsAccumulator, compute_binary_metrics_from_counts
from src.eval.phase4_external import (
    CALFIRE_STRETCH_MAX,
    _build_m1_m4_feature_matrix,
    _discover_calfire_test_samples,
    _discover_seamlines_samples,
    _new_review_acc,
    _new_seamlines_acc,
    _review_metrics_from_counts,
    _update_review_acc,
    _update_seamlines_acc,
    compute_exact_pr_auc_from_files,
)
from src.features.build_parquet import METADATA_COLS_M4, _write_parquet_atomic, validate_feature_parquet
from src.data.registry import utc_now_iso
from src.features.swir_physics import (
    compute_batch_physics_and_texture_maps,
    resolve_feature_schema,
)
from src.models.m2_unet import (
    _load_model_from_checkpoint,
    _set_deterministic_seeds,
    build_m2_loss,
    build_m2_model,
    compute_dl_spatial_from_ensemble_probs,
    compute_dl_spatial_from_logits,
    guard_gpu_temperature,
    plan_d03_patch_samples,
)
from src.models.tabular_gbdt import (
    _make_lgbm_classifier,
    _make_xgb_classifier,
    _predict_probs,
    early_stop_after_warmup,
    raw_early_stop_iter,
    select_threshold_oof_weighted,
)
from src.uq_xai.conformal import (
    CALIBRATION_MODES,
    CLEAN_REBUILD_SUBDIR,
    CLEAN_RUN_TAG,
    COVERAGE_CLAIM,
    M4_MODEL_SPECS,
    CalFireAnalystReviewTriageAccumulator,
    StreamingRadixQuantileCalibrator,
    TriageEvaluationAccumulator,
    _build_conformal_audit_rows,
    _sha256_file_conformal,
    assert_calibration_isolation,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config, resolve_repo_path
from src.data.registry import connect_registry, utc_now_iso


def _log(message: str, log_path: Path | None = None) -> None:
    ts = utc_now_iso()
    line = f"[{ts}] {message}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _stats_dict_to_arrays(stats: dict[str, dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    bands = ("B12", "B11", "B8A")
    mean = np.array([float(stats[b]["mean"]) for b in bands], dtype=np.float32)
    std = np.array([float(stats[b]["std"]) for b in bands], dtype=np.float32)
    return mean, std


def _predict_gbdt_compat(model: Any, gbdt_lib: str, X: np.ndarray) -> np.ndarray:
    """Predict probabilities across both fitted sklearn wrappers and reloaded Boosters."""
    if gbdt_lib == "lightgbm" and isinstance(model, lgb.Booster):
        return np.asarray(model.predict(X), dtype=np.float64)
    return np.asarray(_predict_probs(model, gbdt_lib, X), dtype=np.float64)


def compute_nested_normalization_stats(
    *,
    patch_records: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
    cfg_m2: dict[str, Any],
    repo_root: Path,
    out_json_path: Path,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Accumulate per-cluster float64 `(B12, B11, B8A)` stats once and derive leak-free subset norms."""
    inner_4fold_splits = manifest["inner_4fold_splits"]
    avail_folds = [int(f) for f in sorted(inner_4fold_splits.keys(), key=int)]
    if out_json_path.is_file():
        existing = json.loads(out_json_path.read_text(encoding="utf-8"))
        if (
            str(existing.get("split_manifest_id", "")) == str(cfg_m2["splits"]["split_manifest_id"])
            and bool(existing.get("strict_exclusion_verified", False))
            and all(str(f) in existing.get("folds", {}) for f in avail_folds)
        ):
            _log(f"Loaded verified nested normalization provenance from {out_json_path}", log_path)
            return existing

    _log("Computing per-cluster float64 reflectance accumulators across Fusioka S2...", log_path)
    bands_cfg = cfg_m2["bands"]
    core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])
    min_std_floor = float(cfg_m2["runtime"].get("min_std_floor", 1e-6))

    tile_to_cluster = {str(k): str(v) for k, v in manifest["tile_to_cluster"].items()}
    cluster_to_fold = {str(k): int(v) for k, v in manifest["cluster_to_fold"].items()}
    cluster_accs: dict[str, _ChanBandAccumulator] = {cid: _ChanBandAccumulator() for cid in cluster_to_fold}
    cluster_valid_px: dict[str, int] = {cid: 0 for cid in cluster_to_fold}

    for rec in sorted(patch_records, key=lambda r: str(r["patch_id"])):
        if int(rec["valid_pixels"]) <= 0:
            continue
        cid = str(rec["cluster_id"])
        tid = str(rec["tile_id"])
        if tile_to_cluster[tid] != cid:
            raise RuntimeError(f"Tile/cluster mismatch for {rec['patch_id']}: {tid} -> {cid}")
        img_path = Path(rec.get("img_path") or (repo_root / rec["img_rel_path"]))
        arr = tifffile.imread(img_path)
        core_dn = extract_core_bands(arr, core_indices) if arr.shape[-1] != 3 else arr
        rad = process_fusioka_l1c(
            core_dn,
            scale=scale,
            reflectance_floor=r_floor,
            nodata_dn=nodata_dn,
            saturation_dn=sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            raise RuntimeError(f"Non-finite reflectance in {img_path}")
        if rad.valid_mask.any():
            cluster_accs[cid].update_pixels(rad.reflectance[rad.valid_mask])
            cluster_valid_px[cid] += int(np.count_nonzero(rad.valid_mask))

    inner_4fold_splits = manifest["inner_4fold_splits"]
    folds_payload: dict[str, Any] = {}
    for f in sorted((int(k) for k in inner_4fold_splits.keys())):
        inner_map = {str(k): int(v) for k, v in inner_4fold_splits[str(f)].items()}
        clusters_by_inner: dict[int, list[str]] = {k: [] for k in range(4)}
        for cid, k in inner_map.items():
            if cluster_to_fold[cid] == f:
                raise RuntimeError(f"Outer-test cluster {cid} appeared in inner_4fold_splits[{f}]")
            clusters_by_inner[k].append(cid)

        def _combine(excluded_inner: set[int]) -> dict[str, Any]:
            acc = _ChanBandAccumulator()
            incl_cids: list[str] = []
            excl_cids: list[str] = []
            exp_px = 0
            for inner_k in range(4):
                cids = sorted(clusters_by_inner[inner_k])
                if inner_k in excluded_inner:
                    excl_cids.extend(cids)
                    continue
                for cid in cids:
                    incl_cids.append(cid)
                    acc.merge_accumulator(cluster_accs[cid])
                    exp_px += int(cluster_valid_px[cid])
            if acc.n != exp_px or exp_px <= 0:
                raise RuntimeError(
                    f"Normalization valid-pixel count mismatch on fold {f} excl {excluded_inner}: {acc.n} vs {exp_px}"
                )
            stats = acc.finalize(min_std_floor=min_std_floor)
            return {
                "excluded_inner_folds": sorted(excluded_inner),
                "included_clusters": sorted(incl_cids),
                "excluded_clusters": sorted(excl_cids),
                "valid_pixel_count": int(acc.n),
                "stats": stats,
            }

        single_norms = {str(k): _combine({k}) for k in range(4)}
        pair_norms = {
            f"{a}_{b}": _combine({a, b})
            for a in range(4)
            for b in range(a + 1, 4)
        }
        full_outer = _combine(set())
        folds_payload[str(f)] = {
            "full_outer_train": full_outer,
            "leave_one_inner": single_norms,
            "leave_two_inner": pair_norms,
        }

    payload = {
        "generated_at": utc_now_iso(),
        "split_manifest_id": str(cfg_m2["splits"]["split_manifest_id"]),
        "strict_exclusion_verified": True,
        "folds": folds_payload,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_json_path.with_name(f".{out_json_path.name}.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_p, out_json_path)
    _log(f"Saved strict nested normalization provenance -> {out_json_path}", log_path)
    return payload


def train_fixed_epoch_m2_model(
    *,
    train_records: Sequence[dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    cfg_m2: dict[str, Any],
    checkpoint_path: Path,
    outer_fold: int,
    excluded_inner_folds: Sequence[int],
    model_seed: int,
    epochs: int,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    encoder_weights: str | None,
    repo_root: Path,
    max_gpu_temp_c: float = 82.0,
    cool_target_temp_c: float = 76.0,
    tag: str = "",
) -> dict[str, Any]:
    """Train one M2 `ResNet18-UNet` for fixed `epochs` with zero validation selection on excluded folds."""
    train_cfg = cfg_m2["training"]
    aug_cfg = cfg_m2["augmentations"]
    arch_cfg = cfg_m2["architecture"]

    # Hard check: no training record may come from outer_test or excluded inner folds.
    excl_set = {int(x) for x in excluded_inner_folds}
    for rec in train_records:
        if int(rec["outer_fold"]) == int(outer_fold):
            raise RuntimeError(f"Outer-test leak in train_fixed_epoch_m2_model: {rec['patch_id']}")
        if int(rec["inner_fold"]) in excl_set:
            raise RuntimeError(
                f"Excluded inner-fold {rec['inner_fold']} leaked into {tag} training set!"
            )

    if checkpoint_path.is_file():
        try:
            existing_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if (
                int(existing_ckpt.get("outer_fold", -1)) == int(outer_fold)
                and list(existing_ckpt.get("excluded_inner_folds", [])) == sorted(excl_set)
                and int(existing_ckpt.get("epoch", -1)) == int(epochs)
                and bool(existing_ckpt.get("fixed_epoch_no_val_leakage", False)) is True
                and int(existing_ckpt.get("seed", -1)) == int(model_seed)
                and isinstance(existing_ckpt.get("state_dict"), dict)
            ):
                return {
                    "tag": tag,
                    "checkpoint_path": str(checkpoint_path),
                    "epochs": int(epochs),
                    "last_train_loss": None,
                    "elapsed_sec": 0.0,
                    "fixed_epoch_no_val_leakage": True,
                    "resumed": True,
                }
        except Exception:
            pass

    _set_deterministic_seeds(int(model_seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_active = bool(use_amp and device.type == "cuda")

    train_ds = FusiokaS2Dataset(
        train_records,
        mean,
        std,
        cfg=cfg_m2,
        repo_root=repo_root,
        augment=True,
        random_horizontal_flip=bool(aug_cfg.get("random_horizontal_flip", True)),
        random_vertical_flip=bool(aug_cfg.get("random_vertical_flip", True)),
        random_rot90=bool(aug_cfg.get("random_rot90", True)),
        balanced_sampling=(str(train_cfg.get("patch_sampling", "")) == "balanced_1pos_to_3bg_clutter"),
        neg_ratio=3,
        hard_clutter_fraction=0.50,
        seed=int(model_seed),
        return_aux=False,
    )

    model = build_m2_model(
        encoder_name=str(arch_cfg["encoder_name"]),
        encoder_weights=encoder_weights,
        in_channels=int(arch_cfg["in_channels"]),
        classes=int(arch_cfg["classes"]),
    ).to(device)
    criterion = build_m2_loss(cfg_m2)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(int(epochs), 1),
        eta_min=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active)

    t0 = time.monotonic()
    last_loss = 0.0
    for ep in range(int(epochs)):
        if ep > 0 and ep % 10 == 0 and device.type == "cuda":
            guard_gpu_temperature(
                max_gpu_temp_c=max_gpu_temp_c,
                cool_target_temp_c=cool_target_temp_c,
                context=f"outer{outer_fold}/{tag}/ep{ep}",
            )
        train_ds.set_epoch(ep)
        loader = DataLoader(
            train_ds,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=int(num_workers),
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
            drop_last=False,
        )
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            v = batch["valid_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_active):
                logits = model(x)
            loss = criterion(logits, y, v)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.item())
            n_steps += 1
        del loader
        scheduler.step()
        last_loss = ep_loss / max(n_steps, 1)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")
    state_fp16 = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "state_dict": state_fp16,
            "outer_fold": int(outer_fold),
            "excluded_inner_folds": sorted(excl_set),
            "epoch": int(epochs),
            "fixed_epoch_no_val_leakage": True,
            "seed": int(model_seed),
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, checkpoint_path)
    elapsed = round(time.monotonic() - t0, 2)

    del model, criterion, optimizer, scheduler, scaler, train_ds, state_fp16
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "tag": tag,
        "checkpoint_path": str(checkpoint_path),
        "epochs": int(epochs),
        "last_train_loss": round(last_loss, 6),
        "elapsed_sec": elapsed,
        "fixed_epoch_no_val_leakage": True,
    }


def _predict_m2_dl_spatial_for_batch(
    *,
    batch_rads: Sequence[Any],
    models_with_norms: Sequence[tuple[nn.Module, np.ndarray, np.ndarray]],
    device: torch.device,
    use_amp: bool,
) -> list[dict[str, np.ndarray]]:
    """Run 1 or N normalized M2 models on raw un-normalized RadiometricSamples."""
    if not batch_rads or not models_with_norms:
        return []
    amp_active = bool(use_amp and device.type == "cuda")

    r_np = np.stack([rad.reflectance for rad in batch_rads], axis=0)
    v_np = np.stack([rad.valid_mask for rad in batch_rads], axis=0)
    r_gpu = torch.from_numpy(r_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32, non_blocking=True)
    v_gpu = torch.from_numpy(v_np).unsqueeze(1).to(device=device, dtype=torch.bool, non_blocking=True)

    with torch.inference_mode():
        if len(models_with_norms) == 1:
            m, mean_np, std_np = models_with_norms[0]
            m_t = torch.as_tensor(mean_np, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            s_t = torch.as_tensor(std_np, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            x_t = torch.where(v_gpu, (r_gpu - m_t) / s_t, torch.zeros_like(r_gpu))
            with torch.amp.autocast("cuda", enabled=amp_active):
                logits_t = m(x_t)
            logits_np = logits_t.squeeze(1).float().cpu().numpy()
            out = [compute_dl_spatial_from_logits(logits_np[i], batch_rads[i].valid_mask) for i in range(len(batch_rads))]
        else:
            p_sum: torch.Tensor | None = None
            for m, mean_np, std_np in models_with_norms:
                m_t = torch.as_tensor(mean_np, dtype=torch.float32, device=device).view(1, 3, 1, 1)
                s_t = torch.as_tensor(std_np, dtype=torch.float32, device=device).view(1, 3, 1, 1)
                x_t = torch.where(v_gpu, (r_gpu - m_t) / s_t, torch.zeros_like(r_gpu))
                with torch.amp.autocast("cuda", enabled=amp_active):
                    logits_t = m(x_t)
                p_cur = torch.sigmoid(logits_t.squeeze(1).double())
                p_sum = p_cur if p_sum is None else (p_sum + p_cur)
            assert p_sum is not None
            p_mean = (p_sum / float(len(models_with_norms))).float().cpu().numpy().astype(np.float32)
            out = [
                compute_dl_spatial_from_ensemble_probs(p_mean[i], batch_rads[i].valid_mask)
                for i in range(len(batch_rads))
            ]

    del r_gpu, v_gpu
    return out


def _read_fusioka_batch_rads(
    batch_recs: Sequence[dict[str, Any]],
    *,
    cfg_m2: dict[str, Any],
    repo_root: Path,
    read_masks: bool = True,
) -> tuple[list[Any], list[np.ndarray], list[np.ndarray]]:
    bands_cfg = cfg_m2["bands"]
    core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])
    eps = float(bands_cfg["eps"])

    rads: list[Any] = []
    masks: list[np.ndarray] = []
    clutters: list[np.ndarray] = []
    for rec in batch_recs:
        img_p = Path(rec.get("img_path") or (repo_root / rec["img_rel_path"]))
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
            raise RuntimeError(f"Non-finite reflectance in {img_p}")
        rads.append(rad)
        if read_masks:
            ann_p = Path(rec.get("ann_path") or (repo_root / rec["ann_rel_path"]))
            ann_arr = tifffile.imread(ann_p)
            validate_label_values(ann_arr, {0, 1}, expected_dtype=np.uint8, context=ann_p.name)
            gt_bool = ann_arr > 0
            r12 = rad.reflectance[:, :, 0]
            r8a = rad.reflectance[:, :, 2]
            clut = (
                rad.valid_mask
                & (~gt_bool)
                & (r12 >= np.float32(0.25))
                & ((r12 / (r8a + np.float32(eps))) < np.float32(2.0))
            )
            masks.append(gt_bool)
            clutters.append(clut)
    return rads, masks, clutters


def _extract_m4_sampled_dataset(
    *,
    records: Sequence[dict[str, Any]],
    outer_fold: int,
    d03_seed: int,
    background_ratio_per_pos: int,
    hard_clutter_fraction: float,
    model_by_inner_fold: dict[int, tuple[Path, np.ndarray, np.ndarray]],
    model_id_by_inner_fold: dict[int, str],
    cfg_m2: dict[str, Any],
    m4_feature_names: Sequence[str],
    repo_root: Path,
    device: torch.device,
    use_amp: bool,
    infer_batch_size: int = 32,
) -> dict[str, Any]:
    """Plan D-03 sampling strictly on ``records`` and extract 18 M4 features via blind Stage-1 models."""
    plan = plan_d03_patch_samples(
        records,
        seed=d03_seed,
        outer_fold=outer_fold,
        background_ratio_per_pos=background_ratio_per_pos,
        hard_clutter_fraction=hard_clutter_fraction,
    )
    hard_map = plan["hard_offsets_by_patch"]
    ord_map = plan["ord_offsets_by_patch"]

    w_hard = float(plan["n_hard_available"] / plan["n_hard_clutter"]) if plan["n_hard_clutter"] > 0 else 1.0
    w_ord = float(plan["n_ordinary_available"] / plan["n_ordinary_bg"]) if plan["n_ordinary_bg"] > 0 else 1.0

    by_inner: dict[int, list[dict[str, Any]]] = {}
    for rec in records:
        if int(rec["valid_pixels"]) <= 0:
            continue
        pid = str(rec["patch_id"])
        if int(rec["fire_pixels"]) <= 0 and pid not in hard_map and pid not in ord_map:
            continue
        by_inner.setdefault(int(rec["inner_fold"]), []).append(dict(rec))

    df_chunks: list[pd.DataFrame] = []
    for inner_k in sorted(by_inner):
        sub_recs = sorted(by_inner[inner_k], key=lambda r: str(r["patch_id"]))
        ckpt_p, mean_np, std_np = model_by_inner_fold[inner_k]
        m2_model = _load_model_from_checkpoint(ckpt_p, cfg=cfg_m2, device=device)
        src_model_id = model_id_by_inner_fold[inner_k]

        try:
            for start in range(0, len(sub_recs), infer_batch_size):
                batch = sub_recs[start : start + infer_batch_size]
                rads, masks, clutters = _read_fusioka_batch_rads(
                    batch, cfg_m2=cfg_m2, repo_root=repo_root, read_masks=True
                )
                dl_list = _predict_m2_dl_spatial_for_batch(
                    batch_rads=rads,
                    models_with_norms=[(m2_model, mean_np, std_np)],
                    device=device,
                    use_amp=use_amp,
                )
                phys_list = compute_batch_physics_and_texture_maps(
                    rads,
                    use_cuda=torch.cuda.is_available(),
                    gpu_batch_size=min(infer_batch_size, 16),
                )

                for rec, rad, gt_hw, clut_hw, dl_map, phys_map in zip(
                    batch, rads, masks, clutters, dl_list, phys_list
                ):
                    pid = str(rec["patch_id"])
                    v_hw = rad.valid_mask
                    pos_hw = v_hw & gt_hw
                    hard_off = hard_map.get(pid)
                    ord_off = ord_map.get(pid)

                    sel_r: list[np.ndarray] = []
                    sel_c: list[np.ndarray] = []
                    sel_y: list[np.ndarray] = []
                    sel_s: list[np.ndarray] = []

                    if pos_hw.any():
                        rr, cc = np.nonzero(pos_hw)
                        sel_r.append(rr.astype(np.int16))
                        sel_c.append(cc.astype(np.int16))
                        sel_y.append(np.ones(rr.size, dtype=np.uint8))
                        sel_s.append(np.full(rr.size, "fire_pos", dtype=object))

                    if hard_off is not None and hard_off.size > 0:
                        hr, hc = np.nonzero(clut_hw)
                        if hr.size != int(rec["hard_clutter_pixels"]):
                            raise RuntimeError(f"Hard clutter count mismatch on {pid}")
                        sel_r.append(hr[hard_off].astype(np.int16))
                        sel_c.append(hc[hard_off].astype(np.int16))
                        sel_y.append(np.zeros(hard_off.size, dtype=np.uint8))
                        sel_s.append(np.full(hard_off.size, "hard_swir_clutter", dtype=object))

                    if ord_off is not None and ord_off.size > 0:
                        ord_hw = v_hw & (~gt_hw) & (~clut_hw)
                        or_r, or_c = np.nonzero(ord_hw)
                        if or_r.size != int(rec["ordinary_bg_pixels"]):
                            raise RuntimeError(f"Ordinary bg count mismatch on {pid}")
                        sel_r.append(or_r[ord_off].astype(np.int16))
                        sel_c.append(or_c[ord_off].astype(np.int16))
                        sel_y.append(np.zeros(ord_off.size, dtype=np.uint8))
                        sel_s.append(np.full(ord_off.size, "ordinary_background", dtype=object))

                    if not sel_r:
                        continue
                    rr_all = np.concatenate(sel_r)
                    cc_all = np.concatenate(sel_c)
                    n_r = int(rr_all.size)
                    comb = {**phys_map, **dl_map}
                    chunk_data: dict[str, Any] = {
                        "patch_id": [pid] * n_r,
                        "tile_id": [str(rec["tile_id"])] * n_r,
                        "cluster_id": [str(rec["cluster_id"])] * n_r,
                        "outer_fold": np.full(n_r, outer_fold, dtype=np.int8),
                        "inner_fold": np.full(n_r, inner_k, dtype=np.int8),
                        "source_model_id": [src_model_id] * n_r,
                        "row": rr_all,
                        "col": cc_all,
                        "label": np.concatenate(sel_y),
                        "stratum": np.concatenate(sel_s),
                    }
                    for fname in m4_feature_names:
                        vals = comb[fname][rr_all, cc_all].astype(np.float32)
                        if not np.all(np.isfinite(vals)):
                            raise RuntimeError(f"Non-finite feature {fname} on {pid}")
                        chunk_data[fname] = vals
                    df_chunks.append(pd.DataFrame(chunk_data))
        finally:
            del m2_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    full_df = pd.concat(df_chunks, ignore_index=True)
    ordered_cols = list(METADATA_COLS_M4) + list(m4_feature_names)
    full_df = full_df[ordered_cols]
    X = np.column_stack([full_df[c].to_numpy(dtype=np.float32) for c in m4_feature_names])
    if not np.all(np.isfinite(X)):
        raise RuntimeError(f"Non-finite values in M4 feature matrix on fold {outer_fold}")
    return {
        "df": full_df,
        "X": X,
        "y": full_df["label"].to_numpy(dtype=np.uint8),
        "inner_folds": full_df["inner_fold"].to_numpy(dtype=np.int8),
        "tile_ids": full_df["tile_id"].astype(str).to_numpy(),
        "strata": full_df["stratum"].astype(str).to_numpy(),
        "w_hard": w_hard,
        "w_ord": w_ord,
        "sampling_plan": {
            "sampling_seed": int(plan["sampling_seed"]),
            "n_pos": int(plan["n_pos"]),
            "n_hard_clutter": int(plan["n_hard_clutter"]),
            "n_ordinary_bg": int(plan["n_ordinary_bg"]),
            "n_hard_available": int(plan["n_hard_available"]),
            "n_ordinary_available": int(plan["n_ordinary_available"]),
            "w_hard": w_hard,
            "w_ord": w_ord,
        },
    }


def _tune_and_refit_m4_subset(
    *,
    gbdt_lib: str,
    outer_fold: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    inner_folds: np.ndarray,
    tile_ids: np.ndarray,
    strata: np.ndarray,
    w_hard: float,
    w_ord: float,
    cfg_m4: dict[str, Any],
    ckpt_path: Path,
    seed: int,
    tune_threshold: bool,
    xgb_fit_device: str = "cpu",
) -> dict[str, Any]:
    """Tune `N_trees` strictly across unique `inner_folds` present in `X_train` and refit."""
    cv_cfg = cfg_m4["cv_for_trees_and_threshold"]
    model_params = dict(cfg_m4["models"][gbdt_lib])
    max_n_est = int(model_params["n_estimators"])
    patience = int(model_params["early_stopping_rounds"])
    warmup = min(int(cv_cfg.get("min_early_stopping_warmup_rounds", 100)), max_n_est)
    grid_min = float(cv_cfg["grid_min"])
    grid_max = float(cv_cfg["grid_max"])
    grid_steps = int(cv_cfg["grid_steps"])

    unique_inners = sorted(int(k) for k in np.unique(inner_folds))
    if len(unique_inners) < 2:
        raise RuntimeError(f"Expected >= 2 inner folds for GBDT tuning, got {unique_inners}")

    warmup_iters: list[int] = []
    raw_iters: list[int] = []
    inner_details: dict[str, Any] = {}

    for k in unique_inners:
        tr_mask = inner_folds != k
        va_mask = inner_folds == k
        if not tr_mask.any() or not va_mask.any():
            raise RuntimeError(f"Empty inner fold {k} during M4 tuning")
        inner_seed = int(seed) + int(outer_fold) * 100 + int(k)

        if gbdt_lib == "lightgbm":
            evals_res: dict[str, Any] = {}
            clf = _make_lgbm_classifier(
                {**model_params, "metric": ["average_precision", "binary_logloss"]},
                n_estimators=max_n_est,
                random_state=inner_seed,
            )
            clf.fit(
                X_train[tr_mask],
                y_train[tr_mask],
                eval_X=X_train[va_mask],
                eval_y=y_train[va_mask],
                callbacks=[lgb.record_evaluation(evals_res)],
            )
            ap_curve = [float(x) for x in evals_res["valid_0"]["average_precision"]]
        elif gbdt_lib == "xgboost":
            clf = _make_xgb_classifier(
                model_params,
                n_estimators=max_n_est,
                random_state=inner_seed,
                eval_metric=["aucpr", "logloss"],
                early_stopping_rounds=None,
                device=xgb_fit_device,
            )
            clf.fit(
                X_train[tr_mask],
                y_train[tr_mask],
                eval_set=[(X_train[va_mask], y_train[va_mask])],
                verbose=False,
            )
            ap_curve = [float(x) for x in clf.evals_result()["validation_0"]["aucpr"]]
        else:
            raise ValueError(f"Unsupported gbdt_lib={gbdt_lib!r}")

        raw_it = raw_early_stop_iter(ap_curve, patience=patience, higher_is_better=True)
        wup_it = early_stop_after_warmup(ap_curve, patience=patience, min_iter=warmup, higher_is_better=True)
        raw_iters.append(raw_it)
        warmup_iters.append(wup_it)
        inner_details[str(k)] = {
            "inner_fold": k,
            "n_train_rows": int(tr_mask.sum()),
            "n_val_rows": int(va_mask.sum()),
            "raw_best_iter": raw_it,
            "warmup_best_iter": wup_it,
        }
        del clf

    tuned_n_trees = max(1, int(round(float(np.mean(warmup_iters)))))

    tau_star: float | None = None
    oof_ht_macro_f1: float | None = None
    if tune_threshold:
        p_oof = np.empty(len(y_train), dtype=np.float64)
        for k in unique_inners:
            tr_mask = inner_folds != k
            va_mask = inner_folds == k
            inner_seed = int(seed) + int(outer_fold) * 100 + int(k)
            if gbdt_lib == "lightgbm":
                clf = _make_lgbm_classifier(model_params, n_estimators=tuned_n_trees, random_state=inner_seed)
                clf.fit(X_train[tr_mask], y_train[tr_mask])
                p_oof[va_mask] = clf.predict_proba(X_train[va_mask])[:, 1]
            else:
                clf = _make_xgb_classifier(
                    model_params,
                    n_estimators=tuned_n_trees,
                    random_state=inner_seed,
                    early_stopping_rounds=None,
                    device=xgb_fit_device,
                )
                clf.fit(X_train[tr_mask], y_train[tr_mask], verbose=False)
                if xgb_fit_device != "cpu":
                    clf.set_params(device="cpu")
                    clf.get_booster().set_param({"device": "cpu"})
                p_oof[va_mask] = clf.get_booster().inplace_predict(X_train[va_mask]).astype(np.float64)
            del clf
        if not np.isfinite(p_oof).all():
            raise RuntimeError(f"Non-finite OOF probs for {gbdt_lib} fold {outer_fold}")
        tau_star, oof_ht_macro_f1 = select_threshold_oof_weighted(
            tile_ids,
            y_train,
            p_oof,
            strata,
            w_hard_clutter=w_hard,
            w_ordinary_bg=w_ord,
            grid_min=grid_min,
            grid_max=grid_max,
            grid_steps=grid_steps,
        )

    refit_seed = int(seed) + int(outer_fold) * 100 + 99
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = ckpt_path.with_name(f"tmp_{ckpt_path.name}")
    if gbdt_lib == "lightgbm":
        final_model = _make_lgbm_classifier(model_params, n_estimators=tuned_n_trees, random_state=refit_seed)
        final_model.fit(X_train, y_train)
        final_model.booster_.save_model(str(tmp_ckpt))
        os.replace(tmp_ckpt, ckpt_path)
    else:
        final_model = _make_xgb_classifier(
            model_params,
            n_estimators=tuned_n_trees,
            random_state=refit_seed,
            early_stopping_rounds=None,
            device=xgb_fit_device,
        )
        final_model.fit(X_train, y_train, verbose=False)
        if xgb_fit_device != "cpu":
            final_model.set_params(device="cpu")
            final_model.get_booster().set_param({"device": "cpu"})
        final_model.save_model(str(tmp_ckpt))
        os.replace(tmp_ckpt, ckpt_path)

    return {
        "model": final_model,
        "tuned_n_trees": int(tuned_n_trees),
        "inner_folds_tuned_on": unique_inners,
        "inner_warmup_best_iters": warmup_iters,
        "inner_raw_best_iters": raw_iters,
        "inner_details": inner_details,
        "tau_star": tau_star,
        "oof_ht_scene_macro_f1": oof_ht_macro_f1,
        "checkpoint_path": str(ckpt_path),
    }


def _tune_m2_threshold_on_outer_train(
    *,
    outer_train_records: Sequence[dict[str, Any]],
    triple_models: dict[int, tuple[Path, np.ndarray, np.ndarray]],
    cfg_m2: dict[str, Any],
    repo_root: Path,
    device: torch.device,
    use_amp: bool,
    infer_batch_size: int = 32,
) -> float:
    inf_cfg = cfg_m2["inference"]["oof_threshold_tuning"]
    sweeper = _sweep_init(inf_cfg)

    by_inner: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for rec in outer_train_records:
        if int(rec["valid_pixels"]) > 0:
            by_inner[int(rec["inner_fold"])].append(dict(rec))

    for k in range(4):
        sub_recs = sorted(by_inner[k], key=lambda r: str(r["patch_id"]))
        ckpt_p, mean_np, std_np = triple_models[k]
        m2_model = _load_model_from_checkpoint(ckpt_p, cfg=cfg_m2, device=device)
        try:
            for start in range(0, len(sub_recs), infer_batch_size):
                batch = sub_recs[start : start + infer_batch_size]
                rads, masks, _ = _read_fusioka_batch_rads(
                    batch, cfg_m2=cfg_m2, repo_root=repo_root, read_masks=True
                )
                dl_list = _predict_m2_dl_spatial_for_batch(
                    batch_rads=rads,
                    models_with_norms=[(m2_model, mean_np, std_np)],
                    device=device,
                    use_amp=use_amp,
                )
                for rec, rad, gt_hw, dl_map in zip(batch, rads, masks, dl_list):
                    sweeper.add_patch(str(rec["tile_id"]), gt_hw, dl_map["p_dl"], rad.valid_mask)
        finally:
            del m2_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    tau_star, _ = sweeper.finalize()
    return float(tau_star)


def _sweep_init(inf_cfg: dict[str, Any]):
    from src.eval.metrics import StreamingThresholdSweep

    return StreamingThresholdSweep(
        grid_min=float(inf_cfg["grid_min"]),
        grid_max=float(inf_cfg["grid_max"]),
        grid_steps=int(inf_cfg["grid_steps"]),
    )


def _eval_seamlines_row_dict(
    *,
    model_stage: str,
    model_name: str,
    outer_fold: int,
    threshold: float,
    acc: dict[str, Any],
) -> dict[str, Any]:
    vp = int(acc["valid_pixels"])
    fp = int(acc["fp_pixels"])
    fp_rate = float(fp / vp) if vp > 0 else float("nan")
    n_p = int(acc["n_patches"])
    return {
        "dataset": "fusioka_seamlines",
        "has_human_ground_truth": False,
        "model_stage": model_stage,
        "model_name": model_name,
        "outer_fold": int(outer_fold),
        "threshold": float(threshold),
        "n_patches": n_p,
        "valid_pixels": vp,
        "predicted_fire_pixels": fp,
        "seamline_fp_rate": fp_rate,
        "fp_per_1m_valid_pixels": fp_rate * 1_000_000.0,
        "fp_patches": int(acc["fp_patches"]),
        "fp_patch_rate": float(acc["fp_patches"] / n_p) if n_p > 0 else float("nan"),
        "fp_components_total": int(acc["comp_total"]),
    }


def _process_single_outer_fold(
    *,
    outer_fold: int,
    fusioka_records: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
    norm_prov: dict[str, Any],
    seamlines_samples: Sequence[Any],
    calfire_samples: Sequence[Any],
    cfg_m2: dict[str, Any],
    cfg_m4: dict[str, Any],
    cfg_m5: dict[str, Any],
    repo_root: Path,
    epochs: int,
    encoder_weights: str | None,
    log_path: Path | None,
    seamlines_expected_shape: tuple[int, int, int] = (256, 256, 3),
    calfire_expected_shape: tuple[int, int, int] = (512, 512, 3),
) -> None:
    tables_dir = resolve_repo_path(cfg_m5["paths"]["tables_dir"], repo_root=repo_root)
    rebuild_dir = tables_dir / CLEAN_REBUILD_SUBDIR
    features_dir = resolve_repo_path(cfg_m4["paths"]["features_dir"], repo_root=repo_root) / CLEAN_REBUILD_SUBDIR
    ckpt_dir = resolve_repo_path(cfg_m4["paths"]["checkpoints_dir"], repo_root=repo_root) / CLEAN_REBUILD_SUBDIR
    tmp_dir = features_dir / f"_tmp_fold{outer_fold}"

    rebuild_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg_m5["project"]["seed"])
    cfg_m2_hash = compute_config_hash(cfg_m2)
    cfg_m4_hash = compute_config_hash(cfg_m4)
    cfg_m5_hash = compute_config_hash(cfg_m5)
    split_manifest_id = str(cfg_m5["splits"]["split_manifest_id"])
    m4_names = list(resolve_feature_schema(cfg_m4)["M4"])
    alphas = [float(a) for a in cfg_m5["conformal"]["alphas"]]
    cal_modes = [str(m) for m in cfg_m5["conformal"]["primary_cal_modes"]]

    comp_path = rebuild_dir / f"fold{outer_fold}_complete.json"
    if comp_path.is_file():
        from src.uq_xai.conformal import audit_clean_nested_provenance

        chk = audit_clean_nested_provenance(
            repo_root,
            cfg_m2=cfg_m2,
            cfg_m4=cfg_m4,
            cfg_m5=cfg_m5,
            expected_epochs=epochs,
            folds=(outer_fold,),
            rebuild_subdir=CLEAN_REBUILD_SUBDIR,
        )
        if chk["folds"][str(outer_fold)]["suitable"]:
            _log(f"Fold {outer_fold} already verified cleanly; skipping.", log_path)
            return
        _log(f"Fold {outer_fold} existing artifacts failed audit ({chk['folds'][str(outer_fold)]['reasons']}); rebuilding cleanly.", log_path)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    for stale in tmp_dir.glob("*.f64.bin"):
        stale.unlink(missing_ok=True)
    for stale in tmp_dir.glob("*.tmp"):
        stale.unlink(missing_ok=True)

    inner_map = {str(k): int(v) for k, v in manifest["inner_4fold_splits"][str(outer_fold)].items()}
    outer_train_recs: list[dict[str, Any]] = []
    outer_test_recs: list[dict[str, Any]] = []
    for rec in fusioka_records:
        r_copy = dict(rec)
        if int(r_copy["outer_fold"]) == int(outer_fold):
            r_copy["inner_fold"] = -1
            outer_test_recs.append(r_copy)
        else:
            r_copy["inner_fold"] = int(inner_map[str(r_copy["cluster_id"])])
            outer_train_recs.append(r_copy)

    exp_cal_px = sum(int(r["valid_pixels"]) for r in outer_train_recs if int(r["valid_pixels"]) > 0)
    sl_patch_ids = {str(s.patch_id) for s in seamlines_samples}
    cf_patch_ids = {str(s.patch_id) for s in calfire_samples}
    assert_calibration_isolation(
        cal_patch_ids=[str(r["patch_id"]) for r in outer_train_recs if int(r["valid_pixels"]) > 0],
        cal_tile_ids=[str(r["tile_id"]) for r in outer_train_recs if int(r["valid_pixels"]) > 0],
        cal_cluster_ids=[str(r["cluster_id"]) for r in outer_train_recs if int(r["valid_pixels"]) > 0],
        outer_fold=outer_fold,
        manifest=manifest,
        seamlines_patch_ids=sl_patch_ids,
        calfire_patch_ids=cf_patch_ids,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg_m2["training"].get("use_amp", True) and device.type == "cuda")
    m2_batch_size = int(cfg_m2["training"].get("batch_size_small_gpu", 8))
    num_workers = int(cfg_m2["training"].get("num_workers", 2))
    xgb_fit_device = "cuda" if torch.cuda.is_available() else "cpu"

    norm_fold = norm_prov["folds"][str(outer_fold)]
    single_norms = {
        k: _stats_dict_to_arrays(norm_fold["leave_one_inner"][str(k)]["stats"])
        for k in range(4)
    }
    pair_norms = {
        (a, b): _stats_dict_to_arrays(norm_fold["leave_two_inner"][f"{a}_{b}"]["stats"])
        for a in range(4)
        for b in range(a + 1, 4)
    }

    try:
        # 1. Train 6 pairwise-leave-out Stage-1 M2 models + 4 triple-fold M2 models (fixed epochs, 0 val leakage)
        pair_ckpts: dict[tuple[int, int], tuple[Path, np.ndarray, np.ndarray]] = {}
        for a in range(4):
            for b in range(a + 1, 4):
                p_recs = [r for r in outer_train_recs if int(r["inner_fold"]) not in {a, b} and int(r["valid_pixels"]) > 0]
                mean_ab, std_ab = pair_norms[(a, b)]
                ckpt_ab = tmp_dir / f"m2_pair_{a}_{b}.pth"
                p_seed = seed + outer_fold * 100 + 10 + a * 4 + b
                info = train_fixed_epoch_m2_model(
                    train_records=p_recs,
                    mean=mean_ab,
                    std=std_ab,
                    cfg_m2=cfg_m2,
                    checkpoint_path=ckpt_ab,
                    outer_fold=outer_fold,
                    excluded_inner_folds=(a, b),
                    model_seed=p_seed,
                    epochs=epochs,
                    batch_size=m2_batch_size,
                    num_workers=num_workers,
                    use_amp=use_amp,
                    encoder_weights=encoder_weights,
                    repo_root=repo_root,
                    tag=f"pair_{a}_{b}",
                )
                pair_ckpts[(a, b)] = (ckpt_ab, mean_ab, std_ab)
                _log(f"Fold {outer_fold} trained M2 pair -{{{a},{b}}} ({info['elapsed_sec']}s, loss={info['last_train_loss']})", log_path)

        triple_ckpts: dict[int, tuple[Path, np.ndarray, np.ndarray]] = {}
        for k in range(4):
            t_recs = [r for r in outer_train_recs if int(r["inner_fold"]) != k and int(r["valid_pixels"]) > 0]
            mean_k, std_k = single_norms[k]
            ckpt_k = tmp_dir / f"m2_triple_{k}.pth"
            t_seed = seed + outer_fold * 100 + k
            info = train_fixed_epoch_m2_model(
                train_records=t_recs,
                mean=mean_k,
                std=std_k,
                cfg_m2=cfg_m2,
                checkpoint_path=ckpt_k,
                outer_fold=outer_fold,
                excluded_inner_folds=(k,),
                model_seed=t_seed,
                epochs=epochs,
                batch_size=m2_batch_size,
                num_workers=num_workers,
                use_amp=use_amp,
                encoder_weights=encoder_weights,
                repo_root=repo_root,
                tag=f"triple_{k}",
            )
            triple_ckpts[k] = (ckpt_k, mean_k, std_k)
            _log(f"Fold {outer_fold} trained M2 triple -{{{k}}} ({info['elapsed_sec']}s, loss={info['last_train_loss']})", log_path)

        # 2. Tune M2_nested_v2 OOF threshold & extract clean M4_outer_f training parquet
        step2_path = tmp_dir / "step2_m2_tau.json"
        step3_path = tmp_dir / "step3_m4_outer.json"
        m4_parquet_path = features_dir / f"m4_train_nested_v2_fold{outer_fold}.parquet"
        samp_cfg = cfg_m4["sampling"]
        bg_ratio = int(samp_cfg["background_ratio_per_pos"])
        hard_frac = float(samp_cfg["hard_clutter_fraction"])

        if step2_path.is_file():
            m2_tau_star = float(json.loads(step2_path.read_text(encoding="utf-8"))["m2_tau_star"])
            _log(f"Fold {outer_fold}: resumed cached m2_tau_star={m2_tau_star:.4f}", log_path)
        else:
            _log(f"Fold {outer_fold}: tuning M2 threshold...", log_path)
            m2_tau_star = _tune_m2_threshold_on_outer_train(
                outer_train_records=outer_train_recs,
                triple_models=triple_ckpts,
                cfg_m2=cfg_m2,
                repo_root=repo_root,
                device=device,
                use_amp=use_amp,
            )
            tmp_s2 = step2_path.with_name(f"{step2_path.name}.tmp")
            tmp_s2.write_text(json.dumps({"m2_tau_star": float(m2_tau_star)}), encoding="utf-8")
            os.replace(tmp_s2, step2_path)

        # 3. Extract outer_train M4 parquet & train outer M4_lightgbm / M4_xgboost (or resume verified ckpts)
        can_resume_s3 = False
        if step3_path.is_file() and m4_parquet_path.is_file():
            try:
                validate_feature_parquet(
                    m4_parquet_path,
                    expected_features=m4_names,
                    outer_fold=outer_fold,
                    manifest=manifest,
                    require_source_model_id=True,
                )
                s3 = json.loads(step3_path.read_text(encoding="utf-8"))
                outer_m4_models = {}
                artifact_records = [
                    {
                        "path": m4_parquet_path.relative_to(repo_root).as_posix(),
                        "sha256": _sha256_file_conformal(m4_parquet_path),
                    }
                ]
                for lib in ("lightgbm", "xgboost"):
                    info_l = s3["outer_m4"][lib]
                    ckpt_l = resolve_repo_path(info_l["checkpoint_rel_path"], repo_root=repo_root)
                    if not ckpt_l.is_file() or _sha256_file_conformal(ckpt_l) != info_l["sha256"]:
                        raise RuntimeError("outer_m4 checksum mismatch")
                    if lib == "lightgbm":
                        booster = lgb.Booster(model_file=str(ckpt_l))
                        m_obj = booster
                    else:
                        xgb_m = xgb.XGBClassifier()
                        xgb_m.load_model(str(ckpt_l))
                        xgb_m.set_params(device="cpu")
                        xgb_m.get_booster().set_param({"device": "cpu"})
                        m_obj = xgb_m
                    outer_m4_models[lib] = {**info_l, "model": m_obj, "checkpoint_path": str(ckpt_l)}
                    artifact_records.append({"path": info_l["checkpoint_rel_path"], "sha256": info_l["sha256"]})
                can_resume_s3 = True
                _log(f"Fold {outer_fold}: resumed verified outer M4 checkpoints.", log_path)
            except Exception:
                can_resume_s3 = False

        if not can_resume_s3:
            _log(f"Fold {outer_fold}: extracting outer_train M4 features & fitting outer GBDTs...", log_path)
            outer_m4_ds = _extract_m4_sampled_dataset(
                records=outer_train_recs,
                outer_fold=outer_fold,
                d03_seed=seed,
                background_ratio_per_pos=bg_ratio,
                hard_clutter_fraction=hard_frac,
                model_by_inner_fold=triple_ckpts,
                model_id_by_inner_fold={k: f"m2_nested_v2_fold{outer_fold}_inner{k}" for k in range(4)},
                cfg_m2=cfg_m2,
                m4_feature_names=m4_names,
                repo_root=repo_root,
                device=device,
                use_amp=use_amp,
            )
            _write_parquet_atomic(outer_m4_ds["df"], m4_parquet_path)
            validate_feature_parquet(
                m4_parquet_path,
                expected_features=m4_names,
                outer_fold=outer_fold,
                manifest=manifest,
                require_source_model_id=True,
            )

            outer_m4_models = {}
            artifact_records = [
                {
                    "path": m4_parquet_path.relative_to(repo_root).as_posix(),
                    "sha256": _sha256_file_conformal(m4_parquet_path),
                }
            ]
            s3_save: dict[str, Any] = {}
            for lib in ("lightgbm", "xgboost"):
                ext = "txt" if lib == "lightgbm" else "ubj"
                ckpt_p = ckpt_dir / f"m4_{lib}_nested_v2_outer_fold{outer_fold}.{ext}"
                res = _tune_and_refit_m4_subset(
                    gbdt_lib=lib,
                    outer_fold=outer_fold,
                    X_train=outer_m4_ds["X"],
                    y_train=outer_m4_ds["y"],
                    inner_folds=outer_m4_ds["inner_folds"],
                    tile_ids=outer_m4_ds["tile_ids"],
                    strata=outer_m4_ds["strata"],
                    w_hard=outer_m4_ds["w_hard"],
                    w_ord=outer_m4_ds["w_ord"],
                    cfg_m4=cfg_m4,
                    ckpt_path=ckpt_p,
                    seed=seed,
                    tune_threshold=True,
                    xgb_fit_device=xgb_fit_device,
                )
                ckpt_rel = ckpt_p.relative_to(repo_root).as_posix()
                ckpt_sha = _sha256_file_conformal(ckpt_p)
                outer_m4_models[lib] = res
                artifact_records.append({"path": ckpt_rel, "sha256": ckpt_sha})
                s3_save[lib] = {
                    "tuned_n_trees": int(res["tuned_n_trees"]),
                    "inner_warmup_best_iters": res["inner_warmup_best_iters"],
                    "tau_star": float(res["tau_star"]),
                    "checkpoint_rel_path": ckpt_rel,
                    "sha256": ckpt_sha,
                }
                _log(
                    f"Fold {outer_fold} outer M4_{lib}: tuned_n_trees={res['tuned_n_trees']} ({res['inner_warmup_best_iters']}), tau*={res['tau_star']:.4f}",
                    log_path,
                )
            tmp_s3 = step3_path.with_name(f"{step3_path.name}.tmp")
            tmp_s3.write_text(json.dumps({"outer_m4": s3_save}, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp_s3, step3_path)
            del outer_m4_ds
            gc.collect()

        # 4. For each calibration fold k in 0..3: train leak-free nested M4_{-k} strictly on D_{-k} (resumable)
        step4_path = tmp_dir / "step4_nested_cal.json"
        step5_path = tmp_dir / "step5_quantiles.json"
        nested_cal_models: dict[int, dict[str, Any]] = {}
        nested_cal_meta: dict[str, Any] = {}
        can_resume_s5 = False
        quantiles_by_lib: dict[str, dict[tuple[str, float], dict[str, Any]]] = {}
        streamed_valid_px = 0

        if step4_path.is_file() and step5_path.is_file():
            try:
                s4 = json.loads(step4_path.read_text(encoding="utf-8"))
                s5 = json.loads(step5_path.read_text(encoding="utf-8"))
                if int(s5["streamed_valid_px"]) == exp_cal_px:
                    for art in s4["artifacts"]:
                        ap = resolve_repo_path(art["path"], repo_root=repo_root)
                        if not ap.is_file() or _sha256_file_conformal(ap) != art["sha256"]:
                            raise RuntimeError("step4 artifact sha mismatch")
                    nested_cal_meta = s4["nested_cal_meta"]
                    artifact_records.extend(s4["artifacts"])
                    streamed_valid_px = int(s5["streamed_valid_px"])
                    for lib in ("lightgbm", "xgboost"):
                        quantiles_by_lib[lib] = {
                            (v["cal_mode"], float(v["alpha"])): v
                            for v in s5["quantiles"][lib].values()
                        }
                    can_resume_s5 = True
                    _log(f"Fold {outer_fold}: resumed verified Step 4-5 calibration quantiles ({streamed_valid_px:,} px).", log_path)
            except Exception:
                can_resume_s5 = False

        if not can_resume_s5:
            can_resume_s4 = False
            if step4_path.is_file():
                try:
                    s4 = json.loads(step4_path.read_text(encoding="utf-8"))
                    s4_arts = s4["artifacts"]
                    for art in s4_arts:
                        ap = resolve_repo_path(art["path"], repo_root=repo_root)
                        if not ap.is_file() or _sha256_file_conformal(ap) != art["sha256"]:
                            raise RuntimeError("step4 ckpt sha mismatch")
                    nested_cal_meta = s4["nested_cal_meta"]
                    for k in range(4):
                        nested_cal_models[k] = {}
                        for lib in ("lightgbm", "xgboost"):
                            rel_k = nested_cal_meta[str(k)]["libs"][lib]["checkpoint_rel_path"]
                            ckpt_k = resolve_repo_path(rel_k, repo_root=repo_root)
                            if lib == "lightgbm":
                                nested_cal_models[k][lib] = lgb.Booster(model_file=str(ckpt_k))
                            else:
                                xm = xgb.XGBClassifier()
                                xm.load_model(str(ckpt_k))
                                xm.set_params(device="cpu")
                                xm.get_booster().set_param({"device": "cpu"})
                                nested_cal_models[k][lib] = xm
                    artifact_records.extend(s4_arts)
                    can_resume_s4 = True
                    _log(f"Fold {outer_fold}: resumed verified Step 4 nested M4_-k checkpoints.", log_path)
                except Exception:
                    can_resume_s4 = False
                    nested_cal_models = {}
                    nested_cal_meta = {}

            if not can_resume_s4:
                s4_arts_new: list[dict[str, str]] = []
                for k in range(4):
                    d_minus_k_recs = [r for r in outer_train_recs if int(r["inner_fold"]) != k]
                    for r in d_minus_k_recs:
                        if int(r["inner_fold"]) == k:
                            raise RuntimeError(f"Calibration group {k} leaked into D_-{k}")

                    pair_for_dmk: dict[int, tuple[Path, np.ndarray, np.ndarray]] = {}
                    pair_ids_for_dmk: dict[int, str] = {}
                    for j in range(4):
                        if j == k:
                            continue
                        lo, hi = (k, j) if k < j else (j, k)
                        pair_for_dmk[j] = pair_ckpts[(lo, hi)]
                        pair_ids_for_dmk[j] = f"m2_nested_v2_fold{outer_fold}_excl_{lo}_{hi}"

                    ds_dmk = _extract_m4_sampled_dataset(
                        records=d_minus_k_recs,
                        outer_fold=outer_fold,
                        d03_seed=seed + 1000 + k,
                        background_ratio_per_pos=bg_ratio,
                        hard_clutter_fraction=hard_frac,
                        model_by_inner_fold=pair_for_dmk,
                        model_id_by_inner_fold=pair_ids_for_dmk,
                        cfg_m2=cfg_m2,
                        m4_feature_names=m4_names,
                        repo_root=repo_root,
                        device=device,
                        use_amp=use_amp,
                    )
                    if np.any(ds_dmk["inner_folds"] == k):
                        raise RuntimeError(f"Calibration group {k} rows found inside D_-{k} training dataset!")

                    nested_cal_models[k] = {}
                    meta_k: dict[str, Any] = {"d03_sampling": ds_dmk["sampling_plan"], "libs": {}}
                    for lib in ("lightgbm", "xgboost"):
                        ext = "txt" if lib == "lightgbm" else "ubj"
                        ckpt_k = ckpt_dir / f"m4_{lib}_nested_v2_fold{outer_fold}_cal_group{k}.{ext}"
                        res_k = _tune_and_refit_m4_subset(
                            gbdt_lib=lib,
                            outer_fold=outer_fold,
                            X_train=ds_dmk["X"],
                            y_train=ds_dmk["y"],
                            inner_folds=ds_dmk["inner_folds"],
                            tile_ids=ds_dmk["tile_ids"],
                            strata=ds_dmk["strata"],
                            w_hard=ds_dmk["w_hard"],
                            w_ord=ds_dmk["w_ord"],
                            cfg_m4=cfg_m4,
                            ckpt_path=ckpt_k,
                            seed=seed + 2000 + k * 10,
                            tune_threshold=False,
                            xgb_fit_device=xgb_fit_device,
                        )
                        nested_cal_models[k][lib] = res_k["model"]
                        ckpt_k_rel = ckpt_k.relative_to(repo_root).as_posix()
                        meta_k["libs"][lib] = {
                            "tuned_n_trees": res_k["tuned_n_trees"],
                            "inner_folds_tuned_on": res_k["inner_folds_tuned_on"],
                            "inner_warmup_best_iters": res_k["inner_warmup_best_iters"],
                            "checkpoint_rel_path": ckpt_k_rel,
                        }
                        s4_arts_new.append({"path": ckpt_k_rel, "sha256": _sha256_file_conformal(ckpt_k)})
                    nested_cal_meta[str(k)] = meta_k
                    _log(
                        f"Fold {outer_fold} cal_group {k}: M4_-{k} lgb_trees={meta_k['libs']['lightgbm']['tuned_n_trees']}, xgb_trees={meta_k['libs']['xgboost']['tuned_n_trees']}",
                        log_path,
                    )
                    del ds_dmk
                    gc.collect()
                artifact_records.extend(s4_arts_new)
                tmp_s4 = step4_path.with_name(f"{step4_path.name}.tmp")
                tmp_s4.write_text(
                    json.dumps({"nested_cal_meta": nested_cal_meta, "artifacts": s4_arts_new}, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                os.replace(tmp_s4, step4_path)

            # 5. Stream FULL-POPULATION outer_train calibration scores into StreamingRadixQuantileCalibrator
            _log(f"Fold {outer_fold}: streaming full-population outer_train calibration ({exp_cal_px:,} valid pixels)...", log_path)
            calibrators = {
                lib: StreamingRadixQuantileCalibrator(temp_dir=tmp_dir, prefix=f"f{outer_fold}_{lib}")
                for lib in ("lightgbm", "xgboost")
            }
            streamed_valid_px = 0
            try:
                for k in range(4):
                    cal_recs_k = sorted(
                        (r for r in outer_train_recs if int(r["inner_fold"]) == k and int(r["valid_pixels"]) > 0),
                        key=lambda r: str(r["patch_id"]),
                    )
                    loaded_pair_models: list[tuple[nn.Module, np.ndarray, np.ndarray]] = []
                    for j in range(4):
                        if j == k:
                            continue
                        lo, hi = (k, j) if k < j else (j, k)
                        cp, mn, sd = pair_ckpts[(lo, hi)]
                        loaded_pair_models.append((_load_model_from_checkpoint(cp, cfg=cfg_m2, device=device), mn, sd))

                    m4_lgb_k = nested_cal_models[k]["lightgbm"]
                    m4_xgb_k = nested_cal_models[k]["xgboost"]
                    cal_batch_sz = 16
                    try:
                        for start in range(0, len(cal_recs_k), cal_batch_sz):
                            batch = cal_recs_k[start : start + cal_batch_sz]
                            rads, masks, _ = _read_fusioka_batch_rads(
                                batch, cfg_m2=cfg_m2, repo_root=repo_root, read_masks=True
                            )
                            dl_list = _predict_m2_dl_spatial_for_batch(
                                batch_rads=rads,
                                models_with_norms=loaded_pair_models,
                                device=device,
                                use_amp=use_amp,
                            )
                            phys_list = compute_batch_physics_and_texture_maps(
                                rads,
                                use_cuda=torch.cuda.is_available(),
                                gpu_batch_size=min(cal_batch_sz, 16),
                            )

                            y_chunk_parts: list[np.ndarray] = []
                            x_chunk_parts: list[np.ndarray] = []
                            for rad, gt_hw, dl_map, phys_map in zip(rads, masks, dl_list, phys_list):
                                v_hw = rad.valid_mask
                                nv = int(np.count_nonzero(v_hw))
                                if nv == 0:
                                    continue
                                streamed_valid_px += nv
                                comb = {**phys_map, **dl_map}
                                x_chunk_parts.append(_build_m1_m4_feature_matrix(comb, v_hw, m4_names))
                                y_chunk_parts.append(gt_hw[v_hw].astype(np.uint8))

                            if x_chunk_parts:
                                X_b = np.vstack(x_chunk_parts)
                                y_b = np.concatenate(y_chunk_parts)
                                p_lgb_b = np.clip(_predict_gbdt_compat(m4_lgb_k, "lightgbm", X_b), 0.0, 1.0)
                                p_xgb_b = np.clip(_predict_gbdt_compat(m4_xgb_k, "xgboost", X_b), 0.0, 1.0)
                                calibrators["lightgbm"].update(y_b, p_lgb_b)
                                calibrators["xgboost"].update(y_b, p_xgb_b)
                    finally:
                        del loaded_pair_models
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                if streamed_valid_px != exp_cal_px:
                    raise RuntimeError(
                        f"Full-population calibration mismatch on fold {outer_fold}: streamed {streamed_valid_px} != expected {exp_cal_px}"
                    )

                quantiles_by_lib = {
                    lib: calibrators[lib].calibrate_all(alphas=alphas, cal_modes=cal_modes)
                    for lib in ("lightgbm", "xgboost")
                }
                tmp_s5 = step5_path.with_name(f"{step5_path.name}.tmp")
                tmp_s5.write_text(
                    json.dumps(
                        {
                            "streamed_valid_px": streamed_valid_px,
                            "quantiles": {
                                lib: {f"{m}|{a}": q for (m, a), q in qmap.items()}
                                for lib, qmap in quantiles_by_lib.items()
                            },
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                os.replace(tmp_s5, step5_path)
            finally:
                for cal in calibrators.values():
                    cal.close()
                del nested_cal_models
                gc.collect()

            _log(f"Fold {outer_fold} conformal quantiles calibrated cleanly across {streamed_valid_px:,} valid pixels.", log_path)

        # 6. Load 4 triple M2 models ONCE and evaluate outer_test, Seamlines (1278), CalFire (432 / 233)
        loaded_triple_models = [
            (_load_model_from_checkpoint(triple_ckpts[k][0], cfg=cfg_m2, device=device), triple_ckpts[k][1], triple_ckpts[k][2])
            for k in range(4)
        ]

        test_y_bin = tmp_dir / "eval_test_y.u8.bin"
        test_p_bins = {k: tmp_dir / f"eval_test_p_{k}.f32.bin" for k in ("M2", "lightgbm", "xgboost")}
        cf_y_bin = tmp_dir / "eval_cf_y.u8.bin"
        cf_p_bins = {k: tmp_dir / f"eval_cf_p_{k}.f32.bin" for k in ("M2", "lightgbm", "xgboost")}
        test_pr_auc: dict[str, float | None] = {}
        cf_pr_auc: dict[str, float | None] = {}

        try:
            # --- 6A. Fusioka outer_test ---
            m2_test_acc = TileMetricsAccumulator()
            m4_test_accs = {"lightgbm": TileMetricsAccumulator(), "xgboost": TileMetricsAccumulator()}
            test_triage_accs = {
                (lib, mode, a): TriageEvaluationAccumulator(
                    q_hat_0=quantiles_by_lib[lib][(mode, a)]["q_hat_0"],
                    q_hat_1=quantiles_by_lib[lib][(mode, a)]["q_hat_1"],
                    has_labels=True,
                )
                for lib in ("lightgbm", "xgboost")
                for mode in cal_modes
                for a in alphas
            }

            test_valid_recs = sorted(
                (r for r in outer_test_recs if int(r["valid_pixels"]) > 0),
                key=lambda r: str(r["patch_id"]),
            )
            tau_lgb = float(outer_m4_models["lightgbm"]["tau_star"])
            tau_xgb = float(outer_m4_models["xgboost"]["tau_star"])
            eval_bs = 16

            with (
                test_y_bin.open("wb") as fy,
                test_p_bins["M2"].open("wb") as fp_m2,
                test_p_bins["lightgbm"].open("wb") as fp_lgb,
                test_p_bins["xgboost"].open("wb") as fp_xgb,
            ):
                p_writers = {"lightgbm": fp_lgb, "xgboost": fp_xgb}
                for start in range(0, len(test_valid_recs), eval_bs):
                    batch = test_valid_recs[start : start + eval_bs]
                    rads, masks, _ = _read_fusioka_batch_rads(
                        batch, cfg_m2=cfg_m2, repo_root=repo_root, read_masks=True
                    )
                    dl_list = _predict_m2_dl_spatial_for_batch(
                        batch_rads=rads,
                        models_with_norms=loaded_triple_models,
                        device=device,
                        use_amp=use_amp,
                    )
                    phys_list = compute_batch_physics_and_texture_maps(
                        rads,
                        use_cuda=torch.cuda.is_available(),
                        gpu_batch_size=min(eval_bs, 16),
                    )
                    x_parts_t: list[np.ndarray] = []
                    v_lens_t: list[int] = []
                    meta_t: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
                    for rec, rad, gt_hw, dl_map, phys_map in zip(batch, rads, masks, dl_list, phys_list):
                        pid = str(rec["patch_id"])
                        tid = str(rec["tile_id"])
                        cid = str(rec["cluster_id"])
                        v_hw = rad.valid_mask
                        p_m2_hw = np.asarray(dl_map["p_dl"], dtype=np.float32)
                        m2_test_acc.add_patch(tid, gt_hw, (p_m2_hw >= m2_tau_star) & v_hw, v_hw, probs=None)
                        gt_hw[v_hw].astype(np.uint8).tofile(fy)
                        p_m2_hw[v_hw].astype(np.float32, copy=False).tofile(fp_m2)

                        nv = int(np.count_nonzero(v_hw))
                        if nv > 0:
                            comb = {**phys_map, **dl_map}
                            x_parts_t.append(_build_m1_m4_feature_matrix(comb, v_hw, m4_names))
                            v_lens_t.append(nv)
                            meta_t.append((pid, tid, cid, v_hw, gt_hw))

                    if x_parts_t:
                        X_batch_t = np.vstack(x_parts_t)
                        for lib, tau_m in (("lightgbm", tau_lgb), ("xgboost", tau_xgb)):
                            p_batch_1d = np.clip(
                                _predict_gbdt_compat(outer_m4_models[lib]["model"], lib, X_batch_t),
                                0.0,
                                1.0,
                            ).astype(np.float32, copy=False)
                            off = 0
                            for (pid, tid, cid, v_hw, gt_hw), nv in zip(meta_t, v_lens_t):
                                p_1d = p_batch_1d[off : off + nv]
                                off += nv
                                p_hw = np.zeros(v_hw.shape, dtype=np.float32)
                                p_hw[v_hw] = p_1d
                                m4_test_accs[lib].add_patch(tid, gt_hw, (p_hw >= tau_m) & v_hw, v_hw, probs=None)
                                p_1d.tofile(p_writers[lib])
                                for mode in cal_modes:
                                    for a in alphas:
                                        test_triage_accs[(lib, mode, a)].add_patch(
                                            patch_id=pid,
                                            group_id=cid,
                                            probs=p_hw,
                                            valid_mask=v_hw,
                                            y_true=gt_hw,
                                        )
                        del X_batch_t

            # --- 6B. Seamlines OOD (1,278 patches) ---
            sl_m2_acc = _new_seamlines_acc()
            sl_m4_accs = {"lightgbm": _new_seamlines_acc(), "xgboost": _new_seamlines_acc()}
            sl_triage_accs = {
                (lib, mode, a): TriageEvaluationAccumulator(
                    q_hat_0=quantiles_by_lib[lib][(mode, a)]["q_hat_0"],
                    q_hat_1=quantiles_by_lib[lib][(mode, a)]["q_hat_1"],
                    has_labels=False,
                )
                for lib in ("lightgbm", "xgboost")
                for mode in cal_modes
                for a in alphas
            }
            bands_cfg = cfg_m2["bands"]
            for start in range(0, len(seamlines_samples), eval_bs):
                batch_sl = seamlines_samples[start : start + eval_bs]
                rads_sl = []
                for s in batch_sl:
                    arr = tifffile.imread(s.image_path)
                    if arr.shape != seamlines_expected_shape or arr.dtype != np.uint16:
                        raise RuntimeError(f"Unexpected Seamlines shape/dtype for {s.patch_id}: {arr.shape} {arr.dtype}")
                    rads_sl.append(
                        process_fusioka_l1c(
                            arr,
                            scale=float(bands_cfg["l1c_reflectance_scale"]),
                            reflectance_floor=float(bands_cfg["reflectance_floor"]),
                            nodata_dn=int(bands_cfg["nodata_dn"]),
                            saturation_dn=int(bands_cfg["l1c_saturation_dn"]),
                        )
                    )
                dl_list = _predict_m2_dl_spatial_for_batch(
                    batch_rads=rads_sl,
                    models_with_norms=loaded_triple_models,
                    device=device,
                    use_amp=use_amp,
                )
                phys_list = compute_batch_physics_and_texture_maps(
                    rads_sl,
                    use_cuda=torch.cuda.is_available(),
                    gpu_batch_size=min(eval_bs, 16),
                )
                x_parts_sl: list[np.ndarray] = []
                v_lens_sl: list[int] = []
                meta_sl: list[tuple[str, str, np.ndarray, np.ndarray]] = []
                for s, rad, dl_map, phys_map in zip(batch_sl, rads_sl, dl_list, phys_list):
                    v_hw = rad.valid_mask
                    sat_hw = rad.sat_swir
                    tile_id_sl = str(s.patch_id).split("_")[0]
                    p_m2_hw = np.asarray(dl_map["p_dl"], dtype=np.float32)
                    _update_seamlines_acc(
                        sl_m2_acc,
                        pred_hw=(p_m2_hw >= m2_tau_star) & v_hw,
                        valid_hw=v_hw,
                        sat_hw=sat_hw,
                        probs_hw=p_m2_hw,
                    )
                    nv = int(np.count_nonzero(v_hw))
                    if nv > 0:
                        comb = {**phys_map, **dl_map}
                        x_parts_sl.append(_build_m1_m4_feature_matrix(comb, v_hw, m4_names))
                        v_lens_sl.append(nv)
                        meta_sl.append((str(s.patch_id), tile_id_sl, v_hw, sat_hw))
                    else:
                        zero_hw = np.zeros(v_hw.shape, dtype=np.float32)
                        for lib in ("lightgbm", "xgboost"):
                            _update_seamlines_acc(
                                sl_m4_accs[lib],
                                pred_hw=np.zeros(v_hw.shape, dtype=bool),
                                valid_hw=v_hw,
                                sat_hw=sat_hw,
                                probs_hw=zero_hw,
                            )

                if x_parts_sl:
                    X_batch_sl = np.vstack(x_parts_sl)
                    for lib, tau_m in (("lightgbm", tau_lgb), ("xgboost", tau_xgb)):
                        p_batch_1d = np.clip(
                            _predict_gbdt_compat(outer_m4_models[lib]["model"], lib, X_batch_sl),
                            0.0,
                            1.0,
                        ).astype(np.float32, copy=False)
                        off = 0
                        for (pid_sl, tid_sl, v_hw, sat_hw), nv in zip(meta_sl, v_lens_sl):
                            p_1d = p_batch_1d[off : off + nv]
                            off += nv
                            p_hw = np.zeros(v_hw.shape, dtype=np.float32)
                            p_hw[v_hw] = p_1d
                            _update_seamlines_acc(
                                sl_m4_accs[lib],
                                pred_hw=(p_hw >= tau_m) & v_hw,
                                valid_hw=v_hw,
                                sat_hw=sat_hw,
                                probs_hw=p_hw,
                            )
                            for mode in cal_modes:
                                for a in alphas:
                                    sl_triage_accs[(lib, mode, a)].add_patch(
                                        patch_id=pid_sl,
                                        group_id=tid_sl,
                                        probs=p_hw,
                                        valid_mask=v_hw,
                                        y_true=None,
                                    )
                    del X_batch_sl

            # --- 6C. CalFire Zero-Shot (432 rule-mask chips / 233 analyst-review chips) ---
            cf_bs = 8
            cf_test_fires = tuple(sorted({str(s.fire) for s in calfire_samples}))
            cf_tile_accs = {"M2": TileMetricsAccumulator(), "lightgbm": TileMetricsAccumulator(), "xgboost": TileMetricsAccumulator()}
            cf_rev_accs = {
                "M2": _new_review_acc(cf_test_fires),
                "lightgbm": _new_review_acc(cf_test_fires),
                "xgboost": _new_review_acc(cf_test_fires),
            }
            cf_rule_triage_accs = {
                (lib, mode, a): TriageEvaluationAccumulator(
                    q_hat_0=quantiles_by_lib[lib][(mode, a)]["q_hat_0"],
                    q_hat_1=quantiles_by_lib[lib][(mode, a)]["q_hat_1"],
                    has_labels=True,
                )
                for lib in ("lightgbm", "xgboost")
                for mode in cal_modes
                for a in alphas
            }
            cf_rev_triage_accs = {
                (lib, mode, a): CalFireAnalystReviewTriageAccumulator(
                    q_hat_0=quantiles_by_lib[lib][(mode, a)]["q_hat_0"],
                    q_hat_1=quantiles_by_lib[lib][(mode, a)]["q_hat_1"],
                )
                for lib in ("lightgbm", "xgboost")
                for mode in cal_modes
                for a in alphas
            }
            b12_pos_sum = b12_neg_sum = pdl_pos_sum = pdl_neg_sum = 0.0
            b12_pos_n = b12_neg_n = 0

            with (
                cf_y_bin.open("wb") as fcf_y,
                cf_p_bins["M2"].open("wb") as fcf_m2,
                cf_p_bins["lightgbm"].open("wb") as fcf_lgb,
                cf_p_bins["xgboost"].open("wb") as fcf_xgb,
            ):
                cf_p_writers = {"lightgbm": fcf_lgb, "xgboost": fcf_xgb}
                for start in range(0, len(calfire_samples), cf_bs):
                    batch_cf = calfire_samples[start : start + cf_bs]
                    rads_cf = []
                    gt_cf = []
                    hand_cf: list[np.ndarray | None] = []
                    for s in batch_cf:
                        img = np.asarray(Image.open(s.image_path))
                        msk = np.asarray(Image.open(s.mask_path))
                        if img.shape != calfire_expected_shape or img.dtype != np.uint8:
                            raise RuntimeError(f"Unexpected CalFire shape/dtype for {s.file_name}: {img.shape} {img.dtype}")
                        validate_label_values(msk, {0, 1, 255}, context=f"CalFire mask {s.file_name}")
                        rad = process_calfire_l2a(img, msk, stretch_max=CALFIRE_STRETCH_MAX)
                        if int(np.count_nonzero((msk == 1) & rad.valid_mask)) != int(s.expected_fire_px):
                            raise RuntimeError(f"CalFire expected_fire_px mismatch for {s.file_name}")
                        rads_cf.append(rad)
                        gt_cf.append((msk == 1) & rad.valid_mask)
                        if s.hand_mask_path is not None:
                            hm = np.asarray(Image.open(s.hand_mask_path))
                            validate_label_values(hm, {0, 1}, context=f"CalFire hand_mask {s.file_name}")
                            hand_cf.append(hm > 0)
                        else:
                            hand_cf.append(None)

                    dl_list = _predict_m2_dl_spatial_for_batch(
                        batch_rads=rads_cf,
                        models_with_norms=loaded_triple_models,
                        device=device,
                        use_amp=use_amp,
                    )
                    phys_list = compute_batch_physics_and_texture_maps(
                        rads_cf,
                        use_cuda=torch.cuda.is_available(),
                        gpu_batch_size=min(cf_bs, 4),
                    )
                    x_parts_cf: list[np.ndarray] = []
                    v_lens_cf: list[int] = []
                    meta_cf: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray | None]] = []
                    for s, rad, gt_hw, hand_hw, dl_map, phys_map in zip(
                        batch_cf, rads_cf, gt_cf, hand_cf, dl_list, phys_list
                    ):
                        v_hw = rad.valid_mask
                        y_1d = gt_hw[v_hw].astype(np.uint8)
                        y_1d.tofile(fcf_y)
                        p_m2_hw = np.asarray(dl_map["p_dl"], dtype=np.float32)
                        pdl_valid = p_m2_hw[v_hw]
                        pdl_valid.astype(np.float32, copy=False).tofile(fcf_m2)
                        b12_valid = phys_map["b12_swir2"][v_hw]
                        pos_sel = y_1d == 1
                        neg_sel = ~pos_sel
                        if np.any(pos_sel):
                            b12_pos_sum += float(np.sum(b12_valid[pos_sel], dtype=np.float64))
                            pdl_pos_sum += float(np.sum(pdl_valid[pos_sel], dtype=np.float64))
                            b12_pos_n += int(np.count_nonzero(pos_sel))
                        if np.any(neg_sel):
                            b12_neg_sum += float(np.sum(b12_valid[neg_sel], dtype=np.float64))
                            pdl_neg_sum += float(np.sum(pdl_valid[neg_sel], dtype=np.float64))
                            b12_neg_n += int(np.count_nonzero(neg_sel))

                        cf_tile_accs["M2"].add_patch(s.fire, gt_hw, (p_m2_hw >= m2_tau_star) & v_hw, v_hw, probs=None)
                        if hand_hw is not None:
                            _update_review_acc(cf_rev_accs["M2"], fire=s.fire, pred_hw=(p_m2_hw >= m2_tau_star) & v_hw, hand_hw=hand_hw)

                        nv = int(np.count_nonzero(v_hw))
                        if nv > 0:
                            comb = {**phys_map, **dl_map}
                            x_parts_cf.append(_build_m1_m4_feature_matrix(comb, v_hw, m4_names))
                            v_lens_cf.append(nv)
                            meta_cf.append((s, v_hw, gt_hw, hand_hw))

                    if x_parts_cf:
                        X_batch_cf = np.vstack(x_parts_cf)
                        for lib, tau_m in (("lightgbm", tau_lgb), ("xgboost", tau_xgb)):
                            p_batch_1d = np.clip(
                                _predict_gbdt_compat(outer_m4_models[lib]["model"], lib, X_batch_cf),
                                0.0,
                                1.0,
                            ).astype(np.float32, copy=False)
                            off = 0
                            for (s_cf, v_hw, gt_hw, hand_hw), nv in zip(meta_cf, v_lens_cf):
                                p_1d = p_batch_1d[off : off + nv]
                                off += nv
                                p_hw = np.zeros(v_hw.shape, dtype=np.float32)
                                p_hw[v_hw] = p_1d
                                pred_hw = (p_hw >= tau_m) & v_hw
                                cf_tile_accs[lib].add_patch(s_cf.fire, gt_hw, pred_hw, v_hw, probs=None)
                                p_1d.tofile(cf_p_writers[lib])
                                if hand_hw is not None:
                                    _update_review_acc(cf_rev_accs[lib], fire=s_cf.fire, pred_hw=pred_hw, hand_hw=hand_hw)
                                for mode in cal_modes:
                                    for a in alphas:
                                        cf_rule_triage_accs[(lib, mode, a)].add_patch(
                                            patch_id=str(s_cf.patch_id),
                                            group_id=str(s_cf.fire),
                                            probs=p_hw,
                                            valid_mask=v_hw,
                                            y_true=gt_hw,
                                        )
                                        if hand_hw is not None:
                                            cf_rev_triage_accs[(lib, mode, a)].add_chip(
                                                probs=p_hw,
                                                valid_mask=v_hw,
                                                hand_mask=hand_hw,
                                            )
                        del X_batch_cf

            if b12_pos_n > 0 and b12_neg_n > 0:
                if not ((b12_pos_sum / b12_pos_n) > (b12_neg_sum / b12_neg_n) and (pdl_pos_sum / b12_pos_n) > (pdl_neg_sum / b12_neg_n)):
                    raise RuntimeError(f"CalFire spectral/DL orientation alignment failed on fold {outer_fold}")

            # Release PyTorch models BEFORE low-RAM chunked PR-AUC passes (0 VRAM, <100 MB RAM)
            del loaded_triple_models
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

            for key_name in ("M2", "lightgbm", "xgboost"):
                test_pr_auc[key_name] = compute_exact_pr_auc_from_files(test_y_bin, test_p_bins[key_name])
                test_p_bins[key_name].unlink(missing_ok=True)
            test_y_bin.unlink(missing_ok=True)
            gc.collect()

            for key_name in ("M2", "lightgbm", "xgboost"):
                cf_pr_auc[key_name] = compute_exact_pr_auc_from_files(cf_y_bin, cf_p_bins[key_name])
                cf_p_bins[key_name].unlink(missing_ok=True)
            cf_y_bin.unlink(missing_ok=True)
            gc.collect()

        finally:
            for p_tmp in (test_y_bin, cf_y_bin, *test_p_bins.values(), *cf_p_bins.values()):
                p_tmp.unlink(missing_ok=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 7. Assemble serialized fold Phase 2-4 and Phase 5 M5a payloads atomically
        m2_eval = m2_test_acc.evaluate_tiles()
        m4_evals = {lib: m4_test_accs[lib].evaluate_tiles() for lib in ("lightgbm", "xgboost")}

        p234_payload = {
            "m2_rows": [
                {
                    "model_stage": "M2",
                    "model_name": "resnet18_unet_3band",
                    "outer_fold": outer_fold,
                    "threshold": float(m2_tau_star),
                    "pr_auc": float(test_pr_auc["M2"]),
                    **{
                        k: m2_eval[k]
                        for k in (
                            "valid_pixels",
                            "gt_fire_pixels",
                            "micro_tp",
                            "micro_fp",
                            "micro_fn",
                            "micro_precision",
                            "micro_recall",
                            "micro_f1",
                            "micro_iou",
                            "scene_macro_f1",
                            "scene_macro_iou",
                            "iou_tiny_1_2px",
                            "iou_small_3_10px",
                            "iou_large_gt_10px",
                        )
                    },
                }
            ],
            "m4_rows": [
                {
                    "model_stage": "M4",
                    "model_name": f"hybrid_unet_20m_{lib}",
                    "outer_fold": outer_fold,
                    "tuned_n_trees": int(outer_m4_models[lib]["tuned_n_trees"]),
                    "threshold": float(outer_m4_models[lib]["tau_star"]),
                    "pr_auc": float(test_pr_auc[lib]),
                    "checkpoint_rel_path": Path(outer_m4_models[lib]["checkpoint_path"]).relative_to(repo_root).as_posix(),
                    **{
                        k: m4_evals[lib][k]
                        for k in (
                            "valid_pixels",
                            "gt_fire_pixels",
                            "micro_tp",
                            "micro_fp",
                            "micro_fn",
                            "micro_precision",
                            "micro_recall",
                            "micro_f1",
                            "micro_iou",
                            "scene_macro_f1",
                            "scene_macro_iou",
                            "iou_tiny_1_2px",
                            "iou_small_3_10px",
                            "iou_large_gt_10px",
                        )
                    },
                }
                for lib in ("lightgbm", "xgboost")
            ],
            "seamlines_rows": [
                _eval_seamlines_row_dict(
                    model_stage="M2",
                    model_name="resnet18_unet_3band",
                    outer_fold=outer_fold,
                    threshold=float(m2_tau_star),
                    acc=sl_m2_acc,
                ),
                *[
                    _eval_seamlines_row_dict(
                        model_stage="M4",
                        model_name=f"hybrid_unet_20m_{lib}",
                        outer_fold=outer_fold,
                        threshold=float(outer_m4_models[lib]["tau_star"]),
                        acc=sl_m4_accs[lib],
                    )
                    for lib in ("lightgbm", "xgboost")
                ],
            ],
            "calfire_rule_rows": [
                {
                    "dataset": "calfire_s2_25fires",
                    "assessment_type": "swir_rule_mask_agreement_not_human_gt",
                    "model_stage": "M2" if key_name == "M2" else "M4",
                    "model_name": "resnet18_unet_3band" if key_name == "M2" else f"hybrid_unet_20m_{key_name}",
                    "outer_fold": outer_fold,
                    "threshold": float(m2_tau_star if key_name == "M2" else outer_m4_models[key_name]["tau_star"]),
                    "calfire_rule_mask_precision": float(ev["micro_precision"]),
                    "calfire_rule_mask_recall": float(ev["micro_recall"]),
                    "calfire_rule_mask_f1": float(ev["micro_f1"]),
                    "calfire_rule_mask_iou": float(ev["micro_iou"]),
                    "calfire_rule_mask_scene_macro_f1": float(ev["scene_macro_f1"]),
                    "calfire_rule_mask_pr_auc": cf_pr_auc[key_name],
                }
                for key_name in ("M2", "lightgbm", "xgboost")
                for ev in (cf_tile_accs[key_name].evaluate_tiles(),)
            ],
            "calfire_review_rows": [
                {
                    "dataset": "calfire_s2_25fires",
                    "assessment_unit": "analyst_review_chip_and_component_units_only",
                    "pixel_human_gt_coverage_claimed": False,
                    "model_stage": "M2" if key_name == "M2" else "M4",
                    "model_name": "resnet18_unet_3band" if key_name == "M2" else f"hybrid_unet_20m_{key_name}",
                    "outer_fold": outer_fold,
                    **_review_metrics_from_counts(cf_rev_accs[key_name]),
                }
                for key_name in ("M2", "lightgbm", "xgboost")
            ],
        }

        fusioka_rows: list[dict[str, Any]] = []
        seamlines_rows: list[dict[str, Any]] = []
        calfire_rule_rows: list[dict[str, Any]] = []
        calfire_review_rows: list[dict[str, Any]] = []
        audit_rows_by_model: dict[str, list[dict[str, Any]]] = {}

        cal_source = "nested_pair_oof_m4_with_3model_blind_m2_ensemble_full_valid_outer_train"
        eval_source = "m4_refit_on_outer_train_with_4model_m2_ensemble"
        mismatch_note = (
            "Calibration predictions come from held-out pairwise nested inner-fold M4_{-k} models "
            "fed by 3-model pairwise M2 ensembles strictly excluding calibration group k; outer_test "
            "and OOD evaluations come from outer_train M4 fed by the 4-model triple M2 ensemble; "
            "spatial dependence and predictor shift mean empirical diagnostics carry no formal finite-sample guarantee."
        )

        for _, mname, lib in M4_MODEL_SPECS:
            run_id = f"m5a_{mname}_{CLEAN_RUN_TAG}_fold{outer_fold}_{cfg_m5_hash[:8]}"
            audit_list: list[dict[str, Any]] = []
            for mode in cal_modes:
                for a in alphas:
                    q_info = quantiles_by_lib[lib][(mode, a)]
                    q0 = float(q_info["q_hat_0"])
                    q1 = float(q_info["q_hat_1"])
                    test_sums = test_triage_accs[(lib, mode, a)].summarize()
                    sl_sums = sl_triage_accs[(lib, mode, a)].summarize()
                    cfr_sums = cf_rule_triage_accs[(lib, mode, a)].summarize()
                    cfv_sum = cf_rev_triage_accs[(lib, mode, a)].summarize()

                    sl_unc = float(sl_sums["pixel_20m"]["uncertain_fraction"])
                    cf_unc = float(cfr_sums["pixel_20m"]["uncertain_fraction"])

                    common_prov = {
                        "config_hash": cfg_m5_hash,
                        "split_manifest_id": split_manifest_id,
                        "metric_contract_version": METRIC_CONTRACT_VERSION,
                        "cal_prediction_source": cal_source,
                        "eval_prediction_source": eval_source,
                        "prediction_source_mismatch_disclosed": True,
                        "prediction_source_mismatch_note": mismatch_note,
                    }

                    for u_name, u_m in test_sums.items():
                        fusioka_rows.append(
                            {
                                "run_id": run_id,
                                "model_name": mname,
                                "outer_fold": outer_fold,
                                "cal_mode": mode,
                                "alpha": a,
                                "q_hat_0": q0,
                                "q_hat_1": q1,
                                "n_cal_total": int(q_info["n_cal_total"]),
                                "n_cal_fire": int(q_info["n_cal_fire"]),
                                "n_cal_nonfire": int(q_info["n_cal_nonfire"]),
                                **common_prov,
                                **u_m,
                            }
                        )
                    for u_name, u_m in sl_sums.items():
                        seamlines_rows.append(
                            {
                                "dataset": "fusioka_seamlines",
                                "has_human_ground_truth": False,
                                "model_name": mname,
                                "outer_fold": outer_fold,
                                "cal_mode": mode,
                                "alpha": a,
                                "q_hat_0": q0,
                                "q_hat_1": q1,
                                **common_prov,
                                **u_m,
                            }
                        )
                    for u_name, u_m in cfr_sums.items():
                        calfire_rule_rows.append(
                            {
                                "dataset": "calfire_s2_25fires",
                                "assessment_type": "swir_rule_mask_agreement_not_human_gt",
                                "model_name": mname,
                                "outer_fold": outer_fold,
                                "cal_mode": mode,
                                "alpha": a,
                                "q_hat_0": q0,
                                "q_hat_1": q1,
                                **common_prov,
                                **u_m,
                            }
                        )
                    calfire_review_rows.append(
                        {
                            "dataset": "calfire_s2_25fires",
                            "model_name": mname,
                            "outer_fold": outer_fold,
                            "cal_mode": mode,
                            "alpha": a,
                            "q_hat_0": q0,
                            "q_hat_1": q1,
                            **common_prov,
                            **cfv_sum,
                        }
                    )
                    audit_list.extend(
                        _build_conformal_audit_rows(
                            run_id=run_id,
                            model_name=mname,
                            outer_fold=outer_fold,
                            cal_mode=mode,
                            alpha=a,
                            q_hat_0=q0,
                            q_hat_1=q1,
                            eval_summaries=test_sums,
                            seamline_uncertain_fraction=sl_unc,
                            calfire_uncertain_fraction=cf_unc,
                        )
                    )
            audit_rows_by_model[mname] = audit_list

        m5a_payload = {
            "fusioka_rows": fusioka_rows,
            "seamlines_rows": seamlines_rows,
            "calfire_rule_rows": calfire_rule_rows,
            "calfire_review_rows": calfire_review_rows,
            "audit_rows_by_model": audit_rows_by_model,
        }

        # Clean up temporary fold .pth / score files BEFORE writing fold{f}_complete.json so audit verifies clean tmp dir
        shutil.rmtree(tmp_dir, ignore_errors=True)

        cal_cids = sorted({str(r["cluster_id"]) for r in outer_train_recs if int(r["valid_pixels"]) > 0})
        cal_tids = sorted({str(r["tile_id"]) for r in outer_train_recs if int(r["valid_pixels"]) > 0})
        cal_pids_sample = [str(r["patch_id"]) for r in outer_train_recs if int(r["valid_pixels"]) > 0]

        comp_payload = {
            "completed_at": utc_now_iso(),
            "outer_fold": outer_fold,
            "clean_rebuild_tag": CLEAN_RUN_TAG,
            "split_manifest_id": split_manifest_id,
            "cfg_m2_hash": cfg_m2_hash,
            "cfg_m4_hash": cfg_m4_hash,
            "cfg_m5_hash": cfg_m5_hash,
            "stage1_epochs": int(epochs),
            "nested_val_checkpoint_isolation": True,
            "fixed_epoch_no_val_leakage": True,
            "discrete_d4_only": True,
            "nested_oof_tree_count_isolation": True,
            "d03_sampling_isolated": True,
            "zero_outer_test_leakage": True,
            "zero_seamlines_leakage": True,
            "zero_calfire_leakage": True,
            "cal_population_pixels": int(streamed_valid_px),
            "cal_cluster_ids": cal_cids,
            "cal_tile_ids": cal_tids,
            "cal_sample_patch_ids": sorted(cal_pids_sample),
            "m2_tau_star": float(m2_tau_star),
            "nested_cal_models": nested_cal_meta,
            "artifacts": artifact_records,
        }

        for obj, path_out in (
            (p234_payload, rebuild_dir / f"fold{outer_fold}_phase234_metrics.json"),
            (m5a_payload, rebuild_dir / f"fold{outer_fold}_m5a_results.json"),
            (comp_payload, comp_path),
        ):
            tmp_j = path_out.with_name(f".{path_out.name}.tmp")
            tmp_j.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp_j, path_out)

        _log(f"Fold {outer_fold} verified and persisted cleanly -> {comp_path}", log_path)
    finally:
        for leftover in tmp_dir.glob("*.f64.bin"):
            leftover.unlink(missing_ok=True)


def run_clean_nested_rebuild(
    *,
    root: Path = REPO_ROOT,
    cfg_m2: dict[str, Any] | None = None,
    cfg_m4: dict[str, Any] | None = None,
    cfg_m5: dict[str, Any] | None = None,
    db_path: Path | None = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    epochs: int | None = None,
    patch_records: Sequence[dict[str, Any]] | None = None,
    seamlines_samples: Sequence[Any] | None = None,
    calfire_samples: Sequence[Any] | None = None,
    encoder_weights: str | None = "DEFAULT",
    seamlines_expected_shape: tuple[int, int, int] = (256, 256, 3),
    calfire_expected_shape: tuple[int, int, int] = (512, 512, 3),
) -> dict[str, Any]:
    """Build verified leak-free Stage-1+Stage-2 predictors and full-population M5a fold results."""
    root = Path(root)
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 4)))
    if cfg_m2 is None:
        cfg_m2 = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    if cfg_m4 is None:
        cfg_m4 = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")
    if cfg_m5 is None:
        cfg_m5 = load_config(root / "configs" / "m5_uq_xai.yaml", root / "configs" / "base.yaml")
    if db_path is None:
        db_path = resolve_repo_path(cfg_m5["paths"]["registry_db"], repo_root=root)

    tables_dir = resolve_repo_path(cfg_m5["paths"]["tables_dir"], repo_root=root)
    logs_dir = resolve_repo_path(cfg_m5["paths"]["logs_dir"], repo_root=root)
    rebuild_dir = tables_dir / CLEAN_REBUILD_SUBDIR
    log_path = logs_dir / "phase5_clean_v2_rebuild.log"

    manifest_id = str(cfg_m5["splits"]["split_manifest_id"])
    manifest_path = tables_dir / f"split_manifest_{manifest_id}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if patch_records is not None:
        audit_split_manifest(
            manifest,
            locked_pairs=manifest.get("locked_close_pairs", []),
            expected_num_clusters=len(manifest["cluster_to_fold"]),
            expected_num_folds=len(set(manifest["cluster_to_fold"].values())),
            min_macro_holdout_km=0.0,
        )
        records = [dict(r) for r in patch_records]
    else:
        audit_split_manifest(
            manifest,
            locked_pairs=cfg_m5["splits"]["locked_close_pairs"],
            expected_num_clusters=int(cfg_m5["splits"]["num_clusters"]),
            expected_num_folds=int(cfg_m5["splits"]["num_folds"]),
            min_macro_holdout_km=float(cfg_m5["splits"]["macro_regional_holdout_km"]),
        )
        patch_df = build_or_load_fusioka_patch_index(cfg_m2, manifest=manifest, repo_root=root)
        records = patch_df.to_dict(orient="records")

    sl_samples = list(seamlines_samples) if seamlines_samples is not None else _discover_seamlines_samples(root)
    cf_samples = (
        list(calfire_samples)
        if calfire_samples is not None
        else _discover_calfire_test_samples(root)[0]
    )

    exp_epochs = int(epochs) if epochs is not None else int(cfg_m2["training"]["epochs"])
    if encoder_weights == "DEFAULT":
        enc_w: str | None = cfg_m2["architecture"].get("encoder_weights")
    else:
        enc_w = encoder_weights

    norm_prov = compute_nested_normalization_stats(
        patch_records=records,
        manifest=manifest,
        cfg_m2=cfg_m2,
        repo_root=root,
        out_json_path=rebuild_dir / "nested_normalization_provenance.json",
        log_path=log_path,
    )

    _log(
        f"Starting clean nested rebuild (folds={list(folds)}, stage1_epochs={exp_epochs}, encoder_weights={enc_w})",
        log_path,
    )
    for f in folds:
        _process_single_outer_fold(
            outer_fold=int(f),
            fusioka_records=records,
            manifest=manifest,
            norm_prov=norm_prov,
            seamlines_samples=sl_samples,
            calfire_samples=cf_samples,
            cfg_m2=cfg_m2,
            cfg_m4=cfg_m4,
            cfg_m5=cfg_m5,
            repo_root=root,
            epochs=exp_epochs,
            encoder_weights=enc_w,
            log_path=log_path,
            seamlines_expected_shape=seamlines_expected_shape,
            calfire_expected_shape=calfire_expected_shape,
        )

    return {"status": "rebuild_ready", "rebuild_dir": str(rebuild_dir), "folds": [int(f) for f in folds]}
