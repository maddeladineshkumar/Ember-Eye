"""Stage-1 M2 (ResNet18-UNet) training, inner-4-fold OOF spatial priors, and 4-model ensemble."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.special import expit
from torch.utils.data import DataLoader

from src.data.datasets import (
    CalFireTestDataset,
    FusiokaS2Dataset,
    SeamlinesDataset,
)
from src.data.normalization import (
    STAT_PROFILE_FUSIOKA_3BAND,
    build_or_load_fusioka_patch_index,
    load_fold_normalization_stats,
    run_fold_normalization,
)
from src.data.registry import (
    audit_registry,
    init_registry,
    upsert_experiment_run,
    utc_now_iso,
)
from src.data.splits import audit_split_manifest
from src.eval.metrics import (
    METRIC_CONTRACT_VERSION,
    SIZE_BINS,
    StreamingLogitFloat16AP,
    StreamingThresholdSweep,
    TileMetricsAccumulator,
)
from src.utils.config import REPO_ROOT, _deep_merge, compute_config_hash, load_config, resolve_repo_path
from src.utils.preflight import inspect_hardware

_WIDE_TAIL_TAUS: np.ndarray = np.round(
    np.concatenate([np.linspace(0.951, 0.999, 49, dtype=np.float64), np.array([0.9995, 0.9999], dtype=np.float64)]),
    6,
)

DL_SPATIAL_FEATURE_NAMES: tuple[str, ...] = (
    "p_dl",
    "dl_logit",
    "h_dl_entropy",
    "p_dl_3x3_mean",
    "p_dl_9x9_max",
)


class FocalTverskyLoss(nn.Module):
    """Float32 Focal + Tversky hybrid loss masking `NO_DATA == 0` pixels."""

    def __init__(
        self,
        *,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        tversky_gamma: float = 0.75,
        focal_weight: float = 0.5,
        tversky_weight: float = 0.5,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_gamma = float(tversky_gamma)
        self.focal_weight = float(focal_weight)
        self.tversky_weight = float(tversky_weight)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = logits.float()
        if z.ndim == 4 and z.shape[1] == 1:
            z = z.squeeze(1)
        y = targets.float()
        if y.ndim == 4 and y.shape[1] == 1:
            y = y.squeeze(1)
        if z.shape != y.shape:
            raise ValueError(f"Logits shape {z.shape} != targets shape {y.shape}")

        if valid_mask is not None:
            m = valid_mask.float()
            if m.ndim == 4 and m.shape[1] == 1:
                m = m.squeeze(1)
            if m.shape != z.shape:
                raise ValueError(f"valid_mask shape {m.shape} != logits shape {z.shape}")
        else:
            m = torch.ones_like(z, dtype=torch.float32)

        z_safe = torch.where(m > 0.5, z, torch.zeros_like(z))
        y_safe = torch.where(m > 0.5, y, torch.zeros_like(y))
        bce = F.binary_cross_entropy_with_logits(z_safe, y_safe, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = y_safe * self.focal_alpha + (1.0 - y_safe) * (1.0 - self.focal_alpha)
        focal_map = alpha_t * ((1.0 - pt) ** self.focal_gamma) * bce * m
        valid_denom = m.sum().clamp(min=1.0)
        l_focal = focal_map.sum() / valid_denom

        p = torch.sigmoid(z_safe)
        tp = (p * y_safe * m).sum()
        fp = (p * (1.0 - y_safe) * m).sum()
        fn = ((1.0 - p) * y_safe * m).sum()
        ti = tp / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.eps)
        l_ft = torch.clamp(1.0 - ti, min=self.eps) ** self.tversky_gamma

        loss = self.focal_weight * l_focal + self.tversky_weight * l_ft
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite FocalTverskyLoss encountered: {loss.item()}")
        return loss


class BCEDiceLoss(nn.Module):
    """Float32 BCE + Dice ablation loss masking `NO_DATA == 0` pixels."""

    def __init__(self, *, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = logits.float()
        if z.ndim == 4 and z.shape[1] == 1:
            z = z.squeeze(1)
        y = targets.float()
        if y.ndim == 4 and y.shape[1] == 1:
            y = y.squeeze(1)
        if z.shape != y.shape:
            raise ValueError(f"Logits shape {z.shape} != targets shape {y.shape}")

        if valid_mask is not None:
            m = valid_mask.float()
            if m.ndim == 4 and m.shape[1] == 1:
                m = m.squeeze(1)
            if m.shape != z.shape:
                raise ValueError(f"valid_mask shape {m.shape} != logits shape {z.shape}")
        else:
            m = torch.ones_like(z, dtype=torch.float32)

        z_safe = torch.where(m > 0.5, z, torch.zeros_like(z))
        y_safe = torch.where(m > 0.5, y, torch.zeros_like(y))
        l_bce = (F.binary_cross_entropy_with_logits(z_safe, y_safe, reduction="none") * m).sum() / m.sum().clamp(
            min=1.0
        )
        p = torch.sigmoid(z_safe) * m
        ym = y_safe * m
        inter = (p * ym).sum()
        dice = (2.0 * inter + self.eps) / (p.sum() + ym.sum() + self.eps)
        l_dice = 1.0 - dice
        loss = 0.5 * l_bce + 0.5 * l_dice
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite BCEDiceLoss encountered: {loss.item()}")
        return loss


def build_m2_loss(cfg: dict[str, Any]) -> nn.Module:
    """Construct `FocalTverskyLoss` or `BCEDiceLoss` from M2 YAML config."""
    loss_cfg = cfg["loss"]
    eps = float(cfg["bands"]["eps"])
    name = str(loss_cfg["name"])
    if name == "focal_tversky":
        return FocalTverskyLoss(
            tversky_alpha=float(loss_cfg["tversky_alpha"]),
            tversky_beta=float(loss_cfg["tversky_beta"]),
            tversky_gamma=float(loss_cfg["tversky_gamma"]),
            focal_weight=float(loss_cfg["focal_weight"]),
            tversky_weight=float(loss_cfg["tversky_weight"]),
            focal_alpha=float(loss_cfg["focal_alpha"]),
            focal_gamma=float(loss_cfg["focal_gamma"]),
            eps=eps,
        )
    if name == "bce_plus_dice":
        return BCEDiceLoss(eps=eps)
    raise ValueError(f"Unsupported M2 loss name: {name!r}")


def build_m2_model(
    *,
    encoder_name: str = "resnet18",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """Build standard Stage-1 `ResNet18-UNet` via `segmentation_models_pytorch`."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=int(in_channels),
        classes=int(classes),
    )


def compute_dl_spatial_from_logits(
    logits_hw: np.ndarray,
    valid_mask_hw: np.ndarray,
    *,
    prob_clip: float = 1e-7,
) -> dict[str, np.ndarray]:
    """Compute all 5 `dl_spatial` maps at full patch resolution from single-model logits."""
    z = np.asarray(logits_hw, dtype=np.float32)
    v = np.asarray(valid_mask_hw, dtype=bool)
    if z.ndim != 2 or z.shape != v.shape:
        raise ValueError(f"Expected matching 2D logits/valid_mask shapes, got {z.shape} vs {v.shape}")
    if v.any() and not np.isfinite(z[v]).all():
        raise ValueError("Non-finite logits encountered on valid pixels")

    p_dl = expit(z.astype(np.float64)).astype(np.float32)
    p_clip = np.clip(p_dl.astype(np.float64), prob_clip, 1.0 - prob_clip)
    h_dl_entropy = (-(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))).astype(
        np.float32
    )

    p_for_ops = np.where(v, p_dl, np.float32(0.0))
    p_dl_3x3_mean = uniform_filter(p_for_ops, size=3, mode="reflect").astype(np.float32)
    p_dl_9x9_max = maximum_filter(p_for_ops, size=9, mode="reflect").astype(np.float32)

    out = {
        "p_dl": np.ascontiguousarray(p_dl, dtype=np.float32),
        "dl_logit": np.ascontiguousarray(z, dtype=np.float32),
        "h_dl_entropy": np.ascontiguousarray(h_dl_entropy, dtype=np.float32),
        "p_dl_3x3_mean": np.ascontiguousarray(p_dl_3x3_mean, dtype=np.float32),
        "p_dl_9x9_max": np.ascontiguousarray(p_dl_9x9_max, dtype=np.float32),
    }
    for k, arr in out.items():
        if v.any() and not np.isfinite(arr[v]).all():
            raise ValueError(f"Non-finite values in dl_spatial feature {k}")
    return out


def compute_dl_spatial_from_ensemble_probs(
    mean_prob_hw: np.ndarray,
    valid_mask_hw: np.ndarray,
    *,
    prob_clip: float = 1e-7,
    logit_prob_min: float = 1e-25,
    logit_prob_max: float = 1.0 - 1e-15,
) -> dict[str, np.ndarray]:
    """Compute all 5 `dl_spatial` maps at full resolution from 4-model mean probability."""
    p_dl = np.asarray(mean_prob_hw, dtype=np.float32)
    v = np.asarray(valid_mask_hw, dtype=bool)
    if p_dl.ndim != 2 or p_dl.shape != v.shape:
        raise ValueError(
            f"Expected matching 2D prob/valid_mask shapes, got {p_dl.shape} vs {v.shape}"
        )
    if v.any() and not np.isfinite(p_dl[v]).all():
        raise ValueError("Non-finite probabilities encountered on valid pixels")

    p_clip_logit = np.clip(p_dl.astype(np.float64), logit_prob_min, logit_prob_max)
    dl_logit = np.log(p_clip_logit / (1.0 - p_clip_logit)).astype(np.float32)
    p_clip = np.clip(p_dl.astype(np.float64), prob_clip, 1.0 - prob_clip)
    h_dl_entropy = (-(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))).astype(
        np.float32
    )

    p_for_ops = np.where(v, p_dl, np.float32(0.0))
    p_dl_3x3_mean = uniform_filter(p_for_ops, size=3, mode="reflect").astype(np.float32)
    p_dl_9x9_max = maximum_filter(p_for_ops, size=9, mode="reflect").astype(np.float32)

    out = {
        "p_dl": np.ascontiguousarray(p_dl, dtype=np.float32),
        "dl_logit": np.ascontiguousarray(dl_logit, dtype=np.float32),
        "h_dl_entropy": np.ascontiguousarray(h_dl_entropy, dtype=np.float32),
        "p_dl_3x3_mean": np.ascontiguousarray(p_dl_3x3_mean, dtype=np.float32),
        "p_dl_9x9_max": np.ascontiguousarray(p_dl_9x9_max, dtype=np.float32),
    }
    for k, arr in out.items():
        if v.any() and not np.isfinite(arr[v]).all():
            raise ValueError(f"Non-finite values in ensemble dl_spatial feature {k}")
    return out


def _sample_unique_indices(rng: np.random.Generator, n_total: int, k: int) -> np.ndarray:
    """Exact uniform sampling without replacement of `k` integers from `[0, n_total)` in `O(min(k, n-k))` RAM."""
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= n_total:
        return np.arange(n_total, dtype=np.int64)
    if k > n_total // 2:
        if n_total <= 2_000_000:
            return np.sort(rng.choice(n_total, size=k, replace=False).astype(np.int64))
        drop = _sample_unique_indices(rng, n_total, n_total - k)
        keep_mask = np.ones(n_total, dtype=bool)
        keep_mask[drop] = False
        return np.nonzero(keep_mask)[0].astype(np.int64)

    selected: set[int] = set()
    while len(selected) < k:
        need = k - len(selected)
        batch_size = min(max(need * 2, 1024), 500_000)
        draws = rng.integers(0, n_total, size=batch_size, dtype=np.int64)
        for val in draws.tolist():
            if val not in selected:
                selected.add(val)
                if len(selected) == k:
                    break
    return np.sort(np.fromiter(selected, dtype=np.int64, count=k))


def plan_d03_patch_samples(
    patch_records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    outer_fold: int = 0,
    background_ratio_per_pos: int = 20,
    hard_clutter_fraction: float = 0.50,
) -> dict[str, Any]:
    """Deterministically select per-patch `D-03` pixel offsets without allocating full-corpus arrays."""
    ordered = sorted(
        (r for r in patch_records if int(r["valid_pixels"]) > 0),
        key=lambda r: str(r["patch_id"]),
    )
    if not ordered:
        raise ValueError("No valid outer_train patches available for D-03 sampling")

    hard_counts = np.array([int(r["hard_clutter_pixels"]) for r in ordered], dtype=np.int64)
    ord_counts = np.array([int(r["ordinary_bg_pixels"]) for r in ordered], dtype=np.int64)
    pos_counts = np.array([int(r["fire_pixels"]) for r in ordered], dtype=np.int64)

    n_pos = int(pos_counts.sum())
    n_hard_avail = int(hard_counts.sum())
    n_ord_avail = int(ord_counts.sum())
    if n_pos <= 0:
        raise ValueError("Cannot run D-03 sampling with 0 positive fire pixels")

    n_neg_target = min(int(background_ratio_per_pos) * n_pos, n_hard_avail + n_ord_avail)
    n_hard_target = int(round(hard_clutter_fraction * n_neg_target))
    n_ord_target = n_neg_target - n_hard_target

    if n_hard_avail < n_hard_target:
        n_hard_target = n_hard_avail
        n_ord_target = min(n_neg_target - n_hard_target, n_ord_avail)
    elif n_ord_avail < n_ord_target:
        n_ord_target = n_ord_avail
        n_hard_target = min(n_neg_target - n_ord_target, n_hard_avail)

    sampling_seed = int(seed) + int(outer_fold)
    rng = np.random.default_rng(sampling_seed)
    hard_global = _sample_unique_indices(rng, n_hard_avail, n_hard_target)
    ord_global = _sample_unique_indices(rng, n_ord_avail, n_ord_target)

    def _map_global_to_local(
        global_idx: np.ndarray,
        counts: np.ndarray,
    ) -> dict[str, np.ndarray]:
        if global_idx.size == 0:
            return {}
        cumsum = np.cumsum(counts)
        starts = cumsum - counts
        p_indices = np.searchsorted(cumsum, global_idx, side="right")
        local_offsets = global_idx - starts[p_indices]
        by_patch: dict[str, list[int]] = {}
        for p_i, loc in zip(p_indices.tolist(), local_offsets.tolist()):
            pid = str(ordered[p_i]["patch_id"])
            by_patch.setdefault(pid, []).append(int(loc))
        return {pid: np.asarray(locs, dtype=np.int64) for pid, locs in by_patch.items()}

    return {
        "sampling_seed": sampling_seed,
        "n_pos": n_pos,
        "n_hard_clutter": n_hard_target,
        "n_ordinary_bg": n_ord_target,
        "n_hard_available": n_hard_avail,
        "n_ordinary_available": n_ord_avail,
        "hard_offsets_by_patch": _map_global_to_local(hard_global, hard_counts),
        "ord_offsets_by_patch": _map_global_to_local(ord_global, ord_counts),
    }


def query_gpu_temperature_c() -> float | None:
    """Query current GPU temperature in Celsius via `nvidia-smi`, or `None` if unavailable."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        first_line = res.stdout.strip().splitlines()[0].strip()
        return float(first_line)
    except Exception:
        return None


def guard_gpu_temperature(
    *,
    max_gpu_temp_c: float = 82.0,
    cool_target_temp_c: float = 76.0,
    poll_interval_sec: float = 5.0,
    max_wait_sec: float = 300.0,
    context: str = "",
) -> dict[str, Any]:
    """Pause execution cleanly if GPU temperature exceeds `max_gpu_temp_c` until cooled."""
    temp = query_gpu_temperature_c()
    if temp is None or temp < max_gpu_temp_c:
        return {"temp_c": temp, "cooled": False, "waited_sec": 0.0}

    t0 = time.monotonic()
    print(
        f"[ThermalGuard]{' ' + context if context else ''} GPU temp {temp:.1f}C >= "
        f"{max_gpu_temp_c:.1f}C; pausing until <= {cool_target_temp_c:.1f}C..."
    )
    while temp is not None and temp > cool_target_temp_c:
        if (time.monotonic() - t0) >= max_wait_sec:
            print(f"[ThermalGuard] Max wait {max_wait_sec:.0f}s reached at {temp:.1f}C; resuming.")
            break
        time.sleep(poll_interval_sec)
        temp = query_gpu_temperature_c()
    waited = round(time.monotonic() - t0, 2)
    print(f"[ThermalGuard] Resuming after {waited:.1f}s at {temp}C.")
    return {"temp_c": temp, "cooled": True, "waited_sec": waited}


def _set_deterministic_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate_inner_val(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool,
) -> tuple[float, float]:
    """Compute streaming `inner_val` loss and micro F1@0.50 with constant memory."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    tp = 0
    fp = 0
    fn = 0
    with torch.inference_mode():
        for batch in val_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            v = batch["valid_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(x)
            loss = criterion(logits, y, v)
            total_loss += float(loss.item())
            n_batches += 1

            z = logits.squeeze(1).float()
            pred = (torch.sigmoid(z) >= 0.50) & v
            gt = (y > 0.5) & v
            tp += int((pred & gt).sum().item())
            fp += int((pred & (~gt)).sum().item())
            fn += int(((~pred) & gt).sum().item())

    avg_loss = total_loss / max(n_batches, 1)
    denom = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom) if denom > 0 else 1.0
    return float(avg_loss), float(f1)


def _evaluate_inner_val_rich(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool,
) -> dict[str, Any]:
    """Compute streaming `inner_val` loss, F1@0.50, float16-logit AP, and scene-macro sweep."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    tp = 0
    fp = 0
    fn = 0
    ap_meter = StreamingLogitFloat16AP()
    sweeper = StreamingThresholdSweep(grid_min=0.05, grid_max=0.95, grid_steps=181)
    with torch.inference_mode():
        for batch in val_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            v = batch["valid_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(x)
            loss = criterion(logits, y, v)
            total_loss += float(loss.item())
            n_batches += 1

            z = logits.squeeze(1).float()
            pred = (torch.sigmoid(z) >= 0.50) & v
            gt = (y > 0.5) & v
            tp += int((pred & gt).sum().item())
            fp += int((pred & (~gt)).sum().item())
            fn += int(((~pred) & gt).sum().item())

            z_np = z.cpu().numpy()
            v_np = batch["valid_mask"].numpy().astype(bool)
            gt_np = (batch["mask"].numpy() > 0.5) & v_np
            p_np = expit(z_np.astype(np.float64)).astype(np.float32)
            tids = batch["tile_id"]

            if v_np.any():
                ap_meter.add_logits(gt_np[v_np], z_np[v_np])
            for i in range(len(tids)):
                sweeper.add_patch(str(tids[i]), gt_np[i], p_np[i], v_np[i])

    avg_loss = total_loss / max(n_batches, 1)
    denom = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom) if denom > 0 else 1.0
    ap_val = ap_meter.finalize()
    curve = sweeper.curve_summary()
    idx_05 = int(round((0.50 - 0.05) / 0.005))
    return {
        "val_loss": float(avg_loss),
        "val_f1_05": float(f1),
        "val_ap": float(ap_val) if ap_val is not None else None,
        "val_scene_macro_f1_05": float(curve["scene_macro_f1"][idx_05]),
        "val_scene_macro_f1_best": float(curve["best_scene_macro_f1"]),
        "val_best_tau": float(curve["best_tau"]),
    }


def _select_objective_score(val_metrics: dict[str, Any], metric_key: str) -> float:
    if metric_key == "val_f1_05":
        return float(val_metrics["val_f1_05"])
    if metric_key == "val_ap":
        val = val_metrics.get("val_ap")
        return float(val) if val is not None else float(val_metrics["val_f1_05"])
    if metric_key == "val_scene_macro_f1_best":
        return float(val_metrics["val_scene_macro_f1_best"])
    if metric_key == "val_scene_macro_f1_05":
        return float(val_metrics["val_scene_macro_f1_05"])
    raise ValueError(f"Unsupported checkpoint metric {metric_key!r}")


def train_single_inner_model(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    cfg: dict[str, Any],
    checkpoint_path: Path,
    meta_path: Path,
    outer_fold: int,
    inner_fold: int,
    seed: int,
    epochs: int,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    encoder_weights: str | None = "imagenet",
    repo_root: Path = REPO_ROOT,
    max_gpu_temp_c: float = 82.0,
    cool_target_temp_c: float = 76.0,
    val_every_n_epochs: int = 2,
    config_hash: str = "",
    checkpoint_metric: str = "val_f1_05",
    extra_checkpoint_specs: dict[str, tuple[str, Path]] | None = None,
    rich_val_metrics: bool = False,
    extra_train_dataset_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train one inner-fold M2 `ResNet18-UNet` and save its verified `best.pth` + metadata."""
    valid_metrics = {"val_f1_05", "val_ap", "val_scene_macro_f1_best", "val_scene_macro_f1_05"}
    if checkpoint_metric not in valid_metrics:
        raise ValueError(f"Unknown checkpoint_metric={checkpoint_metric!r}; expected one of {sorted(valid_metrics)}")
    for spec_tag, (spec_metric, _) in (extra_checkpoint_specs or {}).items():
        if spec_metric not in valid_metrics:
            raise ValueError(f"Unknown metric {spec_metric!r} for extra checkpoint {spec_tag!r}")

    train_cfg = cfg["training"]
    aug_cfg = cfg["augmentations"]
    arch_cfg = cfg["architecture"]

    inner_seed = int(seed) + int(outer_fold) * 100 + int(inner_fold)
    _set_deterministic_seeds(inner_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_active = bool(use_amp and device.type == "cuda")

    train_ds = FusiokaS2Dataset(
        train_records,
        mean,
        std,
        cfg=cfg,
        repo_root=repo_root,
        augment=True,
        random_horizontal_flip=bool(aug_cfg.get("random_horizontal_flip", True)),
        random_vertical_flip=bool(aug_cfg.get("random_vertical_flip", True)),
        random_rot90=bool(aug_cfg.get("random_rot90", True)),
        balanced_sampling=(str(train_cfg.get("patch_sampling", "")) == "balanced_1pos_to_3bg_clutter"),
        neg_ratio=3,
        hard_clutter_fraction=0.50,
        seed=inner_seed,
        return_aux=False,
        **(extra_train_dataset_kwargs or {}),
    )
    val_ds = FusiokaS2Dataset(
        val_records,
        mean,
        std,
        cfg=cfg,
        repo_root=repo_root,
        augment=False,
        balanced_sampling=False,
        return_aux=False,
    )

    model = build_m2_model(
        encoder_name=str(arch_cfg["encoder_name"]),
        encoder_weights=encoder_weights,
        in_channels=int(arch_cfg["in_channels"]),
        classes=int(arch_cfg["classes"]),
    ).to(device)
    criterion = build_m2_loss(cfg)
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

    val_loader = DataLoader(
        val_ds,
        batch_size=max(batch_size * 2, 32),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = checkpoint_path.with_suffix(".pth.tmp")
    best_val_f1 = -1.0
    best_primary_score = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []
    t_start = time.monotonic()
    use_rich_val = bool(rich_val_metrics or extra_checkpoint_specs or checkpoint_metric != "val_f1_05")
    extra_trackers: dict[str, dict[str, Any]] = {}
    for spec_tag, (spec_metric, spec_path) in (extra_checkpoint_specs or {}).items():
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        extra_trackers[spec_tag] = {
            "metric_key": spec_metric,
            "path": spec_path,
            "tmp_path": spec_path.with_suffix(".pth.tmp"),
            "best_score": -1.0,
            "best_val_loss": float("inf"),
            "best_epoch": 0,
            "best_val_f1_05": -1.0,
        }
    train_loader: DataLoader | None = None

    try:
        for epoch in range(int(epochs)):
            if epoch > 0 and epoch % 10 == 0 and device.type == "cuda":
                guard_gpu_temperature(
                    max_gpu_temp_c=max_gpu_temp_c,
                    cool_target_temp_c=cool_target_temp_c,
                    context=f"outer{outer_fold}/inner{inner_fold}/ep{epoch}",
                )

            train_ds.set_epoch(epoch)
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=False,  # sample_balanced_epoch_patches already deterministically shuffles per epoch
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
                persistent_workers=False,
                drop_last=False,
            )

            model.train()
            ep_loss = 0.0
            n_steps = 0
            for batch in train_loader:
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
            del train_loader
            train_loader = None

            scheduler.step()
            avg_train_loss = ep_loss / max(n_steps, 1)

            should_val = (
                epoch == 0
                or epoch >= (int(epochs) - 5)
                or ((epoch + 1) % max(int(val_every_n_epochs), 1) == 0)
            )
            val_loss: float | None = None
            val_f1: float | None = None
            val_metrics: dict[str, Any] | None = None
            if should_val:
                if use_rich_val:
                    val_metrics = _evaluate_inner_val_rich(
                        model, val_loader, criterion, device, use_amp=amp_active
                    )
                    val_loss = float(val_metrics["val_loss"])
                    val_f1 = float(val_metrics["val_f1_05"])
                    primary_score = _select_objective_score(val_metrics, checkpoint_metric)
                else:
                    val_loss, val_f1 = _evaluate_inner_val(
                        model, val_loader, criterion, device, use_amp=amp_active
                    )
                    val_metrics = {"val_loss": val_loss, "val_f1_05": val_f1}
                    primary_score = val_f1

                improved = (primary_score > best_primary_score + 1e-12) or (
                    abs(primary_score - best_primary_score) <= 1e-12 and val_loss < best_val_loss
                )
                extra_improved: list[str] = []
                for spec_tag, trk in extra_trackers.items():
                    sc = _select_objective_score(val_metrics, str(trk["metric_key"]))
                    if (
                        trk["best_epoch"] == 0
                        or (sc > float(trk["best_score"]) + 1e-12)
                        or (abs(sc - float(trk["best_score"])) <= 1e-12 and val_loss < float(trk["best_val_loss"]))
                    ):
                        extra_improved.append(spec_tag)

                state_fp16: dict[str, torch.Tensor] | None = None
                if improved or best_epoch == 0 or extra_improved:
                    state_fp16 = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}

                if improved or best_epoch == 0:
                    assert state_fp16 is not None
                    best_primary_score = primary_score
                    best_val_f1 = val_f1
                    best_val_loss = val_loss
                    best_epoch = epoch + 1
                    torch.save(
                        {
                            "state_dict": state_fp16,
                            "outer_fold": int(outer_fold),
                            "inner_fold": int(inner_fold),
                            "epoch": best_epoch,
                            "checkpoint_metric": checkpoint_metric,
                            "best_score": best_primary_score,
                            "val_f1_05": best_val_f1,
                            "val_loss": best_val_loss,
                            "seed": inner_seed,
                        },
                        tmp_ckpt,
                    )
                    os.replace(tmp_ckpt, checkpoint_path)

                for spec_tag in extra_improved:
                    assert state_fp16 is not None
                    trk = extra_trackers[spec_tag]
                    sc = _select_objective_score(val_metrics, str(trk["metric_key"]))
                    trk["best_score"] = float(sc)
                    trk["best_val_loss"] = float(val_loss)
                    trk["best_epoch"] = epoch + 1
                    trk["best_val_f1_05"] = float(val_f1)
                    torch.save(
                        {
                            "state_dict": state_fp16,
                            "outer_fold": int(outer_fold),
                            "inner_fold": int(inner_fold),
                            "epoch": epoch + 1,
                            "checkpoint_metric": str(trk["metric_key"]),
                            "best_score": float(sc),
                            "val_f1_05": float(val_f1),
                            "val_loss": float(val_loss),
                            "seed": inner_seed,
                        },
                        trk["tmp_path"],
                    )
                    os.replace(trk["tmp_path"], trk["path"])

            hist_row: dict[str, Any] = {
                "epoch": epoch + 1,
                "train_loss": round(avg_train_loss, 6),
                "val_loss": round(val_loss, 6) if val_loss is not None else None,
                "val_f1_05": round(val_f1, 6) if val_f1 is not None else None,
                "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            }
            if val_metrics is not None and use_rich_val:
                hist_row["val_ap"] = round(float(val_metrics["val_ap"]), 6) if val_metrics.get("val_ap") is not None else None
                hist_row["val_scene_macro_f1_05"] = round(float(val_metrics["val_scene_macro_f1_05"]), 6)
                hist_row["val_scene_macro_f1_best"] = round(float(val_metrics["val_scene_macro_f1_best"]), 6)
                hist_row["val_best_tau"] = round(float(val_metrics["val_best_tau"]), 4)
            history.append(hist_row)

        elapsed = round(time.monotonic() - t_start, 2)
        meta: dict[str, Any] = {
            "config_hash": str(config_hash),
            "outer_fold": int(outer_fold),
            "inner_fold": int(inner_fold),
            "seed": inner_seed,
            "epochs": int(epochs),
            "checkpoint_metric": checkpoint_metric,
            "best_epoch": int(best_epoch),
            "best_score": float(best_primary_score),
            "best_val_f1_05": float(best_val_f1),
            "best_val_loss": float(best_val_loss),
            "n_train_valid_patches": len(train_ds.all_records),
            "n_train_epoch_patches": len(train_ds),
            "n_val_valid_patches": len(val_ds),
            "elapsed_sec": elapsed,
            "checkpoint_path": str(checkpoint_path),
            "history_tail": history[-5:],
            "history": history,
        }
        if extra_trackers:
            meta["extra_checkpoints"] = {
                spec_tag: {
                    "metric_key": str(trk["metric_key"]),
                    "best_epoch": int(trk["best_epoch"]),
                    "best_score": float(trk["best_score"]),
                    "best_val_loss": float(trk["best_val_loss"]),
                    "best_val_f1_05": float(trk["best_val_f1_05"]),
                    "checkpoint_path": str(trk["path"]),
                }
                for spec_tag, trk in extra_trackers.items()
            }
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    finally:
        if tmp_ckpt.is_file():
            tmp_ckpt.unlink()
        for trk in extra_trackers.values():
            if Path(trk["tmp_path"]).is_file():
                Path(trk["tmp_path"]).unlink()
        del model, optimizer, scheduler, scaler, train_loader, val_loader, train_ds, val_ds
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    print(
        f"[M2][fold={outer_fold} inner={inner_fold}] done in {elapsed:.1f}s | "
        f"best_ep={best_epoch}/{epochs} val_f1@0.5={best_val_f1:.4f} val_loss={best_val_loss:.4f}"
    )
    return meta


def _load_model_from_checkpoint(
    ckpt_path: Path,
    *,
    cfg: dict[str, Any],
    device: torch.device,
) -> nn.Module:
    arch_cfg = cfg["architecture"]
    model = build_m2_model(
        encoder_name=str(arch_cfg["encoder_name"]),
        encoder_weights=None,
        in_channels=int(arch_cfg["in_channels"]),
        classes=int(arch_cfg["classes"]),
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = {k: v.float() for k, v in payload["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def _merge_d04_and_tail_curves(d04_curve: dict[str, Any], tail_curve: dict[str, Any]) -> dict[str, Any]:
    """Merge standard D-04 [0.05, 0.95] and tail [0.951, 0.9999] sweep summaries cleanly."""
    taus = list(d04_curve["taus"]) + list(tail_curve["taus"])
    smf1 = list(d04_curve["scene_macro_f1"]) + list(tail_curve["scene_macro_f1"])
    prec = list(d04_curve["micro_precision"]) + list(tail_curve["micro_precision"])
    rec = list(d04_curve["micro_recall"]) + list(tail_curve["micro_recall"])
    f1 = list(d04_curve["micro_f1"]) + list(tail_curve["micro_f1"])
    zf = None
    if d04_curve["zero_fire_tile_fp_rate"] is not None and tail_curve["zero_fire_tile_fp_rate"] is not None:
        zf = list(d04_curve["zero_fire_tile_fp_rate"]) + list(tail_curve["zero_fire_tile_fp_rate"])
    arr = np.asarray(smf1, dtype=np.float64)
    max_score = float(arr.max())
    tied = [float(taus[i]) for i in range(len(taus)) if arr[i] >= max_score - 1e-12]
    min_dist = min(abs(t - 0.50) for t in tied)
    closest = [t for t in tied if abs(t - 0.50) <= min_dist + 1e-12]
    best_tau = float(min(closest))
    return {
        "taus": taus,
        "scene_macro_f1": smf1,
        "micro_precision": prec,
        "micro_recall": rec,
        "micro_f1": f1,
        "zero_fire_tile_fp_rate": zf,
        "zero_fire_tile_valid_pixels": int(d04_curve["zero_fire_tile_valid_pixels"]),
        "positive_scene_count": int(d04_curve["positive_scene_count"]),
        "zero_fire_scene_count": int(d04_curve["zero_fire_scene_count"]),
        "best_tau": best_tau,
        "best_scene_macro_f1": float(max_score),
    }


def _extract_curve_point(curve: dict[str, Any], target_tau: float) -> dict[str, Any]:
    taus = np.asarray(curve["taus"], dtype=np.float64)
    idx = int(np.argmin(np.abs(taus - float(target_tau))))
    zf_list = curve.get("zero_fire_tile_fp_rate")
    return {
        "threshold": float(taus[idx]),
        "scene_macro_f1": float(curve["scene_macro_f1"][idx]),
        "micro_precision": float(curve["micro_precision"][idx]),
        "micro_recall": float(curve["micro_recall"][idx]),
        "micro_f1": float(curve["micro_f1"][idx]),
        "zero_fire_tile_fp_rate": float(zf_list[idx]) if zf_list is not None else None,
    }


def _generate_outer_train_oof_and_tune_threshold(
    *,
    outer_fold: int,
    outer_train_records: Sequence[dict[str, Any]],
    inner_cluster_map: dict[str, int],
    inner_ckpt_paths: dict[int, Path],
    mean: np.ndarray,
    std: np.ndarray,
    cfg: dict[str, Any],
    oof_parquet_path: Path | None,
    repo_root: Path,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    save_oof_parquet: bool = True,
) -> dict[str, Any]:
    """Stream `outer_train` through each patch's SINGLE held-out inner model for OOF + tau*."""
    inf_cfg = cfg["inference"]["oof_threshold_tuning"]
    seed = int(cfg["project"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_active = bool(use_amp and device.type == "cuda")

    if save_oof_parquet:
        sampling_plan = plan_d03_patch_samples(
            outer_train_records,
            seed=seed,
            outer_fold=outer_fold,
            background_ratio_per_pos=20,
            hard_clutter_fraction=0.50,
        )
        hard_offsets_map: dict[str, np.ndarray] = sampling_plan["hard_offsets_by_patch"]
        ord_offsets_map: dict[str, np.ndarray] = sampling_plan["ord_offsets_by_patch"]
    else:
        sampling_plan = {
            "sampling_seed": seed + outer_fold,
            "n_pos": 0,
            "n_hard_clutter": 0,
            "n_ordinary_bg": 0,
        }
        hard_offsets_map = {}
        ord_offsets_map = {}

    sweeper = StreamingThresholdSweep(
        grid_min=float(inf_cfg["grid_min"]),
        grid_max=float(inf_cfg["grid_max"]),
        grid_steps=int(inf_cfg["grid_steps"]),
    )
    tail_sweeper = StreamingThresholdSweep(taus_override=_WIDE_TAIL_TAUS)
    oof_ap_meter = StreamingLogitFloat16AP()

    records_by_inner: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    rec_by_pid: dict[str, dict[str, Any]] = {}
    for rec in outer_train_records:
        if int(rec["valid_pixels"]) <= 0:
            continue
        cid = str(rec["cluster_id"])
        in_f = int(inner_cluster_map[cid])
        records_by_inner[in_f].append(rec)
        rec_by_pid[str(rec["patch_id"])] = rec

    sampled_chunks: list[pd.DataFrame] = []
    inner_oof_counts: dict[int, dict[str, int]] = {}
    model_name = str(cfg["model_name"])

    for inner_fold in sorted(records_by_inner):
        sub_recs = sorted(records_by_inner[inner_fold], key=lambda r: str(r["patch_id"]))
        if not sub_recs:
            raise RuntimeError(f"Zero validation patches in outer={outer_fold}, inner={inner_fold}")

        # Verify strict inner OOF isolation: every cluster in sub_recs must equal inner_fold.
        for r in sub_recs:
            if int(inner_cluster_map[str(r["cluster_id"])]) != inner_fold:
                raise RuntimeError("Inner-fold OOF isolation breach detected!")

        model = _load_model_from_checkpoint(inner_ckpt_paths[inner_fold], cfg=cfg, device=device)
        ds = FusiokaS2Dataset(
            sub_recs,
            mean,
            std,
            cfg=cfg,
            repo_root=repo_root,
            augment=False,
            balanced_sampling=False,
            return_aux=bool(save_oof_parquet),
        )
        loader = DataLoader(
            ds,
            batch_size=max(batch_size * 2, 32),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )

        oof_patches = 0
        oof_rows = 0
        source_model_id = f"{model_name}_fold{outer_fold}_inner{inner_fold}"

        with torch.inference_mode():
            for batch in loader:
                x = batch["image"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_active):
                    logits_t = model(x)
                logits_np = logits_t.squeeze(1).float().cpu().numpy()

                masks_np = batch["mask"].numpy()
                valids_np = batch["valid_mask"].numpy()
                clutter_np = batch["hard_clutter_mask"].numpy() if save_oof_parquet else None
                patch_ids = batch["patch_id"]
                tile_ids = batch["tile_id"]
                cluster_ids = batch["cluster_id"] if save_oof_parquet else None

                for i in range(len(patch_ids)):
                    pid = str(patch_ids[i])
                    tid = str(tile_ids[i])
                    z_hw = logits_np[i]
                    v_hw = valids_np[i]
                    gt_hw = masks_np[i] > 0.5

                    if save_oof_parquet:
                        dl_maps = compute_dl_spatial_from_logits(z_hw, v_hw)
                        p_hw = dl_maps["p_dl"]
                    else:
                        if v_hw.any() and not np.isfinite(z_hw[v_hw]).all():
                            raise ValueError("Non-finite logits encountered on valid pixels during OOF")
                        p_hw = expit(z_hw.astype(np.float64)).astype(np.float32)

                    sweeper.add_patch(tid, gt_hw, p_hw, v_hw)
                    tail_sweeper.add_patch(tid, gt_hw, p_hw, v_hw)
                    if v_hw.any():
                        oof_ap_meter.add_logits((gt_hw & v_hw)[v_hw], z_hw[v_hw])

                    if not save_oof_parquet:
                        oof_patches += 1
                        continue

                    assert clutter_np is not None and cluster_ids is not None
                    cid = str(cluster_ids[i])
                    clut_hw = clutter_np[i]

                    # Sample D-03 rows for this patch (100% pos + pre-selected hard/ordinary offsets)
                    pos_mask = v_hw & gt_hw
                    hard_off = hard_offsets_map.get(pid)
                    ord_off = ord_offsets_map.get(pid)

                    sel_rows: list[np.ndarray] = []
                    sel_cols: list[np.ndarray] = []
                    sel_labels: list[np.ndarray] = []
                    sel_strata: list[np.ndarray] = []

                    if pos_mask.any():
                        rr, cc = np.nonzero(pos_mask)
                        sel_rows.append(rr.astype(np.int16))
                        sel_cols.append(cc.astype(np.int16))
                        sel_labels.append(np.ones(rr.size, dtype=np.uint8))
                        sel_strata.append(np.full(rr.size, "fire_pos", dtype=object))

                    if hard_off is not None and hard_off.size > 0:
                        hr, hc = np.nonzero(clut_hw)
                        if hr.size != int(rec_by_pid[pid]["hard_clutter_pixels"]):
                            raise RuntimeError(
                                f"Hard clutter count mismatch on {pid}: {hr.size} vs {rec_by_pid[pid]['hard_clutter_pixels']}"
                            )
                        sel_rows.append(hr[hard_off].astype(np.int16))
                        sel_cols.append(hc[hard_off].astype(np.int16))
                        sel_labels.append(np.zeros(hard_off.size, dtype=np.uint8))
                        sel_strata.append(np.full(hard_off.size, "hard_swir_clutter", dtype=object))

                    if ord_off is not None and ord_off.size > 0:
                        ord_mask = v_hw & (~gt_hw) & (~clut_hw)
                        or_r, or_c = np.nonzero(ord_mask)
                        if or_r.size != int(rec_by_pid[pid]["ordinary_bg_pixels"]):
                            raise RuntimeError(
                                f"Ordinary bg count mismatch on {pid}: {or_r.size} vs {rec_by_pid[pid]['ordinary_bg_pixels']}"
                            )
                        sel_rows.append(or_r[ord_off].astype(np.int16))
                        sel_cols.append(or_c[ord_off].astype(np.int16))
                        sel_labels.append(np.zeros(ord_off.size, dtype=np.uint8))
                        sel_strata.append(np.full(ord_off.size, "ordinary_background", dtype=object))

                    if sel_rows:
                        rr_all = np.concatenate(sel_rows)
                        cc_all = np.concatenate(sel_cols)
                        n_r = int(rr_all.size)
                        chunk_dict: dict[str, Any] = {
                            "patch_id": [pid] * n_r,
                            "tile_id": [tid] * n_r,
                            "cluster_id": [cid] * n_r,
                            "outer_fold": np.full(n_r, outer_fold, dtype=np.int8),
                            "inner_fold": np.full(n_r, inner_fold, dtype=np.int8),
                            "source_model_id": [source_model_id] * n_r,
                            "row": rr_all,
                            "col": cc_all,
                            "label": np.concatenate(sel_labels),
                            "stratum": np.concatenate(sel_strata),
                        }
                        for fname in DL_SPATIAL_FEATURE_NAMES:
                            chunk_dict[fname] = dl_maps[fname][rr_all, cc_all].astype(np.float32)
                        sampled_chunks.append(pd.DataFrame(chunk_dict))
                        oof_rows += n_r

                    oof_patches += 1

        inner_oof_counts[inner_fold] = {"oof_patches": oof_patches, "oof_sampled_rows": oof_rows}
        del model, loader, ds
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    d04_curve = sweeper.curve_summary()
    tail_curve = tail_sweeper.curve_summary()
    wide_curve = _merge_d04_and_tail_curves(d04_curve, tail_curve)
    tau_star = float(d04_curve["best_tau"])
    oof_scene_macro_f1 = float(d04_curve["best_scene_macro_f1"])
    d04_at_tau = _extract_curve_point(d04_curve, tau_star)
    wide_tau_star = float(wide_curve["best_tau"])
    wide_at_tau = _extract_curve_point(wide_curve, wide_tau_star)
    oof_pr_auc = oof_ap_meter.finalize()

    if save_oof_parquet:
        assert oof_parquet_path is not None
        oof_df = pd.concat(sampled_chunks, ignore_index=True)
        for fname in DL_SPATIAL_FEATURE_NAMES:
            if not np.isfinite(oof_df[fname].to_numpy()).all():
                raise RuntimeError(f"Non-finite values in exported OOF feature {fname} for fold {outer_fold}")

        actual_pos = int((oof_df["stratum"] == "fire_pos").sum())
        actual_hard = int((oof_df["stratum"] == "hard_swir_clutter").sum())
        actual_ord = int((oof_df["stratum"] == "ordinary_background").sum())
        if (
            actual_pos != sampling_plan["n_pos"]
            or actual_hard != sampling_plan["n_hard_clutter"]
            or actual_ord != sampling_plan["n_ordinary_bg"]
        ):
            raise AssertionError(
                f"D-03 sampled count mismatch on fold {outer_fold}: "
                f"actual=({actual_pos}, {actual_hard}, {actual_ord}) vs "
                f"planned=({sampling_plan['n_pos']}, {sampling_plan['n_hard_clutter']}, {sampling_plan['n_ordinary_bg']})"
            )

        oof_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        oof_df.to_parquet(oof_parquet_path, index=False, compression="zstd")
        n_total_rows = int(len(oof_df))
        parquet_bytes = int(oof_parquet_path.stat().st_size)
        parquet_path_str: str | None = str(oof_parquet_path)
    else:
        actual_pos = 0
        actual_hard = 0
        actual_ord = 0
        n_total_rows = 0
        parquet_bytes = 0
        parquet_path_str = None

    return {
        "tau_star": tau_star,
        "oof_scene_macro_f1": oof_scene_macro_f1,
        "oof_micro_precision": d04_at_tau["micro_precision"],
        "oof_micro_recall": d04_at_tau["micro_recall"],
        "oof_micro_f1": d04_at_tau["micro_f1"],
        "oof_zero_fire_tile_fp_rate": d04_at_tau["zero_fire_tile_fp_rate"],
        "oof_pr_auc": float(oof_pr_auc) if oof_pr_auc is not None else None,
        "wide_tau_star": wide_tau_star,
        "wide_oof_scene_macro_f1": float(wide_curve["best_scene_macro_f1"]),
        "wide_oof_micro_f1": wide_at_tau["micro_f1"],
        "wide_oof_zero_fire_tile_fp_rate": wide_at_tau["zero_fire_tile_fp_rate"],
        "d04_curve_summary": d04_curve,
        "wide_curve_summary": wide_curve,
        "sampling_seed": int(sampling_plan["sampling_seed"]),
        "n_pos": actual_pos,
        "n_hard_clutter": actual_hard,
        "n_ordinary_bg": actual_ord,
        "n_total_sampled_rows": n_total_rows,
        "oof_parquet_path": parquet_path_str,
        "oof_parquet_bytes": parquet_bytes,
        "inner_oof_counts": inner_oof_counts,
    }


def _evaluate_outer_test_and_export_handoff(
    *,
    outer_fold: int,
    outer_test_records: Sequence[dict[str, Any]],
    inner_ckpt_paths: dict[int, Path],
    mean: np.ndarray,
    std: np.ndarray,
    tau_star: float,
    cfg: dict[str, Any],
    repo_root: Path,
    handoff_dir: Path | None,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    export_external_handoff: bool = True,
) -> dict[str, Any]:
    """Evaluate 4-model ensemble on `outer_test` and save verified logit-space Phase 3-4 handoff."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_active = bool(use_amp and device.type == "cuda")

    models = [_load_model_from_checkpoint(inner_ckpt_paths[k], cfg=cfg, device=device) for k in range(4)]

    def _predict_ensemble_prob_and_logit(x_batch: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        prob_sum: torch.Tensor | None = None
        for m in models:
            with torch.amp.autocast("cuda", enabled=amp_active):
                logits_t = m(x_batch)
            # Accumulate probabilities in float64 to avoid underflow/rounding in extreme tails.
            p_t = torch.sigmoid(logits_t.squeeze(1).double())
            prob_sum = p_t if prob_sum is None else (prob_sum + p_t)
        assert prob_sum is not None
        p_mean = prob_sum / 4.0
        z_ens = torch.logit(p_mean.clamp(1e-25, 1.0 - 1e-15))
        return (
            p_mean.float().cpu().numpy().astype(np.float32),
            z_ens.float().cpu().numpy().astype(np.float32),
        )

    # 1. Outer test (all jointly valid patches; zero-valid patches contribute 0 valid pixels)
    test_ds = FusiokaS2Dataset(
        outer_test_records,
        mean,
        std,
        cfg=cfg,
        repo_root=repo_root,
        augment=False,
        balanced_sampling=False,
        return_aux=False,
    ) if any(int(r.get("valid_pixels", 0)) > 0 for r in outer_test_records) else None

    acc = TileMetricsAccumulator()
    test_handoff_ids: list[str] = []
    test_handoff_logits: list[np.ndarray] = []
    test_verify_meta: list[tuple[str, str, np.ndarray, np.ndarray]] = []

    if test_ds is not None:
        test_loader = DataLoader(
            test_ds,
            batch_size=max(batch_size * 2, 32),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )
        with torch.inference_mode():
            for batch in test_loader:
                x = batch["image"].to(device, non_blocking=True)
                probs_np, logits_np = _predict_ensemble_prob_and_logit(x)
                masks_np = batch["mask"].numpy()
                valids_np = batch["valid_mask"].numpy()
                patch_ids = batch["patch_id"]
                tile_ids = batch["tile_id"]

                for i in range(len(patch_ids)):
                    pid = str(patch_ids[i])
                    tid = str(tile_ids[i])
                    p_hw = probs_np[i]
                    z_hw = logits_np[i]
                    v_hw = valids_np[i]
                    gt_hw = masks_np[i] > 0.5
                    pred_hw = (p_hw >= tau_star) & v_hw
                    acc.add_patch(tid, gt_hw, pred_hw, v_hw, probs=p_hw)
                    if handoff_dir is not None:
                        q_hw = _quantize_logits_to_f16(z_hw)
                        test_handoff_ids.append(pid)
                        test_handoff_logits.append(q_hw)
                        test_verify_meta.append((pid, tid, gt_hw, v_hw))

        del test_loader, test_ds

    if handoff_dir is None or not export_external_handoff:
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    metrics = acc.evaluate_tiles()
    del acc

    handoff_info: dict[str, Any] = {}
    if handoff_dir is not None:
        handoff_dir.mkdir(parents=True, exist_ok=True)
        ot_pq = handoff_dir / f"outer_test_fold{outer_fold}_zdl_f16.parquet"
        ot_idx = handoff_dir / f"outer_test_fold{outer_fold}_zdl_index.json"
        ot_bytes = save_handoff_logit_archive(ot_pq, ot_idx, test_handoff_ids, test_handoff_logits)
        handoff_info["outer_test_parquet"] = str(ot_pq)
        handoff_info["outer_test_index"] = str(ot_idx)
        handoff_info["outer_test_bytes"] = ot_bytes
        handoff_info["outer_test_count"] = len(test_handoff_ids)
        del test_handoff_logits

        # Verify handoff round-trip and dl_spatial reconstruction BEFORE deleting .pth checkpoints.
        loaded_ot_z = load_handoff_logit_archive(ot_pq, ot_idx)
        if set(loaded_ot_z.keys()) != set(test_handoff_ids):
            raise RuntimeError(f"Handoff outer_test key mismatch on fold {outer_fold}")
        acc_check = TileMetricsAccumulator()
        for pid, tid, gt_hw, v_hw in test_verify_meta:
            z_rec = loaded_ot_z[pid]
            dl_rec = compute_dl_spatial_from_logits(z_rec, v_hw)
            p_rec = dl_rec["p_dl"]
            acc_check.add_patch(tid, gt_hw, (p_rec >= tau_star) & v_hw, v_hw, probs=p_rec)
        m_rec = acc_check.evaluate_tiles()
        del loaded_ot_z, acc_check, test_verify_meta
        f1_diff = abs(float(m_rec["micro_f1"]) - float(metrics["micro_f1"]))
        pr_diff = abs(float(m_rec["pr_auc"] or 0.0) - float(metrics["pr_auc"] or 0.0))
        if f1_diff > 2e-3 or pr_diff > 2e-3:
            raise RuntimeError(
                f"Handoff verification failed on fold {outer_fold}: "
                f"micro_f1 diff={f1_diff:.6f}, pr_auc diff={pr_diff:.6f}"
            )
        handoff_info["outer_test_verify_f1_diff"] = float(f1_diff)
        handoff_info["outer_test_verify_pr_auc_diff"] = float(pr_diff)
    del test_handoff_ids

    # 2. Optional Seamlines & CalFire test 4-model ensemble handoff for Phase 4 zero-shot
    if handoff_dir is not None and export_external_handoff:
        seam_ds = SeamlinesDataset(mean, std, cfg=cfg, repo_root=repo_root)
        seam_loader = DataLoader(
            seam_ds,
            batch_size=max(batch_size * 2, 32),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )
        seam_ids: list[str] = []
        seam_logits: list[np.ndarray] = []
        with torch.inference_mode():
            for batch in seam_loader:
                x = batch["image"].to(device, non_blocking=True)
                _, logits_np = _predict_ensemble_prob_and_logit(x)
                q_batch = _quantize_logits_to_f16(logits_np)
                for i, pid in enumerate(batch["patch_id"]):
                    seam_ids.append(str(pid))
                    seam_logits.append(q_batch[i])
        del seam_loader, seam_ds
        seam_pq = handoff_dir / f"seamlines_fold{outer_fold}_zdl_f16.parquet"
        seam_idx = handoff_dir / f"seamlines_fold{outer_fold}_zdl_index.json"
        seam_bytes = save_handoff_logit_archive(seam_pq, seam_idx, seam_ids, seam_logits)
        del seam_logits
        loaded_sl_z = load_handoff_logit_archive(seam_pq, seam_idx)
        if len(loaded_sl_z) != len(seam_ids) or any(not np.isfinite(v).all() for v in loaded_sl_z.values()):
            raise RuntimeError(f"Seamlines handoff verification failed on fold {outer_fold}")
        handoff_info["seamlines_parquet"] = str(seam_pq)
        handoff_info["seamlines_index"] = str(seam_idx)
        handoff_info["seamlines_bytes"] = seam_bytes
        handoff_info["seamlines_count"] = len(seam_ids)
        del loaded_sl_z, seam_ids

        cf_ds = CalFireTestDataset(mean, std, cfg=cfg, repo_root=repo_root, split="test")
        cf_loader = DataLoader(
            cf_ds,
            batch_size=min(max(batch_size, 4), 8),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )
        cf_ids: list[str] = []
        cf_logits: list[np.ndarray] = []
        with torch.inference_mode():
            for batch in cf_loader:
                x = batch["image"].to(device, non_blocking=True)
                _, logits_np = _predict_ensemble_prob_and_logit(x)
                q_batch = _quantize_logits_to_f16(logits_np)
                for i, pid in enumerate(batch["patch_id"]):
                    cf_ids.append(str(pid))
                    cf_logits.append(q_batch[i])
        del cf_loader, cf_ds, models
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        cf_pq = handoff_dir / f"calfire_test_fold{outer_fold}_zdl_f16.parquet"
        cf_idx = handoff_dir / f"calfire_test_fold{outer_fold}_zdl_index.json"
        cf_bytes = save_handoff_logit_archive(cf_pq, cf_idx, cf_ids, cf_logits)
        del cf_logits
        loaded_cf_z = load_handoff_logit_archive(cf_pq, cf_idx)
        if len(loaded_cf_z) != len(cf_ids) or any(not np.isfinite(v).all() for v in loaded_cf_z.values()):
            raise RuntimeError(f"CalFire handoff verification failed on fold {outer_fold}")
        handoff_info["calfire_test_parquet"] = str(cf_pq)
        handoff_info["calfire_test_index"] = str(cf_idx)
        handoff_info["calfire_test_bytes"] = cf_bytes
        handoff_info["calfire_test_count"] = len(cf_ids)
        del loaded_cf_z, cf_ids

    return {
        "metrics": metrics,
        "handoff": handoff_info,
    }


def _quantize_logits_to_f16(
    logits: np.ndarray,
    *,
    exact_abs_threshold: float = 6.0,
    tail_step: float = 0.125,
    max_abs_logit: float = 64.0,
) -> np.ndarray:
    """Quantize logits to float16 with exact representation in `[-exact_abs_threshold, exact_abs_threshold]`
    and unbiased `tail_step` rounding in the tail for high Parquet compression.
    """
    arr_f32 = np.asarray(logits, dtype=np.float32)
    if not np.isfinite(arr_f32).all():
        raise ValueError("Non-finite logits passed to _quantize_logits_to_f16")
    arr_f32 = np.clip(arr_f32, -float(max_abs_logit), float(max_abs_logit))
    tail = np.abs(arr_f32) > float(exact_abs_threshold)
    if tail.any():
        inv_step = 1.0 / float(tail_step)
        arr_f32[tail] = np.round(arr_f32[tail] * inv_step) / inv_step
    return arr_f32.astype(np.float16)


def save_handoff_logit_archive(
    parquet_path: Path,
    index_path: Path,
    patch_ids: Sequence[str],
    logit_arrays: Sequence[np.ndarray],
    *,
    exact_abs_threshold: float = 6.0,
    tail_step: float = 0.125,
    max_abs_logit: float = 64.0,
) -> int:
    """Save stacked `(N, H, W)` ensemble logits in byte-split float16 zstd-6 Parquet.

    Preserves exact float16 logits for `|z| <= exact_abs_threshold` (covering `p in [0.0025, 0.9975]`,
    all thresholds, and fire boundaries without probability underflow) and uses unbiased round-to-nearest
    `tail_step = 0.125` (<= 0.0625 logit error) for `|z| > exact_abs_threshold` so 5-fold handoff stays
    compact (~300-600 MB << 2 GB cap) and keeps `dl_spatial` consistent with OOF training tables.
    """
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if not logit_arrays:
        stacked = np.empty((0, 0, 0), dtype=np.float16)
        shape = [0, 0]
    else:
        stacked = np.stack(
            [
                _quantize_logits_to_f16(
                    a,
                    exact_abs_threshold=exact_abs_threshold,
                    tail_step=tail_step,
                    max_abs_logit=max_abs_logit,
                )
                for a in logit_arrays
            ],
            axis=0,
        )
        shape = [int(stacked.shape[1]), int(stacked.shape[2])]

    u16 = stacked.view(np.uint16).ravel()
    tbl = pa.table(
        {
            "hi": pa.array(((u16 >> 8) & 0xFF).astype(np.uint8), type=pa.uint8()),
            "lo": pa.array((u16 & 0xFF).astype(np.uint8), type=pa.uint8()),
        }
    )
    pq.write_table(tbl, parquet_path, compression="zstd", compression_level=6)
    index_path.write_text(
        json.dumps(
            {
                "format": "logit_f16",
                "patch_ids": [str(p) for p in patch_ids],
                "shape": shape,
                "dtype": "float16",
                "exact_abs_threshold": float(exact_abs_threshold),
                "tail_step": float(tail_step),
                "max_abs_logit": float(max_abs_logit),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return int(parquet_path.stat().st_size) + int(index_path.stat().st_size)


def load_handoff_logit_archive(
    parquet_path: Path,
    index_path: Path,
) -> dict[str, np.ndarray]:
    """Load Phase 3-4 `dl_logit` float32 maps keyed by `patch_id`."""
    meta = json.loads(index_path.read_text(encoding="utf-8"))
    patch_ids = [str(p) for p in meta["patch_ids"]]
    h, w = int(meta["shape"][0]), int(meta["shape"][1])
    if not patch_ids:
        return {}
    if meta.get("format") == "logit_f16":
        tbl = pq.read_table(parquet_path, columns=["hi", "lo"])
        hi = tbl["hi"].to_numpy(zero_copy_only=False).astype(np.uint16, copy=False)
        lo = tbl["lo"].to_numpy(zero_copy_only=False).astype(np.uint16, copy=False)
        u16 = ((hi << 8) | lo).astype(np.uint16, copy=False)
        arr_f16 = u16.view(np.float16).reshape(len(patch_ids), h, w)
        return {pid: arr_f16[i].astype(np.float32) for i, pid in enumerate(patch_ids)}

    # Legacy probability-archive fallback
    tbl = pq.read_table(parquet_path, columns=["p_u16"])
    u16 = tbl["p_u16"].to_numpy(zero_copy_only=False).astype(np.uint16, copy=False)
    p_f32 = u16.view(np.float16).reshape(len(patch_ids), h, w).astype(np.float64)
    p_clip = np.clip(p_f32, 1e-25, 1.0 - 1e-15)
    z_f32 = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
    return {pid: z_f32[i] for i, pid in enumerate(patch_ids)}


def save_handoff_prob_archive(
    parquet_path: Path,
    index_path: Path,
    patch_ids: Sequence[str],
    prob_arrays: Sequence[np.ndarray],
    *,
    exact_threshold: float = 0.02,
) -> int:
    """Save stacked `(N, H, W)` probabilities without underflow by storing `logit_f16`."""
    del exact_threshold  # Preserves full dynamic range via logit_f16 instead of truncating p < 0.02.
    logit_arrays = []
    for arr in prob_arrays:
        p64 = np.clip(np.asarray(arr, dtype=np.float64), 1e-25, 1.0 - 1e-15)
        logit_arrays.append(np.log(p64 / (1.0 - p64)).astype(np.float32))
    return save_handoff_logit_archive(parquet_path, index_path, patch_ids, logit_arrays)


def load_handoff_prob_archive(
    parquet_path: Path,
    index_path: Path,
) -> dict[str, np.ndarray]:
    """Load Phase 3-4 `p_dl` float32 probability maps keyed by `patch_id`."""
    meta = json.loads(index_path.read_text(encoding="utf-8"))
    if meta.get("format") == "logit_f16":
        z_map = load_handoff_logit_archive(parquet_path, index_path)
        return {pid: expit(z.astype(np.float64)).astype(np.float32) for pid, z in z_map.items()}
    patch_ids = [str(p) for p in meta["patch_ids"]]
    h, w = int(meta["shape"][0]), int(meta["shape"][1])
    if not patch_ids:
        return {}
    tbl = pq.read_table(parquet_path, columns=["p_u16"])
    u16 = tbl["p_u16"].to_numpy(zero_copy_only=False).astype(np.uint16, copy=False)
    arr_f16 = u16.view(np.float16).reshape(len(patch_ids), h, w)
    return {pid: arr_f16[i].astype(np.float32) for i, pid in enumerate(patch_ids)}


def _collect_dir_size_mb(root: Path) -> float:
    if not root.exists():
        return 0.0
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 3)


def run_m2_pipeline(
    cfg: dict[str, Any] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    resume: bool = True,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers_override: int | None = None,
    cooldown_inner_sec: float = 8.0,
    cooldown_outer_sec: float = 25.0,
    max_gpu_temp_c: float = 82.0,
    cool_target_temp_c: float = 76.0,
    keep_checkpoints: bool = False,
    export_handoff: bool = True,
    export_external_handoff: bool = True,
    encoder_weights: str | None = "imagenet",
    val_every_n_epochs: int = 2,
    ablation: str | None = None,
    experiment_tag: str | None = None,
    save_oof_parquet: bool = True,
    rich_val_metrics: bool = False,
    checkpoint_metric: str = "val_f1_05",
    extra_train_dataset_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full Phase 2 M2 training, inner-4-fold OOF extraction, evaluation, and cleanup."""
    if cfg is None:
        cfg = load_config("configs/m2_unet.yaml")
    if ablation is not None:
        if ablation not in cfg.get("ablations", {}):
            raise ValueError(f"Unknown M2 ablation {ablation!r}")
        cfg = _deep_merge(cfg, cfg["ablations"][ablation])

    # Cap intra-op CPU threads cleanly for balanced laptop thermal/RAM hygiene.
    torch.set_num_threads(4)

    hw = inspect_hardware(repo_root=repo_root)
    hardware_profile = hw.hardware_profile
    config_hash = compute_config_hash(cfg)
    seed = int(cfg["project"]["seed"])
    paths_cfg = cfg["paths"]
    splits_cfg = cfg["splits"]
    train_cfg = cfg["training"]
    manifest_id = str(splits_cfg["split_manifest_id"])
    num_outer_folds = int(splits_cfg["num_folds"])
    num_inner_folds = int(splits_cfg["inner_num_folds"])

    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    if batch_size_override is not None:
        batch_size = int(batch_size_override)
    elif hardware_profile == "gpu_t4_fp16":
        batch_size = int(train_cfg["batch_size_t4"])
    else:
        batch_size = int(train_cfg["batch_size_small_gpu"])
    num_workers = int(num_workers_override if num_workers_override is not None else train_cfg["num_workers"])
    use_amp = bool(train_cfg["use_amp"] and hw.cuda_available)

    target_folds = list(range(num_outer_folds)) if folds is None else [int(f) for f in folds]
    for f in target_folds:
        if not (0 <= f < num_outer_folds):
            raise ValueError(f"Invalid outer fold {f}")

    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    ckpt_dir = resolve_repo_path(paths_cfg["checkpoints_dir"], repo_root=repo_root)
    preds_dir = resolve_repo_path(paths_cfg["predictions_dir"], repo_root=repo_root)
    logs_dir = resolve_repo_path(paths_cfg["logs_dir"], repo_root=repo_root)
    features_dir = resolve_repo_path(paths_cfg["features_dir"], repo_root=repo_root)
    norm_db_path = resolve_repo_path(paths_cfg["registry_db"], repo_root=repo_root)
    db_path = (
        norm_db_path.parent / "phase_bc_experiments_registry.db"
        if experiment_tag is not None
        else norm_db_path
    )
    handoff_dir = (
        (features_dir / (f"m2_handoff_{experiment_tag}" if experiment_tag is not None else "m2_handoff"))
        if export_handoff
        else None
    )

    tables_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = tables_dir / f"split_manifest_{manifest_id}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit_split_manifest(
        manifest,
        locked_pairs=splits_cfg["locked_close_pairs"],
        expected_num_clusters=int(splits_cfg["num_clusters"]),
        expected_num_folds=num_outer_folds,
        min_macro_holdout_km=float(splits_cfg["macro_regional_holdout_km"]),
    )

    # 1. Ensure fold-isolated normalization stats (15 rows) and patch index exist.
    conn_check = init_registry(norm_db_path)
    try:
        norm_rows_count = int(
            conn_check.execute(
                "SELECT COUNT(*) FROM normalization_stats WHERE stat_profile = ?;",
                (STAT_PROFILE_FUSIOKA_3BAND,),
            ).fetchone()[0]
        )
    finally:
        conn_check.close()

    if norm_rows_count != num_outer_folds * 3:
        print("[M2] Computing fold-isolated 3-band normalization stats (outer_train only)...")
        run_fold_normalization(cfg, repo_root=repo_root)
    patch_df = build_or_load_fusioka_patch_index(cfg, manifest=manifest, repo_root=repo_root)
    all_patch_records = patch_df.to_dict(orient="records")

    model_name = str(cfg["model_name"])
    if ablation is not None:
        model_name = f"{model_name}_{ablation}"
    loss_name = str(cfg["loss"]["name"])
    if experiment_tag is not None:
        exp_tables_dir = tables_dir / "experiments"
        exp_preds_dir = preds_dir / "experiments"
        exp_tables_dir.mkdir(parents=True, exist_ok=True)
        exp_preds_dir.mkdir(parents=True, exist_ok=True)
        artifact_prefix = str(experiment_tag)
        fold_metrics_rel = f"outputs/tables/experiments/{artifact_prefix}_fold_metrics.csv"
        fold_metrics_csv = exp_tables_dir / f"{artifact_prefix}_fold_metrics.csv"
        summary_csv = exp_tables_dir / f"{artifact_prefix}_summary.csv"
        provenance_json = exp_tables_dir / f"{artifact_prefix}_oof_provenance.json"
        active_preds_dir = exp_preds_dir
    else:
        artifact_prefix = "m2" if ablation is None else f"m2_{ablation}"
        fold_metrics_rel = f"outputs/tables/{artifact_prefix}_fold_metrics.csv"
        fold_metrics_csv = resolve_repo_path(fold_metrics_rel, repo_root=repo_root)
        summary_csv = tables_dir / f"{artifact_prefix}_summary.csv"
        provenance_json = tables_dir / f"{artifact_prefix}_oof_provenance.json"
        active_preds_dir = preds_dir
    log_path = logs_dir / f"phase2_{artifact_prefix}_{config_hash[:8]}.log"

    fold_results: dict[int, dict[str, Any]] = {}
    provenance_folds: dict[str, Any] = {}
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        line = f"[{utc_now_iso()}] {msg}"
        print(line)
        log_lines.append(line)
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    def _make_run_id(fold_id: int) -> str:
        prefix = f"{artifact_prefix}_" if experiment_tag is not None else "m2_"
        return f"{prefix}{model_name}_fold{fold_id}_{config_hash[:8]}"

    # Pre-load any already-completed folds when resuming so partial `--folds` runs keep full tables.
    if resume:
        conn_res = init_registry(db_path)
        try:
            db_completed_runs = {
                str(r["run_id"]): str(r["config_hash"])
                for r in conn_res.execute(
                    "SELECT run_id, config_hash FROM experiment_runs WHERE model_stage = 'M2' AND status = 'completed';"
                ).fetchall()
            }
        finally:
            conn_res.close()

        for f_prev in range(num_outer_folds):
            prev_run_id = _make_run_id(f_prev)
            prev_done = ckpt_dir / f"{artifact_prefix}_{loss_name}_fold{f_prev}_done.json"
            prev_oof = active_preds_dir / f"{artifact_prefix}_oof_dl_spatial_fold{f_prev}.parquet"
            oof_ok = True if not save_oof_parquet else prev_oof.is_file()
            if (
                prev_done.is_file()
                and oof_ok
                and db_completed_runs.get(prev_run_id) == config_hash
            ):
                cached_prev = json.loads(prev_done.read_text(encoding="utf-8"))
                if cached_prev.get("config_hash") == config_hash:
                    handoff_ok = True
                    if handoff_dir is not None:
                        ot_p = handoff_dir / f"outer_test_fold{f_prev}_zdl_f16.parquet"
                        ot_i = handoff_dir / f"outer_test_fold{f_prev}_zdl_index.json"
                        handoff_ok = ot_p.is_file() and ot_i.is_file()
                        if export_external_handoff:
                            handoff_ok = handoff_ok and (
                                (handoff_dir / f"seamlines_fold{f_prev}_zdl_f16.parquet").is_file()
                                and (handoff_dir / f"seamlines_fold{f_prev}_zdl_index.json").is_file()
                                and (handoff_dir / f"calfire_test_fold{f_prev}_zdl_f16.parquet").is_file()
                                and (handoff_dir / f"calfire_test_fold{f_prev}_zdl_index.json").is_file()
                            )
                    if handoff_ok:
                        fold_results[f_prev] = cached_prev["fold_metric_row"]
                        provenance_folds[str(f_prev)] = cached_prev["provenance"]

    _log(
        f"Starting M2 ({model_name}, loss={loss_name}, hw={hardware_profile}, "
        f"bs={batch_size}, ep={epochs}, amp={use_amp}, folds={target_folds})"
    )

    for idx_f, outer_fold in enumerate(target_folds):
        fold_done_json = ckpt_dir / f"{artifact_prefix}_{loss_name}_fold{outer_fold}_done.json"
        oof_parquet = active_preds_dir / f"{artifact_prefix}_oof_dl_spatial_fold{outer_fold}.parquet"
        run_id = _make_run_id(outer_fold)

        if resume and outer_fold in fold_results:
            _log(f"Resuming: skipping already-completed outer fold {outer_fold}.")
            continue

        # Record running status safely in SQLite; guaranteed to flip to completed/failed on exit/Ctrl+C.
        conn = init_registry(db_path)
        try:
            upsert_experiment_run(
                conn,
                {
                    "run_id": run_id,
                    "model_stage": "M2",
                    "model_name": model_name,
                    "outer_fold": outer_fold,
                    "status": "running",
                    "config_hash": config_hash,
                    "seed": seed,
                    "hardware_profile": hardware_profile,
                    "split_manifest_id": manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "artifact_path": fold_metrics_rel,
                },
            )
        finally:
            conn.close()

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
            outer_test_recs = [
                r for r in all_patch_records if int(r["outer_fold"]) == outer_fold
            ]

            # Strict cluster disjointness verification
            train_clusters = {str(r["cluster_id"]) for r in outer_train_recs}
            test_clusters = {str(r["cluster_id"]) for r in outer_test_recs}
            if train_clusters & test_clusters:
                raise RuntimeError(f"Outer fold {outer_fold} cluster overlap!")
            if set(inner_cluster_map.keys()) & test_clusters:
                raise RuntimeError(f"Inner split leaked outer_test clusters on fold {outer_fold}!")

            inner_ckpt_paths: dict[int, Path] = {}
            inner_meta: dict[str, Any] = {}

            for inner_fold in range(num_inner_folds):
                ckpt_p = ckpt_dir / f"{artifact_prefix}_{loss_name}_fold{outer_fold}_inner{inner_fold}_best.pth"
                meta_p = ckpt_dir / f"{artifact_prefix}_{loss_name}_fold{outer_fold}_inner{inner_fold}_meta.json"
                inner_ckpt_paths[inner_fold] = ckpt_p

                if resume and ckpt_p.is_file() and meta_p.is_file():
                    m_info = json.loads(meta_p.read_text(encoding="utf-8"))
                    if (
                        int(m_info.get("epochs", -1)) == epochs
                        and m_info.get("config_hash", config_hash) == config_hash
                    ):
                        _log(f"Resuming fold={outer_fold} inner={inner_fold} from {ckpt_p.name}")
                        inner_meta[str(inner_fold)] = m_info
                        continue

                if torch.cuda.is_available():
                    guard_gpu_temperature(
                        max_gpu_temp_c=max_gpu_temp_c,
                        cool_target_temp_c=cool_target_temp_c,
                        context=f"before outer{outer_fold}/inner{inner_fold}",
                    )

                in_train_recs = [
                    r
                    for r in outer_train_recs
                    if int(inner_cluster_map[str(r["cluster_id"])]) != inner_fold
                ]
                in_val_recs = [
                    r
                    for r in outer_train_recs
                    if int(inner_cluster_map[str(r["cluster_id"])]) == inner_fold
                ]

                m_info = train_single_inner_model(
                    in_train_recs,
                    in_val_recs,
                    mean,
                    std,
                    cfg=cfg,
                    checkpoint_path=ckpt_p,
                    meta_path=meta_p,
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
                    config_hash=config_hash,
                    checkpoint_metric=checkpoint_metric,
                    rich_val_metrics=rich_val_metrics,
                    extra_train_dataset_kwargs=extra_train_dataset_kwargs,
                )
                inner_meta[str(inner_fold)] = m_info

                if cooldown_inner_sec > 0.0 and inner_fold < (num_inner_folds - 1):
                    time.sleep(cooldown_inner_sec)

            # Generate outer_train OOF features + tune tau* strictly inside outer_train
            oof_res = _generate_outer_train_oof_and_tune_threshold(
                outer_fold=outer_fold,
                outer_train_records=outer_train_recs,
                inner_cluster_map=inner_cluster_map,
                inner_ckpt_paths=inner_ckpt_paths,
                mean=mean,
                std=std,
                cfg=cfg,
                oof_parquet_path=oof_parquet,
                repo_root=repo_root,
                batch_size=batch_size,
                num_workers=num_workers,
                use_amp=use_amp,
                save_oof_parquet=save_oof_parquet,
            )
            tau_star = float(oof_res["tau_star"])
            _log(
                f"Fold {outer_fold} OOF done: tau*={tau_star:.3f}, "
                f"oof_scene_macro_f1={oof_res['oof_scene_macro_f1']:.4f}, "
                f"sampled_rows={oof_res['n_total_sampled_rows']} ({oof_res['oof_parquet_bytes'] / 1024**2:.2f} MB)"
            )

            # Evaluate 4-model probability mean on outer_test + export Phase 3-4 handoff
            eval_res = _evaluate_outer_test_and_export_handoff(
                outer_fold=outer_fold,
                outer_test_records=outer_test_recs,
                inner_ckpt_paths=inner_ckpt_paths,
                mean=mean,
                std=std,
                tau_star=tau_star,
                cfg=cfg,
                repo_root=repo_root,
                handoff_dir=handoff_dir,
                batch_size=batch_size,
                num_workers=num_workers,
                use_amp=use_amp,
                export_external_handoff=export_external_handoff,
            )
            m = eval_res["metrics"]
            _log(
                f"Fold {outer_fold} outer_test: micro_f1={m['micro_f1']:.4f}, "
                f"scene_macro_f1={m['scene_macro_f1']:.4f}, pr_auc={m['pr_auc']:.4f}, "
                f"tiny_iou={m['iou_tiny_1_2px']}, zf_fpr={m['zero_fire_tile_fp_rate']}"
            )

            fold_row = {
                "run_id": run_id,
                "model_stage": "M2",
                "model_name": model_name,
                "loss_name": loss_name,
                "outer_fold": outer_fold,
                "split_manifest_id": manifest_id,
                "metric_contract_version": METRIC_CONTRACT_VERSION,
                "threshold": tau_star,
                "threshold_selection_method": "inner_cluster_4fold_oof_scene_macro_f1",
                "tuning_split": "outer_train",
                "oof_scene_macro_f1": oof_res["oof_scene_macro_f1"],
                "oof_micro_f1": oof_res.get("oof_micro_f1"),
                "oof_pr_auc": oof_res.get("oof_pr_auc"),
                "oof_zero_fire_tile_fp_rate": oof_res.get("oof_zero_fire_tile_fp_rate"),
                "wide_tau_star": oof_res.get("wide_tau_star"),
                "wide_oof_scene_macro_f1": oof_res.get("wide_oof_scene_macro_f1"),
                **{k: v for k, v in m.items() if k != "metric_contract_version"},
            }
            prov_entry = {
                "outer_fold": outer_fold,
                "stat_profile": STAT_PROFILE_FUSIOKA_3BAND,
                "normalization_computed_from_split": "outer_train",
                "oof_protocol": (
                    "single_held_out_inner_model_for_outer_train_"
                    "vs_4model_prob_mean_for_outer_test_and_ood"
                ),
                "zero_in_sample_predictions": True,
                "zero_outer_test_in_oof": True,
                "inner_models": inner_meta,
                "oof_export": oof_res,
                "handoff_export": eval_res["handoff"],
            }
            fold_results[outer_fold] = fold_row
            provenance_folds[str(outer_fold)] = prov_entry

            # Incrementally persist fold_metrics_csv and SQLite completed row BEFORE writing done marker.
            pd.DataFrame([fold_results[f] for f in sorted(fold_results)]).to_csv(
                fold_metrics_csv, index=False
            )

            conn = init_registry(db_path)
            try:
                upsert_experiment_run(
                    conn,
                    {
                        "run_id": run_id,
                        "model_stage": "M2",
                        "model_name": model_name,
                        "outer_fold": outer_fold,
                        "status": "completed",
                        "config_hash": config_hash,
                        "seed": seed,
                        "hardware_profile": hardware_profile,
                        "split_manifest_id": manifest_id,
                        "metric_contract_version": METRIC_CONTRACT_VERSION,
                        "threshold": tau_star,
                        "threshold_selection_method": "inner_cluster_4fold_oof_scene_macro_f1",
                        "tuning_split": "outer_train",
                        "micro_precision": m["micro_precision"],
                        "micro_recall": m["micro_recall"],
                        "micro_f1": m["micro_f1"],
                        "micro_iou": m["micro_iou"],
                        "scene_macro_f1": m["scene_macro_f1"],
                        "scene_macro_iou": m["scene_macro_iou"],
                        "pr_auc": m["pr_auc"],
                        "iou_tiny_1_2px": m["iou_tiny_1_2px"],
                        "iou_small_3_10px": m["iou_small_3_10px"],
                        "iou_large_gt_10px": m["iou_large_gt_10px"],
                        "seamline_fp_rate": None,
                        "calfire_rule_mask_f1": None,
                        "calfire_rule_mask_iou": None,
                        "calfire_review_chip_agreement": None,
                        "calfire_review_component_agreement": None,
                        "artifact_path": fold_metrics_rel,
                        "created_at": utc_now_iso(),
                    },
                )
            finally:
                conn.close()

            fold_done_json.write_text(
                json.dumps(
                    {
                        "config_hash": config_hash,
                        "fold_metric_row": fold_row,
                        "provenance": prov_entry,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

            # Remove this fold's temporary .pth files only AFTER OOF, handoff, CSV, and DB are committed.
            if not keep_checkpoints:
                for pth in inner_ckpt_paths.values():
                    if pth.is_file():
                        pth.unlink()
                _log(f"Fold {outer_fold} temporary inner .pth checkpoints cleaned after verification.")

        except BaseException:
            conn = init_registry(db_path)
            try:
                upsert_experiment_run(
                    conn,
                    {
                        "run_id": run_id,
                        "model_stage": "M2",
                        "model_name": model_name,
                        "outer_fold": outer_fold,
                        "status": "failed",
                        "config_hash": config_hash,
                        "seed": seed,
                        "hardware_profile": hardware_profile,
                        "split_manifest_id": manifest_id,
                        "metric_contract_version": METRIC_CONTRACT_VERSION,
                        "artifact_path": fold_metrics_rel,
                    },
                )
            finally:
                conn.close()
            raise

        if cooldown_outer_sec > 0.0 and idx_f < (len(target_folds) - 1):
            _log(f"Cooldown pause {cooldown_outer_sec:.1f}s before next outer fold...")
            time.sleep(cooldown_outer_sec)

    # Export fold metrics CSV & summary CSV
    if not fold_results:
        raise RuntimeError("No outer folds were evaluated or loaded; cannot write summary metrics.")
    ordered_rows = [fold_results[f] for f in sorted(fold_results)]
    fold_df = pd.DataFrame(ordered_rows)
    fold_df.to_csv(fold_metrics_csv, index=False)

    # Compute pooled micro sums across evaluated folds cleanly from micro TP/FP/FN/TN
    tot_tp = int(fold_df["micro_tp"].sum())
    tot_fp = int(fold_df["micro_fp"].sum())
    tot_fn = int(fold_df["micro_fn"].sum())
    tot_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    tot_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    tot_f1 = (2 * tot_tp) / (2 * tot_tp + tot_fp + tot_fn) if (2 * tot_tp + tot_fp + tot_fn) > 0 else 1.0
    tot_iou = tot_tp / (tot_tp + tot_fp + tot_fn) if (tot_tp + tot_fp + tot_fn) > 0 else 1.0

    summary_row: dict[str, Any] = {
        "model_stage": "M2",
        "model_name": model_name,
        "loss_name": loss_name,
        "split_manifest_id": manifest_id,
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "n_folds": len(fold_df),
        "fold_mean_threshold": float(fold_df["threshold"].mean()),
        "fold_mean_micro_precision": float(fold_df["micro_precision"].mean()),
        "fold_mean_micro_recall": float(fold_df["micro_recall"].mean()),
        "fold_mean_micro_f1": float(fold_df["micro_f1"].mean()),
        "fold_std_micro_f1": float(fold_df["micro_f1"].std(ddof=1)) if len(fold_df) > 1 else 0.0,
        "fold_mean_micro_iou": float(fold_df["micro_iou"].mean()),
        "fold_mean_scene_macro_f1": float(fold_df["scene_macro_f1"].dropna().mean()),
        "fold_std_scene_macro_f1": float(fold_df["scene_macro_f1"].dropna().std(ddof=1)) if len(fold_df) > 1 else 0.0,
        "fold_mean_scene_macro_iou": float(fold_df["scene_macro_iou"].dropna().mean()),
        "fold_mean_pr_auc": float(fold_df["pr_auc"].dropna().mean()),
        "fold_mean_iou_tiny_1_2px": float(fold_df["iou_tiny_1_2px"].dropna().mean()),
        "fold_mean_iou_small_3_10px": float(fold_df["iou_small_3_10px"].dropna().mean()),
        "fold_mean_iou_large_gt_10px": float(fold_df["iou_large_gt_10px"].dropna().mean()),
        "fold_mean_zero_fire_tile_fp_rate": (
            float(fold_df["zero_fire_tile_fp_rate"].dropna().mean())
            if len(fold_df["zero_fire_tile_fp_rate"].dropna())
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
        btp = int(fold_df[f"tp_{b}"].sum())
        bfp = int(fold_df[f"fp_{b}"].sum())
        bfn = int(fold_df[f"fn_{b}"].sum())
        summary_row[f"pooled_iou_{b}"] = float(btp / (btp + bfp + bfn)) if (btp + bfp + bfn) > 0 else None

    pd.DataFrame([summary_row]).to_csv(summary_csv, index=False)

    # Verify handoff files & delete temporary .pth checkpoints to satisfy < 200 MB outputs budget
    if not keep_checkpoints:
        # Remove temporary best.pth / .tmp checkpoints after verifying fold outputs & handoff
        for pth in ckpt_dir.glob(f"{artifact_prefix}_{loss_name}_*.pth*"):
            if pth.is_file():
                pth.unlink()
        _log("Deleted temporary M2 .pth checkpoints after OOF & Phase 3-4 handoff verification.")

    outputs_dir = resolve_repo_path(paths_cfg["outputs_dir"], repo_root=repo_root)
    outputs_size_mb = _collect_dir_size_mb(outputs_dir)
    logs_size_mb = _collect_dir_size_mb(logs_dir)
    features_size_mb = _collect_dir_size_mb(features_dir)

    provenance_payload = {
        "model_stage": "M2",
        "model_name": model_name,
        "loss_name": loss_name,
        "config_hash": config_hash,
        "seed": seed,
        "hardware_profile": hardware_profile,
        "split_manifest_id": manifest_id,
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "outputs_total_mb": outputs_size_mb,
        "logs_total_mb": logs_size_mb,
        "features_total_mb": features_size_mb,
        "folds": provenance_folds,
    }
    provenance_json.write_text(json.dumps(provenance_payload, indent=2, sort_keys=True), encoding="utf-8")

    conn = init_registry(db_path)
    try:
        reg_audit = audit_registry(conn, repo_root=repo_root, require_empty_normalization_stats=False)
    finally:
        conn.close()

    return {
        "fold_metrics_csv": str(fold_metrics_csv),
        "summary_csv": str(summary_csv),
        "provenance_json": str(provenance_json),
        "outputs_total_mb": outputs_size_mb,
        "logs_total_mb": logs_size_mb,
        "features_total_mb": features_size_mb,
        "registry_audit": reg_audit,
        "summary": summary_row,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage-1 M2 ResNet18-UNet training and OOF export.")
    parser.add_argument("--config", type=str, default="configs/m2_unet.yaml")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="Outer folds (default 0..4)")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--cooldown-inner", type=float, default=8.0)
    parser.add_argument("--cooldown-outer", type=float, default=25.0)
    parser.add_argument("--max-gpu-temp", type=float, default=82.0)
    parser.add_argument("--cool-target-temp", type=float, default=76.0)
    parser.add_argument("--keep-checkpoints", action="store_true", default=False)
    parser.add_argument("--export-handoff", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--export-external-handoff", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--ablation", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = run_m2_pipeline(
        cfg,
        folds=args.folds,
        resume=args.resume,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        num_workers_override=args.num_workers,
        cooldown_inner_sec=args.cooldown_inner,
        cooldown_outer_sec=args.cooldown_outer,
        max_gpu_temp_c=args.max_gpu_temp,
        cool_target_temp_c=args.cool_target_temp,
        keep_checkpoints=args.keep_checkpoints,
        export_handoff=args.export_handoff,
        export_external_handoff=args.export_external_handoff,
        val_every_n_epochs=args.val_every,
        ablation=args.ablation,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
