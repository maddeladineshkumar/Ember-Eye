"""Epsilon-safe native 20 m SWIR physics, saturation, and local contrast/texture feature extraction."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from scipy.ndimage import correlate, laplace, maximum_filter

from src.data.radiometry import RadiometryResult
from src.utils.config import load_config

DL_SPATIAL_FEATURES: tuple[str, ...] = (
    "p_dl",
    "dl_logit",
    "h_dl_entropy",
    "p_dl_3x3_mean",
    "p_dl_9x9_max",
)

SWIR_PHYSICS_FEATURES: tuple[str, ...] = (
    "b12_swir2",
    "b11_swir1",
    "b8a_nir",
    "swir_ratio_12_11",
    "swir_nir_ratio_12_8a",
    "swir_diff_12_11",
    "swir_nir_diff_12_8a",
    "sat_swir",
)

LOCAL_CONTRAST_TEXTURE_FEATURES: tuple[str, ...] = (
    "b12_local_contrast_15x15",
    "ratio_12_8a_local_contrast_15x15",
    "b12_3x3_max",
    "b12_grad_energy",
    "b12_laplacian_energy",
)

M1_FEATURE_NAMES: tuple[str, ...] = SWIR_PHYSICS_FEATURES + LOCAL_CONTRAST_TEXTURE_FEATURES
M4_FEATURE_NAMES: tuple[str, ...] = (
    DL_SPATIAL_FEATURES + SWIR_PHYSICS_FEATURES + LOCAL_CONTRAST_TEXTURE_FEATURES
)

_CENTRAL_DIFF_KX = np.array([[-0.5, 0.0, 0.5]], dtype=np.float32)
_CENTRAL_DIFF_KY = np.array([[-0.5], [0.0], [0.5]], dtype=np.float32)


def resolve_feature_schema(
    cfg_m4: dict[str, Any] | None = None,
    cfg_m1: dict[str, Any] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Load and validate exact M1 (13) and M4 (18) feature names/order from YAML configs."""
    if cfg_m4 is None:
        cfg_m4 = load_config("configs/m4_hybrid.yaml")
    if cfg_m1 is None:
        cfg_m1 = load_config("configs/m1_tabular.yaml")

    groups = cfg_m4["features"]["groups"]
    dl_cols = tuple(str(x) for x in groups["dl_spatial"])
    swir_cols = tuple(str(x) for x in groups["swir_physics"])
    tex_cols = tuple(str(x) for x in groups["local_contrast_texture"])

    if dl_cols != DL_SPATIAL_FEATURES:
        raise ValueError(f"dl_spatial config mismatch: {dl_cols} vs {DL_SPATIAL_FEATURES}")
    if swir_cols != SWIR_PHYSICS_FEATURES:
        raise ValueError(f"swir_physics config mismatch: {swir_cols} vs {SWIR_PHYSICS_FEATURES}")
    if tex_cols != LOCAL_CONTRAST_TEXTURE_FEATURES:
        raise ValueError(
            f"local_contrast_texture config mismatch: {tex_cols} vs {LOCAL_CONTRAST_TEXTURE_FEATURES}"
        )

    m4_cols = dl_cols + swir_cols + tex_cols
    m1_groups = list(cfg_m1["feature_groups"])
    m1_cols = tuple(str(c) for g in m1_groups for c in groups[g])
    if m1_cols != M1_FEATURE_NAMES:
        raise ValueError(f"M1 feature schema mismatch: {m1_cols} vs {M1_FEATURE_NAMES}")
    if len(m1_cols) != 13 or len(m4_cols) != 18:
        raise ValueError(f"Unexpected feature counts: M1={len(m1_cols)}, M4={len(m4_cols)}")

    return {
        "dl_spatial": dl_cols,
        "swir_physics": swir_cols,
        "local_contrast_texture": tex_cols,
        "M1": m1_cols,
        "M4": m4_cols,
    }


def fast_median_2d(arr: np.ndarray, *, size: int = 15, strip_rows: int = 32) -> np.ndarray:
    """Compute exact reflect-padded (`mode='reflect'` half-sample symmetric) 2D median on CPU.

    Produces bit-for-bit identical results to `scipy.ndimage.median_filter(arr, size=size, mode='reflect')`
    while avoiding `O(k^2 log k^2)` full sorting via strip-cache-friendly `np.partition`.
    """
    if size < 1 or size % 2 == 0:
        raise ValueError(f"Median filter window size must be a positive odd integer, got {size}")
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array for fast_median_2d, got shape {a.shape}")
    if size == 1:
        return a.copy()

    h, w = a.shape
    pad = size // 2
    if h < pad + 1 or w < pad + 1:
        # Handle tiny synthetic test arrays cleanly via scipy-exact symmetric extension.
        from scipy.ndimage import median_filter

        return median_filter(a, size=size, mode="reflect").astype(np.float32, copy=False)

    padded = np.pad(a, pad_width=pad, mode="symmetric")
    win = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    k_mid = (size * size) // 2
    out = np.empty((h, w), dtype=np.float32)
    for r0 in range(0, h, strip_rows):
        r1 = min(r0 + strip_rows, h)
        blk = win[r0:r1].reshape(r1 - r0, w, size * size)
        out[r0:r1] = np.partition(blk, k_mid, axis=-1)[:, :, k_mid]
    return out


def _symmetric_pad_torch_4d(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Half-sample symmetric reflection pad matching `scipy.ndimage` `mode='reflect'`."""
    h, w = x.shape[-2], x.shape[-1]
    if h <= pad or w <= pad:
        raise ValueError(f"Input spatial shape {(h, w)} too small for direct pad={pad}")
    idx_h = torch.cat(
        [
            torch.arange(pad - 1, -1, -1, device=x.device),
            torch.arange(h, device=x.device),
            torch.arange(h - 1, h - 1 - pad, -1, device=x.device),
        ]
    )
    idx_w = torch.cat(
        [
            torch.arange(pad - 1, -1, -1, device=x.device),
            torch.arange(w, device=x.device),
            torch.arange(w - 1, w - 1 - pad, -1, device=x.device),
        ]
    )
    return x[:, :, idx_h][:, :, :, idx_w]


def batch_median_2d(
    arrays: Sequence[np.ndarray],
    *,
    size: int = 15,
    use_cuda: bool = True,
    gpu_batch_size: int = 16,
) -> list[np.ndarray]:
    """Compute exact half-sample symmetric 2D medians over a sequence of matching `(H, W)` arrays.

    Uses CUDA `torch.median` when available and arrays have `H, W > size // 2` (~10x faster than
    SciPy); falls back automatically to `fast_median_2d` on CPU or tiny inputs.
    """
    if not arrays:
        return []
    if size < 1 or size % 2 == 0:
        raise ValueError(f"Median filter window size must be a positive odd integer, got {size}")
    if size == 1:
        return [np.asarray(a, dtype=np.float32).copy() for a in arrays]

    pad = size // 2
    first_shape = np.asarray(arrays[0]).shape
    can_gpu = (
        use_cuda
        and torch.cuda.is_available()
        and len(first_shape) == 2
        and first_shape[0] > pad
        and first_shape[1] > pad
        and all(np.asarray(a).shape == first_shape for a in arrays)
    )
    if not can_gpu:
        return [fast_median_2d(a, size=size) for a in arrays]

    device = torch.device("cuda")
    h, w = first_shape
    k_win = size * size
    results: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(arrays), gpu_batch_size):
            chunk = arrays[start : start + gpu_batch_size]
            stacked = np.stack([np.asarray(a, dtype=np.float32) for a in chunk], axis=0)
            t = torch.from_numpy(stacked).unsqueeze(1).to(device, non_blocking=True)
            padded = _symmetric_pad_torch_4d(t, pad)
            unfolded = (
                padded.unfold(2, size, 1)
                .unfold(3, size, 1)
                .contiguous()
                .view(len(chunk), h, w, k_win)
            )
            med = torch.median(unfolded, dim=-1).values.cpu().numpy().astype(np.float32, copy=False)
            for idx in range(len(chunk)):
                results.append(np.ascontiguousarray(med[idx], dtype=np.float32))
            del t, padded, unfolded, med
    return results


def _compute_swir_physics_arrays(
    rad: RadiometryResult,
    *,
    eps: float = 1e-8,
    ratio_clip_min: float = 0.0,
    ratio_clip_max: float = 100.0,
) -> dict[str, np.ndarray]:
    if rad.has_nan or rad.has_inf:
        raise ValueError("Non-finite reflectance values passed to SWIR physics feature extractor")
    refl = np.asarray(rad.reflectance, dtype=np.float32)
    if refl.ndim != 3 or refl.shape[2] != 3:
        raise ValueError(f"Expected reflectance shape (H, W, 3), got {refl.shape}")
    valid = np.asarray(rad.valid_mask, dtype=bool)
    sat = np.asarray(rad.sat_swir, dtype=bool)
    if valid.shape != refl.shape[:2] or sat.shape != refl.shape[:2]:
        raise ValueError("RadiometryResult valid_mask / sat_swir spatial shape mismatch")

    b12 = refl[:, :, 0]
    b11 = refl[:, :, 1]
    b8a = refl[:, :, 2]

    eps_f = np.float32(eps)
    rmin = np.float32(ratio_clip_min)
    rmax = np.float32(ratio_clip_max)

    swir_ratio_12_11 = np.clip(b12 / (b11 + eps_f), rmin, rmax).astype(np.float32, copy=False)
    swir_nir_ratio_12_8a = np.clip(b12 / (b8a + eps_f), rmin, rmax).astype(np.float32, copy=False)
    swir_diff_12_11 = (b12 - b11).astype(np.float32, copy=False)
    swir_nir_diff_12_8a = (b12 - b8a).astype(np.float32, copy=False)

    return {
        "b12_swir2": np.ascontiguousarray(b12, dtype=np.float32),
        "b11_swir1": np.ascontiguousarray(b11, dtype=np.float32),
        "b8a_nir": np.ascontiguousarray(b8a, dtype=np.float32),
        "swir_ratio_12_11": np.ascontiguousarray(swir_ratio_12_11, dtype=np.float32),
        "swir_nir_ratio_12_8a": np.ascontiguousarray(swir_nir_ratio_12_8a, dtype=np.float32),
        "swir_diff_12_11": np.ascontiguousarray(swir_diff_12_11, dtype=np.float32),
        "swir_nir_diff_12_8a": np.ascontiguousarray(swir_nir_diff_12_8a, dtype=np.float32),
        "sat_swir": np.ascontiguousarray(sat.astype(np.float32), dtype=np.float32),
    }


def _compute_3x3_texture_arrays(b12_ops: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute reflect-padded 3x3 max, central-difference gradient magnitude, and 4-neighbor Laplacian."""
    b12_3x3_max = maximum_filter(b12_ops, size=3, mode="reflect").astype(np.float32, copy=False)
    dy = correlate(b12_ops, _CENTRAL_DIFF_KY, mode="reflect").astype(np.float32, copy=False)
    dx = correlate(b12_ops, _CENTRAL_DIFF_KX, mode="reflect").astype(np.float32, copy=False)
    b12_grad_energy = np.hypot(dy, dx).astype(np.float32, copy=False)
    b12_laplacian_energy = np.abs(laplace(b12_ops, mode="reflect")).astype(np.float32, copy=False)
    return (
        np.ascontiguousarray(b12_3x3_max, dtype=np.float32),
        np.ascontiguousarray(b12_grad_energy, dtype=np.float32),
        np.ascontiguousarray(b12_laplacian_energy, dtype=np.float32),
    )


def compute_physics_and_texture_maps(
    rad: RadiometryResult,
    *,
    eps: float = 1e-8,
    ratio_clip_min: float = 0.0,
    ratio_clip_max: float = 100.0,
    local_contrast_window: int = 15,
    precomputed_medians: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Compute all 13 `swir_physics` + `local_contrast_texture` maps at native 20 m pixel resolution.

    Invalid (`NO_DATA` / `ignore == 255`) pixels are zeroed before neighborhood operators (matching
    `m2_unet.py`) so invalid pixels with partial-band zeros (`B12 > 0, B8A == 0 -> ratio=100`) never
    corrupt valid neighbors.
    """
    swir = _compute_swir_physics_arrays(
        rad, eps=eps, ratio_clip_min=ratio_clip_min, ratio_clip_max=ratio_clip_max
    )
    valid = np.asarray(rad.valid_mask, dtype=bool)
    b12_ops = np.where(valid, swir["b12_swir2"], np.float32(0.0))
    ratio_ops = np.where(valid, swir["swir_nir_ratio_12_8a"], np.float32(0.0))

    if precomputed_medians is not None:
        med_b12, med_ratio = precomputed_medians
        med_b12 = np.asarray(med_b12, dtype=np.float32)
        med_ratio = np.asarray(med_ratio, dtype=np.float32)
        if med_b12.shape != valid.shape or med_ratio.shape != valid.shape:
            raise ValueError(
                f"precomputed_medians shape mismatch: {med_b12.shape}, {med_ratio.shape} vs {valid.shape}"
            )
    else:
        med_b12 = fast_median_2d(b12_ops, size=local_contrast_window)
        med_ratio = fast_median_2d(ratio_ops, size=local_contrast_window)

    b12_lc = (b12_ops - med_b12).astype(np.float32, copy=False)
    ratio_lc = (ratio_ops - med_ratio).astype(np.float32, copy=False)
    b12_3x3_max, b12_grad_energy, b12_laplacian_energy = _compute_3x3_texture_arrays(b12_ops)

    out = {
        **swir,
        "b12_local_contrast_15x15": np.ascontiguousarray(b12_lc, dtype=np.float32),
        "ratio_12_8a_local_contrast_15x15": np.ascontiguousarray(ratio_lc, dtype=np.float32),
        "b12_3x3_max": b12_3x3_max,
        "b12_grad_energy": b12_grad_energy,
        "b12_laplacian_energy": b12_laplacian_energy,
    }
    for fname in M1_FEATURE_NAMES:
        arr = out[fname]
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in full feature map {fname!r}")
    return out


def extract_physics_and_texture_at_coords(
    rad: RadiometryResult,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    eps: float = 1e-8,
    ratio_clip_min: float = 0.0,
    ratio_clip_max: float = 100.0,
    local_contrast_window: int = 15,
    require_valid: bool = True,
) -> dict[str, np.ndarray]:
    """Extract exact 13 `swir_physics` + `local_contrast_texture` vectors at `(rows, cols)`.

    Bit-for-bit identical to indexing `compute_physics_and_texture_maps(rad)[feat][rows, cols]`,
    while computing the 15x15 median only at sampled coordinates when sparse.
    """
    rr = np.asarray(rows, dtype=np.int64).ravel()
    cc = np.asarray(cols, dtype=np.int64).ravel()
    if rr.shape != cc.shape:
        raise ValueError(f"rows/cols length mismatch: {rr.shape} vs {cc.shape}")
    if rr.size == 0:
        return {fname: np.empty(0, dtype=np.float32) for fname in M1_FEATURE_NAMES}

    valid = np.asarray(rad.valid_mask, dtype=bool)
    h, w = valid.shape
    if (rr < 0).any() or (rr >= h).any() or (cc < 0).any() or (cc >= w).any():
        raise IndexError(f"Coordinates out of bounds for shape {(h, w)}")
    if require_valid and not bool(valid[rr, cc].all()):
        raise ValueError("Attempted to extract training/eval features at invalid NO_DATA coordinates")

    if local_contrast_window < 1 or local_contrast_window % 2 == 0:
        raise ValueError(f"local_contrast_window must be odd >= 1, got {local_contrast_window}")
    pad = local_contrast_window // 2

    # Delegate to full-patch map if dense or tiny patch.
    if rr.size > (h * w) // 8 or h <= pad or w <= pad:
        maps = compute_physics_and_texture_maps(
            rad,
            eps=eps,
            ratio_clip_min=ratio_clip_min,
            ratio_clip_max=ratio_clip_max,
            local_contrast_window=local_contrast_window,
        )
        return {fname: np.ascontiguousarray(maps[fname][rr, cc], dtype=np.float32) for fname in M1_FEATURE_NAMES}

    swir = _compute_swir_physics_arrays(
        rad, eps=eps, ratio_clip_min=ratio_clip_min, ratio_clip_max=ratio_clip_max
    )
    b12_ops = np.where(valid, swir["b12_swir2"], np.float32(0.0))
    ratio_ops = np.where(valid, swir["swir_nir_ratio_12_8a"], np.float32(0.0))

    if local_contrast_window == 1:
        med_b12 = b12_ops[rr, cc]
        med_ratio = ratio_ops[rr, cc]
    else:
        k_win = local_contrast_window * local_contrast_window
        k_mid = k_win // 2
        b12_pad = np.pad(b12_ops, pad_width=pad, mode="symmetric")
        b12_win = np.lib.stride_tricks.sliding_window_view(
            b12_pad, (local_contrast_window, local_contrast_window)
        )[rr, cc].reshape(rr.size, k_win)
        med_b12 = np.partition(b12_win, k_mid, axis=-1)[:, k_mid]

        ratio_pad = np.pad(ratio_ops, pad_width=pad, mode="symmetric")
        ratio_win = np.lib.stride_tricks.sliding_window_view(
            ratio_pad, (local_contrast_window, local_contrast_window)
        )[rr, cc].reshape(rr.size, k_win)
        med_ratio = np.partition(ratio_win, k_mid, axis=-1)[:, k_mid]

    b12_3x3_max, b12_grad_energy, b12_laplacian_energy = _compute_3x3_texture_arrays(b12_ops)

    out: dict[str, np.ndarray] = {
        fname: np.ascontiguousarray(swir[fname][rr, cc], dtype=np.float32)
        for fname in SWIR_PHYSICS_FEATURES
    }
    out["b12_local_contrast_15x15"] = np.ascontiguousarray(
        b12_ops[rr, cc] - med_b12, dtype=np.float32
    )
    out["ratio_12_8a_local_contrast_15x15"] = np.ascontiguousarray(
        ratio_ops[rr, cc] - med_ratio, dtype=np.float32
    )
    out["b12_3x3_max"] = np.ascontiguousarray(b12_3x3_max[rr, cc], dtype=np.float32)
    out["b12_grad_energy"] = np.ascontiguousarray(b12_grad_energy[rr, cc], dtype=np.float32)
    out["b12_laplacian_energy"] = np.ascontiguousarray(
        b12_laplacian_energy[rr, cc], dtype=np.float32
    )

    for fname in M1_FEATURE_NAMES:
        vec = out[fname]
        if not np.isfinite(vec).all():
            raise ValueError(f"Non-finite values detected in sparse feature {fname!r}")
    return out


def compute_batch_physics_and_texture_maps(
    rads: Sequence[RadiometryResult],
    *,
    eps: float = 1e-8,
    ratio_clip_min: float = 0.0,
    ratio_clip_max: float = 100.0,
    local_contrast_window: int = 15,
    use_cuda: bool = True,
    gpu_batch_size: int = 16,
) -> list[dict[str, np.ndarray]]:
    """Compute 13-feature maps for a batch of patches, accelerating 15x15 medians via GPU when available."""
    if not rads:
        return []
    swir_list = [
        _compute_swir_physics_arrays(
            rad, eps=eps, ratio_clip_min=ratio_clip_min, ratio_clip_max=ratio_clip_max
        )
        for rad in rads
    ]
    b12_ops_list = [
        np.where(np.asarray(rad.valid_mask, dtype=bool), sw["b12_swir2"], np.float32(0.0))
        for rad, sw in zip(rads, swir_list)
    ]
    ratio_ops_list = [
        np.where(np.asarray(rad.valid_mask, dtype=bool), sw["swir_nir_ratio_12_8a"], np.float32(0.0))
        for rad, sw in zip(rads, swir_list)
    ]
    med_b12_list = batch_median_2d(
        b12_ops_list, size=local_contrast_window, use_cuda=use_cuda, gpu_batch_size=gpu_batch_size
    )
    med_ratio_list = batch_median_2d(
        ratio_ops_list, size=local_contrast_window, use_cuda=use_cuda, gpu_batch_size=gpu_batch_size
    )

    out_maps: list[dict[str, np.ndarray]] = []
    for rad, sw, b12_ops, ratio_ops, mb, mr in zip(
        rads, swir_list, b12_ops_list, ratio_ops_list, med_b12_list, med_ratio_list
    ):
        del rad
        b12_lc = np.ascontiguousarray((b12_ops - mb).astype(np.float32, copy=False), dtype=np.float32)
        ratio_lc = np.ascontiguousarray((ratio_ops - mr).astype(np.float32, copy=False), dtype=np.float32)
        b12_3x3_max, b12_grad_energy, b12_laplacian_energy = _compute_3x3_texture_arrays(b12_ops)
        fmap = {
            **sw,
            "b12_local_contrast_15x15": b12_lc,
            "ratio_12_8a_local_contrast_15x15": ratio_lc,
            "b12_3x3_max": b12_3x3_max,
            "b12_grad_energy": b12_grad_energy,
            "b12_laplacian_energy": b12_laplacian_energy,
        }
        for fname in M1_FEATURE_NAMES:
            if not np.isfinite(fmap[fname]).all():
                raise ValueError(f"Non-finite values detected in batch feature map {fname!r}")
        out_maps.append(fmap)
    return out_maps


def build_feature_matrix_at_mask(
    feature_maps: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    """Stack `(N_valid, F)` `float32` matrix in exact `feature_names` order over `valid_mask` pixels."""
    v = np.asarray(valid_mask, dtype=bool)
    cols = []
    for fname in feature_names:
        arr = feature_maps[fname]
        if arr.shape != v.shape:
            raise ValueError(f"Feature {fname!r} shape {arr.shape} != valid_mask shape {v.shape}")
        vec = arr[v].astype(np.float32, copy=False)
        if not np.isfinite(vec).all():
            raise ValueError(f"Non-finite values in valid slice of feature {fname!r}")
        cols.append(vec)
    if not cols:
        return np.empty((int(np.count_nonzero(v)), 0), dtype=np.float32)
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
