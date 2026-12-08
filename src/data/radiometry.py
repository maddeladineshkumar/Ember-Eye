"""Core 3-band radiometric extraction, pre-scaling masking, and dtype/domain validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

CORE_BAND_NAMES: tuple[str, str, str] = ("B12", "B11", "B8A")
FUSIOKA_CORE_INDICES: tuple[int, int, int] = (5, 4, 3)
CALFIRE_STRETCH_MAX: tuple[float, float, float] = (0.60, 0.50, 0.45)


@dataclass(frozen=True)
class RadiometryResult:
    """Validated physical reflectance array alongside pre-scaling masks and finiteness flags."""

    reflectance: np.ndarray
    valid_mask: np.ndarray
    sat_swir: np.ndarray
    has_nan: bool
    has_inf: bool


def extract_core_bands(
    arr: np.ndarray,
    indices: Sequence[int] = FUSIOKA_CORE_INDICES,
) -> np.ndarray:
    """Extract `(B12, B11, B8A)` channels from a multi-band `(H, W, C)` array without modifying input."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (H, W, C) array, got shape {arr.shape}")
    idx_list = list(indices)
    if len(idx_list) != 3:
        raise ValueError(f"Expected 3 core band indices, got {idx_list}")
    if min(idx_list) < 0 or max(idx_list) >= arr.shape[2]:
        raise ValueError(f"Band indices {idx_list} out of bounds for shape {arr.shape}")
    return np.ascontiguousarray(arr[:, :, idx_list])


def process_fusioka_l1c(
    core_dn: np.ndarray,
    *,
    scale: float = 10000.0,
    reflectance_floor: float = 0.0,
    nodata_dn: int = 0,
    saturation_dn: int = 65535,
) -> RadiometryResult:
    """Compute pre-scaling `valid_mask`, `sat_swir`, and unclipped physical reflectance for L1C `uint16`.

    Expects `core_dn` of shape `(H, W, 3)` ordered `[B12, B11, B8A]` with dtype `uint16`.
    """
    if core_dn.ndim != 3 or core_dn.shape[2] != 3:
        raise ValueError(f"Expected core_dn shape (H, W, 3), got {core_dn.shape}")
    if core_dn.dtype != np.uint16:
        raise TypeError(f"Expected Fusioka L1C dtype uint16, got {core_dn.dtype}")
    if scale <= 0.0:
        raise ValueError(f"Reflectance scale must be positive, got {scale}")

    # Pre-scaling masks extracted strictly before normalization/scaling.
    valid_mask = np.all(core_dn != nodata_dn, axis=-1)
    sat_dn_mask = (core_dn[:, :, 0] == saturation_dn) | (core_dn[:, :, 1] == saturation_dn)

    # Unclipped non-negative physical reflectance (never clip R > 1.0 on active fire cores).
    reflectance = np.maximum(
        core_dn.astype(np.float32) / np.float32(scale),
        np.float32(reflectance_floor),
    )

    # Dual-SWIR saturation: raw DN ceiling OR both SWIR bands >= 1.0 reflectance.
    sat_swir = sat_dn_mask | (
        (reflectance[:, :, 1] >= np.float32(1.0)) & (reflectance[:, :, 0] >= np.float32(1.0))
    )

    has_nan = bool(np.isnan(reflectance).any())
    has_inf = bool(np.isinf(reflectance).any())
    return RadiometryResult(
        reflectance=reflectance,
        valid_mask=valid_mask,
        sat_swir=sat_swir,
        has_nan=has_nan,
        has_inf=has_inf,
    )


def process_calfire_l2a(
    u8_img: np.ndarray,
    mask_arr: np.ndarray | None = None,
    *,
    stretch_max: Sequence[float] = CALFIRE_STRETCH_MAX,
    saturation_u8: int = 255,
    ignore_label: int = 255,
) -> RadiometryResult:
    """Compute pre-scaling `sat_swir`, stretch-matched reflectance, and `valid_mask` for CalFire `uint8`.

    Expects `u8_img` of shape `(H, W, 3)` ordered `[B12, B11, B8A]` with dtype `uint8`.
    """
    if u8_img.ndim != 3 or u8_img.shape[2] != 3:
        raise ValueError(f"Expected CalFire image shape (H, W, 3), got {u8_img.shape}")
    if u8_img.dtype != np.uint8:
        raise TypeError(f"Expected CalFire L2A image dtype uint8, got {u8_img.dtype}")
    stretch_vec = np.asarray(stretch_max, dtype=np.float32)
    if stretch_vec.shape != (3,):
        raise ValueError(f"Expected 3 stretch_max values, got {stretch_max}")

    # Pre-scaling uint8 SWIR ceiling saturation indicator.
    sat_swir = (u8_img[:, :, 0] == saturation_u8) | (u8_img[:, :, 1] == saturation_u8)

    reflectance = np.maximum(
        (u8_img.astype(np.float32) / np.float32(255.0)) * stretch_vec,
        np.float32(0.0),
    )

    if mask_arr is not None:
        if mask_arr.shape != u8_img.shape[:2]:
            raise ValueError(
                f"CalFire mask shape {mask_arr.shape} does not match image spatial shape {u8_img.shape[:2]}"
            )
        validate_label_values(mask_arr, {0, 1, ignore_label}, expected_dtype=np.uint8, context="calfire_mask")
        valid_mask = mask_arr != ignore_label
    else:
        valid_mask = np.ones(u8_img.shape[:2], dtype=bool)

    has_nan = bool(np.isnan(reflectance).any())
    has_inf = bool(np.isinf(reflectance).any())
    return RadiometryResult(
        reflectance=reflectance,
        valid_mask=valid_mask,
        sat_swir=sat_swir,
        has_nan=has_nan,
        has_inf=has_inf,
    )


def validate_label_values(
    arr: np.ndarray,
    allowed_values: set[int],
    *,
    expected_dtype: np.dtype | type | None = None,
    context: str = "mask",
) -> None:
    """Assert expected dtype and strict value domain on a label or rule mask array."""
    if expected_dtype is not None and arr.dtype != np.dtype(expected_dtype):
        raise TypeError(f"{context}: expected dtype {np.dtype(expected_dtype)}, got {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"{context}: expected 2D mask array, got shape {arr.shape}")

    if allowed_values == {0, 1}:
        ok = bool(((arr == 0) | (arr == 1)).all())
    elif allowed_values == {0, 1, 255}:
        ok = bool(((arr == 0) | (arr == 1) | (arr == 255)).all())
    else:
        mask_ok = np.zeros(arr.shape, dtype=bool)
        for v in allowed_values:
            mask_ok |= arr == v
        ok = bool(mask_ok.all())

    if not ok:
        observed = sorted(int(x) for x in np.unique(arr))
        raise ValueError(f"{context}: invalid label values {observed}; allowed={sorted(allowed_values)}")
