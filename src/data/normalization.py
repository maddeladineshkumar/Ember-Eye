"""Fold-isolated 3-band radiometric normalization (`B12, B11, B8A`) and Fusioka patch index."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import tifffile

from src.data.radiometry import CORE_BAND_NAMES, extract_core_bands, process_fusioka_l1c
from src.data.registry import audit_registry, connect_registry, init_registry, upsert_normalization_stat
from src.data.splits import audit_split_manifest
from src.utils.config import REPO_ROOT, load_config, resolve_repo_path

STAT_PROFILE_FUSIOKA_3BAND = "fusioka_3band"
COMPUTED_FROM_SPLIT = "outer_train"
DEFAULT_PATCH_INDEX_REL = "data/features/fusioka_patch_index.csv"


@dataclass
class _ChanBandAccumulator:
    """Numerically stable float64 Chan parallel Welford accumulator for 3 bands."""

    n: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    min_val: np.ndarray | None = None
    max_val: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.mean is None:
            self.mean = np.zeros(3, dtype=np.float64)
        if self.m2 is None:
            self.m2 = np.zeros(3, dtype=np.float64)
        if self.min_val is None:
            self.min_val = np.full(3, np.inf, dtype=np.float64)
        if self.max_val is None:
            self.max_val = np.full(3, -np.inf, dtype=np.float64)

    def update_pixels(self, vals: np.ndarray) -> None:
        """Update running float64 statistics from an `(N, 3)` valid reflectance slice."""
        if vals.size == 0:
            return
        if vals.ndim != 2 or vals.shape[1] != 3:
            raise ValueError(f"Expected (N, 3) pixel slice, got shape {vals.shape}")
        vals64 = np.asarray(vals, dtype=np.float64)
        if not np.isfinite(vals64).all():
            raise ValueError("Non-finite reflectance values encountered during normalization update")
        n_b = int(vals64.shape[0])
        mean_b = vals64.mean(axis=0, dtype=np.float64)
        diff_b = vals64 - mean_b
        m2_b = np.einsum("ij,ij->j", diff_b, diff_b, dtype=np.float64)
        min_b = vals64.min(axis=0)
        max_b = vals64.max(axis=0)
        self._merge(n_b, mean_b, m2_b, min_b, max_b)

    def merge_accumulator(self, other: "_ChanBandAccumulator") -> None:
        """Merge another `_ChanBandAccumulator` into `self` using Chan's parallel formula."""
        if other.n == 0:
            return
        assert other.mean is not None and other.m2 is not None
        assert other.min_val is not None and other.max_val is not None
        self._merge(other.n, other.mean, other.m2, other.min_val, other.max_val)

    def _merge(
        self,
        n_b: int,
        mean_b: np.ndarray,
        m2_b: np.ndarray,
        min_b: np.ndarray,
        max_b: np.ndarray,
    ) -> None:
        if n_b <= 0:
            return
        assert self.mean is not None and self.m2 is not None
        assert self.min_val is not None and self.max_val is not None
        if self.n == 0:
            self.n = int(n_b)
            self.mean = mean_b.copy()
            self.m2 = m2_b.copy()
            self.min_val = min_b.copy()
            self.max_val = max_b.copy()
            return
        n_a = self.n
        n_ab = n_a + int(n_b)
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (float(n_b) / float(n_ab))
        self.m2 = self.m2 + m2_b + (delta * delta) * (float(n_a) * float(n_b) / float(n_ab))
        self.n = n_ab
        self.min_val = np.minimum(self.min_val, min_b)
        self.max_val = np.maximum(self.max_val, max_b)

    def finalize(self, *, min_std_floor: float = 1e-6) -> dict[str, dict[str, float]]:
        """Finalize exact `float64` per-band stats with `std >= min_std_floor`."""
        if self.n <= 0:
            raise ValueError("Zero valid pixels encountered while computing normalization stats")
        assert self.mean is not None and self.m2 is not None
        assert self.min_val is not None and self.max_val is not None
        var = np.maximum(self.m2 / float(self.n), 0.0)
        raw_std = np.sqrt(var)
        std = np.maximum(raw_std, float(min_std_floor))
        if not (
            np.isfinite(self.mean).all()
            and np.isfinite(std).all()
            and np.isfinite(self.min_val).all()
            and np.isfinite(self.max_val).all()
        ):
            raise ValueError("Non-finite normalization statistics computed")
        out: dict[str, dict[str, float]] = {}
        for idx, band in enumerate(CORE_BAND_NAMES):
            out[band] = {
                "mean": float(self.mean[idx]),
                "std": float(std[idx]),
                "min_val": float(self.min_val[idx]),
                "max_val": float(self.max_val[idx]),
                "valid_pixel_count": int(self.n),
            }
        return out


def _fusioka_patch_key(path: Path) -> str:
    parts = path.stem.split("_")
    return f"{parts[0]}_{parts[1]}_{parts[-1]}"


def compute_stats_from_patch_paths(
    patch_paths: Sequence[Path],
    *,
    core_indices: Sequence[int] = (5, 4, 3),
    scale: float = 10000.0,
    reflectance_floor: float = 0.0,
    nodata_dn: int = 0,
    saturation_dn: int = 65535,
    min_std_floor: float = 1e-6,
) -> dict[str, dict[str, float]]:
    """Compute float64 `(B12, B11, B8A)` stats strictly over `valid_mask` pixels of `patch_paths`.

    Reuses `extract_core_bands` and `process_fusioka_l1c` so reflectance remains unclipped (`R >= 0.0`)
    and `NO_DATA == 0` pixels are strictly excluded.
    """
    acc = _ChanBandAccumulator()
    for path in patch_paths:
        arr = tifffile.imread(path)
        core_dn = extract_core_bands(arr, core_indices) if arr.shape[-1] != 3 else arr
        rad = process_fusioka_l1c(
            core_dn,
            scale=scale,
            reflectance_floor=reflectance_floor,
            nodata_dn=nodata_dn,
            saturation_dn=saturation_dn,
        )
        if rad.has_nan or rad.has_inf:
            raise ValueError(f"Non-finite reflectance detected in {path}")
        if rad.valid_mask.any():
            acc.update_pixels(rad.reflectance[rad.valid_mask])
    return acc.finalize(min_std_floor=min_std_floor)


def compute_all_fold_normalization_stats(
    cfg: dict[str, Any] | None = None,
    *,
    manifest: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
    write_patch_index: bool = True,
    patch_index_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute fold-isolated `outer_train` normalization stats (15 rows) and Fusioka patch index.

    Streams all Fusioka S2 patches once, partitioning statistics by `outer_fold`, and combines only
    `outer_fold != fold_id` accumulators per fold via Chan's parallel formula so `outer_test`,
    `Seamlines`, and `CalFire` pixels never enter normalization.
    """
    if cfg is None:
        cfg = load_config()

    paths_cfg = cfg["paths"]
    bands_cfg = cfg["bands"]
    splits_cfg = cfg["splits"]
    ds_cfg = cfg["datasets"]["fusioka_s2"]
    runtime_cfg = cfg["runtime"]

    fusioka_dir = resolve_repo_path(paths_cfg["fusioka_s2_dir"], repo_root=repo_root)
    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    manifest_id = str(splits_cfg["split_manifest_id"])
    num_folds = int(splits_cfg["num_folds"])
    min_std_floor = float(runtime_cfg.get("min_std_floor", 1e-6))

    if manifest is None:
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
        expected_num_folds=num_folds,
        min_macro_holdout_km=float(splits_cfg["macro_regional_holdout_km"]),
    )
    tile_to_fold: dict[str, int] = {str(k): int(v) for k, v in manifest["tile_to_fold"].items()}
    tile_to_cluster: dict[str, str] = {str(k): str(v) for k, v in manifest["tile_to_cluster"].items()}

    core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])
    eps = float(bands_cfg["eps"])

    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    img_paths = sorted(imgs_dir.glob("*.tif"))
    ann_map = {_fusioka_patch_key(p): p for p in sorted(anns_dir.glob("*.tif"))}

    expected_patches = int(ds_cfg["expected_patches"])
    if len(img_paths) != expected_patches:
        raise RuntimeError(
            f"Expected {expected_patches} Fusioka S2 patches in {imgs_dir}, found {len(img_paths)}"
        )

    fold_accumulators: dict[int, _ChanBandAccumulator] = {
        f: _ChanBandAccumulator() for f in range(num_folds)
    }
    patch_index_rows: list[dict[str, Any]] = []

    for img_path in img_paths:
        key = _fusioka_patch_key(img_path)
        ann_path = ann_map.get(key)
        if ann_path is None:
            raise RuntimeError(f"Missing annotation mask for Fusioka patch {img_path.name}")
        tile_id = img_path.stem.split("_")[0]
        if tile_id not in tile_to_fold:
            raise RuntimeError(f"Patch tile_id {tile_id!r} missing from split manifest")
        outer_fold = tile_to_fold[tile_id]
        cluster_id = tile_to_cluster[tile_id]

        arr = tifffile.imread(img_path)
        core_dn = extract_core_bands(arr, core_indices)
        rad = process_fusioka_l1c(
            core_dn,
            scale=scale,
            reflectance_floor=r_floor,
            nodata_dn=nodata_dn,
            saturation_dn=sat_dn,
        )
        if rad.has_nan or rad.has_inf:
            raise RuntimeError(f"Non-finite reflectance detected in {img_path.name}")

        ann_arr = tifffile.imread(ann_path)
        if ann_arr.shape != rad.valid_mask.shape:
            raise RuntimeError(f"Mask shape mismatch on {ann_path.name}: {ann_arr.shape}")

        valid_mask = rad.valid_mask
        fire_mask = (ann_arr > 0) & valid_mask
        valid_px = int(np.count_nonzero(valid_mask))
        fire_px = int(np.count_nonzero(fire_mask))
        sat_px = int(np.count_nonzero(rad.sat_swir))

        if valid_px > 0:
            fold_accumulators[outer_fold].update_pixels(rad.reflectance[valid_mask])
            r12 = rad.reflectance[:, :, 0]
            r8a = rad.reflectance[:, :, 2]
            nonfire_valid = valid_mask & (~fire_mask)
            hard_clutter_mask = nonfire_valid & (r12 >= np.float32(0.25)) & (
                (r12 / (r8a + np.float32(eps))) < np.float32(2.0)
            )
            hard_clutter_px = int(np.count_nonzero(hard_clutter_mask))
            ordinary_bg_px = valid_px - fire_px - hard_clutter_px
        else:
            hard_clutter_px = 0
            ordinary_bg_px = 0

        patch_index_rows.append(
            {
                "patch_id": img_path.stem,
                "tile_id": tile_id,
                "cluster_id": cluster_id,
                "outer_fold": outer_fold,
                "valid_pixels": valid_px,
                "fire_pixels": fire_px,
                "sat_pixels": sat_px,
                "hard_clutter_pixels": hard_clutter_px,
                "ordinary_bg_pixels": ordinary_bg_px,
                "img_rel_path": img_path.relative_to(repo_root).as_posix()
                if img_path.is_relative_to(repo_root)
                else str(img_path),
                "ann_rel_path": ann_path.relative_to(repo_root).as_posix()
                if ann_path.is_relative_to(repo_root)
                else str(ann_path),
            }
        )

    # Combine strictly outer_fold != target_fold accumulators for each outer fold 0..num_folds-1.
    norm_rows: list[dict[str, Any]] = []
    for target_fold in range(num_folds):
        train_acc = _ChanBandAccumulator()
        for src_fold in range(num_folds):
            if src_fold == target_fold:
                continue  # Strict outer_test isolation!
            train_acc.merge_accumulator(fold_accumulators[src_fold])
        fold_stats = train_acc.finalize(min_std_floor=min_std_floor)
        for band_name in CORE_BAND_NAMES:
            bs = fold_stats[band_name]
            norm_rows.append(
                {
                    "fold_id": target_fold,
                    "stat_profile": STAT_PROFILE_FUSIOKA_3BAND,
                    "band_name": band_name,
                    "mean": bs["mean"],
                    "std": bs["std"],
                    "min_val": bs["min_val"],
                    "max_val": bs["max_val"],
                    "computed_from_split": COMPUTED_FROM_SPLIT,
                    "valid_pixel_count": bs["valid_pixel_count"],
                }
            )

    if write_patch_index:
        out_idx = patch_index_path or resolve_repo_path(DEFAULT_PATCH_INDEX_REL, repo_root=repo_root)
        out_idx.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(patch_index_rows).to_csv(out_idx, index=False)

    return norm_rows, patch_index_rows


def persist_normalization_stats(
    rows: Sequence[dict[str, Any]],
    db_path: str | Path,
    *,
    csv_path: str | Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Persist fold normalization rows to `normalization_stats` in SQLite (and optional CSV)."""
    if not rows:
        raise ValueError("Cannot persist empty normalization stats list")
    for row in rows:
        if row.get("computed_from_split") != COMPUTED_FROM_SPLIT:
            raise ValueError(
                f"Illegal computed_from_split={row.get('computed_from_split')!r}; must be {COMPUTED_FROM_SPLIT!r}"
            )
        if float(row["std"]) < 1e-6:
            raise ValueError(f"std {row['std']} violates min_std_floor=1e-6")

    conn = init_registry(db_path)
    try:
        for row in rows:
            upsert_normalization_stat(
                conn,
                {
                    "fold_id": int(row["fold_id"]),
                    "stat_profile": str(row["stat_profile"]),
                    "band_name": str(row["band_name"]),
                    "mean": float(row["mean"]),
                    "std": float(row["std"]),
                    "min_val": float(row["min_val"]),
                    "max_val": float(row["max_val"]),
                    "computed_from_split": COMPUTED_FROM_SPLIT,
                },
            )
        audit = audit_registry(conn, repo_root=repo_root, require_empty_normalization_stats=False)
    finally:
        conn.close()

    if csv_path is not None:
        resolved_csv = Path(csv_path)
        resolved_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "fold_id",
            "stat_profile",
            "band_name",
            "mean",
            "std",
            "min_val",
            "max_val",
            "computed_from_split",
            "valid_pixel_count",
        ]
        with resolved_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k) for k in fieldnames})

    return audit


def load_fold_normalization_stats(
    db_path: str | Path,
    fold_id: int,
    *,
    stat_profile: str = STAT_PROFILE_FUSIOKA_3BAND,
) -> tuple[np.ndarray, np.ndarray]:
    """Load `(mean[3], std[3])` ordered `(B12, B11, B8A)` as `float32` from SQLite registry."""
    conn = connect_registry(db_path)
    try:
        rows = conn.execute(
            """
            SELECT band_name, mean, std, computed_from_split
            FROM normalization_stats
            WHERE fold_id = ? AND stat_profile = ?;
            """,
            (int(fold_id), str(stat_profile)),
        ).fetchall()
    finally:
        conn.close()

    by_band = {str(r["band_name"]): r for r in rows}
    missing = [b for b in CORE_BAND_NAMES if b not in by_band]
    if missing:
        raise KeyError(
            f"Missing normalization_stats for fold_id={fold_id}, stat_profile={stat_profile!r}: {missing}"
        )

    means = np.empty(3, dtype=np.float32)
    stds = np.empty(3, dtype=np.float32)
    for idx, b in enumerate(CORE_BAND_NAMES):
        row = by_band[b]
        if str(row["computed_from_split"]) != COMPUTED_FROM_SPLIT:
            raise RuntimeError(f"Invalid computed_from_split={row['computed_from_split']!r} on fold {fold_id}")
        s_val = float(row["std"])
        if not np.isfinite(float(row["mean"])) or not np.isfinite(s_val) or s_val < 1e-6:
            raise RuntimeError(f"Invalid stats for fold {fold_id} band {b}: mean={row['mean']}, std={s_val}")
        means[idx] = np.float32(row["mean"])
        stds[idx] = np.float32(s_val)
    return means, stds


def apply_zscore_normalization(
    reflectance: np.ndarray,
    mean: Sequence[float] | np.ndarray,
    std: Sequence[float] | np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply channel-wise z-score standardization to `(H, W, 3)` reflectance without clipping R>1.0.

    Invalid (`NO_DATA` / `ignore == 255`) pixels are zeroed (`0.0` in z-score space) when
    `valid_mask` is supplied so boundary padding does not inject spurious negative step edges.
    """
    arr = np.asarray(reflectance, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected reflectance shape (H, W, 3), got {arr.shape}")
    mean_v = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_v = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    if (std_v < np.float32(1e-6)).any():
        raise ValueError(f"std values must be >= 1e-6, got {std_v.ravel().tolist()}")

    norm = (arr - mean_v) / std_v
    if valid_mask is not None:
        v_mask = np.asarray(valid_mask, dtype=bool)
        if v_mask.shape != arr.shape[:2]:
            raise ValueError(
                f"valid_mask shape {v_mask.shape} does not match image spatial shape {arr.shape[:2]}"
            )
        norm = np.where(v_mask[:, :, None], norm, np.float32(0.0))

    if not np.isfinite(norm).all():
        raise ValueError("Non-finite values produced during z-score normalization")
    return np.ascontiguousarray(norm, dtype=np.float32)


def build_or_load_fusioka_patch_index(
    cfg: dict[str, Any] | None = None,
    *,
    manifest: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
    rebuild: bool = False,
) -> pd.DataFrame:
    """Load cached `fusioka_patch_index.csv` if verified, or build it from raw Fusioka S2 files."""
    if cfg is None:
        cfg = load_config()
    idx_path = resolve_repo_path(DEFAULT_PATCH_INDEX_REL, repo_root=repo_root)
    ds_cfg = cfg["datasets"]["fusioka_s2"]
    if idx_path.is_file() and not rebuild:
        df = pd.read_csv(idx_path)
        expected_cols = {
            "patch_id",
            "tile_id",
            "cluster_id",
            "outer_fold",
            "valid_pixels",
            "fire_pixels",
            "sat_pixels",
            "hard_clutter_pixels",
            "ordinary_bg_pixels",
            "img_rel_path",
            "ann_rel_path",
        }
        manifest_match = True
        if manifest is not None and len(df) == int(ds_cfg["expected_patches"]):
            tile_to_fold = {str(k): int(v) for k, v in manifest["tile_to_fold"].items()}
            tile_to_cluster = {str(k): str(v) for k, v in manifest["tile_to_cluster"].items()}
            manifest_match = bool(
                df["tile_id"].map(tile_to_fold).equals(df["outer_fold"].astype(int))
                and df["tile_id"].map(tile_to_cluster).equals(df["cluster_id"].astype(str))
            )
        if (
            expected_cols.issubset(df.columns)
            and len(df) == int(ds_cfg["expected_patches"])
            and int((df["valid_pixels"] > 0).sum()) == int(ds_cfg["expected_jointly_valid_patches"])
            and int(df["fire_pixels"].sum()) == int(ds_cfg["expected_mask1_fire_pixels"])
            and manifest_match
        ):
            return df

    _, rows = compute_all_fold_normalization_stats(
        cfg,
        manifest=manifest,
        repo_root=repo_root,
        write_patch_index=True,
        patch_index_path=idx_path,
    )
    return pd.DataFrame(rows)


def run_fold_normalization(
    cfg: dict[str, Any] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Compute and persist all 15 fold-isolated normalization rows (`5 folds x 3 bands`)."""
    if cfg is None:
        cfg = load_config()
    paths_cfg = cfg["paths"]
    db_path = resolve_repo_path(paths_cfg["registry_db"], repo_root=repo_root)
    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    csv_path = tables_dir / "fusioka_3band_normalization_stats.csv"

    norm_rows, index_rows = compute_all_fold_normalization_stats(
        cfg,
        repo_root=repo_root,
        write_patch_index=True,
    )
    reg_audit = persist_normalization_stats(
        norm_rows,
        db_path,
        csv_path=csv_path,
        repo_root=repo_root,
    )
    return {
        "rows_persisted": len(norm_rows),
        "patch_index_rows": len(index_rows),
        "normalization_csv": str(csv_path),
        "registry_audit": reg_audit,
        "stats": norm_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute fold-isolated Fusioka 3-band normalization stats.")
    parser.add_argument("--config", type=str, default=None, help="Optional stage YAML config.")
    args = parser.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    res = run_fold_normalization(cfg)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
