"""Leakage-free 24-cluster 5-fold CV, inner 4-fold splits, macro holdout, and overlap audit (D-02)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

DEFAULT_SPLIT_MANIFEST_ID = "fusioka_24c_5f_seed42_v1"

# Canonical locked-pair cluster names matching D-02.
NAMED_LOCKED_CLUSTERS: dict[tuple[str, str], str] = {
    ("T52VFQ", "T52WES"): "C_SIBERIA_52",
    ("T39TWN", "T39UXT"): "C_CASPIAN_39",
}


def utm_to_wgs84(easting: float, northing: float, epsg: int) -> tuple[float, float]:
    """Convert WGS84 UTM `(easting, northing)` in meters to `(lat_deg, lon_deg)`."""
    if 32601 <= epsg <= 32660:
        zone = epsg - 32600
        northern = True
    elif 32701 <= epsg <= 32760:
        zone = epsg - 32700
        northern = False
    else:
        raise ValueError(f"Unsupported UTM EPSG code: {epsg}")

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996

    x = easting - 500000.0
    y = northing if northern else northing - 10000000.0
    m_val = y / k0
    mu = m_val / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )
    sin_phi1 = math.sin(phi1)
    cos_phi1 = math.cos(phi1)
    tan_phi1 = math.tan(phi1)
    n1 = a / math.sqrt(1.0 - e2 * sin_phi1**2)
    t1 = tan_phi1**2
    c1 = ep2 * cos_phi1**2
    r1 = a * (1.0 - e2) / ((1.0 - e2 * sin_phi1**2) ** 1.5)
    d_val = x / (n1 * k0)

    lat = phi1 - (n1 * tan_phi1 / r1) * (
        d_val**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * ep2) * d_val**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * ep2 - 3.0 * c1**2)
        * d_val**6
        / 720.0
    )
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    lon = (
        lon0
        + (
            d_val
            - (1.0 + 2.0 * t1 + c1) * d_val**3 / 6.0
            + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * ep2 + 24.0 * t1**2)
            * d_val**5
            / 120.0
        )
        / cos_phi1
    )
    return math.degrees(lat), math.degrees(lon)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle Haversine distance in kilometers on WGS84 mean Earth radius."""
    earth_r_km = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * earth_r_km * math.asin(math.sqrt(a))


def extract_scene_geo_centers(scenes_dir: Path) -> dict[str, dict[str, Any]]:
    """Read GeoTIFF tags of `scenes/stack_20m/*.tif` to get center coordinates and swath timestamp."""
    centers: dict[str, dict[str, Any]] = {}
    for tif_path in sorted(scenes_dir.glob("*.tif")):
        parts = tif_path.stem.split("_")
        tile_id = parts[0]
        if tile_id in centers:
            raise ValueError(f"Duplicate scene GeoTIFF for tile_id {tile_id}: {tif_path.name}")
        swath_ts = parts[1] if len(parts) > 1 else ""
        with tifffile.TiffFile(tif_path) as tif:
            page = tif.pages[0]
            h, w = page.shape[:2]
            tie = page.tags["ModelTiepointTag"].value
            scale = page.tags["ModelPixelScaleTag"].value
            gkd = page.tags["GeoKeyDirectoryTag"].value
            num_keys = int(gkd[3])
            epsg = None
            for idx in range(num_keys):
                base = 4 + 4 * idx
                if int(gkd[base]) == 3072:
                    epsg = int(gkd[base + 3])
                    break
            if epsg is None:
                raise ValueError(f"Missing ProjectedCSTypeGeoKey (3072) in {tif_path}")
            cx = float(tie[3]) + (w / 2.0) * float(scale[0])
            cy = float(tie[4]) - (h / 2.0) * float(scale[1])
            lat, lon = utm_to_wgs84(cx, cy, epsg)
            centers[tile_id] = {
                "tile_id": tile_id,
                "swath_timestamp": swath_ts,
                "epsg": epsg,
                "center_lat": round(lat, 6),
                "center_lon": round(lon, 6),
            }
    return centers


def build_clusters(
    tile_stats: list[dict[str, Any]],
    locked_pairs: list[list[str] | tuple[str, str]],
    zero_fire_tiles: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Group MGRS tiles into clusters, locking close/swath-linked pairs together."""
    by_tile = {row["tile_id"]: dict(row) for row in tile_stats}
    if len(by_tile) != len(tile_stats):
        raise ValueError("Duplicate tile_id entries in tile_stats")

    zero_set = set(zero_fire_tiles or set())
    for row in tile_stats:
        if int(row["fire_pixels"]) == 0:
            zero_set.add(row["tile_id"])

    assigned_tiles: set[str] = set()
    clusters: list[dict[str, Any]] = []

    for pair in locked_pairs:
        if len(pair) != 2:
            raise ValueError(f"Each locked pair must have exactly 2 tiles, got {pair}")
        t1, t2 = pair[0], pair[1]
        if t1 == t2:
            raise ValueError(f"Locked pair cannot contain identical tile {t1}")
        for t in (t1, t2):
            if t not in by_tile:
                raise ValueError(f"Locked pair tile {t} missing from tile_stats")
            if t in assigned_tiles:
                raise ValueError(f"Tile {t} appears in multiple locked pairs")
        assigned_tiles.update((t1, t2))
        key = tuple(sorted((t1, t2)))
        cluster_id = NAMED_LOCKED_CLUSTERS.get((key[0], key[1]), f"C_PAIR_{key[0]}_{key[1]}")
        sub = [by_tile[t1], by_tile[t2]]
        clusters.append(
            {
                "cluster_id": cluster_id,
                "tiles": sorted([t1, t2]),
                "fire_pixels": sum(int(r["fire_pixels"]) for r in sub),
                "fire_patches": sum(int(r["fire_patches"]) for r in sub),
                "total_patches": sum(int(r.get("total_patches", 0)) for r in sub),
                "valid_patches": sum(int(r.get("valid_patches", 0)) for r in sub),
                "jointly_valid_patches": sum(int(r.get("jointly_valid_patches", 0)) for r in sub),
                "valid_pixels": sum(int(r.get("valid_pixels", 0)) for r in sub),
                "zero_fire_tiles": sum(1 for t in (t1, t2) if t in zero_set),
                "is_locked_pair": True,
            }
        )

    for tile_id in sorted(by_tile):
        if tile_id in assigned_tiles:
            continue
        r = by_tile[tile_id]
        clusters.append(
            {
                "cluster_id": f"C_{tile_id}",
                "tiles": [tile_id],
                "fire_pixels": int(r["fire_pixels"]),
                "fire_patches": int(r["fire_patches"]),
                "total_patches": int(r.get("total_patches", 0)),
                "valid_patches": int(r.get("valid_patches", 0)),
                "jointly_valid_patches": int(r.get("jointly_valid_patches", 0)),
                "valid_pixels": int(r.get("valid_pixels", 0)),
                "zero_fire_tiles": 1 if tile_id in zero_set else 0,
                "is_locked_pair": False,
            }
        )

    return sorted(clusters, key=lambda c: c["cluster_id"])


def _compute_balance_objective(
    fold_px: list[int],
    fold_fp: list[int],
    fold_zf: list[int],
    fold_nc: list[int],
    mean_px: float,
    mean_fp: float,
    target_zf: float,
    target_nc: float,
) -> float:
    """D-02 multi-objective fold imbalance score J."""
    num_folds = len(fold_px)
    denom_px = max(mean_px, 1e-8)
    denom_fp = max(mean_fp, 1e-8)
    term_px = sum(((fold_px[f] - mean_px) / denom_px) ** 2 for f in range(num_folds))
    term_fp = sum(((fold_fp[f] - mean_fp) / denom_fp) ** 2 for f in range(num_folds))
    term_zf = sum((fold_zf[f] - target_zf) ** 2 for f in range(num_folds))
    term_nc = sum((fold_nc[f] - target_nc) ** 2 for f in range(num_folds))
    return 1.0 * term_px + 0.5 * term_fp + 0.25 * term_zf + 0.25 * term_nc


def _can_pack_remaining(
    rem_zf_list: list[int],
    fold_nc: list[int],
    fold_zf: list[int],
    min_nc: int,
    max_nc: int,
    max_zf: int,
) -> bool:
    """Exact feasibility check that remaining clusters can fill `[min_nc, max_nc]` and `zf <= max_zf`."""
    num_folds = len(fold_nc)
    rem_clusters = len(rem_zf_list)
    min_deficit = sum(max(0, min_nc - fold_nc[g]) for g in range(num_folds))
    if min_deficit > rem_clusters:
        return False

    pos_zf = sorted((z for z in rem_zf_list if z > 0), reverse=True)
    if not pos_zf:
        return True

    zf_rem = [max_zf - fold_zf[g] for g in range(num_folds)]
    nc_rem = [max_nc - fold_nc[g] for g in range(num_folds)]
    if any(r < 0 for r in zf_rem) or any(r < 0 for r in nc_rem):
        return False
    if sum(pos_zf) > sum(zf_rem):
        return False

    # Fast exact path when every remaining cluster has at most 1 zero-fire tile.
    if pos_zf[0] <= 1:
        return len(pos_zf) <= sum(min(nc_rem[g], zf_rem[g]) for g in range(num_folds))

    n_zero_zf = rem_clusters - len(pos_zf)
    cur_nc = list(fold_nc)
    cur_zf_rem = list(zf_rem)

    def _backtrack(idx: int) -> bool:
        if idx == len(pos_zf):
            rem_def = sum(max(0, min_nc - cur_nc[g]) for g in range(num_folds))
            return rem_def <= n_zero_zf
        z = pos_zf[idx]
        seen_states: set[tuple[int, int]] = set()
        for g in range(num_folds):
            if cur_nc[g] >= max_nc or cur_zf_rem[g] < z:
                continue
            state = (cur_nc[g], cur_zf_rem[g])
            if state in seen_states:
                continue
            seen_states.add(state)
            cur_nc[g] += 1
            cur_zf_rem[g] -= z
            if _backtrack(idx + 1):
                return True
            cur_nc[g] -= 1
            cur_zf_rem[g] += z
        return False

    return _backtrack(0)


def assign_clusters_to_folds(
    clusters: list[dict[str, Any]],
    num_folds: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Deterministically assign clusters to `num_folds` balancing fire px, fire patches, zero-fire, and cluster count.

    Implements D-02:
      1. Sort by `(-fire_pixels, -fire_patches, cluster_id)`.
      2. Constrained LPT greedy initialization enforcing `floor(N/K) <= nc_f <= ceil(N/K)` and `zf_f <= max_zf`.
      3. Exhaustive single-cluster move and two-cluster swap local search minimizing `J`,
         tie-broken deterministically using `numpy.random.default_rng(seed)`.
    """
    if num_folds < 2:
        raise ValueError(f"num_folds must be >= 2, got {num_folds}")
    n_clusters = len(clusters)
    if n_clusters < num_folds:
        raise ValueError(f"Need at least num_folds ({num_folds}) clusters, got {n_clusters}")

    ordered = sorted(
        clusters,
        key=lambda c: (-int(c["fire_pixels"]), -int(c["fire_patches"]), str(c["cluster_id"])),
    )

    min_nc = n_clusters // num_folds
    max_nc = math.ceil(n_clusters / num_folds)
    all_zf = [int(c["zero_fire_tiles"]) for c in ordered]
    total_zf = sum(all_zf)
    max_cluster_zf = max(all_zf)
    max_zf = max(math.ceil(total_zf / num_folds) if total_zf > 0 else 0, max_cluster_zf)
    while not _can_pack_remaining(all_zf, [0] * num_folds, [0] * num_folds, min_nc, max_nc, max_zf):
        max_zf += 1

    mean_px = sum(int(c["fire_pixels"]) for c in ordered) / num_folds
    mean_fp = sum(int(c["fire_patches"]) for c in ordered) / num_folds
    target_zf = total_zf / num_folds
    target_nc = n_clusters / num_folds

    # Track fold totals during greedy LPT initialization.
    fold_px = [0] * num_folds
    fold_fp = [0] * num_folds
    fold_zf = [0] * num_folds
    fold_nc = [0] * num_folds
    assignment: dict[str, int] = {}

    for idx, c in enumerate(ordered):
        c_px = int(c["fire_pixels"])
        c_fp = int(c["fire_patches"])
        c_zf = int(c["zero_fire_tiles"])
        rem_zf_list = all_zf[idx + 1 :]

        eligible: list[int] = []
        for f in range(num_folds):
            if fold_nc[f] + 1 > max_nc:
                continue
            if fold_zf[f] + c_zf > max_zf:
                continue
            fold_nc[f] += 1
            fold_zf[f] += c_zf
            ok = _can_pack_remaining(rem_zf_list, fold_nc, fold_zf, min_nc, max_nc, max_zf)
            fold_nc[f] -= 1
            fold_zf[f] -= c_zf
            if ok:
                eligible.append(f)

        if not eligible:
            raise RuntimeError(f"Constrained LPT greedy found no eligible fold for cluster {c['cluster_id']}")

        best_f = min(
            eligible,
            key=lambda f: (fold_px[f], fold_fp[f], fold_zf[f], fold_nc[f], f),
        )
        assignment[str(c["cluster_id"])] = best_f
        fold_px[best_f] += c_px
        fold_fp[best_f] += c_fp
        fold_zf[best_f] += c_zf
        fold_nc[best_f] += 1

    # Local search refinement: exhaustive single-move and two-cluster swap.
    cluster_by_id = {str(c["cluster_id"]): c for c in ordered}
    cids = [str(c["cluster_id"]) for c in ordered]
    rng = np.random.default_rng(seed)

    current_j = _compute_balance_objective(
        fold_px, fold_fp, fold_zf, fold_nc, mean_px, mean_fp, target_zf, target_nc
    )

    while True:
        candidates: list[tuple[str, Any]] = []
        # Single-cluster moves
        for cid in cids:
            src = assignment[cid]
            if fold_nc[src] - 1 < min_nc:
                continue
            c = cluster_by_id[cid]
            c_zf = int(c["zero_fire_tiles"])
            for dst in range(num_folds):
                if dst == src:
                    continue
                if fold_nc[dst] + 1 > max_nc:
                    continue
                if fold_zf[dst] + c_zf > max_zf:
                    continue
                candidates.append(("move", (cid, src, dst)))

        # Two-cluster swaps across distinct folds
        for i in range(len(cids)):
            cid_a = cids[i]
            f_a = assignment[cid_a]
            ca = cluster_by_id[cid_a]
            zf_a = int(ca["zero_fire_tiles"])
            for j in range(i + 1, len(cids)):
                cid_b = cids[j]
                f_b = assignment[cid_b]
                if f_a == f_b:
                    continue
                cb = cluster_by_id[cid_b]
                zf_b = int(cb["zero_fire_tiles"])
                if fold_zf[f_a] - zf_a + zf_b > max_zf:
                    continue
                if fold_zf[f_b] - zf_b + zf_a > max_zf:
                    continue
                candidates.append(("swap", (cid_a, f_a, cid_b, f_b)))

        if not candidates:
            break

        order = rng.permutation(len(candidates))
        best_j = current_j - 1e-12
        best_action: tuple[str, Any] | None = None

        for idx in order:
            kind, payload = candidates[int(idx)]
            if kind == "move":
                cid, src, dst = payload
                c = cluster_by_id[cid]
                px, fp, zf = int(c["fire_pixels"]), int(c["fire_patches"]), int(c["zero_fire_tiles"])
                fold_px[src] -= px
                fold_px[dst] += px
                fold_fp[src] -= fp
                fold_fp[dst] += fp
                fold_zf[src] -= zf
                fold_zf[dst] += zf
                fold_nc[src] -= 1
                fold_nc[dst] += 1
                new_j = _compute_balance_objective(
                    fold_px, fold_fp, fold_zf, fold_nc, mean_px, mean_fp, target_zf, target_nc
                )
                fold_px[src] += px
                fold_px[dst] -= px
                fold_fp[src] += fp
                fold_fp[dst] -= fp
                fold_zf[src] += zf
                fold_zf[dst] -= zf
                fold_nc[src] += 1
                fold_nc[dst] -= 1
            else:
                cid_a, f_a, cid_b, f_b = payload
                ca, cb = cluster_by_id[cid_a], cluster_by_id[cid_b]
                dpx = int(cb["fire_pixels"]) - int(ca["fire_pixels"])
                dfp = int(cb["fire_patches"]) - int(ca["fire_patches"])
                dzf = int(cb["zero_fire_tiles"]) - int(ca["zero_fire_tiles"])
                fold_px[f_a] += dpx
                fold_px[f_b] -= dpx
                fold_fp[f_a] += dfp
                fold_fp[f_b] -= dfp
                fold_zf[f_a] += dzf
                fold_zf[f_b] -= dzf
                new_j = _compute_balance_objective(
                    fold_px, fold_fp, fold_zf, fold_nc, mean_px, mean_fp, target_zf, target_nc
                )
                fold_px[f_a] -= dpx
                fold_px[f_b] += dpx
                fold_fp[f_a] -= dfp
                fold_fp[f_b] += dfp
                fold_zf[f_a] -= dzf
                fold_zf[f_b] += dzf

            if new_j < best_j:
                best_j = new_j
                best_action = (kind, payload)

        if best_action is None:
            break

        kind, payload = best_action
        if kind == "move":
            cid, src, dst = payload
            c = cluster_by_id[cid]
            px, fp, zf = int(c["fire_pixels"]), int(c["fire_patches"]), int(c["zero_fire_tiles"])
            assignment[cid] = dst
            fold_px[src] -= px
            fold_px[dst] += px
            fold_fp[src] -= fp
            fold_fp[dst] += fp
            fold_zf[src] -= zf
            fold_zf[dst] += zf
            fold_nc[src] -= 1
            fold_nc[dst] += 1
        else:
            cid_a, f_a, cid_b, f_b = payload
            ca, cb = cluster_by_id[cid_a], cluster_by_id[cid_b]
            dpx = int(cb["fire_pixels"]) - int(ca["fire_pixels"])
            dfp = int(cb["fire_patches"]) - int(ca["fire_patches"])
            dzf = int(cb["zero_fire_tiles"]) - int(ca["zero_fire_tiles"])
            assignment[cid_a] = f_b
            assignment[cid_b] = f_a
            fold_px[f_a] += dpx
            fold_px[f_b] -= dpx
            fold_fp[f_a] += dfp
            fold_fp[f_b] -= dfp
            fold_zf[f_a] += dzf
            fold_zf[f_b] -= dzf
        current_j = best_j

    return assignment


def build_fusioka_split_manifest(
    tile_stats: list[dict[str, Any]],
    cfg: dict[str, Any],
    scene_geo: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct the versioned `fusioka_24c_5f_seed42_v1` split manifest, inner 4-folds, and macro holdout."""
    splits_cfg = cfg["splits"]
    seed = int(cfg["project"]["seed"])
    num_folds = int(splits_cfg["num_folds"])
    inner_num_folds = int(splits_cfg["inner_num_folds"])
    locked_pairs = [list(p) for p in splits_cfg["locked_close_pairs"]]
    zero_fire_tiles = set(splits_cfg["zero_fire_tiles"])
    macro_tiles = list(splits_cfg["macro_regional_holdout_tiles"])
    manifest_id = str(splits_cfg.get("split_manifest_id", DEFAULT_SPLIT_MANIFEST_ID))

    clusters = build_clusters(tile_stats, locked_pairs=locked_pairs, zero_fire_tiles=zero_fire_tiles)
    cluster_to_fold = assign_clusters_to_folds(clusters, num_folds=num_folds, seed=seed)

    cluster_by_id = {c["cluster_id"]: c for c in clusters}
    tile_to_cluster: dict[str, str] = {}
    tile_to_fold: dict[str, int] = {}
    for c in clusters:
        f = cluster_to_fold[c["cluster_id"]]
        for t in c["tiles"]:
            tile_to_cluster[t] = c["cluster_id"]
            tile_to_fold[t] = f

    outer_fold_summary: list[dict[str, Any]] = []
    inner_4fold_splits: dict[str, dict[str, int]] = {}

    for f in range(num_folds):
        test_clusters = sorted(cid for cid, fold in cluster_to_fold.items() if fold == f)
        train_clusters = sorted(cid for cid, fold in cluster_to_fold.items() if fold != f)
        test_tiles = sorted(t for cid in test_clusters for t in cluster_by_id[cid]["tiles"])
        train_tiles = sorted(t for cid in train_clusters for t in cluster_by_id[cid]["tiles"])

        outer_fold_summary.append(
            {
                "outer_fold": f,
                "n_clusters": len(test_clusters),
                "n_tiles": len(test_tiles),
                "clusters": test_clusters,
                "tiles": test_tiles,
                "zero_fire_tiles": sorted(t for t in test_tiles if t in zero_fire_tiles),
                "n_zero_fire_tiles": sum(1 for t in test_tiles if t in zero_fire_tiles),
                "fire_pixels": sum(cluster_by_id[cid]["fire_pixels"] for cid in test_clusters),
                "fire_patches": sum(cluster_by_id[cid]["fire_patches"] for cid in test_clusters),
                "total_patches": sum(cluster_by_id[cid]["total_patches"] for cid in test_clusters),
                "valid_patches": sum(cluster_by_id[cid]["valid_patches"] for cid in test_clusters),
                "jointly_valid_patches": sum(
                    cluster_by_id[cid]["jointly_valid_patches"] for cid in test_clusters
                ),
                "valid_pixels": sum(cluster_by_id[cid]["valid_pixels"] for cid in test_clusters),
                "train_clusters_count": len(train_clusters),
                "train_tiles_count": len(train_tiles),
            }
        )

        # Inner 4-fold cluster partition strictly inside outer_train clusters.
        train_cluster_objs = [cluster_by_id[cid] for cid in train_clusters]
        inner_4fold_splits[str(f)] = assign_clusters_to_folds(
            train_cluster_objs,
            num_folds=inner_num_folds,
            seed=seed,
        )

    # Macro-regional holdout (>= 1,000 km South America)
    all_tiles = sorted(tile_to_fold.keys())
    holdout_set = set(macro_tiles)
    train_macro_tiles = [t for t in all_tiles if t not in holdout_set]

    by_tile = {r["tile_id"]: r for r in tile_stats}
    holdout_fire_px = sum(int(by_tile[t]["fire_pixels"]) for t in macro_tiles if t in by_tile)
    train_macro_fire_px = sum(int(by_tile[t]["fire_pixels"]) for t in train_macro_tiles if t in by_tile)

    pair_distances_km: dict[str, float] = {}
    min_macro_sep_km: float | None = None
    if scene_geo:
        for t1, t2 in locked_pairs:
            if t1 in scene_geo and t2 in scene_geo:
                d = haversine_km(
                    scene_geo[t1]["center_lat"],
                    scene_geo[t1]["center_lon"],
                    scene_geo[t2]["center_lat"],
                    scene_geo[t2]["center_lon"],
                )
                pair_distances_km[f"{t1}_{t2}"] = round(d, 2)
        cross_dists = [
            haversine_km(
                scene_geo[ht]["center_lat"],
                scene_geo[ht]["center_lon"],
                scene_geo[tr]["center_lat"],
                scene_geo[tr]["center_lon"],
            )
            for ht in macro_tiles
            for tr in train_macro_tiles
            if ht in scene_geo and tr in scene_geo
        ]
        if cross_dists:
            min_macro_sep_km = round(min(cross_dists), 2)

    return {
        "split_manifest_id": manifest_id,
        "cv_strategy": str(splits_cfg["cv_strategy"]),
        "seed": seed,
        "num_folds": num_folds,
        "inner_num_folds": inner_num_folds,
        "num_clusters": len(clusters),
        "num_tiles": len(all_tiles),
        "locked_close_pairs": locked_pairs,
        "locked_pair_distances_km": pair_distances_km,
        "zero_fire_tiles": sorted(zero_fire_tiles),
        "never_use_upstream_mixed_folds": bool(splits_cfg.get("never_use_upstream_mixed_folds", True)),
        "clusters": clusters,
        "cluster_to_fold": cluster_to_fold,
        "tile_to_cluster": tile_to_cluster,
        "tile_to_fold": tile_to_fold,
        "outer_fold_summary": outer_fold_summary,
        "inner_4fold_splits": inner_4fold_splits,
        "macro_regional_holdout": {
            "region": str(splits_cfg["macro_regional_holdout_region"]),
            "threshold_km": float(splits_cfg["macro_regional_holdout_km"]),
            "min_haversine_km": min_macro_sep_km,
            "holdout_tiles": sorted(macro_tiles),
            "train_tiles": sorted(train_macro_tiles),
            "holdout_fire_pixels": holdout_fire_px,
            "train_fire_pixels": train_macro_fire_px,
        },
        "scene_geo": scene_geo or {},
    }


def audit_split_manifest(
    manifest: dict[str, Any],
    *,
    expected_tiles: set[str] | None = None,
    locked_pairs: list[list[str] | tuple[str, str]] | None = None,
    expected_num_clusters: int = 24,
    expected_num_folds: int = 5,
    min_macro_holdout_km: float = 1000.0,
) -> dict[str, Any]:
    """Run strict zero-overlap, locked-pair, inner-fold, and macro-holdout verification checks.

    Raises ValueError immediately if any leakage or structural violation is detected.
    """
    if not manifest.get("never_use_upstream_mixed_folds", False):
        raise ValueError("never_use_upstream_mixed_folds must be True")

    tile_to_fold: dict[str, int] = manifest["tile_to_fold"]
    tile_to_cluster: dict[str, str] = manifest["tile_to_cluster"]
    cluster_to_fold: dict[str, int] = manifest["cluster_to_fold"]
    clusters: list[dict[str, Any]] = manifest["clusters"]
    num_folds = int(manifest["num_folds"])

    if num_folds != expected_num_folds:
        raise ValueError(f"Expected {expected_num_folds} outer folds, got {num_folds}")
    if len(clusters) != expected_num_clusters:
        raise ValueError(f"Expected {expected_num_clusters} clusters, got {len(clusters)}")
    if set(cluster_to_fold.keys()) != {c["cluster_id"] for c in clusters}:
        raise ValueError("cluster_to_fold keys do not match clusters list")

    all_tiles = set(tile_to_fold.keys())
    if expected_tiles is not None and all_tiles != expected_tiles:
        missing = sorted(expected_tiles - all_tiles)
        extra = sorted(all_tiles - expected_tiles)
        raise ValueError(f"Tile mismatch in manifest: missing={missing}, extra={extra}")

    # Verify every cluster maps its tiles cleanly and outer folds have zero overlap.
    fold_tiles: dict[int, set[str]] = {f: set() for f in range(num_folds)}
    fold_clusters: dict[int, set[str]] = {f: set() for f in range(num_folds)}
    seen_tiles: list[str] = []
    for c in clusters:
        cid = c["cluster_id"]
        f = int(cluster_to_fold[cid])
        if not (0 <= f < num_folds):
            raise ValueError(f"Invalid fold {f} for cluster {cid}")
        fold_clusters[f].add(cid)
        for t in c["tiles"]:
            if tile_to_cluster.get(t) != cid:
                raise ValueError(f"tile_to_cluster mismatch for {t}: {tile_to_cluster.get(t)} vs {cid}")
            if int(tile_to_fold.get(t, -1)) != f:
                raise ValueError(f"tile_to_fold mismatch for {t}: {tile_to_fold.get(t)} vs {f}")
            fold_tiles[f].add(t)
            seen_tiles.append(t)

    if len(seen_tiles) != len(set(seen_tiles)):
        raise ValueError("Duplicate tile detected across clusters")
    if set(seen_tiles) != all_tiles:
        raise ValueError("Cluster tile union does not equal tile_to_fold keys")

    # Pairwise zero-overlap across outer folds & train/test disjointness
    for f in range(num_folds):
        test_t = fold_tiles[f]
        test_c = fold_clusters[f]
        train_t = set().union(*(fold_tiles[g] for g in range(num_folds) if g != f))
        train_c = set().union(*(fold_clusters[g] for g in range(num_folds) if g != f))
        if test_t & train_t:
            raise ValueError(f"Outer fold {f} tile overlap between train and test: {sorted(test_t & train_t)}")
        if test_c & train_c:
            raise ValueError(
                f"Outer fold {f} cluster overlap between train and test: {sorted(test_c & train_c)}"
            )
        if not test_t:
            raise ValueError(f"Outer fold {f} has empty test tile set")

    # Locked pair enforcement
    pairs_to_check = locked_pairs if locked_pairs is not None else manifest.get("locked_close_pairs", [])
    for pair in pairs_to_check:
        t1, t2 = pair[0], pair[1]
        if t1 not in tile_to_cluster or t2 not in tile_to_cluster:
            raise ValueError(f"Locked pair {pair} missing from manifest")
        if tile_to_cluster[t1] != tile_to_cluster[t2]:
            raise ValueError(
                f"Locked pair {pair} split across clusters: {tile_to_cluster[t1]} vs {tile_to_cluster[t2]}"
            )
        if tile_to_fold[t1] != tile_to_fold[t2]:
            raise ValueError(
                f"Locked pair {pair} split across folds: {tile_to_fold[t1]} vs {tile_to_fold[t2]}"
            )

    # Fold balance constraints check
    cluster_by_id = {c["cluster_id"]: c for c in clusters}
    min_nc = len(clusters) // num_folds
    max_nc = math.ceil(len(clusters) / num_folds)
    zero_fire_set = set(manifest.get("zero_fire_tiles", []))
    all_cluster_zf = [sum(1 for t in c["tiles"] if t in zero_fire_set) for c in clusters]
    total_zf = sum(all_cluster_zf)
    max_cluster_zf = max(all_cluster_zf)
    max_zf = max(math.ceil(total_zf / num_folds) if total_zf > 0 else 0, max_cluster_zf)
    while not _can_pack_remaining(
        all_cluster_zf, [0] * num_folds, [0] * num_folds, min_nc, max_nc, max_zf
    ):
        max_zf += 1
    for f in range(num_folds):
        nc_f = len(fold_clusters[f])
        zf_f = sum(1 for t in fold_tiles[f] if t in zero_fire_set)
        if not (min_nc <= nc_f <= max_nc):
            raise ValueError(f"Outer fold {f} cluster count {nc_f} outside [{min_nc}, {max_nc}]")
        if zf_f > max_zf:
            raise ValueError(f"Outer fold {f} zero-fire tile count {zf_f} exceeds max {max_zf}")

    # Verify outer_fold_summary consistency if present.
    outer_summary = manifest.get("outer_fold_summary")
    if outer_summary is not None:
        if len(outer_summary) != num_folds:
            raise ValueError(
                f"outer_fold_summary length {len(outer_summary)} != expected {num_folds}"
            )
        for row in outer_summary:
            f = int(row["outer_fold"])
            if set(row["clusters"]) != fold_clusters[f]:
                raise ValueError(f"outer_fold_summary fold {f} clusters mismatch")
            if set(row["tiles"]) != fold_tiles[f]:
                raise ValueError(f"outer_fold_summary fold {f} tiles mismatch")
            exp_px = sum(int(cluster_by_id[cid].get("fire_pixels", 0)) for cid in fold_clusters[f])
            if int(row.get("fire_pixels", exp_px)) != exp_px:
                raise ValueError(f"outer_fold_summary fold {f} fire_pixels mismatch")

    # Inner 4-fold leakage, non-emptiness & balance coverage audit
    inner_splits: dict[str, dict[str, int]] = manifest.get("inner_4fold_splits", {})
    if set(inner_splits.keys()) != {str(f) for f in range(num_folds)}:
        raise ValueError(f"Missing inner_4fold_splits for outer folds: got {sorted(inner_splits.keys())}")
    inner_num_folds = int(manifest.get("inner_num_folds", 4))
    for f in range(num_folds):
        expected_train_c = set().union(*(fold_clusters[g] for g in range(num_folds) if g != f))
        inner_map = inner_splits[str(f)]
        if set(inner_map.keys()) != expected_train_c:
            raise ValueError(
                f"Outer fold {f} inner_4fold_splits keys do not match outer_train clusters"
            )
        if set(inner_map.keys()) & fold_clusters[f]:
            raise ValueError(f"Outer fold {f} inner split leaked outer_test clusters!")
        in_fold_clusters: dict[int, list[str]] = {k: [] for k in range(inner_num_folds)}
        for cid, infold in inner_map.items():
            in_i = int(infold)
            if not (0 <= in_i < inner_num_folds):
                raise ValueError(f"Invalid inner fold {infold} for {cid} in outer fold {f}")
            in_fold_clusters[in_i].append(cid)
        min_nc_in = len(expected_train_c) // inner_num_folds
        max_nc_in = math.ceil(len(expected_train_c) / inner_num_folds)
        train_zf_list = [
            sum(1 for t in cluster_by_id[cid]["tiles"] if t in zero_fire_set)
            for cid in sorted(expected_train_c)
        ]
        total_zf_in = sum(train_zf_list)
        max_cluster_zf_in = max(train_zf_list) if train_zf_list else 0
        max_zf_in = max(
            math.ceil(total_zf_in / inner_num_folds) if total_zf_in > 0 else 0,
            max_cluster_zf_in,
        )
        while not _can_pack_remaining(
            train_zf_list,
            [0] * inner_num_folds,
            [0] * inner_num_folds,
            min_nc_in,
            max_nc_in,
            max_zf_in,
        ):
            max_zf_in += 1
        for in_i in range(inner_num_folds):
            nc_in = len(in_fold_clusters[in_i])
            zf_in = sum(
                sum(1 for t in cluster_by_id[cid]["tiles"] if t in zero_fire_set)
                for cid in in_fold_clusters[in_i]
            )
            if nc_in == 0:
                raise ValueError(f"Outer fold {f} inner fold {in_i} is empty")
            if not (min_nc_in <= nc_in <= max_nc_in):
                raise ValueError(
                    f"Outer fold {f} inner fold {in_i} cluster count {nc_in} outside [{min_nc_in}, {max_nc_in}]"
                )
            if zf_in > max_zf_in:
                raise ValueError(
                    f"Outer fold {f} inner fold {in_i} zero-fire count {zf_in} exceeds max {max_zf_in}"
                )

    # Macro-regional holdout check
    macro = manifest.get("macro_regional_holdout", {})
    holdout_tiles = set(macro.get("holdout_tiles", []))
    train_macro_tiles = set(macro.get("train_tiles", []))
    if not holdout_tiles or not train_macro_tiles:
        raise ValueError("Macro-regional holdout and train tile sets must both be non-empty")
    if holdout_tiles & train_macro_tiles:
        raise ValueError(f"Macro holdout overlap: {sorted(holdout_tiles & train_macro_tiles)}")
    if (holdout_tiles | train_macro_tiles) != all_tiles:
        raise ValueError("Macro holdout + train tiles do not partition all tiles")
    for pair in pairs_to_check:
        in_h = [t in holdout_tiles for t in pair]
        if any(in_h) and not all(in_h):
            raise ValueError(f"Locked pair {pair} split across macro-regional holdout boundary")

    min_dist = macro.get("min_haversine_km")
    scene_geo = manifest.get("scene_geo") or {}
    if scene_geo and all(t in scene_geo for t in all_tiles):
        recomputed_min = min(
            haversine_km(
                scene_geo[ht]["center_lat"],
                scene_geo[ht]["center_lon"],
                scene_geo[tr]["center_lat"],
                scene_geo[tr]["center_lon"],
            )
            for ht in holdout_tiles
            for tr in train_macro_tiles
        )
        if recomputed_min < min_macro_holdout_km:
            raise ValueError(
                f"Macro holdout recomputed min distance {recomputed_min:.2f} km < required {min_macro_holdout_km} km"
            )
        if min_dist is not None and abs(float(min_dist) - round(recomputed_min, 2)) > 0.5:
            raise ValueError(
                f"Macro holdout min_haversine_km {min_dist} inconsistent with scene_geo ({recomputed_min:.2f} km)"
            )
        min_dist = round(recomputed_min, 2)
    elif min_dist is not None and float(min_dist) < min_macro_holdout_km:
        raise ValueError(
            f"Macro holdout min distance {min_dist} km < required {min_macro_holdout_km} km"
        )

    return {
        "passed": True,
        "split_manifest_id": manifest["split_manifest_id"],
        "num_tiles": len(all_tiles),
        "num_clusters": len(clusters),
        "num_outer_folds": num_folds,
        "num_inner_folds": inner_num_folds,
        "outer_train_test_tile_overlap_count": 0,
        "outer_train_test_cluster_overlap_count": 0,
        "inner_vs_outer_test_overlap_count": 0,
        "locked_pairs_intact": True,
        "locked_pair_distances_km": manifest.get("locked_pair_distances_km", {}),
        "macro_holdout_overlap_count": 0,
        "macro_holdout_min_haversine_km": min_dist,
        "never_use_upstream_mixed_folds": True,
    }


def export_split_artifacts(
    manifest: dict[str, Any],
    audit: dict[str, Any],
    tables_dir: Path,
) -> dict[str, Path]:
    """Write versioned JSON split manifest, tile/fold CSVs, and zero-overlap audit JSON."""
    import pandas as pd

    tables_dir.mkdir(parents=True, exist_ok=True)
    mid = manifest["split_manifest_id"]

    manifest_path = tables_dir / f"split_manifest_{mid}.json"
    audit_path = tables_dir / f"split_audit_{mid}.json"
    tile_csv_path = tables_dir / f"{mid}_tile_folds.csv"
    fold_csv_path = tables_dir / f"{mid}_fold_summary.csv"

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")

    zero_set = set(manifest["zero_fire_tiles"])
    macro_holdout = set(manifest["macro_regional_holdout"]["holdout_tiles"])
    cluster_by_id = {c["cluster_id"]: c for c in manifest["clusters"]}
    geo = manifest.get("scene_geo", {})

    tile_rows = []
    for tile_id in sorted(manifest["tile_to_fold"]):
        cid = manifest["tile_to_cluster"][tile_id]
        c = cluster_by_id[cid]
        g = geo.get(tile_id, {})
        tile_rows.append(
            {
                "split_manifest_id": mid,
                "tile_id": tile_id,
                "cluster_id": cid,
                "outer_fold": int(manifest["tile_to_fold"][tile_id]),
                "is_locked_pair": bool(c["is_locked_pair"]),
                "is_zero_fire_tile": tile_id in zero_set,
                "macro_holdout_partition": "holdout" if tile_id in macro_holdout else "train",
                "center_lat": g.get("center_lat"),
                "center_lon": g.get("center_lon"),
                "swath_timestamp": g.get("swath_timestamp"),
            }
        )
    pd.DataFrame(tile_rows).to_csv(tile_csv_path, index=False)

    fold_rows = []
    for row in manifest["outer_fold_summary"]:
        fold_rows.append(
            {
                "split_manifest_id": mid,
                "outer_fold": row["outer_fold"],
                "n_clusters": row["n_clusters"],
                "n_tiles": row["n_tiles"],
                "n_zero_fire_tiles": row["n_zero_fire_tiles"],
                "zero_fire_tiles": ";".join(row["zero_fire_tiles"]),
                "clusters": ";".join(row["clusters"]),
                "tiles": ";".join(row["tiles"]),
                "fire_pixels": row["fire_pixels"],
                "fire_patches": row["fire_patches"],
                "total_patches": row["total_patches"],
                "valid_patches": row["valid_patches"],
                "jointly_valid_patches": row["jointly_valid_patches"],
                "valid_pixels": row["valid_pixels"],
            }
        )
    pd.DataFrame(fold_rows).to_csv(fold_csv_path, index=False)

    return {
        "manifest_json": manifest_path,
        "audit_json": audit_path,
        "tile_folds_csv": tile_csv_path,
        "fold_summary_csv": fold_csv_path,
    }
