"""Tests for D-02 24-cluster 5-fold splits, deterministic seed=42, locked pairs, and leakage rejection."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.splits import (
    assign_clusters_to_folds,
    audit_split_manifest,
    build_clusters,
    build_fusioka_split_manifest,
    haversine_km,
    utm_to_wgs84,
)
from src.utils.config import REPO_ROOT, load_config


def _make_synthetic_tile_stats() -> list[dict]:
    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T43TGH", "T21WXU", "T30PYB"}
    rows = []
    for idx, t in enumerate(tiles):
        is_zf = t in zero_fire
        rows.append(
            {
                "tile_id": t,
                "fire_pixels": 0 if is_zf else (idx + 1) * 100,
                "fire_patches": 0 if is_zf else (idx % 12) + 1,
                "total_patches": 484,
                "valid_patches": 480,
                "jointly_valid_patches": 480,
                "valid_pixels": 30000000,
            }
        )
    return rows


def test_utm_to_wgs84_and_haversine_sanity() -> None:
    # Equator at central meridian of zone 31N (EPSG:32631): easting=500000, northing=0 -> (0 deg, 3 deg)
    lat, lon = utm_to_wgs84(500000.0, 0.0, 32631)
    assert lat == pytest.approx(0.0, abs=1e-6)
    assert lon == pytest.approx(3.0, abs=1e-6)
    assert haversine_km(0.0, 0.0, 0.0, 1.0) == pytest.approx(111.195, abs=0.2)


def test_deterministic_split_and_adversarial_corruption_failures() -> None:
    cfg = load_config()
    tile_stats = _make_synthetic_tile_stats()

    m1 = build_fusioka_split_manifest(tile_stats, cfg)
    m2 = build_fusioka_split_manifest(tile_stats, cfg)
    assert m1["cluster_to_fold"] == m2["cluster_to_fold"]
    assert m1["tile_to_fold"] == m2["tile_to_fold"]
    assert m1["inner_4fold_splits"] == m2["inner_4fold_splits"]

    expected_tiles = {r["tile_id"] for r in tile_stats}
    audit = audit_split_manifest(m1, expected_tiles=expected_tiles)
    assert audit["passed"] is True
    assert audit["locked_pairs_intact"] is True

    # 1. Corrupt: split locked pair {T52WES, T52VFQ} across folds
    bad_pair = copy.deepcopy(m1)
    f_wes = bad_pair["tile_to_fold"]["T52WES"]
    bad_pair["tile_to_fold"]["T52VFQ"] = (f_wes + 1) % 5
    with pytest.raises(ValueError):
        audit_split_manifest(bad_pair, expected_tiles=expected_tiles)

    # 2. Corrupt: split locked pair across different clusters
    bad_cluster = copy.deepcopy(m1)
    bad_cluster["tile_to_cluster"]["T39UXT"] = "C_T39UXT"
    with pytest.raises(ValueError):
        audit_split_manifest(bad_cluster, expected_tiles=expected_tiles)

    # 3. Corrupt: duplicate tile across two clusters (causes train/test overlap)
    bad_dup = copy.deepcopy(m1)
    # Find another cluster in a different fold and inject T12TUQ into its tiles
    f_12 = bad_dup["tile_to_fold"]["T12TUQ"]
    for c in bad_dup["clusters"]:
        if bad_dup["cluster_to_fold"][c["cluster_id"]] != f_12:
            c["tiles"].append("T12TUQ")
            break
    with pytest.raises(ValueError):
        audit_split_manifest(bad_dup, expected_tiles=expected_tiles)

    # 4. Corrupt: leak outer_test cluster into inner_4fold_splits
    bad_inner = copy.deepcopy(m1)
    test_cid = next(cid for cid, f in bad_inner["cluster_to_fold"].items() if f == 0)
    bad_inner["inner_4fold_splits"]["0"][test_cid] = 0
    with pytest.raises(ValueError):
        audit_split_manifest(bad_inner, expected_tiles=expected_tiles)

    # 5. Corrupt: macro-regional holdout < 1000 km
    bad_macro = copy.deepcopy(m1)
    bad_macro["macro_regional_holdout"]["min_haversine_km"] = 850.0
    with pytest.raises(ValueError, match="1000"):
        audit_split_manifest(bad_macro, expected_tiles=expected_tiles)

    # 6. Corrupt: prohibited upstream mixed folds flag turned off
    bad_flag = copy.deepcopy(m1)
    bad_flag["never_use_upstream_mixed_folds"] = False
    with pytest.raises(ValueError, match="never_use_upstream_mixed_folds"):
        audit_split_manifest(bad_flag, expected_tiles=expected_tiles)

    # 7. Corrupt: empty inner fold
    bad_empty_inner = copy.deepcopy(m1)
    for cid in list(bad_empty_inner["inner_4fold_splits"]["0"].keys()):
        if bad_empty_inner["inner_4fold_splits"]["0"][cid] == 3:
            bad_empty_inner["inner_4fold_splits"]["0"][cid] = 0
    with pytest.raises(ValueError, match="inner fold"):
        audit_split_manifest(bad_empty_inner, expected_tiles=expected_tiles)

    # 8. Corrupt: outer_fold_summary fire_pixels falsified
    bad_summary = copy.deepcopy(m1)
    bad_summary["outer_fold_summary"][0]["fire_pixels"] += 999
    with pytest.raises(ValueError, match="outer_fold_summary"):
        audit_split_manifest(bad_summary, expected_tiles=expected_tiles)

    # 9. Corrupt: empty macro holdout tiles
    bad_macro_empty = copy.deepcopy(m1)
    bad_macro_empty["macro_regional_holdout"]["train_tiles"] = sorted(expected_tiles)
    bad_macro_empty["macro_regional_holdout"]["holdout_tiles"] = []
    with pytest.raises(ValueError, match="non-empty"):
        audit_split_manifest(bad_macro_empty, expected_tiles=expected_tiles)


def test_assign_clusters_handles_multi_zerofire_locked_clusters() -> None:
    # Case 1: locked pair with 2 zero-fire tiles alongside singletons and fire clusters
    clusters_1 = [
        {"cluster_id": "C_A", "fire_pixels": 1000, "fire_patches": 10, "zero_fire_tiles": 0},
        {"cluster_id": "C_B", "fire_pixels": 900, "fire_patches": 9, "zero_fire_tiles": 0},
        {"cluster_id": "C_C", "fire_pixels": 800, "fire_patches": 8, "zero_fire_tiles": 0},
        {"cluster_id": "C_D", "fire_pixels": 700, "fire_patches": 7, "zero_fire_tiles": 0},
        {"cluster_id": "C_Z2", "fire_pixels": 0, "fire_patches": 0, "zero_fire_tiles": 2},
        {"cluster_id": "C_Z1a", "fire_pixels": 0, "fire_patches": 0, "zero_fire_tiles": 1},
        {"cluster_id": "C_Z1b", "fire_pixels": 0, "fire_patches": 0, "zero_fire_tiles": 1},
        {"cluster_id": "C_E", "fire_pixels": 100, "fire_patches": 1, "zero_fire_tiles": 0},
    ]
    a1 = assign_clusters_to_folds(clusters_1, num_folds=4, seed=42)
    assert len(a1) == 8
    for f in range(4):
        cids = [k for k, v in a1.items() if v == f]
        assert len(cids) == 2
        assert sum(next(c["zero_fire_tiles"] for c in clusters_1 if c["cluster_id"] == k) for k in cids) <= 2

    # Case 2: mixed 1-zf clusters + 2-zf cluster where naive LPT strands the 2-zf cluster
    clusters_2 = [
        {"cluster_id": "C_M1", "fire_pixels": 100, "fire_patches": 1, "zero_fire_tiles": 1},
        {"cluster_id": "C_M2", "fire_pixels": 90, "fire_patches": 1, "zero_fire_tiles": 1},
        {"cluster_id": "C_Z2", "fire_pixels": 0, "fire_patches": 0, "zero_fire_tiles": 2},
        {"cluster_id": "C_A", "fire_pixels": 50, "fire_patches": 1, "zero_fire_tiles": 0},
    ]
    a2 = assign_clusters_to_folds(clusters_2, num_folds=2, seed=42)
    assert len(a2) == 4
    assert a2["C_M1"] == a2["C_M2"]
    assert a2["C_Z2"] != a2["C_M1"]

    # Case 3: full manifest with a locked pair of 2 zero-fire tiles passes audit_split_manifest
    cfg = copy.deepcopy(load_config())
    tile_stats = _make_synthetic_tile_stats()
    # Replace locked pair {T52WES, T52VFQ} with two zero-fire tiles {T19FDA, T43TGH}
    cfg["splits"]["locked_close_pairs"] = [["T19FDA", "T43TGH"], ["T39TWN", "T39UXT"]]
    cfg["splits"]["macro_regional_holdout_tiles"] = ["T19FDA", "T43TGH", "T20JQR", "T21LVK", "T22MEA"]
    m_zf2 = build_fusioka_split_manifest(tile_stats, cfg)
    audit_zf2 = audit_split_manifest(
        m_zf2,
        expected_tiles={r["tile_id"] for r in tile_stats},
        locked_pairs=cfg["splits"]["locked_close_pairs"],
    )
    assert audit_zf2["passed"] is True


def test_build_clusters_rejects_duplicate_or_missing_locked_tiles() -> None:
    stats = _make_synthetic_tile_stats()
    with pytest.raises(ValueError, match="missing"):
        build_clusters(stats, [["T52WES", "T99ZZZ"]])
    with pytest.raises(ValueError, match="multiple locked pairs"):
        build_clusters(stats, [["T52WES", "T52VFQ"], ["T52WES", "T39TWN"]])


def test_real_phase1_split_manifest_and_reproducibility() -> None:
    cfg = load_config()
    mid = cfg["splits"]["split_manifest_id"]
    tables_dir = REPO_ROOT / "outputs" / "tables"
    manifest_path = tables_dir / f"split_manifest_{mid}.json"
    audit_path = tables_dir / f"split_audit_{mid}.json"
    tile_summary_path = tables_dir / "fusioka_tile_summary.csv"

    assert manifest_path.is_file()
    assert audit_path.is_file()
    assert tile_summary_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert saved_audit["passed"] is True
    assert saved_audit["deterministic_rerun_identical"] is True

    tile_df = pd.read_csv(tile_summary_path)
    tile_stats = tile_df.to_dict(orient="records")
    rebuilt = build_fusioka_split_manifest(tile_stats, cfg, scene_geo=manifest["scene_geo"])
    assert rebuilt["cluster_to_fold"] == manifest["cluster_to_fold"]
    assert rebuilt["tile_to_fold"] == manifest["tile_to_fold"]
    assert rebuilt["inner_4fold_splits"] == manifest["inner_4fold_splits"]

    re_audit = audit_split_manifest(
        manifest,
        expected_tiles=set(tile_df["tile_id"]),
        locked_pairs=cfg["splits"]["locked_close_pairs"],
    )
    # Spoofing holdout_tiles or min_haversine_km when scene_geo is present must fail audit.
    bad_spoof = copy.deepcopy(manifest)
    bad_spoof["macro_regional_holdout"]["holdout_tiles"] = sorted(
        ["T39TWN", "T39UXT", "T37TEN", "T38SPA"]
    )
    bad_spoof["macro_regional_holdout"]["train_tiles"] = sorted(
        set(tile_df["tile_id"]) - set(bad_spoof["macro_regional_holdout"]["holdout_tiles"])
    )
    with pytest.raises(ValueError, match="inconsistent with scene_geo"):
        audit_split_manifest(
            bad_spoof,
            expected_tiles=set(tile_df["tile_id"]),
            locked_pairs=cfg["splits"]["locked_close_pairs"],
        )

    bad_close = copy.deepcopy(manifest)
    bad_close["macro_regional_holdout"]["holdout_tiles"] = ["T39TWN", "T39UXT"]
    bad_close["macro_regional_holdout"]["train_tiles"] = sorted(
        set(tile_df["tile_id"]) - {"T39TWN", "T39UXT"}
    )
    bad_close["macro_regional_holdout"]["min_haversine_km"] = None
    with pytest.raises(ValueError, match="recomputed min distance"):
        audit_split_manifest(
            bad_close,
            expected_tiles=set(tile_df["tile_id"]),
            locked_pairs=cfg["splits"]["locked_close_pairs"],
        )
    assert re_audit["outer_train_test_tile_overlap_count"] == 0
    assert re_audit["outer_train_test_cluster_overlap_count"] == 0
    assert re_audit["inner_vs_outer_test_overlap_count"] == 0
    assert manifest["tile_to_cluster"]["T52WES"] == manifest["tile_to_cluster"]["T52VFQ"] == "C_SIBERIA_52"
    assert manifest["tile_to_cluster"]["T39TWN"] == manifest["tile_to_cluster"]["T39UXT"] == "C_CASPIAN_39"
    assert manifest["locked_pair_distances_km"]["T52WES_T52VFQ"] == pytest.approx(223.05, abs=0.2)
    assert manifest["locked_pair_distances_km"]["T39TWN_T39UXT"] == pytest.approx(509.83, abs=0.2)
    assert manifest["macro_regional_holdout"]["min_haversine_km"] >= 1000.0
    assert set(manifest["macro_regional_holdout"]["holdout_tiles"]) == {
        "T19FDA", "T20JQR", "T21LVK", "T22MEA"
    }


def test_no_prohibited_upstream_split_references_in_src_or_configs() -> None:
    forbidden = ("sentinel_extracted_folds.csv", "generate_folds.py", "KFold(shuffle")
    for base in (REPO_ROOT / "src", REPO_ROOT / "configs"):
        for fpath in base.rglob("*"):
            if fpath.is_file() and fpath.suffix in {".py", ".yaml", ".yml"}:
                text = fpath.read_text(encoding="utf-8")
                for token in forbidden:
                    assert token not in text, f"Forbidden upstream split token {token!r} in {fpath}"
