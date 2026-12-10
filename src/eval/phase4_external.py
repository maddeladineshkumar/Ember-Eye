"""Phase 4 held-out external evaluation for ConformalFire-MLDL.

Zero-shot / zero-fine-tuning evaluation of verified Phase 1-3 models and baselines
on the two held-out external benchmarks without fitting, tuning, or threshold adjustment:

1. Track C — Fusioka Seamlines (1,278 L1C 256x256 patches):
   Evaluated strictly as an out-of-distribution (OOD) false-alarm / commission test
   (zero human active-fire labels exist on Seamlines). Reports ``B_RULES``
   (Kato, Liu, Murphy, Voting, Intersection), ``M2`` (ResNet18-UNet handoff),
   ``M1`` (Pure-Physics LightGBM/XGBoost), and ``M4`` (Hybrid LightGBM/XGBoost).

2. Track B — CalFire S2-25Fires (432 L2A 512x512 test chips across 4 pinned fires):
   Evaluated strictly zero-shot with [0.60, 0.50, 0.45] stretch matching, pre-scaling
   ``sat_swir``, and ``mask == 255`` exclusion, keeping the two assessments separated:
   - Assessment B1: Distributed SWIR-rule mask pixel/scene agreement across 432 test chips
     (explicitly labeled as rule-mask agreement, never independent human ground truth).
   - Assessment B2: Independent analyst-reviewed evaluation across the 233 reviewed test
     chips, strictly in chip-presence and 8-connected component overlap F1 units.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label as ndimage_label
from sklearn.metrics import average_precision_score
import tifffile
import torch
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.radiometry import (  # noqa: E402
    CALFIRE_STRETCH_MAX,
    process_calfire_l2a,
    process_fusioka_l1c,
    validate_label_values,
)
from src.data.registry import (  # noqa: E402
    audit_registry,
    connect_registry,
    utc_now_iso,
)
from src.eval.metrics import (  # noqa: E402
    B_RULE_NAMES,
    METRIC_CONTRACT_VERSION,
    SIZE_BINS,
    STRUCT_8,
    TileMetricsAccumulator,
    classify_size_bin,
    combine_b_rules,
    compute_binary_metrics_from_counts,
)
from src.features.build_parquet import file_identity, sha256_file  # noqa: E402
from src.features.swir_physics import (  # noqa: E402
    compute_batch_physics_and_texture_maps,
    resolve_feature_schema,
)
from src.models.m2_unet import (  # noqa: E402
    compute_dl_spatial_from_logits,
    load_handoff_logit_archive,
)
from src.models.tabular_gbdt import read_stage2_oof_provenance  # noqa: E402
from src.utils.config import REPO_ROOT, compute_config_hash, load_config  # noqa: E402
from src.utils.preflight import inspect_hardware  # noqa: E402

SEAMLINES_EXPECTED_PATCHES = 1278
CALFIRE_TEST_EXPECTED_CHIPS = 432
CALFIRE_REVIEW_EXPECTED_CHIPS = 233
CALFIRE_TEST_FIRES: tuple[str, ...] = ("CALDWELL", "Hopkins", "Slater", "Windy")

MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("M2", "resnet18_unet_3band", "M2_unet"),
    ("M1", "pure_physics_20m_lightgbm", "M1_lightgbm"),
    ("M1", "pure_physics_20m_xgboost", "M1_xgboost"),
    ("M4", "hybrid_unet_20m_lightgbm", "M4_lightgbm"),
    ("M4", "hybrid_unet_20m_xgboost", "M4_xgboost"),
)

DISPLAY_LABELS: dict[tuple[str, str], str] = {
    ("B_RULES", "Kato"): "B_RULES Kato",
    ("B_RULES", "Liu"): "B_RULES Liu",
    ("B_RULES", "Murphy"): "B_RULES Murphy",
    ("B_RULES", "Voting"): "B_RULES Voting",
    ("B_RULES", "Intersection"): "B_RULES Intersect.",
    ("M2", "resnet18_unet_3band"): "M2 ResNet18-UNet",
    ("M1", "pure_physics_20m_lightgbm"): "M1 LGBM",
    ("M1", "pure_physics_20m_xgboost"): "M1 XGB",
    ("M4", "hybrid_unet_20m_lightgbm"): "M4 LGBM",
    ("M4", "hybrid_unet_20m_xgboost"): "M4 XGB",
}


@dataclass(frozen=True)
class SeamlinesSample:
    """Metadata for a single Fusioka Seamlines patch."""

    patch_id: str
    image_path: Path
    kato_path: Path
    liu_path: Path
    murphy_path: Path


@dataclass(frozen=True)
class CalFireChipSample:
    """Metadata for a single held-out CalFire test chip."""

    patch_id: str
    file_name: str
    fire: str
    date: str
    day_of_burn: int
    expected_fire_px: int
    image_path: Path
    mask_path: Path
    hand_mask_path: Path | None


def _resolve(path_like: str | Path, root: Path) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return root / p


def _rel_str(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 3)


def _seamlines_alg_stem(image_stem: str) -> str:
    if "_b12b11b8a_" not in image_stem:
        raise RuntimeError(f"Unexpected Seamlines filename format (missing '_b12b11b8a_'): {image_stem}")
    return image_stem.replace("_b12b11b8a_", "_mask_")


def _discover_seamlines_samples(
    root: Path,
    *,
    expected_count: int = SEAMLINES_EXPECTED_PATCHES,
) -> list[SeamlinesSample]:
    raw_dir = root / "data" / "raw" / "fusioka_seamlines"
    img_dir = raw_dir / "gdal_patches_441"
    alg_root = raw_dir / "gdal_algorithms_441"
    if not img_dir.is_dir():
        raise RuntimeError(f"Missing Seamlines imagery directory: {img_dir}")

    samples: list[SeamlinesSample] = []
    seen: set[str] = set()
    for img_path in sorted(img_dir.glob("*.tif")):
        patch_id = img_path.stem
        if patch_id in seen:
            raise RuntimeError(f"Duplicate Seamlines patch_id detected: {patch_id}")
        seen.add(patch_id)
        alg_stem = _seamlines_alg_stem(patch_id)
        k_p = alg_root / "KatoNakamura" / f"{alg_stem}.tif"
        l_p = alg_root / "Liu" / f"{alg_stem}.tif"
        m_p = alg_root / "Murphy" / f"{alg_stem}.tif"
        for algo, mp in (("KatoNakamura", k_p), ("Liu", l_p), ("Murphy", m_p)):
            if not mp.is_file():
                raise RuntimeError(f"Missing Seamlines {algo} mask for {patch_id}: {mp}")
        samples.append(
            SeamlinesSample(
                patch_id=patch_id,
                image_path=img_path,
                kato_path=k_p,
                liu_path=l_p,
                murphy_path=m_p,
            )
        )
    if len(samples) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} Seamlines patches in {img_dir}, found {len(samples)}"
        )
    return samples


def _discover_calfire_test_samples(
    root: Path,
    *,
    expected_test_fires: tuple[str, ...] = CALFIRE_TEST_FIRES,
    expected_test_count: int = CALFIRE_TEST_EXPECTED_CHIPS,
    expected_review_count: int = CALFIRE_REVIEW_EXPECTED_CHIPS,
) -> tuple[list[CalFireChipSample], set[str]]:
    raw_dir = root / "data" / "raw" / "calfire_s2_25fires"
    part_path = raw_dir / "partitions.csv"
    sum_path = raw_dir / "summary.csv"
    rev_dir = raw_dir / "analyst_review" / "hand_masks"
    for req in (part_path, sum_path, rev_dir):
        if not req.exists():
            raise RuntimeError(f"Missing CalFire required path: {req}")

    parts = pd.read_csv(part_path)
    test_fires = sorted(parts.loc[parts["split"] == "test", "fire"].astype(str).tolist())
    if tuple(test_fires) != tuple(sorted(expected_test_fires)):
        raise RuntimeError(
            f"Pinned CalFire test incidents mismatch: expected {sorted(expected_test_fires)}, got {test_fires}"
        )
    test_fire_set = set(test_fires)

    summary = pd.read_csv(sum_path)
    test_rows = summary[summary["fire"].astype(str).isin(test_fire_set)].copy()
    if len(test_rows) != expected_test_count:
        raise RuntimeError(
            f"Expected {expected_test_count} CalFire test chips, found {len(test_rows)}"
        )

    hand_files = sorted(rev_dir.glob("*.png"))
    if len(hand_files) != expected_review_count:
        raise RuntimeError(
            f"Expected {expected_review_count} analyst hand masks, found {len(hand_files)}"
        )
    hand_map = {p.name: p for p in hand_files}

    samples: list[CalFireChipSample] = []
    seen_ids: set[str] = set()
    test_file_names: set[str] = set()
    for _, row in test_rows.sort_values("file_name").iterrows():
        fn = str(row["file_name"])
        pid = Path(fn).stem
        if pid in seen_ids:
            raise RuntimeError(f"Duplicate CalFire test patch_id detected: {pid}")
        seen_ids.add(pid)
        test_file_names.add(fn)
        img_p = raw_dir / "images" / fn
        msk_p = raw_dir / "masks" / fn
        if not img_p.is_file() or not msk_p.is_file():
            raise RuntimeError(f"Missing CalFire test image/mask for {fn}")
        samples.append(
            CalFireChipSample(
                patch_id=pid,
                file_name=fn,
                fire=str(row["fire"]),
                date=str(row["date"]),
                day_of_burn=int(row["day_of_burn"]),
                expected_fire_px=int(row["fire_px"]),
                image_path=img_p,
                mask_path=msk_p,
                hand_mask_path=hand_map.get(fn),
            )
        )

    missing_review = sorted(set(hand_map) - test_file_names)
    if missing_review:
        raise RuntimeError(f"Analyst hand masks outside CalFire test split: {missing_review[:5]}")
    return samples, set(hand_map.keys())


def _load_gbdt_predictor(checkpoint_path: Path, gbdt_lib: str) -> Any:
    if not checkpoint_path.is_file():
        raise RuntimeError(f"Missing active Stage-2 checkpoint: {checkpoint_path}")
    if gbdt_lib == "lightgbm":
        return lgb.Booster(model_file=str(checkpoint_path))
    if gbdt_lib == "xgboost":
        clf = xgb.XGBClassifier()
        clf.load_model(str(checkpoint_path))
        clf.set_params(device="cpu")
        clf.get_booster().set_param({"device": "cpu"})
        return clf
    raise ValueError(f"Unsupported gbdt_lib: {gbdt_lib}")


def _predict_gbdt(predictor: Any, gbdt_lib: str, X: np.ndarray) -> np.ndarray:
    if X.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    X_f32 = np.ascontiguousarray(X, dtype=np.float32)
    if gbdt_lib == "lightgbm":
        probs = np.asarray(predictor.predict(X_f32), dtype=np.float32)
    elif gbdt_lib == "xgboost":
        probs = np.asarray(predictor.get_booster().inplace_predict(X_f32), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported gbdt_lib: {gbdt_lib}")
    if not np.all(np.isfinite(probs)):
        raise RuntimeError(f"Non-finite probability output encountered from {gbdt_lib}")
    return np.clip(probs, 0.0, 1.0)


def _build_m1_m4_feature_matrix(
    fmap: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    cols = [np.asarray(fmap[name][valid_mask], dtype=np.float32) for name in feature_names]
    if not cols:
        return np.empty((0, len(feature_names)), dtype=np.float32)
    mat = np.column_stack(cols)
    if not np.all(np.isfinite(mat)):
        raise RuntimeError("Non-finite feature value encountered during Phase 4 evaluation")
    return mat


def _ap_from_positive_scores_and_fp_hist(
    pos_scores: np.ndarray,
    fp_hist: np.ndarray,
    u_pos: np.ndarray,
    pos_counts: np.ndarray,
    n_pos: int,
) -> float:
    """Compute exact scikit-learn-equivalent AP from ascending unique positive scores and fp histogram."""
    del pos_scores, u_pos  # all needed statistics are in pos_counts & fp_hist
    tps_desc = np.cumsum(pos_counts[::-1], dtype=np.float64)
    fps_desc = np.cumsum(fp_hist[1:][::-1], dtype=np.float64)
    recall = tps_desc / float(n_pos)
    precision = tps_desc / (tps_desc + fps_desc)
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def _compute_exact_pr_auc(
    y_true_u8: np.ndarray,
    y_score_f32: np.ndarray,
    *,
    chunk_elems: int = 4_000_000,
) -> float | None:
    """Compute exact average precision using bounded-RAM chunked histogramming (0 VRAM)."""
    y_arr = np.asarray(y_true_u8)
    p_arr = np.asarray(y_score_f32)
    if y_arr.shape != p_arr.shape:
        y_arr = y_arr.ravel()
        p_arr = p_arr.ravel()
    if y_arr.size != p_arr.size:
        raise ValueError(f"Label/score length mismatch: {y_arr.size} vs {p_arr.size}")
    if p_arr.dtype == np.float16:
        p_arr = p_arr.astype(np.float32)

    n_total = int(y_arr.size)
    if n_total == 0:
        return None

    pos_chunks: list[np.ndarray] = []
    n_pos = 0
    step = max(1, int(chunk_elems))
    for start in range(0, n_total, step):
        end = min(start + step, n_total)
        pos_mask = y_arr[start:end] != 0
        cnt = int(np.count_nonzero(pos_mask))
        if cnt > 0:
            n_pos += cnt
            pos_chunks.append(np.array(p_arr[start:end][pos_mask], copy=False))

    if n_pos == 0 or n_pos == n_total:
        return None

    pos_scores = np.concatenate(pos_chunks) if len(pos_chunks) > 1 else pos_chunks[0]
    del pos_chunks
    u_pos, pos_counts = np.unique(pos_scores, return_counts=True)
    fp_hist = np.zeros(u_pos.size + 1, dtype=np.int64)
    for start in range(0, n_total, step):
        end = min(start + step, n_total)
        neg_mask = y_arr[start:end] == 0
        if np.any(neg_mask):
            p_neg = p_arr[start:end][neg_mask]
            bins = np.searchsorted(u_pos, p_neg, side="right")
            fp_hist += np.bincount(bins, minlength=u_pos.size + 1)

    return _ap_from_positive_scores_and_fp_hist(pos_scores, fp_hist, u_pos, pos_counts, n_pos)


def compute_exact_pr_auc_from_files(
    y_path: str | Path,
    p_path: str | Path,
    *,
    y_dtype: Any = np.uint8,
    p_dtype: Any = np.float32,
    chunk_elems: int = 4_000_000,
) -> float | None:
    """Stream labels and scores from flat binary files to compute exact PR-AUC in <100 MB RAM."""
    y_file = Path(y_path)
    p_file = Path(p_path)
    y_item = np.dtype(y_dtype).itemsize
    p_item = np.dtype(p_dtype).itemsize
    y_bytes = y_file.stat().st_size
    p_bytes = p_file.stat().st_size
    if y_bytes % y_item != 0 or p_bytes % p_item != 0:
        raise ValueError(f"Unaligned binary sizes: y={y_bytes}, p={p_bytes}")
    n_total = y_bytes // y_item
    if p_bytes // p_item != n_total:
        raise ValueError(f"Element count mismatch between {y_file} ({n_total}) and {p_file} ({p_bytes // p_item})")
    if n_total == 0:
        return None

    step = max(1, int(chunk_elems))
    pos_chunks: list[np.ndarray] = []
    n_pos = 0
    with y_file.open("rb") as fy, p_file.open("rb") as fp:
        remaining = n_total
        while remaining > 0:
            take = min(step, remaining)
            yc = np.fromfile(fy, dtype=y_dtype, count=take)
            pc = np.fromfile(fp, dtype=p_dtype, count=take)
            pos_mask = yc != 0
            cnt = int(np.count_nonzero(pos_mask))
            if cnt > 0:
                n_pos += cnt
                pos_chunks.append(np.array(pc[pos_mask], copy=True))
            remaining -= take

    if n_pos == 0 or n_pos == n_total:
        return None

    pos_scores = np.concatenate(pos_chunks) if len(pos_chunks) > 1 else pos_chunks[0]
    del pos_chunks
    u_pos, pos_counts = np.unique(pos_scores, return_counts=True)
    fp_hist = np.zeros(u_pos.size + 1, dtype=np.int64)
    with y_file.open("rb") as fy, p_file.open("rb") as fp:
        remaining = n_total
        while remaining > 0:
            take = min(step, remaining)
            yc = np.fromfile(fy, dtype=y_dtype, count=take)
            pc = np.fromfile(fp, dtype=p_dtype, count=take)
            neg_mask = yc == 0
            if np.any(neg_mask):
                p_neg = pc[neg_mask]
                bins = np.searchsorted(u_pos, p_neg, side="right")
                fp_hist += np.bincount(bins, minlength=u_pos.size + 1)
            remaining -= take

    return _ap_from_positive_scores_and_fp_hist(pos_scores, fp_hist, u_pos, pos_counts, n_pos)


def verify_phase4_provenance(
    root: Path = REPO_ROOT,
    *,
    require_seamlines: bool = True,
    require_calfire: bool = True,
    db_path: Path | None = None,
    expected_seamlines_count: int = SEAMLINES_EXPECTED_PATCHES,
    expected_calfire_fires: tuple[str, ...] = CALFIRE_TEST_FIRES,
    expected_calfire_test_count: int = CALFIRE_TEST_EXPECTED_CHIPS,
    expected_calfire_review_count: int = CALFIRE_REVIEW_EXPECTED_CHIPS,
) -> dict[str, Any]:
    """Verify all Phase 1-3 provenance chains, splits, normalization, checkpoints, and datasets."""
    cfg_base = load_config(root / "configs" / "base.yaml")
    cfg_m1 = load_config(root / "configs" / "m1_tabular.yaml", root / "configs" / "base.yaml")
    cfg_m2 = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    cfg_m4 = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")

    m1_hash = compute_config_hash(cfg_m1)
    m2_hash = compute_config_hash(cfg_m2)
    m4_hash = compute_config_hash(cfg_m4)
    split_manifest_id = str(cfg_base["splits"]["split_manifest_id"])
    seed = int(cfg_base["project"]["seed"])
    metric_contract = str(cfg_base["project"]["metric_contract_version"])
    if metric_contract != METRIC_CONTRACT_VERSION:
        raise RuntimeError(f"Metric contract mismatch: {metric_contract} != {METRIC_CONTRACT_VERSION}")

    split_path = root / "outputs" / "tables" / f"split_manifest_{split_manifest_id}.json"
    if not split_path.is_file():
        raise RuntimeError(f"Missing split manifest: {split_path}")
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    if split_manifest.get("split_manifest_id") != split_manifest_id or int(split_manifest.get("seed", -1)) != seed:
        raise RuntimeError("Split manifest metadata mismatch")

    p3_path = root / "outputs" / "tables" / "phase3_provenance.json"
    m2p_path = root / "outputs" / "tables" / "m2_oof_provenance.json"
    fsm_path = root / "data" / "features" / "feature_store_manifest.json"
    norm_csv_path = root / "outputs" / "tables" / "fusioka_3band_normalization_stats.csv"
    m1_csv_path = root / "outputs" / "tables" / "m1_fold_metrics.csv"
    m2_csv_path = root / "outputs" / "tables" / "m2_fold_metrics.csv"
    m4_csv_path = root / "outputs" / "tables" / "m4_fold_metrics.csv"
    for req in (p3_path, m2p_path, fsm_path, norm_csv_path, m1_csv_path, m2_csv_path, m4_csv_path):
        if not req.is_file():
            raise RuntimeError(f"Missing required provenance/metrics artifact: {req}")

    p3 = json.loads(p3_path.read_text(encoding="utf-8"))
    m2p = json.loads(m2p_path.read_text(encoding="utf-8"))
    fsm = json.loads(fsm_path.read_text(encoding="utf-8"))
    m1_df = pd.read_csv(m1_csv_path)
    m2_df = pd.read_csv(m2_csv_path)
    m4_df = pd.read_csv(m4_csv_path)
    norm_csv = pd.read_csv(norm_csv_path)

    if p3.get("split_manifest_id") != split_manifest_id or m2p.get("split_manifest_id") != split_manifest_id:
        raise RuntimeError("split_manifest_id mismatch in Phase 2/3 provenance")
    if p3.get("config_hashes", {}).get("M1") != m1_hash:
        raise RuntimeError(f"M1 config_hash mismatch: expected {m1_hash}, got {p3.get('config_hashes', {}).get('M1')}")
    if p3.get("config_hashes", {}).get("M4") != m4_hash:
        raise RuntimeError(f"M4 config_hash mismatch: expected {m4_hash}, got {p3.get('config_hashes', {}).get('M4')}")
    if m2p.get("config_hash") != m2_hash:
        raise RuntimeError(f"M2 config_hash mismatch: expected {m2_hash}, got {m2p.get('config_hash')}")

    schema = resolve_feature_schema(cfg_m4, cfg_m1)
    seamlines_samples = (
        _discover_seamlines_samples(root, expected_count=expected_seamlines_count) if require_seamlines else []
    )
    calfire_samples, calfire_review_names = (
        _discover_calfire_test_samples(
            root,
            expected_test_fires=expected_calfire_fires,
            expected_test_count=expected_calfire_test_count,
            expected_review_count=expected_calfire_review_count,
        )
        if require_calfire
        else ([], set())
    )
    seamlines_id_set = {s.patch_id for s in seamlines_samples}
    calfire_id_set = {s.patch_id for s in calfire_samples}

    resolved_db = db_path or _resolve(cfg_base["paths"]["registry_db"], root)
    if not resolved_db.is_file():
        raise RuntimeError(f"Missing SQLite registry: {resolved_db}")

    conn = connect_registry(resolved_db)
    folds_info: dict[int, dict[str, Any]] = {}
    norm_summary: dict[int, dict[str, dict[str, float]]] = {}
    try:
        reg_audit = audit_registry(conn, repo_root=root, require_empty_normalization_stats=False)
        if reg_audit["normalization_stats_rows"] != 15:
            raise RuntimeError(
                f"Expected 15 outer_train normalization_stats rows, got {reg_audit['normalization_stats_rows']}"
            )
        norm_rows = conn.execute(
            "SELECT fold_id, stat_profile, band_name, mean, std, computed_from_split FROM normalization_stats ORDER BY fold_id, band_name;"
        ).fetchall()
        for r in norm_rows:
            if r["stat_profile"] != "fusioka_3band" or r["computed_from_split"] != "outer_train":
                raise RuntimeError(f"Invalid normalization_stats row: {dict(r)}")
            f_id = int(r["fold_id"])
            band = str(r["band_name"])
            norm_summary.setdefault(f_id, {})[band] = {"mean": float(r["mean"]), "std": float(r["std"])}
            csv_match = norm_csv[(norm_csv["fold_id"] == f_id) & (norm_csv["band_name"] == band)]
            if len(csv_match) != 1:
                raise RuntimeError(f"Missing matching CSV normalization row for fold={f_id}, band={band}")
            if abs(float(csv_match.iloc[0]["mean"]) - float(r["mean"])) > 1e-8 or abs(float(csv_match.iloc[0]["std"]) - float(r["std"])) > 1e-8:
                raise RuntimeError(f"DB vs CSV normalization mismatch for fold={f_id}, band={band}")

        if require_seamlines:
            db_sl_ids = {
                str(r[0]) for r in conn.execute("SELECT patch_id FROM patches WHERE dataset = 'fusioka_seamlines';").fetchall()
            }
            if db_sl_ids != seamlines_id_set:
                raise RuntimeError("Seamlines raw files do not match patches table in active_fire_registry.db")
        if require_calfire:
            placeholders = ",".join("?" for _ in expected_calfire_fires)
            db_cf_test_ids = {
                str(r[0])
                for r in conn.execute(
                    f"SELECT patch_id FROM patches WHERE dataset = 'calfire' AND tile_id IN ({placeholders});",
                    tuple(expected_calfire_fires),
                ).fetchall()
            }
            if db_cf_test_ids != calfire_id_set:
                raise RuntimeError("CalFire test files do not match patches table in active_fire_registry.db")

        for f in range(5):
            f_str = str(f)
            f3 = p3["folds"][f_str]
            fp3_path = root / "outputs" / "tables" / f"phase3_fold{f}_provenance.json"
            if not fp3_path.is_file():
                raise RuntimeError(f"Missing fold provenance file: {fp3_path}")
            fp3 = json.loads(fp3_path.read_text(encoding="utf-8"))
            if fp3.get("models") != f3.get("models"):
                raise RuntimeError(f"Mismatch between phase3_provenance.json and {fp3_path.name} for fold {f}")

            for st_lower in ("m1", "m4"):
                feat_pq = root / "data" / "features" / f"{st_lower}_train_fold{f}.parquet"
                if not feat_pq.is_file():
                    raise RuntimeError(f"Missing Phase 3 feature Parquet: {feat_pq}")
                if sha256_file(feat_pq) != fsm["folds"][f_str][st_lower]["sha256"]:
                    raise RuntimeError(f"Feature Parquet SHA-256 mismatch for {feat_pq.name}")
                schema_key = st_lower.upper()
                fsm_cols = fsm["folds"][f_str]["cache_signatures"][st_lower]["inputs"]["feature_schema"][schema_key]
                if list(schema[schema_key]) != list(fsm_cols):
                    raise RuntimeError(f"Feature schema mismatch for {schema_key} fold {f}")

            oof_p = _resolve(f3["stage2_oof_probs_parquet"], root)
            if not oof_p.is_file():
                raise RuntimeError(f"Missing Stage-2 OOF Parquet: {oof_p}")
            if sha256_file(oof_p) != f3["stage2_oof_prediction_provenance"]["artifact_identity"]["sha256"]:
                raise RuntimeError(f"Stage-2 OOF Parquet SHA-256 mismatch: {oof_p.name}")
            stored_oof_prov, err = read_stage2_oof_provenance(oof_p)
            if err is not None or stored_oof_prov is None:
                raise RuntimeError(f"Failed reading OOF Parquet metadata for {oof_p.name}: {err}")
            for col_name, col_prov in f3["stage2_oof_prediction_provenance"]["columns"].items():
                if stored_oof_prov.get("columns", {}).get(col_name) != col_prov:
                    raise RuntimeError(f"OOF prediction column {col_name} provenance mismatch in fold {f}")

            verified_models: dict[str, dict[str, Any]] = {}
            for m_key, mdata in f3["models"].items():
                ckpt = _resolve(mdata["checkpoint_path"], root)
                if not ckpt.is_file():
                    raise RuntimeError(f"Missing Phase 3 checkpoint for {m_key} fold {f}: {ckpt}")
                if ckpt.stat().st_size != int(mdata["checkpoint_bytes"]):
                    raise RuntimeError(f"Checkpoint byte mismatch for {ckpt.name}")

                stage = str(mdata["model_stage"])
                model_name = str(mdata["model_name"])
                run_id = str(mdata["run_id"])
                tau_star = float(mdata["tau_star"])
                exp_cfg_hash = m1_hash if stage == "M1" else m4_hash

                csv_src = m1_df if stage == "M1" else m4_df
                csv_row = csv_src[(csv_src["outer_fold"] == f) & (csv_src["model_name"] == model_name)]
                if len(csv_row) != 1 or str(csv_row.iloc[0]["run_id"]) != run_id:
                    raise RuntimeError(f"Phase 3 CSV run_id mismatch for {stage} {model_name} fold {f}")
                if abs(float(csv_row.iloc[0]["threshold"]) - tau_star) > 1e-12:
                    raise RuntimeError(f"Phase 3 CSV tau mismatch for {stage} {model_name} fold {f}")

                db_row_raw = conn.execute("SELECT * FROM experiment_runs WHERE run_id = ?;", (run_id,)).fetchone()
                if db_row_raw is None:
                    raise RuntimeError(f"Active run_id missing from DB: {run_id}")
                db_row = dict(db_row_raw)
                if (
                    db_row["status"] != "completed"
                    or db_row["config_hash"] != exp_cfg_hash
                    or db_row["tuning_split"] != "outer_train"
                    or abs(float(db_row["threshold"]) - tau_star) > 1e-12
                ):
                    raise RuntimeError(f"Active DB row provenance mismatch for {run_id}")

                verified_models[m_key] = {
                    "model_stage": stage,
                    "model_name": model_name,
                    "gbdt_lib": str(mdata["gbdt_lib"]),
                    "run_id": run_id,
                    "config_hash": exp_cfg_hash,
                    "threshold": tau_star,
                    "checkpoint_path": ckpt,
                    "checkpoint_identity": file_identity(ckpt, display_path=_rel_str(ckpt, root)),
                }

            m2f = m2p["folds"][f_str]
            if m2f.get("normalization_computed_from_split") != "outer_train" or m2f.get("stat_profile") != "fusioka_3band":
                raise RuntimeError(f"M2 fold {f} normalization provenance invalid")
            m2_tau = float(m2f["oof_export"]["tau_star"])
            m2_csv_row = m2_df[m2_df["outer_fold"] == f]
            if len(m2_csv_row) != 1 or abs(float(m2_csv_row.iloc[0]["threshold"]) - m2_tau) > 1e-12:
                raise RuntimeError(f"M2 CSV threshold mismatch at fold {f}")
            m2_run_id = str(m2_csv_row.iloc[0]["run_id"])
            m2_db_raw = conn.execute("SELECT * FROM experiment_runs WHERE run_id = ?;", (m2_run_id,)).fetchone()
            if m2_db_raw is None:
                raise RuntimeError(f"M2 run_id missing from DB: {m2_run_id}")
            m2_db = dict(m2_db_raw)
            if (
                m2_db["status"] != "completed"
                or m2_db["config_hash"] != m2_hash
                or m2_db["tuning_split"] != "outer_train"
                or abs(float(m2_db["threshold"]) - m2_tau) > 1e-12
            ):
                raise RuntimeError(f"M2 DB provenance mismatch at fold {f}")

            he = m2f["handoff_export"]
            handoff_paths: dict[str, dict[str, Any]] = {}
            checks: list[tuple[str, set[str] | None]] = []
            if require_seamlines:
                checks.append(("seamlines", seamlines_id_set))
            if require_calfire:
                checks.append(("calfire_test", calfire_id_set))
            for ds_k, expected_ids in checks:
                pq_p = _resolve(he[f"{ds_k}_parquet"], root)
                idx_p = _resolve(he[f"{ds_k}_index"], root)
                if not pq_p.is_file() or not idx_p.is_file():
                    raise RuntimeError(f"Missing M2 handoff archive {ds_k} fold {f}: {pq_p}")
                if pq_p.stat().st_size + idx_p.stat().st_size != int(he[f"{ds_k}_bytes"]):
                    raise RuntimeError(f"M2 handoff byte sum mismatch for {ds_k} fold {f}")
                idx_meta = json.loads(idx_p.read_text(encoding="utf-8"))
                pids = list(idx_meta["patch_ids"])
                if len(pids) != len(set(pids)) or len(pids) != int(he[f"{ds_k}_count"]):
                    raise RuntimeError(f"Duplicate or count mismatch in {idx_p.name}")
                if expected_ids is not None and set(pids) != expected_ids:
                    raise RuntimeError(f"M2 handoff patch_id set mismatch vs raw inventory for {ds_k} fold {f}")
                handoff_paths[ds_k] = {
                    "parquet_path": pq_p,
                    "index_path": idx_p,
                    "count": len(pids),
                    "parquet_identity": file_identity(pq_p, display_path=_rel_str(pq_p, root)),
                }

            verified_models["M2_unet"] = {
                "model_stage": "M2",
                "model_name": "resnet18_unet_3band",
                "gbdt_lib": None,
                "run_id": m2_run_id,
                "config_hash": m2_hash,
                "threshold": m2_tau,
                "checkpoint_path": None,
                "handoff_source": handoff_paths,
                "outer_test_verify_f1_diff": float(he.get("outer_test_verify_f1_diff", 0.0)),
                "outer_test_verify_pr_auc_diff": float(he.get("outer_test_verify_pr_auc_diff", 0.0)),
                "note": "Phase 2 temporary .pth checkpoints removed per <200 MB cap after verified handoff export.",
            }

            folds_info[f] = {
                "outer_fold": f,
                "normalization": norm_summary[f],
                "models": verified_models,
            }
    finally:
        conn.close()

    b_dafdm_implemented = (root / "src" / "models" / "b_dafdm.py").is_file()
    return {
        "verified_at": utc_now_iso(),
        "split_manifest_id": split_manifest_id,
        "seed": seed,
        "metric_contract_version": metric_contract,
        "config_hashes": {"M1": m1_hash, "M2": m2_hash, "M4": m4_hash},
        "feature_schema": {k: list(v) for k, v in schema.items()},
        "calfire_stretch_max": list(CALFIRE_STRETCH_MAX),
        "b_dafdm_status": "implemented" if b_dafdm_implemented else "not_implemented_optional_baseline",
        "seamlines_samples": seamlines_samples,
        "calfire_samples": calfire_samples,
        "calfire_test_fires": tuple(expected_calfire_fires),
        "calfire_review_count": len(calfire_review_names),
        "folds": folds_info,
        "registry_audit": reg_audit,
    }


def _summarize_5fold(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    *,
    extra_const: dict[str, Any] | None = None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for keys, grp in df.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))
        if "outer_fold" in grp.columns:
            uniq_folds = sorted({str(x) for x in grp["outer_fold"]})
            row["n_folds"] = len(uniq_folds)
            row["fold_aggregation"] = (
                "deterministic_single_evaluation" if uniq_folds == ["deterministic"] else "5fold_mean_sd"
            )
        else:
            row["n_folds"] = len(grp)
        for col in metric_cols:
            if col not in grp.columns:
                continue
            vals = pd.to_numeric(grp[col], errors="coerce").dropna()
            if len(vals) == 0:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
                row[f"{col}_min"] = None
                row[f"{col}_max"] = None
            else:
                row[f"{col}_mean"] = float(vals.mean())
                row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                row[f"{col}_min"] = float(vals.min())
                row[f"{col}_max"] = float(vals.max())
        if extra_const:
            row.update(extra_const)
        rows.append(row)
    return pd.DataFrame(rows)


def _count_8cc_size_bins(mask_hw: np.ndarray) -> dict[str, int]:
    """Count predicted/false-positive 8-connected components and pixels by size bin."""
    out = {
        "comp_total": 0,
        "comp_tiny_1_2px": 0,
        "comp_small_3_10px": 0,
        "comp_large_gt_10px": 0,
        "px_tiny_1_2px": 0,
        "px_small_3_10px": 0,
        "px_large_gt_10px": 0,
    }
    if not np.any(mask_hw):
        return out
    labels, n_comp = ndimage_label(mask_hw, structure=STRUCT_8)
    out["comp_total"] = int(n_comp)
    sizes = np.bincount(labels.ravel())[1:]
    for sz in sizes.tolist():
        bname = classify_size_bin(int(sz))
        out[f"comp_{bname}"] += 1
        out[f"px_{bname}"] += int(sz)
    return out


def _finalize_seamlines_row(
    *,
    model_stage: str,
    model_name: str,
    outer_fold: str | int,
    run_id: str,
    config_hash: str,
    threshold: float | None,
    threshold_source: str,
    acc: dict[str, Any],
) -> dict[str, Any]:
    valid_px = int(acc["valid_pixels"])
    fp_px = int(acc["fp_pixels"])
    fp_rate = float(fp_px / valid_px) if valid_px > 0 else float("nan")
    n_patches = int(acc["n_patches"])
    fp_patches = int(acc["fp_patches"])
    mean_prob = float(acc["prob_sum"] / valid_px) if acc["prob_sum"] is not None and valid_px > 0 else None
    return {
        "dataset": "fusioka_seamlines",
        "evaluation_unit": "pixel_20m_ood_commission_only",
        "has_human_ground_truth": False,
        "model_stage": model_stage,
        "model_name": model_name,
        "outer_fold": outer_fold,
        "run_id": run_id,
        "config_hash": config_hash,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "evaluation_status": "completed",
        "n_patches": n_patches,
        "valid_pixels": valid_px,
        "nodata_pixels": int(acc["nodata_pixels"]),
        "sat_valid_pixels": int(acc["sat_valid_pixels"]),
        "predicted_fire_pixels": fp_px,
        "seamline_fp_rate": fp_rate,
        "fp_per_1m_valid_pixels": fp_rate * 1_000_000.0,
        "fp_patches": fp_patches,
        "fp_patch_rate": float(fp_patches / n_patches) if n_patches > 0 else float("nan"),
        "fp_components_total": int(acc["comp_total"]),
        "fp_comp_tiny_1_2px": int(acc["comp_tiny_1_2px"]),
        "fp_comp_small_3_10px": int(acc["comp_small_3_10px"]),
        "fp_comp_large_gt_10px": int(acc["comp_large_gt_10px"]),
        "fp_px_tiny_1_2px": int(acc["px_tiny_1_2px"]),
        "fp_px_small_3_10px": int(acc["px_small_3_10px"]),
        "fp_px_large_gt_10px": int(acc["px_large_gt_10px"]),
        "sat_fp_pixels": int(acc["sat_fp_pixels"]),
        "raw_pred_in_nodata_pixels": int(acc.get("raw_pred_in_nodata_pixels", 0)),
        "mean_prob_valid": mean_prob,
        "max_prob_valid": acc["max_prob_valid"],
        "nonfinite_prob_count": 0,
        "skipped_patches": 0,
        "duplicate_patches": 0,
        "micro_f1": None,
        "pr_auc": None,
        "notes": "Zero fine-tuning OOD commission rate on detector seamlines; predicted pixels represent false alarms/predicted fire area, not ground-truth accuracy.",
    }


def _new_seamlines_acc() -> dict[str, Any]:
    return {
        "n_patches": 0,
        "valid_pixels": 0,
        "nodata_pixels": 0,
        "sat_valid_pixels": 0,
        "fp_pixels": 0,
        "fp_patches": 0,
        "comp_total": 0,
        "comp_tiny_1_2px": 0,
        "comp_small_3_10px": 0,
        "comp_large_gt_10px": 0,
        "px_tiny_1_2px": 0,
        "px_small_3_10px": 0,
        "px_large_gt_10px": 0,
        "sat_fp_pixels": 0,
        "raw_pred_in_nodata_pixels": 0,
        "prob_sum": 0.0,
        "max_prob_valid": 0.0,
    }


def _update_seamlines_acc(
    acc: dict[str, Any],
    *,
    pred_hw: np.ndarray,
    valid_hw: np.ndarray,
    sat_hw: np.ndarray,
    probs_hw: np.ndarray | None = None,
    raw_nodata_hits: int = 0,
) -> None:
    acc["n_patches"] += 1
    n_valid = int(np.count_nonzero(valid_hw))
    acc["valid_pixels"] += n_valid
    acc["nodata_pixels"] += int(valid_hw.size - n_valid)
    acc["sat_valid_pixels"] += int(np.count_nonzero(sat_hw & valid_hw))
    fp_px = int(np.count_nonzero(pred_hw))
    acc["fp_pixels"] += fp_px
    acc["raw_pred_in_nodata_pixels"] += int(raw_nodata_hits)
    if fp_px > 0:
        acc["fp_patches"] += 1
        acc["sat_fp_pixels"] += int(np.count_nonzero(pred_hw & sat_hw))
        cc = _count_8cc_size_bins(pred_hw)
        for k, v in cc.items():
            acc[k] += v
    if probs_hw is None:
        acc["prob_sum"] = None
        acc["max_prob_valid"] = None
    elif n_valid > 0:
        vp = probs_hw[valid_hw]
        acc["prob_sum"] += float(np.sum(vp, dtype=np.float64))
        p_max = float(np.max(vp))
        if p_max > acc["max_prob_valid"]:
            acc["max_prob_valid"] = p_max


def evaluate_seamlines_ood(
    provenance: dict[str, Any],
    *,
    root: Path = REPO_ROOT,
    batch_size: int = 32,
    use_cuda: bool = True,
    expected_shape: tuple[int, int, int] = (256, 256, 3),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate B_RULES, M2, M1, and M4 zero-fine-tuning on all Seamlines patches."""
    samples: list[SeamlinesSample] = provenance["seamlines_samples"]
    schema = provenance["feature_schema"]
    m1_names = schema["M1"]
    m4_names = schema["M4"]
    b_rules_cfg_hash = compute_config_hash(load_config(root / "configs" / "base.yaml"))

    b_accs = {name: _new_seamlines_acc() for name in B_RULE_NAMES}
    model_accs = {(f, key): _new_seamlines_acc() for f in range(5) for _, _, key in MODEL_SPECS}

    b_rules_evaluated = False
    for f in range(5):
        f_info = provenance["folds"][f]
        m_info = f_info["models"]
        sl_z = load_handoff_logit_archive(
            m_info["M2_unet"]["handoff_source"]["seamlines"]["parquet_path"],
            m_info["M2_unet"]["handoff_source"]["seamlines"]["index_path"],
        )
        gbdt_models = {
            "M1_lightgbm": ("lightgbm", _load_gbdt_predictor(m_info["M1_lightgbm"]["checkpoint_path"], "lightgbm")),
            "M1_xgboost": ("xgboost", _load_gbdt_predictor(m_info["M1_xgboost"]["checkpoint_path"], "xgboost")),
            "M4_lightgbm": ("lightgbm", _load_gbdt_predictor(m_info["M4_lightgbm"]["checkpoint_path"], "lightgbm")),
            "M4_xgboost": ("xgboost", _load_gbdt_predictor(m_info["M4_xgboost"]["checkpoint_path"], "xgboost")),
        }
        taus = {k: float(m_info[k]["threshold"]) for _, _, k in MODEL_SPECS}

        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            rads = []
            for s in batch:
                arr = tifffile.imread(s.image_path)
                if arr.shape != expected_shape or arr.dtype != np.uint16:
                    raise RuntimeError(f"Unexpected Seamlines shape/dtype for {s.patch_id}: {arr.shape} {arr.dtype}")
                rads.append(process_fusioka_l1c(arr))

            fmaps = compute_batch_physics_and_texture_maps(
                rads,
                use_cuda=use_cuda and torch.cuda.is_available(),
                gpu_batch_size=batch_size,
            )

            for s, rad, fm in zip(batch, rads, fmaps):
                valid_hw = rad.valid_mask
                sat_hw = rad.sat_swir
                if not b_rules_evaluated:
                    k_arr = tifffile.imread(s.kato_path)
                    l_arr = tifffile.imread(s.liu_path)
                    m_arr = tifffile.imread(s.murphy_path)
                    for rname, rarr in (("Kato", k_arr), ("Liu", l_arr), ("Murphy", m_arr)):
                        validate_label_values(rarr, {0, 1}, context=f"Seamlines {rname} {s.patch_id}")
                    combined = combine_b_rules(k_arr, l_arr, m_arr)
                    for rname, rmask in combined.items():
                        nodata_hits = int(np.count_nonzero(rmask & (~valid_hw)))
                        _update_seamlines_acc(
                            b_accs[rname],
                            pred_hw=rmask & valid_hw,
                            valid_hw=valid_hw,
                            sat_hw=sat_hw,
                            probs_hw=None,
                            raw_nodata_hits=nodata_hits,
                        )

                dl_map = compute_dl_spatial_from_logits(sl_z[s.patch_id], valid_hw)
                fm.update(dl_map)
                p_m2 = np.asarray(dl_map["p_dl"], dtype=np.float32)
                if not np.all(np.isfinite(p_m2)):
                    raise RuntimeError(f"Non-finite M2 handoff probability on Seamlines {s.patch_id} fold {f}")
                _update_seamlines_acc(
                    model_accs[(f, "M2_unet")],
                    pred_hw=(p_m2 >= taus["M2_unet"]) & valid_hw,
                    valid_hw=valid_hw,
                    sat_hw=sat_hw,
                    probs_hw=p_m2,
                )

                X_m1 = _build_m1_m4_feature_matrix(fm, valid_hw, m1_names)
                X_m4 = _build_m1_m4_feature_matrix(fm, valid_hw, m4_names)
                for key, X_mat in (
                    ("M1_lightgbm", X_m1),
                    ("M1_xgboost", X_m1),
                    ("M4_lightgbm", X_m4),
                    ("M4_xgboost", X_m4),
                ):
                    lib, model_obj = gbdt_models[key]
                    probs_1d = _predict_gbdt(model_obj, lib, X_mat)
                    probs_hw = np.zeros(valid_hw.shape, dtype=np.float32)
                    probs_hw[valid_hw] = probs_1d
                    _update_seamlines_acc(
                        model_accs[(f, key)],
                        pred_hw=(probs_hw >= taus[key]) & valid_hw,
                        valid_hw=valid_hw,
                        sat_hw=sat_hw,
                        probs_hw=probs_hw,
                    )
        b_rules_evaluated = True
        del sl_z, gbdt_models
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows: list[dict[str, Any]] = []
    for rname in B_RULE_NAMES:
        rows.append(
            _finalize_seamlines_row(
                model_stage="B_RULES",
                model_name=rname,
                outer_fold="deterministic",
                run_id=f"b_rules_{rname.lower()}_deterministic",
                config_hash=b_rules_cfg_hash,
                threshold=None,
                threshold_source="deterministic_spectral_rule",
                acc=b_accs[rname],
            )
        )
    for stage, model_name, key in MODEL_SPECS:
        for f in range(5):
            mi = provenance["folds"][f]["models"][key]
            rows.append(
                _finalize_seamlines_row(
                    model_stage=stage,
                    model_name=model_name,
                    outer_fold=f,
                    run_id=str(mi["run_id"]),
                    config_hash=str(mi["config_hash"]),
                    threshold=float(mi["threshold"]),
                    threshold_source="fusioka_outer_train_oof",
                    acc=model_accs[(f, key)],
                )
            )

    fold_df = pd.DataFrame(rows)
    summary_metrics = [
        "predicted_fire_pixels",
        "seamline_fp_rate",
        "fp_per_1m_valid_pixels",
        "fp_patches",
        "fp_patch_rate",
        "fp_components_total",
        "fp_comp_tiny_1_2px",
        "fp_comp_small_3_10px",
        "fp_comp_large_gt_10px",
        "sat_fp_pixels",
        "mean_prob_valid",
        "max_prob_valid",
    ]
    summary_df = _summarize_5fold(
        fold_df,
        ["model_stage", "model_name"],
        summary_metrics,
        extra_const={
            "dataset": "fusioka_seamlines",
            "evaluation_unit": "pixel_20m_ood_commission_only",
            "has_human_ground_truth": False,
            "n_patches": len(samples),
            "valid_pixels": int(fold_df["valid_pixels"].iloc[0]),
            "micro_f1": None,
            "pr_auc": None,
        },
    )
    diag = {
        "n_patches": len(samples),
        "valid_pixels": int(fold_df["valid_pixels"].iloc[0]),
        "nodata_pixels": int(fold_df["nodata_pixels"].iloc[0]),
        "sat_valid_pixels": int(fold_df["sat_valid_pixels"].iloc[0]),
        "nonfinite_prob_count": 0,
        "skipped_patches": 0,
        "duplicate_patches": 0,
    }
    return fold_df, summary_df, diag


def _new_review_acc(test_fires: Sequence[str] = CALFIRE_TEST_FIRES) -> dict[str, Any]:
    return {
        "n_chips": 0,
        "tp_chips": 0,
        "fp_chips": 0,
        "fn_chips": 0,
        "tn_chips": 0,
        "n_pred_components": 0,
        "n_pred_matched_components": 0,
        "n_hand_components": 0,
        "n_hand_matched_components": 0,
        "per_fire": {
            fire: {
                "n_chips": 0,
                "tp_chips": 0,
                "fp_chips": 0,
                "fn_chips": 0,
                "tn_chips": 0,
                "n_pred_components": 0,
                "n_pred_matched_components": 0,
                "n_hand_components": 0,
                "n_hand_matched_components": 0,
            }
            for fire in test_fires
        },
    }


def _update_review_acc(
    acc: dict[str, Any],
    *,
    fire: str,
    pred_hw: np.ndarray,
    hand_hw: np.ndarray,
) -> None:
    pred_has = bool(np.any(pred_hw))
    hand_has = bool(np.any(hand_hw))
    for target in (acc, acc["per_fire"][fire]):
        target["n_chips"] += 1
        if pred_has and hand_has:
            target["tp_chips"] += 1
        elif pred_has and not hand_has:
            target["fp_chips"] += 1
        elif hand_has and not pred_has:
            target["fn_chips"] += 1
        else:
            target["tn_chips"] += 1

    if pred_has or hand_has:
        p_lab, n_pred = ndimage_label(pred_hw, structure=STRUCT_8)
        h_lab, n_hand = ndimage_label(hand_hw, structure=STRUCT_8)
        n_pred_hit = 0
        n_hand_hit = 0
        if n_pred > 0 and n_hand > 0:
            overlap = (p_lab > 0) & (h_lab > 0)
            if np.any(overlap):
                n_pred_hit = int(np.unique(p_lab[overlap]).size)
                n_hand_hit = int(np.unique(h_lab[overlap]).size)
        for target in (acc, acc["per_fire"][fire]):
            target["n_pred_components"] += int(n_pred)
            target["n_pred_matched_components"] += int(n_pred_hit)
            target["n_hand_components"] += int(n_hand)
            target["n_hand_matched_components"] += int(n_hand_hit)


def _review_metrics_from_counts(counts: dict[str, Any]) -> dict[str, Any]:
    n = int(counts["n_chips"])
    tp = int(counts["tp_chips"])
    fp = int(counts["fp_chips"])
    fn = int(counts["fn_chips"])
    tn = int(counts["tn_chips"])
    chip_agreement = float((tp + tn) / n) if n > 0 else float("nan")
    chip_metrics = compute_binary_metrics_from_counts(tp, fp, fn)
    pred_pos_chips = tp + fp
    unconfirmed_rate = float(fp / pred_pos_chips) if pred_pos_chips > 0 else 0.0

    n_pred_c = int(counts["n_pred_components"])
    n_pred_hit = int(counts["n_pred_matched_components"])
    n_hand_c = int(counts["n_hand_components"])
    n_hand_hit = int(counts["n_hand_matched_components"])
    comp_prec = float(n_pred_hit / n_pred_c) if n_pred_c > 0 else (1.0 if n_hand_c == 0 else 0.0)
    comp_rec = float(n_hand_hit / n_hand_c) if n_hand_c > 0 else 1.0
    comp_f1 = (
        float(2.0 * comp_prec * comp_rec / (comp_prec + comp_rec)) if (comp_prec + comp_rec) > 0.0 else 0.0
    )
    return {
        "n_reviewed_chips": n,
        "tp_chips": tp,
        "fp_chips": fp,
        "fn_chips": fn,
        "tn_chips": tn,
        "calfire_review_chip_agreement": chip_agreement,
        "chip_precision": float(chip_metrics["precision"]),
        "chip_recall": float(chip_metrics["recall"]),
        "chip_f1": float(chip_metrics["f1"]),
        "unconfirmed_pred_chip_rate": unconfirmed_rate,
        "n_pred_components": n_pred_c,
        "n_pred_matched_components": n_pred_hit,
        "n_hand_components": n_hand_c,
        "n_hand_matched_components": n_hand_hit,
        "component_overlap_precision": comp_prec,
        "component_overlap_recall": comp_rec,
        "calfire_review_component_agreement": comp_f1,
    }


def evaluate_calfire_zero_shot(
    provenance: dict[str, Any],
    *,
    root: Path = REPO_ROOT,
    batch_size: int = 16,
    use_cuda: bool = True,
    expected_shape: tuple[int, int, int] = (512, 512, 3),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate M2, M1, and M4 zero-shot on CalFire test chips, separating rule-mask vs analyst review."""
    samples: list[CalFireChipSample] = provenance["calfire_samples"]
    test_fires: tuple[str, ...] = tuple(provenance.get("calfire_test_fires", CALFIRE_TEST_FIRES))
    schema = provenance["feature_schema"]
    m1_names = schema["M1"]
    m4_names = schema["M4"]
    fire_to_code = {fire: idx for idx, fire in enumerate(test_fires)}

    rule_fold_rows: list[dict[str, Any]] = []
    rule_fire_rows: list[dict[str, Any]] = []
    review_fold_rows: list[dict[str, Any]] = []
    review_fire_rows: list[dict[str, Any]] = []

    rule_ref_acc = _new_review_acc(test_fires)
    rule_ref_done = False
    hand_gt_mask_255_diffs = 0
    hand_gt_mask_255_overlap_px = 0
    alignment_checks: list[dict[str, Any]] = []

    for f in range(5):
        f_info = provenance["folds"][f]
        m_info = f_info["models"]
        cf_z = load_handoff_logit_archive(
            m_info["M2_unet"]["handoff_source"]["calfire_test"]["parquet_path"],
            m_info["M2_unet"]["handoff_source"]["calfire_test"]["index_path"],
        )
        m1_lgb = _load_gbdt_predictor(m_info["M1_lightgbm"]["checkpoint_path"], "lightgbm")
        m1_xgb = _load_gbdt_predictor(m_info["M1_xgboost"]["checkpoint_path"], "xgboost")
        m4_lgb = _load_gbdt_predictor(m_info["M4_lightgbm"]["checkpoint_path"], "lightgbm")
        m4_xgb = _load_gbdt_predictor(m_info["M4_xgboost"]["checkpoint_path"], "xgboost")
        taus = {k: float(m_info[k]["threshold"]) for _, _, k in MODEL_SPECS}

        tile_accs = {k: TileMetricsAccumulator() for _, _, k in MODEL_SPECS}
        review_accs = {k: _new_review_acc(test_fires) for _, _, k in MODEL_SPECS}
        sat_counts = {
            k: {
                "sat_valid_px": 0,
                "sat_rule_fire_px": 0,
                "sat_tp": 0,
                "sat_fp": 0,
                "sat_fn": 0,
                "unsat_tp": 0,
                "unsat_fp": 0,
                "unsat_fn": 0,
            }
            for _, _, k in MODEL_SPECS
        }
        y_chunks: list[np.ndarray] = []
        fire_chunks: list[np.ndarray] = []
        p_chunks: dict[str, list[np.ndarray]] = {k: [] for _, _, k in MODEL_SPECS}

        ignore_total = 0
        b12_pos_sum = b12_neg_sum = 0.0
        b12_pos_n = b12_neg_n = 0
        pdl_pos_sum = pdl_neg_sum = 0.0

        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            rads = []
            gt_masks = []
            hand_masks: list[np.ndarray | None] = []
            for s in batch:
                img = np.asarray(Image.open(s.image_path))
                msk = np.asarray(Image.open(s.mask_path))
                if img.shape != expected_shape or img.dtype != np.uint8:
                    raise RuntimeError(f"Unexpected CalFire image shape/dtype for {s.file_name}: {img.shape} {img.dtype}")
                if msk.shape != expected_shape[:2] or msk.dtype != np.uint8:
                    raise RuntimeError(f"Unexpected CalFire mask shape/dtype for {s.file_name}: {msk.shape} {msk.dtype}")
                validate_label_values(msk, {0, 1, 255}, context=f"CalFire mask {s.file_name}")
                rad = process_calfire_l2a(img, msk, stretch_max=CALFIRE_STRETCH_MAX)
                if int(np.count_nonzero((msk == 1) & rad.valid_mask)) != s.expected_fire_px:
                    raise RuntimeError(f"CalFire mask fire_px mismatch for {s.file_name}")
                rads.append(rad)
                gt_masks.append((msk == 1) & rad.valid_mask)
                ignore_total += int(np.count_nonzero(~rad.valid_mask))
                if s.hand_mask_path is not None:
                    hm = np.asarray(Image.open(s.hand_mask_path))
                    validate_label_values(hm, {0, 1}, context=f"CalFire hand_mask {s.file_name}")
                    hand_bool = hm > 0
                    if not rule_ref_done:
                        hand_valid = hand_bool & rad.valid_mask
                        hand_gt_mask_255_overlap_px += int(np.count_nonzero(hand_bool & (~rad.valid_mask)))
                        if bool(np.any(hand_bool)) != bool(np.any(hand_valid)):
                            hand_gt_mask_255_diffs += 1
                        _update_review_acc(rule_ref_acc, fire=s.fire, pred_hw=gt_masks[-1], hand_hw=hand_bool)
                    hand_masks.append(hand_bool)
                else:
                    hand_masks.append(None)

            fmaps = compute_batch_physics_and_texture_maps(
                rads,
                use_cuda=use_cuda and torch.cuda.is_available(),
                gpu_batch_size=min(batch_size, 8),
            )

            for s, rad, gt_hw, hand_hw, fm in zip(batch, rads, gt_masks, hand_masks, fmaps):
                valid_hw = rad.valid_mask
                sat_hw = rad.sat_swir
                y_1d = gt_hw[valid_hw].astype(np.uint8)
                y_chunks.append(y_1d)
                fire_chunks.append(np.full(y_1d.shape, fire_to_code[s.fire], dtype=np.uint8))

                dl_map = compute_dl_spatial_from_logits(cf_z[s.patch_id], valid_hw)
                fm.update(dl_map)
                p_m2_hw = np.asarray(dl_map["p_dl"], dtype=np.float32)
                if not np.all(np.isfinite(p_m2_hw)):
                    raise RuntimeError(f"Non-finite M2 handoff probability on CalFire {s.file_name} fold {f}")

                b12_valid = fm["b12_swir2"][valid_hw]
                pdl_valid = p_m2_hw[valid_hw]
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

                X_m1 = _build_m1_m4_feature_matrix(fm, valid_hw, m1_names)
                X_m4 = _build_m1_m4_feature_matrix(fm, valid_hw, m4_names)

                probs_by_key: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                probs_by_key["M2_unet"] = (p_m2_hw, pdl_valid.astype(np.float32, copy=True))
                for key, model_obj, X_mat in (
                    ("M1_lightgbm", m1_lgb, X_m1),
                    ("M1_xgboost", m1_xgb, X_m1),
                    ("M4_lightgbm", m4_lgb, X_m4),
                    ("M4_xgboost", m4_xgb, X_m4),
                ):
                    lib = "lightgbm" if "lightgbm" in key else "xgboost"
                    p_1d = _predict_gbdt(model_obj, lib, X_mat)
                    p_hw = np.zeros(valid_hw.shape, dtype=np.float32)
                    p_hw[valid_hw] = p_1d
                    probs_by_key[key] = (p_hw, p_1d)

                sat_v = sat_hw & valid_hw
                unsat_v = (~sat_hw) & valid_hw
                n_sat_v = int(np.count_nonzero(sat_v))
                n_sat_gt = int(np.count_nonzero(gt_hw & sat_v))

                for _, _, key in MODEL_SPECS:
                    p_hw, p_1d = probs_by_key[key]
                    pred_hw = (p_hw >= taus[key]) & valid_hw
                    tile_accs[key].add_patch(s.fire, gt_hw, pred_hw, valid_hw, probs=None)
                    p_chunks[key].append(p_1d)

                    sc = sat_counts[key]
                    sc["sat_valid_px"] += n_sat_v
                    sc["sat_rule_fire_px"] += n_sat_gt
                    sc["sat_tp"] += int(np.count_nonzero(pred_hw & gt_hw & sat_v))
                    sc["sat_fp"] += int(np.count_nonzero(pred_hw & (~gt_hw) & sat_v))
                    sc["sat_fn"] += int(np.count_nonzero((~pred_hw) & gt_hw & sat_v))
                    sc["unsat_tp"] += int(np.count_nonzero(pred_hw & gt_hw & unsat_v))
                    sc["unsat_fp"] += int(np.count_nonzero(pred_hw & (~gt_hw) & unsat_v))
                    sc["unsat_fn"] += int(np.count_nonzero((~pred_hw) & gt_hw & unsat_v))

                    if hand_hw is not None:
                        _update_review_acc(review_accs[key], fire=s.fire, pred_hw=pred_hw, hand_hw=hand_hw)

        rule_ref_done = True
        del cf_z, m1_lgb, m1_xgb, m4_lgb, m4_xgb
        gc.collect()

        mean_b12_pos = b12_pos_sum / max(b12_pos_n, 1)
        mean_b12_neg = b12_neg_sum / max(b12_neg_n, 1)
        mean_pdl_pos = pdl_pos_sum / max(b12_pos_n, 1)
        mean_pdl_neg = pdl_neg_sum / max(b12_neg_n, 1)
        if not (mean_b12_pos > mean_b12_neg and mean_pdl_pos > mean_pdl_neg):
            raise RuntimeError(
                f"CalFire spectral/DL orientation alignment failed at fold {f}: "
                f"b12=({mean_b12_pos:.4f} vs {mean_b12_neg:.4f}), pdl=({mean_pdl_pos:.4f} vs {mean_pdl_neg:.4f})"
            )
        alignment_checks.append(
            {
                "outer_fold": f,
                "mean_b12_rule_fire": mean_b12_pos,
                "mean_b12_background": mean_b12_neg,
                "mean_p_dl_rule_fire": mean_pdl_pos,
                "mean_p_dl_background": mean_pdl_neg,
            }
        )

        y_all = np.concatenate(y_chunks)
        fire_all = np.concatenate(fire_chunks)
        del y_chunks, fire_chunks
        gc.collect()

        fire_masks = {fire: (fire_all == fire_to_code[fire]) for fire in test_fires}

        for stage, model_name, key in MODEL_SPECS:
            mi = m_info[key]
            p_all = np.concatenate(p_chunks.pop(key))
            overall_eval = tile_accs[key].evaluate_tiles()
            overall_pr_auc = _compute_exact_pr_auc(y_all, p_all)

            sc = sat_counts[key]
            has_sat_signal = (sc["sat_tp"] + sc["sat_fp"] + sc["sat_fn"]) > 0
            sat_m = compute_binary_metrics_from_counts(sc["sat_tp"], sc["sat_fp"], sc["sat_fn"]) if has_sat_signal else {"recall": None, "f1": None}
            has_unsat_signal = (sc["unsat_tp"] + sc["unsat_fp"] + sc["unsat_fn"]) > 0
            unsat_m = compute_binary_metrics_from_counts(sc["unsat_tp"], sc["unsat_fp"], sc["unsat_fn"]) if has_unsat_signal else {"recall": None, "f1": None}
            tp = int(overall_eval["micro_tp"])
            fp = int(overall_eval["micro_fp"])
            fn = int(overall_eval["micro_fn"])

            rule_fold_rows.append(
                {
                    "dataset": "calfire_s2_25fires",
                    "split": "test_432_chips",
                    "assessment_type": "swir_rule_mask_agreement_not_human_gt",
                    "test_incidents": ",".join(test_fires),
                    "stretch_max": ",".join(f"{x:.2f}" for x in CALFIRE_STRETCH_MAX),
                    "model_stage": stage,
                    "model_name": model_name,
                    "outer_fold": f,
                    "run_id": str(mi["run_id"]),
                    "config_hash": str(mi["config_hash"]),
                    "threshold": float(mi["threshold"]),
                    "threshold_source": "fusioka_outer_train_oof",
                    "evaluation_status": "completed",
                    "n_chips": len(samples),
                    "valid_pixels": int(overall_eval["valid_pixels"]),
                    "ignore_pixels": ignore_total,
                    "rule_fire_pixels": int(overall_eval["gt_fire_pixels"]),
                    "predicted_fire_pixels": tp + fp,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "calfire_rule_mask_precision": float(overall_eval["micro_precision"]),
                    "calfire_rule_mask_recall": float(overall_eval["micro_recall"]),
                    "calfire_rule_mask_f1": float(overall_eval["micro_f1"]),
                    "calfire_rule_mask_iou": float(overall_eval["micro_iou"]),
                    "calfire_rule_mask_scene_macro_f1": float(overall_eval["scene_macro_f1"]),
                    "calfire_rule_mask_scene_macro_iou": float(overall_eval["scene_macro_iou"]),
                    "calfire_rule_mask_pr_auc": overall_pr_auc,
                    "iou_tiny_1_2px": overall_eval["iou_tiny_1_2px"],
                    "recall_tiny_1_2px": overall_eval["recall_tiny_1_2px"],
                    "iou_small_3_10px": overall_eval["iou_small_3_10px"],
                    "recall_small_3_10px": overall_eval["recall_small_3_10px"],
                    "iou_large_gt_10px": overall_eval["iou_large_gt_10px"],
                    "recall_large_gt_10px": overall_eval["recall_large_gt_10px"],
                    "sat_valid_pixels": int(sc["sat_valid_px"]),
                    "sat_rule_fire_pixels": int(sc["sat_rule_fire_px"]),
                    "sat_tp": int(sc["sat_tp"]),
                    "sat_fp": int(sc["sat_fp"]),
                    "sat_fn": int(sc["sat_fn"]),
                    "sat_rule_mask_recall": sat_m["recall"],
                    "sat_rule_mask_f1": sat_m["f1"],
                    "unsat_rule_mask_recall": unsat_m["recall"],
                    "unsat_rule_mask_f1": unsat_m["f1"],
                    "nonfinite_prob_count": 0,
                    "skipped_chips": 0,
                    "duplicate_chips": 0,
                }
            )

            for fire in test_fires:
                fe = tile_accs[key].evaluate_tiles({fire})
                f_mask = fire_masks[fire]
                f_pr_auc = _compute_exact_pr_auc(y_all[f_mask], p_all[f_mask])
                rule_fire_rows.append(
                    {
                        "dataset": "calfire_s2_25fires",
                        "split": "test_432_chips",
                        "assessment_type": "swir_rule_mask_agreement_not_human_gt",
                        "fire": fire,
                        "n_chips": int(sum(1 for s in samples if s.fire == fire)),
                        "model_stage": stage,
                        "model_name": model_name,
                        "outer_fold": f,
                        "threshold": float(mi["threshold"]),
                        "valid_pixels": int(fe["valid_pixels"]),
                        "rule_fire_pixels": int(fe["gt_fire_pixels"]),
                        "tp": int(fe["micro_tp"]),
                        "fp": int(fe["micro_fp"]),
                        "fn": int(fe["micro_fn"]),
                        "calfire_rule_mask_precision": float(fe["micro_precision"]),
                        "calfire_rule_mask_recall": float(fe["micro_recall"]),
                        "calfire_rule_mask_f1": float(fe["micro_f1"]),
                        "calfire_rule_mask_iou": float(fe["micro_iou"]),
                        "calfire_rule_mask_pr_auc": f_pr_auc,
                    }
                )

            del p_all
            gc.collect()

            rev_m = _review_metrics_from_counts(review_accs[key])
            review_fold_rows.append(
                {
                    "dataset": "calfire_s2_25fires",
                    "split": "analyst_review_233_test_chips",
                    "assessment_type": "analyst_review_chip_and_component_units_only",
                    "model_stage": stage,
                    "model_name": model_name,
                    "outer_fold": f,
                    "run_id": str(mi["run_id"]),
                    "config_hash": str(mi["config_hash"]),
                    "threshold": float(mi["threshold"]),
                    "threshold_source": "fusioka_outer_train_oof",
                    "evaluation_status": "completed",
                    "hand_positive_chips": int(rev_m["tp_chips"] + rev_m["fn_chips"]),
                    "hand_negative_chips": int(rev_m["fp_chips"] + rev_m["tn_chips"]),
                    **rev_m,
                }
            )
            for fire in test_fires:
                f_rev = _review_metrics_from_counts(review_accs[key]["per_fire"][fire])
                review_fire_rows.append(
                    {
                        "dataset": "calfire_s2_25fires",
                        "split": "analyst_review_233_test_chips",
                        "fire": fire,
                        "model_stage": stage,
                        "model_name": model_name,
                        "outer_fold": f,
                        **f_rev,
                    }
                )

        del y_all, fire_all, fire_masks, tile_accs, review_accs
        gc.collect()

    # Include distributed SWIR rule mask vs analyst review reference row (no pixel IoU)
    ref_m = _review_metrics_from_counts(rule_ref_acc)
    review_fold_rows.append(
        {
            "dataset": "calfire_s2_25fires",
            "split": "analyst_review_233_test_chips",
            "assessment_type": "analyst_review_chip_and_component_units_only",
            "model_stage": "CALFIRE_DISTRIBUTED_RULE_MASK",
            "model_name": "distributed_hotmap_swir_rule",
            "outer_fold": "deterministic",
            "run_id": "calfire_distributed_swir_rule_ref",
            "config_hash": "dataset_release_v1_0_0",
            "threshold": None,
            "threshold_source": "distributed_dataset_mask",
            "evaluation_status": "completed",
            "hand_positive_chips": int(ref_m["tp_chips"] + ref_m["fn_chips"]),
            "hand_negative_chips": int(ref_m["fp_chips"] + ref_m["tn_chips"]),
            **ref_m,
        }
    )

    rule_fold_df = pd.DataFrame(rule_fold_rows)
    rule_fire_df = pd.DataFrame(rule_fire_rows)
    review_fold_df = pd.DataFrame(review_fold_rows)
    review_fire_df = pd.DataFrame(review_fire_rows)

    rule_summary_df = _summarize_5fold(
        rule_fold_df,
        ["model_stage", "model_name"],
        [
            "calfire_rule_mask_precision",
            "calfire_rule_mask_recall",
            "calfire_rule_mask_f1",
            "calfire_rule_mask_iou",
            "calfire_rule_mask_scene_macro_f1",
            "calfire_rule_mask_scene_macro_iou",
            "calfire_rule_mask_pr_auc",
            "iou_tiny_1_2px",
            "recall_tiny_1_2px",
            "iou_small_3_10px",
            "recall_small_3_10px",
            "iou_large_gt_10px",
            "recall_large_gt_10px",
            "sat_rule_mask_recall",
            "sat_rule_mask_f1",
            "unsat_rule_mask_recall",
            "unsat_rule_mask_f1",
        ],
        extra_const={
            "dataset": "calfire_s2_25fires",
            "split": "test_432_chips",
            "assessment_type": "swir_rule_mask_agreement_not_human_gt",
            "n_chips": len(samples),
        },
    )
    rule_fire_summary_df = _summarize_5fold(
        rule_fire_df,
        ["fire", "model_stage", "model_name"],
        [
            "calfire_rule_mask_precision",
            "calfire_rule_mask_recall",
            "calfire_rule_mask_f1",
            "calfire_rule_mask_iou",
            "calfire_rule_mask_pr_auc",
        ],
    )
    review_summary_df = _summarize_5fold(
        review_fold_df,
        ["model_stage", "model_name"],
        [
            "tp_chips",
            "fp_chips",
            "fn_chips",
            "tn_chips",
            "calfire_review_chip_agreement",
            "chip_precision",
            "chip_recall",
            "chip_f1",
            "unconfirmed_pred_chip_rate",
            "n_pred_components",
            "n_pred_matched_components",
            "component_overlap_precision",
            "component_overlap_recall",
            "calfire_review_component_agreement",
        ],
        extra_const={
            "dataset": "calfire_s2_25fires",
            "split": "analyst_review_233_test_chips",
            "assessment_type": "analyst_review_chip_and_component_units_only",
            "n_reviewed_chips": int(provenance.get("calfire_review_count", CALFIRE_REVIEW_EXPECTED_CHIPS)),
            "n_hand_components": int(ref_m["n_hand_components"]),
        },
    )
    diag = {
        "n_test_chips": int(len(samples)),
        "n_reviewed_chips": int(provenance.get("calfire_review_count", CALFIRE_REVIEW_EXPECTED_CHIPS)),
        "valid_pixels": int(rule_fold_df["valid_pixels"].iloc[0]),
        "ignore_pixels": int(rule_fold_df["ignore_pixels"].iloc[0]),
        "rule_fire_pixels": int(rule_fold_df["rule_fire_pixels"].iloc[0]),
        "sat_valid_pixels": int(rule_fold_df["sat_valid_pixels"].iloc[0]),
        "sat_rule_fire_pixels": int(rule_fold_df["sat_rule_fire_pixels"].iloc[0]),
        "hand_positive_chips": int(ref_m["tp_chips"] + ref_m["fn_chips"]),
        "hand_negative_chips": int(ref_m["fp_chips"] + ref_m["tn_chips"]),
        "hand_gt_mask_255_overlap_pixels": int(hand_gt_mask_255_overlap_px),
        "hand_gt_mask_255_chip_presence_diffs": int(hand_gt_mask_255_diffs),
        "alignment_checks": alignment_checks,
        "nonfinite_prob_count": 0,
        "skipped_chips": 0,
        "duplicate_chips": 0,
    }
    return (
        rule_fold_df,
        rule_summary_df,
        rule_fire_summary_df,
        review_fold_df,
        review_summary_df,
        review_fire_df,
        diag,
    )


def build_phase3_vs_phase4_comparison(
    root: Path,
    seamlines_summary: pd.DataFrame | None,
    calfire_rule_summary: pd.DataFrame | None,
    calfire_review_summary: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build an honest comparison linking Phase 3 Fusioka CV to Phase 4 OOD results."""
    p3_sum = pd.read_csv(root / "outputs" / "tables" / "phase3_model_comparison_summary.csv")
    rows: list[dict[str, Any]] = []
    sl_lookup = (
        {(r["model_stage"], r["model_name"]): r for _, r in seamlines_summary.iterrows()}
        if seamlines_summary is not None and not seamlines_summary.empty
        else {}
    )
    cf_rule_lookup = (
        {(r["model_stage"], r["model_name"]): r for _, r in calfire_rule_summary.iterrows()}
        if calfire_rule_summary is not None and not calfire_rule_summary.empty
        else {}
    )
    cf_rev_lookup = (
        {(r["model_stage"], r["model_name"]): r for _, r in calfire_review_summary.iterrows()}
        if calfire_review_summary is not None and not calfire_review_summary.empty
        else {}
    )

    for _, r in p3_sum.iterrows():
        key = (str(r["model_stage"]), str(r["model_name"]))
        sl = sl_lookup.get(key)
        cr = cf_rule_lookup.get(key)
        cv = cf_rev_lookup.get(key)
        rows.append(
            {
                "model_stage": key[0],
                "model_name": key[1],
                "fusioka_micro_f1_mean": float(r["fold_mean_micro_f1"]),
                "fusioka_micro_iou_mean": float(r["fold_mean_micro_iou"]),
                "fusioka_scene_macro_f1_mean": float(r["fold_mean_scene_macro_f1"]),
                "fusioka_pr_auc_mean": None if pd.isna(r.get("fold_mean_pr_auc")) else float(r["fold_mean_pr_auc"]),
                "fusioka_pooled_micro_f1": None if pd.isna(r.get("pooled_micro_f1")) else float(r["pooled_micro_f1"]),
                "fusioka_pooled_micro_iou": None if pd.isna(r.get("pooled_micro_iou")) else float(r["pooled_micro_iou"]),
                "fusioka_zero_fire_tile_fp_rate_mean": (
                    None
                    if pd.isna(r.get("fold_mean_zero_fire_tile_fp_rate"))
                    else float(r["fold_mean_zero_fire_tile_fp_rate"])
                ),
                "seamline_fp_rate_mean": None if sl is None else sl.get("seamline_fp_rate_mean"),
                "seamline_fp_per_1m_valid_mean": None if sl is None else sl.get("fp_per_1m_valid_pixels_mean"),
                "seamline_fp_patches_mean": None if sl is None else sl.get("fp_patches_mean"),
                "calfire_rule_mask_f1_mean": None if cr is None else cr.get("calfire_rule_mask_f1_mean"),
                "calfire_rule_mask_iou_mean": None if cr is None else cr.get("calfire_rule_mask_iou_mean"),
                "calfire_rule_mask_pr_auc_mean": None if cr is None else cr.get("calfire_rule_mask_pr_auc_mean"),
                "calfire_review_chip_agreement_mean": None if cv is None else cv.get("calfire_review_chip_agreement_mean"),
                "calfire_review_chip_f1_mean": None if cv is None else cv.get("chip_f1_mean"),
                "calfire_review_component_agreement_mean": (
                    None if cv is None else cv.get("calfire_review_component_agreement_mean")
                ),
            }
        )

    if calfire_review_summary is not None and ("CALFIRE_DISTRIBUTED_RULE_MASK", "distributed_hotmap_swir_rule") in cf_rev_lookup:
        cv = cf_rev_lookup[("CALFIRE_DISTRIBUTED_RULE_MASK", "distributed_hotmap_swir_rule")]
        rows.append(
            {
                "model_stage": "CALFIRE_DISTRIBUTED_RULE_MASK",
                "model_name": "distributed_hotmap_swir_rule",
                "fusioka_micro_f1_mean": None,
                "fusioka_micro_iou_mean": None,
                "fusioka_scene_macro_f1_mean": None,
                "fusioka_pr_auc_mean": None,
                "fusioka_pooled_micro_f1": None,
                "fusioka_pooled_micro_iou": None,
                "fusioka_zero_fire_tile_fp_rate_mean": None,
                "seamline_fp_rate_mean": None,
                "seamline_fp_per_1m_valid_mean": None,
                "seamline_fp_patches_mean": None,
                "calfire_rule_mask_f1_mean": 1.0,
                "calfire_rule_mask_iou_mean": 1.0,
                "calfire_rule_mask_pr_auc_mean": None,
                "calfire_review_chip_agreement_mean": cv.get("calfire_review_chip_agreement_mean"),
                "calfire_review_chip_f1_mean": cv.get("chip_f1_mean"),
                "calfire_review_component_agreement_mean": cv.get("calfire_review_component_agreement_mean"),
            }
        )
    return pd.DataFrame(rows)


def update_registry_external_metrics(
    db_path: Path,
    *,
    root: Path,
    seamlines_fold_df: pd.DataFrame | None,
    calfire_rule_fold_df: pd.DataFrame | None,
    calfire_review_fold_df: pd.DataFrame | None,
) -> dict[str, int]:
    """Populate Phase 4 external metric columns on active experiment_runs rows without altering Phase 1-3 metrics."""
    sl_by_key: dict[tuple[str, str, str], float] = {}
    if seamlines_fold_df is not None and not seamlines_fold_df.empty:
        for _, r in seamlines_fold_df.iterrows():
            sl_by_key[(str(r["model_stage"]), str(r["model_name"]), str(r["outer_fold"]))] = float(r["seamline_fp_rate"])

    cf_rule_by_run: dict[str, tuple[float, float]] = {}
    if calfire_rule_fold_df is not None and not calfire_rule_fold_df.empty:
        for _, r in calfire_rule_fold_df.iterrows():
            cf_rule_by_run[str(r["run_id"])] = (float(r["calfire_rule_mask_f1"]), float(r["calfire_rule_mask_iou"]))

    cf_rev_by_run: dict[str, tuple[float, float]] = {}
    if calfire_review_fold_df is not None and not calfire_review_fold_df.empty:
        for _, r in calfire_review_fold_df.iterrows():
            cf_rev_by_run[str(r["run_id"])] = (
                float(r["calfire_review_chip_agreement"]),
                float(r["calfire_review_component_agreement"]),
            )

    conn = connect_registry(db_path)
    updated_model_runs = 0
    updated_b_rules = 0
    try:
        # Update deterministic B_RULES rows with seamline_fp_rate
        for rname in B_RULE_NAMES:
            if ("B_RULES", rname, "deterministic") in sl_by_key:
                cur = conn.execute(
                    """
                    UPDATE experiment_runs
                    SET seamline_fp_rate = ?
                    WHERE model_stage = 'B_RULES' AND model_name = ? AND status = 'completed';
                    """,
                    (sl_by_key[("B_RULES", rname, "deterministic")], rname),
                )
                updated_b_rules += int(cur.rowcount)

        # Update active M2 / M1 / M4 rows by verified run_id
        for f in range(5):
            for stage, mname, _ in MODEL_SPECS:
                # Look up run_id from CSV/inputs via Seamlines or CalFire tables
                run_ids_found: set[str] = set()
                if seamlines_fold_df is not None:
                    sub = seamlines_fold_df[
                        (seamlines_fold_df["model_stage"] == stage)
                        & (seamlines_fold_df["model_name"] == mname)
                        & (seamlines_fold_df["outer_fold"].astype(str) == str(f))
                    ]
                    run_ids_found.update(sub["run_id"].astype(str).tolist())
                if calfire_rule_fold_df is not None:
                    sub = calfire_rule_fold_df[
                        (calfire_rule_fold_df["model_stage"] == stage)
                        & (calfire_rule_fold_df["model_name"] == mname)
                        & (calfire_rule_fold_df["outer_fold"].astype(str) == str(f))
                    ]
                    run_ids_found.update(sub["run_id"].astype(str).tolist())
                if not run_ids_found:
                    continue
                assert len(run_ids_found) == 1
                run_id = next(iter(run_ids_found))
                sl_rate = sl_by_key.get((stage, mname, str(f)))
                cf_f1, cf_iou = cf_rule_by_run.get(run_id, (None, None))
                rev_chip, rev_comp = cf_rev_by_run.get(run_id, (None, None))
                cur = conn.execute(
                    """
                    UPDATE experiment_runs
                    SET seamline_fp_rate = COALESCE(?, seamline_fp_rate),
                        calfire_rule_mask_f1 = COALESCE(?, calfire_rule_mask_f1),
                        calfire_rule_mask_iou = COALESCE(?, calfire_rule_mask_iou),
                        calfire_review_chip_agreement = COALESCE(?, calfire_review_chip_agreement),
                        calfire_review_component_agreement = COALESCE(?, calfire_review_component_agreement)
                    WHERE run_id = ? AND status = 'completed';
                    """,
                    (sl_rate, cf_f1, cf_iou, rev_chip, rev_comp, run_id),
                )
                updated_model_runs += int(cur.rowcount)
        conn.commit()
        audit_registry(conn, repo_root=root, require_empty_normalization_stats=False)
    finally:
        conn.close()
    return {"updated_active_model_runs": updated_model_runs, "updated_b_rules_runs": updated_b_rules}


def generate_phase4_figures(
    root: Path,
    seamlines_summary: pd.DataFrame | None,
    calfire_rule_summary: pd.DataFrame | None,
    calfire_review_summary: pd.DataFrame | None,
    calfire_fire_summary: pd.DataFrame | None,
) -> list[Path]:
    """Generate publication-quality Phase 4 PNG figures under outputs/figures/."""
    fig_dir = root / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Figure 1: Three-panel Phase 4 overview
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)

    # Panel A: Seamlines OOD Commission Rate (FP per 1M valid pixels)
    ax = axes[0]
    if seamlines_summary is not None and not seamlines_summary.empty:
        sl_order = [("B_RULES", r) for r in B_RULE_NAMES] + [(s, m) for s, m, _ in MODEL_SPECS]
        labels, means, stds, colors = [], [], [], []
        sl_map = {(r["model_stage"], r["model_name"]): r for _, r in seamlines_summary.iterrows()}
        for k in sl_order:
            if k not in sl_map:
                continue
            row = sl_map[k]
            labels.append(DISPLAY_LABELS[k])
            means.append(float(row["fp_per_1m_valid_pixels_mean"]))
            stds.append(float(row["fp_per_1m_valid_pixels_std"] or 0.0))
            colors.append("#9aa0a6" if k[0] == "B_RULES" else ("#4285f4" if k[0] == "M2" else ("#fbbc04" if k[0] == "M1" else "#34a853")))
        x = np.arange(len(labels))
        ax.bar(x, means, yerr=stds, capsize=3, color=colors, edgecolor="#202124", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("Predicted Fire Pixels / 1M Valid Pixels")
        ax.set_title("A. Seamlines OOD Commission (1,278 Patches)\n(Lower = Fewer Detector False Alarms)", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: CalFire Rule-Mask Agreement (F1 & IoU, 432 chips)
    ax = axes[1]
    if calfire_rule_summary is not None and not calfire_rule_summary.empty:
        cf_map = {(r["model_stage"], r["model_name"]): r for _, r in calfire_rule_summary.iterrows()}
        labels, f1_m, f1_s, iou_m, iou_s = [], [], [], [], []
        for s, m, _ in MODEL_SPECS:
            if (s, m) not in cf_map:
                continue
            row = cf_map[(s, m)]
            labels.append(DISPLAY_LABELS[(s, m)])
            f1_m.append(float(row["calfire_rule_mask_f1_mean"]))
            f1_s.append(float(row["calfire_rule_mask_f1_std"]))
            iou_m.append(float(row["calfire_rule_mask_iou_mean"]))
            iou_s.append(float(row["calfire_rule_mask_iou_std"]))
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, f1_m, w, yerr=f1_s, capsize=3, label="Rule-Mask F1", color="#1a73e8", edgecolor="#202124", linewidth=0.6)
        ax.bar(x + w / 2, iou_m, w, yerr=iou_s, capsize=3, label="Rule-Mask IoU", color="#34a853", edgecolor="#202124", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Agreement Score")
        ax.set_title("B. CalFire Rule-Mask Agreement (432 Test Chips)\n(SWIR-Rule Masks != Human Ground Truth)", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: CalFire Analyst Review (N=233 chips: Chip Agreement & 8-CC Overlap F1)
    ax = axes[2]
    if calfire_review_summary is not None and not calfire_review_summary.empty:
        rev_map = {(r["model_stage"], r["model_name"]): r for _, r in calfire_review_summary.iterrows()}
        order = [(s, m) for s, m, _ in MODEL_SPECS]
        labels, chip_m, chip_s, comp_m, comp_s = [], [], [], [], []
        for k in order:
            if k not in rev_map:
                continue
            row = rev_map[k]
            labels.append(DISPLAY_LABELS[k])
            chip_m.append(float(row["calfire_review_chip_agreement_mean"]))
            chip_s.append(float(row["calfire_review_chip_agreement_std"]))
            comp_m.append(float(row["calfire_review_component_agreement_mean"]))
            comp_s.append(float(row["calfire_review_component_agreement_std"]))
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, chip_m, w, yerr=chip_s, capsize=3, label="Chip Agreement (N=233)", color="#f9ab00", edgecolor="#202124", linewidth=0.6)
        ax.bar(x + w / 2, comp_m, w, yerr=comp_s, capsize=3, label="8-CC Overlap F1 (N=233)", color="#e37400", edgecolor="#202124", linewidth=0.6)
        if ("CALFIRE_DISTRIBUTED_RULE_MASK", "distributed_hotmap_swir_rule") in rev_map:
            ref = rev_map[("CALFIRE_DISTRIBUTED_RULE_MASK", "distributed_hotmap_swir_rule")]
            ax.axhline(float(ref["calfire_review_chip_agreement_mean"]), color="#5f6368", linestyle="--", linewidth=1.1, label="Dist. Rule Chip Agree.")
            ax.axhline(float(ref["calfire_review_component_agreement_mean"]), color="#202124", linestyle=":", linewidth=1.1, label="Dist. Rule 8-CC F1")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.18)
        ax.set_ylabel("Agreement Score")
        ax.set_title("C. CalFire Analyst Review (233 Test Chips)\n(Chip Presence & 8-CC Overlap Units Only)", fontsize=10, fontweight="bold")
        ax.legend(fontsize=7.0, loc="upper right", ncol=2, framealpha=0.92)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out1 = fig_dir / "phase4_seamlines_commission_and_calfire_transfer.png"
    fig.savefig(out1, bbox_inches="tight")
    plt.close(fig)
    written.append(out1)

    # Figure 2: Per-incident CalFire breakdown + saturated vs unsaturated SWIR recall
    if calfire_fire_summary is not None and not calfire_fire_summary.empty and calfire_rule_summary is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=200)
        ax = axes[0]
        fires = list(CALFIRE_TEST_FIRES)
        x = np.arange(len(fires))
        w = 0.15
        for idx, (s, m, _) in enumerate(MODEL_SPECS):
            vals, errs = [], []
            for fire in fires:
                sub = calfire_fire_summary[
                    (calfire_fire_summary["fire"] == fire)
                    & (calfire_fire_summary["model_stage"] == s)
                    & (calfire_fire_summary["model_name"] == m)
                ]
                vals.append(float(sub.iloc[0]["calfire_rule_mask_f1_mean"]) if len(sub) else 0.0)
                errs.append(float(sub.iloc[0]["calfire_rule_mask_f1_std"]) if len(sub) else 0.0)
            ax.bar(x + (idx - 2) * w, vals, w, yerr=errs, capsize=2, label=DISPLAY_LABELS[(s, m)], edgecolor="#202124", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(fires, fontsize=9)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("SWIR Rule-Mask F1")
        ax.set_title("A. CalFire Per-Incident Rule-Mask F1 (Zero-Shot)", fontsize=10, fontweight="bold")
        ax.legend(fontsize=7.5, loc="best")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        ax = axes[1]
        cf_map = {(r["model_stage"], r["model_name"]): r for _, r in calfire_rule_summary.iterrows()}
        labels, sat_r, sat_s, uns_r, uns_s = [], [], [], [], []
        for s, m, _ in MODEL_SPECS:
            if (s, m) not in cf_map:
                continue
            row = cf_map[(s, m)]
            labels.append(DISPLAY_LABELS[(s, m)])
            sat_r.append(float(row["sat_rule_mask_recall_mean"]))
            sat_s.append(float(row["sat_rule_mask_recall_std"]))
            uns_r.append(float(row["unsat_rule_mask_recall_mean"]))
            uns_s.append(float(row["unsat_rule_mask_recall_std"]))
        x2 = np.arange(len(labels))
        w2 = 0.35
        ax.bar(x2 - w2 / 2, sat_r, w2, yerr=sat_s, capsize=3, label="Saturated SWIR (u8==255)", color="#d93025", edgecolor="#202124", linewidth=0.6)
        ax.bar(x2 + w2 / 2, uns_r, w2, yerr=uns_s, capsize=3, label="Unsaturated Valid Pixels", color="#1a73e8", edgecolor="#202124", linewidth=0.6)
        ax.set_xticks(x2)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.16)
        ax.set_ylabel("Rule-Mask Recall")
        ax.set_title("B. CalFire Saturated vs. Unsaturated SWIR Recall", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.92)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        plt.tight_layout()
        out2 = fig_dir / "phase4_calfire_incident_and_saturation_diagnostics.png"
        fig.savefig(out2, bbox_inches="tight")
        plt.close(fig)
        written.append(out2)

    return written


def _finalize_phase4_outputs(
    root: Path,
    *,
    cfg_base: dict[str, Any],
    db_path: Path,
    hw: Any,
    provenance: dict[str, Any],
    run_seamlines: bool,
    run_calfire: bool,
    update_registry: bool,
    sl_fold_df: pd.DataFrame | None,
    sl_summary_df: pd.DataFrame | None,
    sl_diag: dict[str, Any] | None,
    cf_rule_fold_df: pd.DataFrame | None,
    cf_rule_summary_df: pd.DataFrame | None,
    cf_rule_fire_df: pd.DataFrame | None,
    cf_rev_fold_df: pd.DataFrame | None,
    cf_rev_summary_df: pd.DataFrame | None,
    cf_diag: dict[str, Any] | None,
) -> dict[str, Any]:
    tables_dir = root / "outputs" / "tables"
    comp_df = build_phase3_vs_phase4_comparison(root, sl_summary_df, cf_rule_summary_df, cf_rev_summary_df)
    comp_df.to_csv(tables_dir / "phase4_external_vs_phase3_comparison.csv", index=False)

    reg_update_info = {"updated_active_model_runs": 0, "updated_b_rules_runs": 0}
    if update_registry:
        reg_update_info = update_registry_external_metrics(
            db_path,
            root=root,
            seamlines_fold_df=sl_fold_df,
            calfire_rule_fold_df=cf_rule_fold_df,
            calfire_review_fold_df=cf_rev_fold_df,
        )

    written_figs = generate_phase4_figures(
        root,
        sl_summary_df,
        cf_rule_summary_df,
        cf_rev_summary_df,
        cf_rule_fire_df,
    )

    fold_prov_summary: dict[str, Any] = {}
    for f, finfo in provenance["folds"].items():
        fold_prov_summary[str(f)] = {
            "normalization": finfo["normalization"],
            "models": {
                k: {
                    "model_stage": m["model_stage"],
                    "model_name": m["model_name"],
                    "run_id": m["run_id"],
                    "config_hash": m["config_hash"],
                    "threshold": m["threshold"],
                    "checkpoint_identity": m.get("checkpoint_identity"),
                    "handoff_source": {
                        dk: {
                            "count": dv["count"],
                            "parquet_identity": dv["parquet_identity"],
                        }
                        for dk, dv in m.get("handoff_source", {}).items()
                    }
                    if m.get("handoff_source")
                    else None,
                    "note": m.get("note"),
                }
                for k, m in finfo["models"].items()
            },
        }

    phase4_prov = {
        "phase": "phase4_external_evaluation",
        "completed_at": utc_now_iso(),
        "hardware_profile": hw.hardware_profile,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "split_manifest_id": provenance["split_manifest_id"],
        "seed": provenance["seed"],
        "metric_contract_version": provenance["metric_contract_version"],
        "config_hashes": provenance["config_hashes"],
        "calfire_stretch_max": provenance["calfire_stretch_max"],
        "b_dafdm_status": provenance["b_dafdm_status"],
        "macro_regional_holdout_status": (
            "not_executed_in_phase4_existing_models_only "
            "(24-cluster 5-fold models already validated on Fusioka S2; "
            "re-training a separate 22-vs-4 South America model is outside Phase 4 zero-shot external evaluation)."
        ),
        "tracks_executed": {"seamlines": run_seamlines, "calfire": run_calfire},
        "seamlines_diagnostics": sl_diag,
        "calfire_diagnostics": cf_diag,
        "registry_updates": reg_update_info,
        "folds_verified": fold_prov_summary,
        "figures_written": [str(p.relative_to(root)) for p in written_figs],
        "storage_audit": {
            "outputs_total_mb": _dir_size_mb(root / "outputs"),
            "logs_total_mb": _dir_size_mb(root / "outputs" / "logs"),
            "features_total_mb": _dir_size_mb(root / "data" / "features"),
            "outputs_cap_mb": float(cfg_base["runtime"]["max_active_outputs_mb"]),
            "logs_cap_mb": 5.0,
        },
    }
    prov_path = tables_dir / "phase4_provenance.json"
    prov_path.write_text(json.dumps(phase4_prov, indent=2, sort_keys=True), encoding="utf-8")
    return phase4_prov


def run_phase4_external(
    root: Path = REPO_ROOT,
    *,
    run_seamlines: bool = True,
    run_calfire: bool = True,
    update_registry: bool = True,
    use_cuda: bool = True,
    seamlines_batch_size: int = 32,
    calfire_batch_size: int = 16,
    expected_seamlines_count: int = SEAMLINES_EXPECTED_PATCHES,
    expected_calfire_fires: tuple[str, ...] = CALFIRE_TEST_FIRES,
    expected_calfire_test_count: int = CALFIRE_TEST_EXPECTED_CHIPS,
    expected_calfire_review_count: int = CALFIRE_REVIEW_EXPECTED_CHIPS,
    expected_seamlines_shape: tuple[int, int, int] = (256, 256, 3),
    expected_calfire_shape: tuple[int, int, int] = (512, 512, 3),
) -> dict[str, Any]:
    """Execute complete verified Phase 4 external evaluation and write tables, figures, and provenance."""
    cfg_base = load_config(root / "configs" / "base.yaml")
    db_path = _resolve(cfg_base["paths"]["registry_db"], root)
    hw = inspect_hardware(root)

    provenance = verify_phase4_provenance(
        root=root,
        require_seamlines=run_seamlines,
        require_calfire=run_calfire,
        db_path=db_path,
        expected_seamlines_count=expected_seamlines_count,
        expected_calfire_fires=expected_calfire_fires,
        expected_calfire_test_count=expected_calfire_test_count,
        expected_calfire_review_count=expected_calfire_review_count,
    )

    tables_dir = root / "outputs" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    sl_fold_df = sl_summary_df = None
    sl_diag: dict[str, Any] | None = None
    if run_seamlines:
        sl_fold_df, sl_summary_df, sl_diag = evaluate_seamlines_ood(
            provenance,
            root=root,
            batch_size=seamlines_batch_size,
            use_cuda=use_cuda,
            expected_shape=expected_seamlines_shape,
        )
        sl_fold_df.to_csv(tables_dir / "phase4_seamlines_fold_metrics.csv", index=False)
        sl_summary_df.to_csv(tables_dir / "phase4_seamlines_summary.csv", index=False)

    cf_rule_fold_df = cf_rule_summary_df = cf_rule_fire_df = None
    cf_rev_fold_df = cf_rev_summary_df = None
    cf_diag: dict[str, Any] | None = None
    if run_calfire:
        (
            cf_rule_fold_df,
            cf_rule_summary_df,
            cf_rule_fire_df,
            cf_rev_fold_df,
            cf_rev_summary_df,
            cf_rev_fire_df,
            cf_diag,
        ) = evaluate_calfire_zero_shot(
            provenance,
            root=root,
            batch_size=calfire_batch_size,
            use_cuda=use_cuda,
            expected_shape=expected_calfire_shape,
        )
        cf_rule_fold_df.to_csv(tables_dir / "phase4_calfire_rule_mask_fold_metrics.csv", index=False)
        cf_rule_summary_df.to_csv(tables_dir / "phase4_calfire_rule_mask_summary.csv", index=False)
        cf_rule_fire_df.to_csv(tables_dir / "phase4_calfire_rule_mask_per_fire_summary.csv", index=False)
        cf_rev_fold_df.to_csv(tables_dir / "phase4_calfire_analyst_review_fold_metrics.csv", index=False)
        cf_rev_summary_df.to_csv(tables_dir / "phase4_calfire_analyst_review_summary.csv", index=False)
        cf_rev_fire_df.to_csv(tables_dir / "phase4_calfire_analyst_review_per_fire_fold.csv", index=False)

    return _finalize_phase4_outputs(
        root,
        cfg_base=cfg_base,
        db_path=db_path,
        hw=hw,
        provenance=provenance,
        run_seamlines=run_seamlines,
        run_calfire=run_calfire,
        update_registry=update_registry,
        sl_fold_df=sl_fold_df,
        sl_summary_df=sl_summary_df,
        sl_diag=sl_diag,
        cf_rule_fold_df=cf_rule_fold_df,
        cf_rule_summary_df=cf_rule_summary_df,
        cf_rule_fire_df=cf_rule_fire_df,
        cf_rev_fold_df=cf_rev_fold_df,
        cf_rev_summary_df=cf_rev_summary_df,
        cf_diag=cf_diag,
    )


def finalize_phase4_from_existing_tables(
    root: Path = REPO_ROOT,
    *,
    run_seamlines: bool = True,
    run_calfire: bool = True,
    update_registry: bool = True,
    expected_seamlines_count: int = SEAMLINES_EXPECTED_PATCHES,
    expected_calfire_fires: tuple[str, ...] = CALFIRE_TEST_FIRES,
    expected_calfire_test_count: int = CALFIRE_TEST_EXPECTED_CHIPS,
    expected_calfire_review_count: int = CALFIRE_REVIEW_EXPECTED_CHIPS,
) -> dict[str, Any]:
    """Finalize comparison CSV, SQLite registry, figures, and provenance from already-evaluated Phase 4 CSVs."""
    cfg_base = load_config(root / "configs" / "base.yaml")
    db_path = _resolve(cfg_base["paths"]["registry_db"], root)
    hw = inspect_hardware(root)
    provenance = verify_phase4_provenance(
        root=root,
        require_seamlines=run_seamlines,
        require_calfire=run_calfire,
        db_path=db_path,
        expected_seamlines_count=expected_seamlines_count,
        expected_calfire_fires=expected_calfire_fires,
        expected_calfire_test_count=expected_calfire_test_count,
        expected_calfire_review_count=expected_calfire_review_count,
    )
    tables_dir = root / "outputs" / "tables"

    sl_fold_df = sl_summary_df = sl_diag = None
    if run_seamlines:
        sl_fold_df = pd.read_csv(tables_dir / "phase4_seamlines_fold_metrics.csv")
        sl_summary_df = pd.read_csv(tables_dir / "phase4_seamlines_summary.csv")
        if int(sl_fold_df["n_patches"].iloc[0]) != expected_seamlines_count:
            raise RuntimeError("Existing Seamlines CSV patch count mismatch")
        if int(sl_fold_df["nonfinite_prob_count"].sum()) != 0 or int(sl_fold_df["skipped_patches"].sum()) != 0:
            raise RuntimeError("Existing Seamlines CSV failed integrity checks")
        sl_diag = {
            "n_patches": int(sl_fold_df["n_patches"].iloc[0]),
            "valid_pixels": int(sl_fold_df["valid_pixels"].iloc[0]),
            "nodata_pixels": int(sl_fold_df["nodata_pixels"].iloc[0]),
            "sat_valid_pixels": int(sl_fold_df["sat_valid_pixels"].iloc[0]),
            "nonfinite_prob_count": 0,
            "skipped_patches": 0,
            "duplicate_patches": 0,
        }

    cf_rule_fold_df = cf_rule_summary_df = cf_rule_fire_df = None
    cf_rev_fold_df = cf_rev_summary_df = cf_diag = None
    if run_calfire:
        cf_rule_fold_df = pd.read_csv(tables_dir / "phase4_calfire_rule_mask_fold_metrics.csv")
        cf_rule_summary_df = pd.read_csv(tables_dir / "phase4_calfire_rule_mask_summary.csv")
        cf_rule_fire_df = pd.read_csv(tables_dir / "phase4_calfire_rule_mask_per_fire_summary.csv")
        cf_rev_fold_df = pd.read_csv(tables_dir / "phase4_calfire_analyst_review_fold_metrics.csv")
        cf_rev_summary_df = pd.read_csv(tables_dir / "phase4_calfire_analyst_review_summary.csv")
        if int(cf_rule_fold_df["n_chips"].iloc[0]) != expected_calfire_test_count:
            raise RuntimeError("Existing CalFire rule-mask CSV chip count mismatch")
        if int(cf_rev_fold_df["n_reviewed_chips"].iloc[0]) != expected_calfire_review_count:
            raise RuntimeError("Existing CalFire analyst review CSV chip count mismatch")
        if int(cf_rule_fold_df["nonfinite_prob_count"].sum()) != 0 or int(cf_rule_fold_df["skipped_chips"].sum()) != 0:
            raise RuntimeError("Existing CalFire CSV failed integrity checks")
        # Verify exact run_id provenance alignment against current Phase 2/3 metadata
        expected_run_ids = {
            m["run_id"]
            for finfo in provenance["folds"].values()
            for m in finfo["models"].values()
        }
        if set(cf_rule_fold_df["run_id"].astype(str)) != expected_run_ids:
            raise RuntimeError("Existing CalFire CSV run_ids do not match current provenance")
        cf_diag = {
            "n_test_chips": int(cf_rule_fold_df["n_chips"].iloc[0]),
            "n_reviewed_chips": int(cf_rev_fold_df["n_reviewed_chips"].iloc[0]),
            "valid_pixels": int(cf_rule_fold_df["valid_pixels"].iloc[0]),
            "ignore_pixels": int(cf_rule_fold_df["ignore_pixels"].iloc[0]),
            "rule_fire_pixels": int(cf_rule_fold_df["rule_fire_pixels"].iloc[0]),
            "sat_valid_pixels": int(cf_rule_fold_df["sat_valid_pixels"].iloc[0]),
            "sat_rule_fire_pixels": int(cf_rule_fold_df["sat_rule_fire_pixels"].iloc[0]),
            "hand_positive_chips": int(cf_rev_fold_df["hand_positive_chips"].iloc[0]),
            "hand_negative_chips": int(cf_rev_fold_df["hand_negative_chips"].iloc[0]),
            "nonfinite_prob_count": 0,
            "skipped_chips": 0,
            "duplicate_chips": 0,
        }

    return _finalize_phase4_outputs(
        root,
        cfg_base=cfg_base,
        db_path=db_path,
        hw=hw,
        provenance=provenance,
        run_seamlines=run_seamlines,
        run_calfire=run_calfire,
        update_registry=update_registry,
        sl_fold_df=sl_fold_df,
        sl_summary_df=sl_summary_df,
        sl_diag=sl_diag,
        cf_rule_fold_df=cf_rule_fold_df,
        cf_rule_summary_df=cf_rule_summary_df,
        cf_rule_fire_df=cf_rule_fire_df,
        cf_rev_fold_df=cf_rev_fold_df,
        cf_rev_summary_df=cf_rev_summary_df,
        cf_diag=cf_diag,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 held-out Seamlines and CalFire evaluation.")
    parser.add_argument("--dry-run-provenance", action="store_true", help="Verify all inputs and exit.")
    parser.add_argument("--finalize-from-tables", action="store_true", help="Build comparison/figures/DB/provenance from verified existing Phase 4 CSVs.")
    parser.add_argument("--seamlines-only", action="store_true", help="Run only Seamlines OOD evaluation.")
    parser.add_argument("--calfire-only", action="store_true", help="Run only CalFire zero-shot evaluation.")
    parser.add_argument("--skip-registry-update", action="store_true", help="Do not update SQLite registry.")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU physics/AP computation.")
    parser.add_argument("--seamlines-batch-size", type=int, default=32)
    parser.add_argument("--calfire-batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    if args.seamlines_only and args.calfire_only:
        raise SystemExit("Cannot set both --seamlines-only and --calfire-only.")

    run_sl = not args.calfire_only
    run_cf = not args.seamlines_only
    if args.dry_run_provenance:
        prov = verify_phase4_provenance(REPO_ROOT, require_seamlines=run_sl, require_calfire=run_cf)
        print(
            json.dumps(
                {
                    "status": "provenance_verified",
                    "split_manifest_id": prov["split_manifest_id"],
                    "config_hashes": prov["config_hashes"],
                    "b_dafdm_status": prov["b_dafdm_status"],
                    "seamlines_patches": len(prov["seamlines_samples"]),
                    "calfire_test_chips": len(prov["calfire_samples"]),
                    "calfire_review_chips": prov["calfire_review_count"],
                },
                indent=2,
            )
        )
        return

    if args.finalize_from_tables:
        result = finalize_phase4_from_existing_tables(
            REPO_ROOT,
            run_seamlines=run_sl,
            run_calfire=run_cf,
            update_registry=not args.skip_registry_update,
        )
    else:
        result = run_phase4_external(
            REPO_ROOT,
            run_seamlines=run_sl,
            run_calfire=run_cf,
            update_registry=not args.skip_registry_update,
            use_cuda=not args.cpu_only,
            seamlines_batch_size=args.seamlines_batch_size,
            calfire_batch_size=args.calfire_batch_size,
        )
    print(
        json.dumps(
            {
                "phase": result["phase"],
                "completed_at": result["completed_at"],
                "b_dafdm_status": result["b_dafdm_status"],
                "seamlines_diagnostics": result["seamlines_diagnostics"],
                "calfire_diagnostics": result["calfire_diagnostics"],
                "registry_updates": result["registry_updates"],
                "storage_audit": result["storage_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
