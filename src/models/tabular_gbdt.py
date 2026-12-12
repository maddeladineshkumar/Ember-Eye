"""Stage-2 M1 (13 physics/texture feats) & M4 (18 hybrid DL+ML feats) LightGBM and XGBoost pipeline."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tifffile
import xgboost as xgb
from scipy.ndimage import label as ndimage_label
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from src.data.normalization import build_or_load_fusioka_patch_index
from src.data.radiometry import extract_core_bands, process_fusioka_l1c, validate_label_values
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
    STRUCT_8,
    TileMetricsAccumulator,
    compute_binary_metrics_from_counts,
)
from src.features.build_parquet import (
    compute_expected_feature_cache_signatures,
    compute_feature_source_identities,
    feature_cache_signature_matches,
    file_identity,
    validate_feature_parquet,
)
from src.features.swir_physics import (
    M1_FEATURE_NAMES,
    M4_FEATURE_NAMES,
    build_feature_matrix_at_mask,
    compute_batch_physics_and_texture_maps,
    resolve_feature_schema,
)
from src.models.m2_unet import (
    compute_dl_spatial_from_logits,
    load_handoff_logit_archive,
    plan_d03_patch_samples,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config, resolve_repo_path
from src.utils.preflight import inspect_hardware

STAGE_VARIANT_NAMES: dict[tuple[str, str], str] = {
    ("M1", "lightgbm"): "pure_physics_20m_lightgbm",
    ("M1", "xgboost"): "pure_physics_20m_xgboost",
    ("M4", "lightgbm"): "hybrid_unet_20m_lightgbm",
    ("M4", "xgboost"): "hybrid_unet_20m_xgboost",
}

OOF_PROVENANCE_METADATA_KEY = b"conformalfire.phase3_oof_prediction_provenance"
OOF_PROVENANCE_SCHEMA_VERSION = "phase3_oof_prediction_columns_v1"
OOF_ROW_IDENTITY_COLUMNS = (
    "patch_id",
    "tile_id",
    "cluster_id",
    "outer_fold",
    "inner_fold",
    "row",
    "col",
    "label",
    "stratum",
)
OOF_PROVENANCE_REQUIRED_FIELDS = (
    "model_stage",
    "library",
    "effective_config_hash",
    "outer_fold",
    "split_manifest_id",
    "seed",
    "training_feature_table_identity",
)


def prediction_column_provenance_matches(stored: Any, expected: dict[str, Any]) -> bool:
    """Return true only when all required producer and input identity fields match exactly."""
    if not isinstance(stored, dict):
        return False
    return all(
        field in stored
        and field in expected
        and stored[field] == expected[field]
        for field in OOF_PROVENANCE_REQUIRED_FIELDS
    )


def read_stage2_oof_provenance(parquet_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read per-column provenance embedded in the Stage-2 OOF Parquet schema metadata."""
    try:
        metadata = pq.read_schema(parquet_path).metadata or {}
        raw = metadata.get(OOF_PROVENANCE_METADATA_KEY)
        if raw is None:
            return None, "Parquet schema has no Phase 3 OOF column provenance metadata"
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("columns"), dict):
            return None, "Phase 3 OOF column provenance metadata has an invalid structure"
        return payload, None
    except Exception as exc:
        return None, f"Cannot read Phase 3 OOF column provenance: {type(exc).__name__}: {exc}"


def reuse_compatible_oof_prediction_columns(
    base_oof_df: pd.DataFrame,
    previous_oof_df: pd.DataFrame | None,
    previous_provenance: dict[str, Any] | None,
    expected_provenance: dict[str, dict[str, Any]],
    *,
    recomputed_columns: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carry forward only probability columns with exact provenance and identical row identity."""
    out = base_oof_df.copy()
    recomputed = recomputed_columns or set()
    status: dict[str, Any] = {"reused": [], "rejected": {}}
    if previous_oof_df is None:
        return out, status

    prior_probability_columns = [c for c in previous_oof_df.columns if str(c).startswith("p_")]
    if not prior_probability_columns:
        return out, status
    if not set(OOF_ROW_IDENTITY_COLUMNS).issubset(previous_oof_df.columns) or not set(
        OOF_ROW_IDENTITY_COLUMNS
    ).issubset(base_oof_df.columns):
        for column in prior_probability_columns:
            status["rejected"][str(column)] = "missing_row_identity_columns"
        return out, status

    prior_rows = previous_oof_df[list(OOF_ROW_IDENTITY_COLUMNS)].reset_index(drop=True)
    current_rows = base_oof_df[list(OOF_ROW_IDENTITY_COLUMNS)].reset_index(drop=True)
    if not prior_rows.equals(current_rows):
        for column in prior_probability_columns:
            status["rejected"][str(column)] = "row_identity_mismatch"
        return out, status

    prior_columns_provenance = (
        previous_provenance.get("columns", {}) if isinstance(previous_provenance, dict) else {}
    )
    for column in prior_probability_columns:
        name = str(column)
        if name in recomputed:
            continue
        expected = expected_provenance.get(name)
        stored = prior_columns_provenance.get(name) if isinstance(prior_columns_provenance, dict) else None
        if expected is None:
            status["rejected"][name] = "current_training_feature_table_unavailable"
            continue
        if not prediction_column_provenance_matches(stored, expected):
            status["rejected"][name] = "missing_or_mismatched_provenance"
            continue
        try:
            values = pd.to_numeric(previous_oof_df[name], errors="raise").to_numpy(dtype=np.float32)
        except Exception as exc:
            status["rejected"][name] = f"unreadable_probability_column:{type(exc).__name__}"
            continue
        if values.shape != (len(base_oof_df),) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            status["rejected"][name] = "invalid_probability_values"
            continue
        out[name] = values
        status["reused"].append(name)
    return out, status


def write_stage2_oof_probabilities_atomic(
    oof_df: pd.DataFrame,
    parquet_path: Path,
    *,
    provenance_payload: dict[str, Any],
) -> None:
    """Atomically save OOF probabilities and their per-column provenance in one Parquet artifact."""
    probability_columns = {str(c) for c in oof_df.columns if str(c).startswith("p_")}
    provenance_columns = set(provenance_payload.get("columns", {}))
    if probability_columns != provenance_columns:
        raise ValueError(
            "OOF probability columns and provenance columns differ: "
            f"data={sorted(probability_columns)} provenance={sorted(provenance_columns)}"
        )
    for column in probability_columns:
        producer = provenance_payload["columns"][column]
        if not prediction_column_provenance_matches(producer, producer):
            raise ValueError(f"OOF column {column} lacks required provenance fields")
        values = pd.to_numeric(oof_df[column], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"OOF column {column} contains invalid probabilities")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = parquet_path.with_suffix(".parquet.tmp")
    table = pa.Table.from_pandas(oof_df, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[OOF_PROVENANCE_METADATA_KEY] = json.dumps(
        provenance_payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, temp_path, compression="zstd", compression_level=6)
    os.replace(temp_path, parquet_path)


def _training_feature_table_identity(
    features_dir: Path,
    parquet_path: Path,
    *,
    outer_fold: int,
    stage: str,
    repo_root: Path,
) -> dict[str, Any] | None:
    if not parquet_path.is_file():
        return None
    try:
        display_path = parquet_path.relative_to(repo_root).as_posix()
    except ValueError:
        display_path = parquet_path.name
    identity = file_identity(parquet_path, display_path=display_path)
    manifest_path = features_dir / "feature_store_manifest.json"
    if manifest_path.is_file():
        try:
            store_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            signature_entry = (
                store_manifest.get("folds", {})
                .get(str(outer_fold), {})
                .get("cache_signatures", {})
                .get(stage.lower(), {})
            )
            if isinstance(signature_entry, dict):
                identity["feature_cache_signature"] = signature_entry.get("signature")
        except (OSError, json.JSONDecodeError, AttributeError, TypeError):
            identity["feature_cache_signature"] = None
    else:
        identity["feature_cache_signature"] = None
    return identity


def early_stop_after_warmup(
    curve: Sequence[float],
    *,
    patience: int = 50,
    min_iter: int = 100,
    higher_is_better: bool = True,
) -> int:
    """Select 1-based best iteration with `patience` rounds after a `min_iter` warmup guard.

    Prevents rank-based PR-AUC / AP on D-03 20:1 inner folds from firing early stopping in
    trees 7-29 before log-odds and probabilities move away from the prior.
    """
    n_pts = len(curve)
    if n_pts == 0:
        raise ValueError("Empty validation metric curve passed to early_stop_after_warmup")
    warmup = min(max(int(min_iter), 1), n_pts)
    best_idx = warmup - 1
    best_val = float(curve[best_idx])
    no_imp = 0
    for idx in range(warmup, n_pts):
        val = float(curve[idx])
        improved = (val > best_val) if higher_is_better else (val < best_val)
        if improved:
            best_val = val
            best_idx = idx
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= int(patience):
                break
    return int(best_idx + 1)


def raw_early_stop_iter(
    curve: Sequence[float],
    *,
    patience: int = 50,
    higher_is_better: bool = True,
) -> int:
    """Return unguarded 1-based patience iteration from iter 1 for diagnostic provenance."""
    return early_stop_after_warmup(
        curve, patience=patience, min_iter=1, higher_is_better=higher_is_better
    )


def select_threshold_oof_weighted(
    tile_ids: Sequence[str] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    strata: Sequence[str] | np.ndarray,
    *,
    w_hard_clutter: float,
    w_ordinary_bg: float,
    grid_min: float = 0.05,
    grid_max: float = 0.95,
    grid_steps: int = 181,
) -> tuple[float, float]:
    """Tune binary cutoff `tau*` maximizing Horvitz-Thompson stratum-weighted `scene_macro_fire_f1`.

    Uses exact D-04 tie-breaking:
      1. Candidates within `1e-12` of max `scene_macro_fire_f1`.
      2. Closest to `0.50` (within `1e-12`).
      3. Lowest threshold (favoring active-fire recall).
    """
    tids = np.asarray(tile_ids)
    y = np.asarray(labels, dtype=np.int32) > 0
    p = np.asarray(probs, dtype=np.float64)
    st = np.asarray(strata)
    if not (tids.shape == y.shape == p.shape == st.shape):
        raise ValueError("Mismatched array shapes passed to select_threshold_oof_weighted")
    if tids.size == 0:
        raise ValueError("Empty arrays passed to select_threshold_oof_weighted")
    if not np.isfinite(p).all():
        raise ValueError("Non-finite OOF probabilities passed to select_threshold_oof_weighted")
    if grid_steps < 1 or grid_min > grid_max:
        raise ValueError(f"Invalid threshold grid: [{grid_min}, {grid_max}] steps={grid_steps}")

    # Verify known strata only
    is_fire = st == "fire_pos"
    is_hard = st == "hard_swir_clutter"
    is_ord = st == "ordinary_background"
    if not bool((is_fire | is_hard | is_ord).all()):
        unknown = sorted(set(str(x) for x in np.unique(st)) - {"fire_pos", "hard_swir_clutter", "ordinary_background"})
        raise ValueError(f"Unknown strata in select_threshold_oof_weighted: {unknown}")

    taus = np.array(
        [float(round(float(t), 10)) for t in np.linspace(grid_min, grid_max, grid_steps)],
        dtype=np.float64,
    )
    n_bins = grid_steps + 1

    # Histogram per positive-fire tile by stratum for O(N + grid_steps * n_tiles) exact sweep
    pos_tile_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for tid in sorted(set(str(x) for x in tids)):
        mask_t = tids == tid
        y_t = y[mask_t]
        if not y_t.any():
            continue
        p_t = p[mask_t]
        st_t = st[mask_t]
        bins = np.searchsorted(taus, p_t, side="right")
        pos_h = np.bincount(bins[y_t], minlength=n_bins).astype(np.float64)
        hard_h = np.bincount(bins[(~y_t) & (st_t == "hard_swir_clutter")], minlength=n_bins).astype(np.float64)
        ord_h = np.bincount(bins[(~y_t) & (st_t == "ordinary_background")], minlength=n_bins).astype(np.float64)
        pos_tile_data.append((pos_h, hard_h, ord_h))

    if not pos_tile_data:
        raise ValueError("Cannot tune threshold on a split with zero positive-fire tiles")

    macro_sum = np.zeros(grid_steps, dtype=np.float64)
    wh = float(w_hard_clutter)
    wo = float(w_ordinary_bg)
    for pos_h, hard_h, ord_h in pos_tile_data:
        tot_pos = float(pos_h.sum())
        tp = np.cumsum(pos_h[::-1])[::-1][1:]
        fp_hard = np.cumsum(hard_h[::-1])[::-1][1:]
        fp_ord = np.cumsum(ord_h[::-1])[::-1][1:]
        fp_ht = wh * fp_hard + wo * fp_ord
        fn = tot_pos - tp
        denom = 2.0 * tp + fp_ht + fn
        f1_vec = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1e-12), 1.0)
        macro_sum += f1_vec

    macro_f1 = macro_sum / float(len(pos_tile_data))
    max_score = float(macro_f1.max())
    tied = [float(taus[i]) for i in range(grid_steps) if macro_f1[i] >= max_score - 1e-12]
    min_dist = min(abs(t - 0.50) for t in tied)
    closest = [t for t in tied if abs(t - 0.50) <= min_dist + 1e-12]
    best_tau = min(closest)
    return float(best_tau), float(max_score)


def _make_lgbm_classifier(
    params: dict[str, Any],
    *,
    n_estimators: int,
    random_state: int,
) -> lgb.LGBMClassifier:
    clean = {
        k: v
        for k, v in params.items()
        if k not in {"early_stopping_rounds", "n_estimators", "random_state", "verbose"}
    }
    return lgb.LGBMClassifier(
        **clean,
        n_estimators=int(n_estimators),
        random_state=int(random_state),
        verbose=-1,
    )


def _make_xgb_classifier(
    params: dict[str, Any],
    *,
    n_estimators: int,
    random_state: int,
    early_stopping_rounds: int | None = None,
    eval_metric: Any | None = None,
    device: str = "cpu",
) -> xgb.XGBClassifier:
    clean = {
        k: v
        for k, v in params.items()
        if k not in {"early_stopping_rounds", "n_estimators", "random_state", "eval_metric", "device"}
    }
    kwargs: dict[str, Any] = {
        **clean,
        "n_estimators": int(n_estimators),
        "random_state": int(random_state),
        "eval_metric": eval_metric if eval_metric is not None else params.get("eval_metric", "aucpr"),
        "device": device,
    }
    if early_stopping_rounds is not None:
        kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
    return xgb.XGBClassifier(**kwargs)


def build_ht_sample_weights(
    y_train: np.ndarray,
    strata: np.ndarray,
    *,
    w_hard: float,
    w_ord: float,
    mode: str = "none",
) -> np.ndarray | None:
    """Construct Horvitz-Thompson stratum weights for GBDT training/validation or return None."""
    if mode == "none":
        return None
    y_arr = np.asarray(y_train, dtype=np.int32) > 0
    s_arr = np.asarray(strata).astype(str)
    w_raw = np.where(
        y_arr,
        1.0,
        np.where(s_arr == "hard_swir_clutter", float(w_hard), float(w_ord)),
    ).astype(np.float64)
    if mode == "ht_raw":
        return w_raw
    if mode == "ht_mean1":
        mean_w = float(np.mean(w_raw))
        return w_raw / max(mean_w, 1e-12)
    raise ValueError(f"Unsupported sample weight mode {mode!r}; expected 'none', 'ht_raw', or 'ht_mean1'")


def extract_effective_gbdt_params(model: Any, gbdt_lib: str) -> dict[str, Any]:
    """Extract effective fitted parameters directly from a trained LightGBM or XGBoost booster."""
    if gbdt_lib == "lightgbm":
        all_lines = model.booster_.model_to_string().splitlines()
        param_start = next((i + 1 for i, ln in enumerate(all_lines) if ln.strip() == "parameters:"), 0)
        booster_params: dict[str, str] = {}
        for ln in all_lines[param_start:]:
            s = ln.strip()
            if s.startswith("[") and ":" in s and s.endswith("]"):
                key, val = s[1:-1].split(":", 1)
                booster_params[key.strip()] = val.strip()
        return {
            "sklearn_params": {k: v for k, v in model.get_params().items() if k != "callbacks"},
            "booster_params": booster_params,
        }
    if gbdt_lib == "xgboost":
        cfg_json = json.loads(model.get_booster().save_config())
        return {
            "sklearn_params": dict(model.get_params()),
            "learner_train_param": cfg_json.get("learner", {}).get("gradient_booster", {}).get("tree_train_param", {}),
        }
    raise ValueError(f"Unsupported gbdt_lib {gbdt_lib!r}")


def _fit_single_calibrator(
    method: str,
    p_raw: np.ndarray,
    y_true: np.ndarray,
    sample_weight: np.ndarray | None,
) -> tuple[str, Any]:
    """Fit a 1D probability calibrator strictly on training/inner-OOF rows."""
    p_arr = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_arr = (np.asarray(y_true) > 0).astype(np.int32)
    if np.unique(y_arr).size < 2:
        return ("constant", float(np.average(y_arr, weights=sample_weight) if sample_weight is not None else np.mean(y_arr)))

    if method in {"platt_ht", "platt_unw"}:
        logits = np.log(p_arr / (1.0 - p_arr)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(logits, y_arr, sample_weight=sample_weight)
        return ("platt", lr)
    if method in {"isotonic_ht", "isotonic_unw"}:
        iso = IsotonicRegression(y_min=1e-7, y_max=1.0 - 1e-7, out_of_bounds="clip")
        iso.fit(p_arr, y_arr, sample_weight=sample_weight)
        return ("isotonic", iso)
    raise ValueError(f"Unsupported posthoc_calibration method {method!r}")


def apply_posthoc_calibrator(calibrator_spec: tuple[str, Any] | None, probs: np.ndarray) -> np.ndarray:
    """Apply a fitted Platt or Isotonic calibrator to predicted probability vectors."""
    p_arr = np.asarray(probs, dtype=np.float64)
    if calibrator_spec is None:
        return p_arr
    kind, obj = calibrator_spec
    if kind == "constant":
        out = np.full(p_arr.shape, float(obj), dtype=np.float64)
    elif kind == "platt":
        p_clip = np.clip(p_arr, 1e-7, 1.0 - 1e-7)
        logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
        out = obj.predict_proba(logits)[:, 1].astype(np.float64)
    elif kind == "isotonic":
        out = obj.predict(np.clip(p_arr, 0.0, 1.0)).astype(np.float64)
    else:
        raise ValueError(f"Unknown calibrator kind {kind!r}")
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite probabilities produced by post-hoc calibrator")
    return np.clip(out, 0.0, 1.0)


def compute_gbdt_oof_diagnostics(
    y_true: np.ndarray,
    probs: np.ndarray,
    strata: np.ndarray,
    tile_ids: np.ndarray,
    *,
    w_hard: float,
    w_ord: float,
    tau_star: float | None = None,
) -> dict[str, Any]:
    """Compute exact HT-weighted & stratified inner-OOF ranking, calibration, and reliability metrics."""
    y_arr = (np.asarray(y_true) > 0).astype(np.int32)
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    s_arr = np.asarray(strata).astype(str)
    t_arr = np.asarray(tile_ids).astype(str)
    w_ht = build_ht_sample_weights(y_arr, s_arr, w_hard=w_hard, w_ord=w_ord, mode="ht_raw")
    assert w_ht is not None

    ht_ap = float(average_precision_score(y_arr, p_arr, sample_weight=w_ht))
    ht_ll = float(log_loss(y_arr, p_arr, sample_weight=w_ht, labels=[0, 1]))
    ht_brier = float(brier_score_loss(y_arr, p_arr, sample_weight=w_ht))
    unw_ap = float(average_precision_score(y_arr, p_arr))
    unw_ll = float(log_loss(y_arr, p_arr, labels=[0, 1]))
    unw_brier = float(brier_score_loss(y_arr, p_arr))

    out: dict[str, Any] = {
        "ht_ap": ht_ap,
        "ht_logloss": ht_ll,
        "ht_brier": ht_brier,
        "ht_pos_prevalence": float(np.sum(w_ht * y_arr) / np.sum(w_ht)),
        "ht_mean_pred": float(np.sum(w_ht * p_arr) / np.sum(w_ht)),
        "unw_ap": unw_ap,
        "unw_logloss": unw_ll,
        "unw_brier": unw_brier,
        "unw_pos_prevalence": float(np.mean(y_arr)),
        "unw_mean_pred": float(np.mean(p_arr)),
        "strata": {},
        "reliability_bins": [],
    }

    for st_name in ("fire_pos", "hard_swir_clutter", "ordinary_background"):
        m_st = s_arr == st_name
        n_st = int(m_st.sum())
        if n_st == 0:
            continue
        ps = p_arr[m_st]
        st_rec: dict[str, Any] = {
            "count": n_st,
            "mean_prob": float(np.mean(ps)),
            "median_prob": float(np.median(ps)),
            "q95_prob": float(np.quantile(ps, 0.95)),
            "max_prob": float(np.max(ps)),
            "ge_0_50": int((ps >= 0.50).sum()),
            "ge_0_95": int((ps >= 0.95).sum()),
        }
        if tau_star is not None:
            st_rec["ge_tau_star"] = int((ps >= float(tau_star)).sum())
            st_rec["rate_ge_tau_star"] = float(np.mean(ps >= float(tau_star)))
        out["strata"][st_name] = st_rec

    if tau_star is not None:
        pred_tau = p_arr >= float(tau_star)
        zf_fp_w = 0.0
        zf_tot_w = 0.0
        for tid in np.unique(t_arr):
            mt = t_arr == tid
            if not (y_arr[mt] > 0).any():
                zf_tot_w += float(w_ht[mt].sum())
                zf_fp_w += float(w_ht[mt & pred_tau].sum())
        out["ht_zero_fire_tile_fp_rate"] = float(zf_fp_w / zf_tot_w) if zf_tot_w > 0.0 else None

    edges = (0.0, 0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95, 1.0001)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mb = (p_arr >= lo) & (p_arr < hi)
        if not mb.any():
            continue
        w_sub = w_ht[mb]
        out["reliability_bins"].append(
            {
                "bin_lo": float(lo),
                "bin_hi": float(min(hi, 1.0)),
                "n_sampled": int(mb.sum()),
                "n_pos": int(y_arr[mb].sum()),
                "mean_pred_unw": float(np.mean(p_arr[mb])),
                "emp_pos_rate_unw": float(np.mean(y_arr[mb])),
                "mean_pred_ht": float(np.sum(w_sub * p_arr[mb]) / np.sum(w_sub)),
                "emp_pos_rate_ht": float(np.sum(w_sub * y_arr[mb]) / np.sum(w_sub)),
            }
        )
    return out


def _tune_and_refit_single_fold_model(
    *,
    stage: str,
    gbdt_lib: str,
    outer_fold: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    inner_folds: np.ndarray,
    tile_ids: np.ndarray,
    strata: np.ndarray,
    w_hard: float,
    w_ord: float,
    cfg: dict[str, Any],
    ckpt_path: Path | None,
    seed: int,
    xgb_fit_device: str = "cpu",
    model_params_override: dict[str, Any] | None = None,
    fit_sample_weight_mode: str = "none",
    val_sample_weight_mode: str = "none",
    val_selection_metric: str = "ap",
    posthoc_calibration: str = "none",
    save_checkpoint: bool = True,
) -> dict[str, Any]:
    """Tune `N_trees` and `tau*` strictly inside `outer_train` via `inner_cluster_4fold_oof`, then refit."""
    cv_cfg = cfg["cv_for_trees_and_threshold"]
    strategy = str(cv_cfg.get("strategy", "inner_cluster_4fold_oof"))
    if strategy != "inner_cluster_4fold_oof":
        raise ValueError(
            f"Unsupported cv_for_trees_and_threshold.strategy={strategy!r}; expected 'inner_cluster_4fold_oof'."
        )
    split_scope = str(cv_cfg.get("split", "outer_train"))
    if split_scope != "outer_train":
        raise ValueError(
            f"Unsupported cv_for_trees_and_threshold.split={split_scope!r}; expected 'outer_train'."
        )
    objective_name = str(cv_cfg.get("objective", "scene_macro_fire_f1"))
    if objective_name != "scene_macro_fire_f1":
        raise ValueError(
            f"Unsupported cv_for_trees_and_threshold.objective={objective_name!r}; expected 'scene_macro_fire_f1'."
        )
    if not bool(cv_cfg.get("oof_tree_count_refit", True)):
        raise ValueError(
            "cv_for_trees_and_threshold.oof_tree_count_refit must be True to align OOF tree counts with outer refit."
        )
    oof_weighting = str(cv_cfg.get("oof_stratum_weighting", "horvitz_thompson_outer_train"))
    if oof_weighting != "horvitz_thompson_outer_train":
        raise ValueError(
            f"Unsupported cv_for_trees_and_threshold.oof_stratum_weighting={oof_weighting!r}; "
            "expected 'horvitz_thompson_outer_train'."
        )

    if val_selection_metric not in {"ap", "logloss"}:
        raise ValueError(f"Unsupported val_selection_metric={val_selection_metric!r}; expected 'ap' or 'logloss'")
    if posthoc_calibration not in {"none", "platt_ht", "isotonic_ht", "platt_unw", "isotonic_unw"}:
        raise ValueError(f"Unsupported posthoc_calibration={posthoc_calibration!r}")

    model_params = dict(cfg["models"][gbdt_lib])
    if model_params_override:
        model_params.update(model_params_override)
    max_n_est = int(model_params["n_estimators"])
    patience = int(model_params["early_stopping_rounds"])
    warmup = int(cv_cfg.get("min_early_stopping_warmup_rounds", 100))
    if warmup < 1:
        raise ValueError(f"min_early_stopping_warmup_rounds must be >= 1, got {warmup}")
    grid_min = float(cv_cfg["grid_min"])
    grid_max = float(cv_cfg["grid_max"])
    grid_steps = int(cv_cfg["grid_steps"])
    if grid_steps < 2 or not (0.0 <= grid_min < grid_max <= 1.0):
        raise ValueError(
            f"Invalid threshold grid config: grid_min={grid_min}, grid_max={grid_max}, grid_steps={grid_steps}"
        )

    w_fit_all = build_ht_sample_weights(
        y_train, strata, w_hard=w_hard, w_ord=w_ord, mode=fit_sample_weight_mode
    )
    w_val_all = build_ht_sample_weights(
        y_train, strata, w_hard=w_hard, w_ord=w_ord, mode=val_sample_weight_mode
    )

    inner_details: dict[str, Any] = {}
    warmup_iters: list[int] = []
    raw_iters: list[int] = []

    # Step 1: Early-stopping tree count discovery on 4 inner folds
    for k in range(4):
        tr_mask = inner_folds != k
        va_mask = inner_folds == k
        if not tr_mask.any() or not va_mask.any():
            raise RuntimeError(f"Empty inner fold {k} in outer fold {outer_fold}")
        inner_seed = int(seed) + int(outer_fold) * 100 + int(k)
        sw_tr = w_fit_all[tr_mask] if w_fit_all is not None else None
        sw_va = w_val_all[va_mask] if w_val_all is not None else None

        if gbdt_lib == "lightgbm":
            evals_res: dict[str, Any] = {}
            clf = _make_lgbm_classifier(
                {**model_params, "metric": ["average_precision", "binary_logloss"]},
                n_estimators=max_n_est,
                random_state=inner_seed,
            )
            fit_kw: dict[str, Any] = {
                "eval_X": X_train[va_mask],
                "eval_y": y_train[va_mask],
                "callbacks": [lgb.record_evaluation(evals_res)],
            }
            if sw_tr is not None:
                fit_kw["sample_weight"] = sw_tr
            if sw_va is not None:
                fit_kw["eval_sample_weight"] = [sw_va]
            clf.fit(X_train[tr_mask], y_train[tr_mask], **fit_kw)
            ap_curve = [float(x) for x in evals_res["valid_0"]["average_precision"]]
            ll_curve = [float(x) for x in evals_res["valid_0"]["binary_logloss"]]
        elif gbdt_lib == "xgboost":
            clf = _make_xgb_classifier(
                model_params,
                n_estimators=max_n_est,
                random_state=inner_seed,
                eval_metric=["aucpr", "logloss"],
                early_stopping_rounds=None,
                device=xgb_fit_device,
            )
            xgb_kw: dict[str, Any] = {
                "eval_set": [(X_train[va_mask], y_train[va_mask])],
                "verbose": False,
            }
            if sw_tr is not None:
                xgb_kw["sample_weight"] = sw_tr
            if sw_va is not None:
                xgb_kw["sample_weight_eval_set"] = [sw_va]
            clf.fit(X_train[tr_mask], y_train[tr_mask], **xgb_kw)
            res_dict = clf.evals_result()["validation_0"]
            ap_curve = [float(x) for x in res_dict["aucpr"]]
            ll_curve = [float(x) for x in res_dict["logloss"]]
        else:
            raise ValueError(f"Unsupported gbdt_lib {gbdt_lib!r}")

        target_curve = ap_curve if val_selection_metric == "ap" else ll_curve
        higher_is_better = val_selection_metric == "ap"
        raw_it = raw_early_stop_iter(target_curve, patience=patience, higher_is_better=higher_is_better)
        wup_it = early_stop_after_warmup(
            target_curve, patience=patience, min_iter=warmup, higher_is_better=higher_is_better
        )
        raw_iters.append(raw_it)
        warmup_iters.append(wup_it)
        sample_steps = sorted(
            {s for s in [1, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, raw_it, wup_it, len(ap_curve)] if 1 <= s <= len(ap_curve)}
        )
        inner_details[str(k)] = {
            "inner_fold": k,
            "n_train_rows": int(tr_mask.sum()),
            "n_val_rows": int(va_mask.sum()),
            "n_val_pos": int(y_train[va_mask].sum()),
            "val_selection_metric": val_selection_metric,
            "raw_unguarded_best_iter": raw_it,
            "warmup_best_iter": wup_it,
            "val_ap_at_warmup_best_iter": ap_curve[wup_it - 1],
            "val_logloss_at_warmup_best_iter": ll_curve[wup_it - 1],
            "val_ap_at_raw_iter": ap_curve[raw_it - 1],
            "val_logloss_at_raw_iter": ll_curve[raw_it - 1],
            "sampled_curve": [
                {"iter": int(s), "ap": round(ap_curve[s - 1], 6), "logloss": round(ll_curve[s - 1], 6)}
                for s in sample_steps
            ],
        }
        del clf

    tuned_n_trees = max(1, int(round(float(np.mean(warmup_iters)))))

    # Step 2: Uniform-horizon OOF predictions at `tuned_n_trees` for tau* & M5a calibration
    p_oof_raw = np.empty(len(y_train), dtype=np.float64)
    for k in range(4):
        tr_mask = inner_folds != k
        va_mask = inner_folds == k
        inner_seed = int(seed) + int(outer_fold) * 100 + int(k)
        sw_tr = w_fit_all[tr_mask] if w_fit_all is not None else None
        if gbdt_lib == "lightgbm":
            clf = _make_lgbm_classifier(
                model_params, n_estimators=tuned_n_trees, random_state=inner_seed
            )
            if sw_tr is not None:
                clf.fit(X_train[tr_mask], y_train[tr_mask], sample_weight=sw_tr)
            else:
                clf.fit(X_train[tr_mask], y_train[tr_mask])
            p_oof_raw[va_mask] = clf.predict_proba(X_train[va_mask])[:, 1]
        else:
            clf = _make_xgb_classifier(
                model_params,
                n_estimators=tuned_n_trees,
                random_state=inner_seed,
                early_stopping_rounds=None,
                device=xgb_fit_device,
            )
            if sw_tr is not None:
                clf.fit(X_train[tr_mask], y_train[tr_mask], sample_weight=sw_tr, verbose=False)
            else:
                clf.fit(X_train[tr_mask], y_train[tr_mask], verbose=False)
            if xgb_fit_device != "cpu":
                clf.set_params(device="cpu")
                clf.get_booster().set_param({"device": "cpu"})
            p_oof_raw[va_mask] = clf.get_booster().inplace_predict(X_train[va_mask]).astype(np.float64)
        del clf

    if not np.isfinite(p_oof_raw).all():
        raise RuntimeError(f"Non-finite OOF probabilities for {stage} {gbdt_lib} fold {outer_fold}")

    # Optional strictly out-of-fold inner post-hoc probability calibration (Phase C4)
    calibrator_spec: tuple[str, Any] | None = None
    if posthoc_calibration != "none":
        p_oof = np.empty(len(y_train), dtype=np.float64)
        use_ht_cal = posthoc_calibration.endswith("_ht")
        w_cal_all = (
            build_ht_sample_weights(y_train, strata, w_hard=w_hard, w_ord=w_ord, mode="ht_mean1")
            if use_ht_cal
            else None
        )
        for k in range(4):
            tr_mask = inner_folds != k
            va_mask = inner_folds == k
            sw_cal = w_cal_all[tr_mask] if w_cal_all is not None else None
            c_spec = _fit_single_calibrator(posthoc_calibration, p_oof_raw[tr_mask], y_train[tr_mask], sw_cal)
            p_oof[va_mask] = apply_posthoc_calibrator(c_spec, p_oof_raw[va_mask])
        calibrator_spec = _fit_single_calibrator(posthoc_calibration, p_oof_raw, y_train, w_cal_all)
    else:
        p_oof = p_oof_raw

    # Step 3: Tune tau* via Horvitz-Thompson stratum-weighted scene_macro_fire_f1 (D-07)
    tau_ht, oof_ht_macro_f1 = select_threshold_oof_weighted(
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
    tau_unw_diag, oof_unw_macro_f1 = select_threshold_oof_weighted(
        tile_ids,
        y_train,
        p_oof,
        strata,
        w_hard_clutter=1.0,
        w_ordinary_bg=1.0,
        grid_min=grid_min,
        grid_max=grid_max,
        grid_steps=grid_steps,
    )
    oof_diag = compute_gbdt_oof_diagnostics(
        y_train,
        p_oof,
        strata,
        tile_ids,
        w_hard=w_hard,
        w_ord=w_ord,
        tau_star=tau_ht,
    )

    # Step 4: Final refit on all 4/4 outer_train sampled rows with tuned_n_trees
    refit_seed = int(seed) + int(outer_fold) * 100 + 99
    ckpt_bytes = 0
    ckpt_str = ""
    if gbdt_lib == "lightgbm":
        final_model = _make_lgbm_classifier(
            model_params, n_estimators=tuned_n_trees, random_state=refit_seed
        )
        if w_fit_all is not None:
            final_model.fit(X_train, y_train, sample_weight=w_fit_all)
        else:
            final_model.fit(X_train, y_train)
        if save_checkpoint and ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = ckpt_path.with_name(ckpt_path.stem + "_tmp" + ckpt_path.suffix)
            final_model.booster_.save_model(str(tmp_ckpt))
            os.replace(tmp_ckpt, ckpt_path)
            reloaded = lgb.Booster(model_file=str(ckpt_path))
            probe_n = min(1000, len(X_train))
            p_orig = final_model.predict_proba(X_train[:probe_n])[:, 1]
            p_reld = reloaded.predict(X_train[:probe_n])
            if np.max(np.abs(p_orig - p_reld)) > 1e-6:
                raise RuntimeError(f"LightGBM checkpoint reload mismatch on {ckpt_path.name}")
            del reloaded
            ckpt_bytes = int(ckpt_path.stat().st_size)
            ckpt_str = str(ckpt_path)
    else:
        final_model = _make_xgb_classifier(
            model_params,
            n_estimators=tuned_n_trees,
            random_state=refit_seed,
            early_stopping_rounds=None,
            device=xgb_fit_device,
        )
        if w_fit_all is not None:
            final_model.fit(X_train, y_train, sample_weight=w_fit_all, verbose=False)
        else:
            final_model.fit(X_train, y_train, verbose=False)
        if xgb_fit_device != "cpu":
            final_model.set_params(device="cpu")
            final_model.get_booster().set_param({"device": "cpu"})
        if save_checkpoint and ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = ckpt_path.with_name(ckpt_path.stem + "_tmp" + ckpt_path.suffix)
            final_model.save_model(str(tmp_ckpt))
            os.replace(tmp_ckpt, ckpt_path)
            reloaded_xgb = xgb.XGBClassifier()
            reloaded_xgb.load_model(str(ckpt_path))
            reloaded_xgb.set_params(device="cpu")
            reloaded_xgb.get_booster().set_param({"device": "cpu"})
            probe_n = min(1000, len(X_train))
            p_orig = final_model.get_booster().inplace_predict(X_train[:probe_n])
            p_reld = reloaded_xgb.get_booster().inplace_predict(X_train[:probe_n])
            if np.max(np.abs(p_orig - p_reld)) > 1e-6:
                raise RuntimeError(f"XGBoost checkpoint reload mismatch on {ckpt_path.name}")
            del reloaded_xgb
            ckpt_bytes = int(ckpt_path.stat().st_size)
            ckpt_str = str(ckpt_path)

    effective_params = extract_effective_gbdt_params(final_model, gbdt_lib)

    return {
        "model": final_model,
        "calibrator": calibrator_spec,
        "p_oof": p_oof.astype(np.float32),
        "p_oof_raw": p_oof_raw.astype(np.float32),
        "tau_star": float(tau_ht),
        "oof_ht_scene_macro_f1": float(oof_ht_macro_f1),
        "tau_unweighted_diagnostic": float(tau_unw_diag),
        "oof_unweighted_scene_macro_f1": float(oof_unw_macro_f1),
        "oof_diagnostics": oof_diag,
        "effective_params": effective_params,
        "fit_sample_weight_mode": fit_sample_weight_mode,
        "val_sample_weight_mode": val_sample_weight_mode,
        "val_selection_metric": val_selection_metric,
        "posthoc_calibration": posthoc_calibration,
        "tuned_n_trees": int(tuned_n_trees),
        "inner_warmup_best_iters": warmup_iters,
        "inner_raw_best_iters": raw_iters,
        "inner_details": inner_details,
        "checkpoint_path": ckpt_str,
        "checkpoint_bytes": ckpt_bytes,
    }


def _predict_probs(model: Any, gbdt_lib: str, X: np.ndarray) -> np.ndarray:
    if gbdt_lib == "lightgbm":
        return model.predict_proba(X)[:, 1]
    if gbdt_lib == "xgboost":
        return model.get_booster().inplace_predict(X)
    raise ValueError(f"Unsupported gbdt_lib {gbdt_lib!r}")


def evaluate_models_on_outer_test(
    models_spec: dict[Any, dict[str, Any]],
    *,
    outer_fold: int,
    outer_test_valid_recs: Sequence[dict[str, Any]],
    features_dir: Path,
    m1_cols: Sequence[str],
    m4_cols: Sequence[str],
    core_indices: tuple[int, int, int],
    scale: float,
    r_floor: float,
    nodata_dn: int,
    sat_dn: int,
    eps: float,
    ratio_min: float,
    ratio_max: float,
    local_win: int,
    eval_batch_size: int = 32,
    use_cuda_median: bool = True,
    handoff_dir: Path | None = None,
    streaming_ap: bool = False,
) -> dict[Any, TileMetricsAccumulator]:
    """Stream all valid native 20 m pixels of an outer_test fold through >=1 GBDT models once."""
    stages_needed = {str(spec["stage"]) for spec in models_spec.values()}
    z_map: dict[str, np.ndarray] = {}
    if "M4" in stages_needed:
        active_handoff_dir = handoff_dir if handoff_dir is not None else (features_dir / "m2_handoff")
        ot_pq = active_handoff_dir / f"outer_test_fold{outer_fold}_zdl_f16.parquet"
        ot_idx = active_handoff_dir / f"outer_test_fold{outer_fold}_zdl_index.json"
        if not ot_pq.is_file() or not ot_idx.is_file():
            raise FileNotFoundError(
                f"Missing Phase 2 M2 outer_test handoff for fold {outer_fold}: {ot_pq}"
            )
        z_map = load_handoff_logit_archive(ot_pq, ot_idx)
        expected_pids = {str(r["patch_id"]) for r in outer_test_valid_recs}
        if set(z_map.keys()) != expected_pids:
            raise RuntimeError(
                f"Phase 2 M2 handoff patch_id mismatch on outer fold {outer_fold}"
            )

    accumulators: dict[Any, TileMetricsAccumulator] = {
        key: TileMetricsAccumulator(streaming_ap=streaming_ap) for key in models_spec
    }
    ordered_test = sorted(outer_test_valid_recs, key=lambda r: str(r["patch_id"]))
    for b0 in range(0, len(ordered_test), eval_batch_size):
        batch_recs = ordered_test[b0 : b0 + eval_batch_size]
        rads = []
        anns = []
        for rec in batch_recs:
            raw_img = tifffile.imread(rec["img_abs_path"])
            core_dn = (
                extract_core_bands(raw_img, core_indices)
                if raw_img.shape[-1] != 3
                else raw_img
            )
            rad = process_fusioka_l1c(
                core_dn,
                scale=scale,
                reflectance_floor=r_floor,
                nodata_dn=nodata_dn,
                saturation_dn=sat_dn,
            )
            if rad.has_nan or rad.has_inf:
                raise RuntimeError(f"Non-finite reflectance on outer_test {rec['patch_id']}")
            ann_arr = tifffile.imread(rec["ann_abs_path"])
            validate_label_values(
                ann_arr, {0, 1}, expected_dtype=np.uint8, context=str(rec["patch_id"])
            )
            rads.append(rad)
            anns.append(ann_arr)

        phys_maps_batch = compute_batch_physics_and_texture_maps(
            rads,
            eps=eps,
            ratio_clip_min=ratio_min,
            ratio_clip_max=ratio_max,
            local_contrast_window=local_win,
            use_cuda=use_cuda_median,
            gpu_batch_size=eval_batch_size,
        )

        x_m1_chunks: list[np.ndarray] = []
        x_m4_chunks: list[np.ndarray] = []
        patch_meta: list[tuple[str, str, np.ndarray, np.ndarray, int, Any]] = []

        for rec, rad, ann_arr, pmap in zip(batch_recs, rads, anns, phys_maps_batch):
            v_hw = rad.valid_mask
            n_val = int(np.count_nonzero(v_hw))
            pid = str(rec["patch_id"])
            tid = str(rec["tile_id"])
            if n_val == 0:
                continue
            if "M1" in stages_needed:
                x_m1_chunks.append(build_feature_matrix_at_mask(pmap, v_hw, m1_cols))
            if "M4" in stages_needed:
                dl_map = compute_dl_spatial_from_logits(z_map[pid], v_hw)
                merged_map = {**dl_map, **pmap}
                x_m4_chunks.append(build_feature_matrix_at_mask(merged_map, v_hw, m4_cols))
            gt_hw = ann_arr > 0
            gt_v = gt_hw & v_hw
            if gt_v.any():
                gt_labels, n_gt = ndimage_label(gt_v, structure=STRUCT_8)
                gt_areas = np.bincount(gt_labels.ravel(), minlength=n_gt + 1)
                precomp = (gt_labels, n_gt, gt_areas)
            else:
                precomp = None
            patch_meta.append((pid, tid, gt_hw, v_hw, n_val, precomp))

        if not patch_meta:
            continue

        x_by_stage: dict[str, np.ndarray] = {}
        if "M1" in stages_needed:
            x_by_stage["M1"] = np.vstack(x_m1_chunks)
        if "M4" in stages_needed:
            x_by_stage["M4"] = np.vstack(x_m4_chunks)

        for key, spec in models_spec.items():
            stage = str(spec["stage"])
            lib = str(spec["gbdt_lib"])
            model = spec["model"]
            tau_star = float(spec["tau_star"])
            cal = spec.get("calibrator")
            probs_flat = _predict_probs(model, lib, x_by_stage[stage])
            if not np.isfinite(probs_flat).all():
                raise RuntimeError(f"Non-finite outer_test predictions for {key} fold {outer_fold}")
            if cal is not None:
                probs_flat = apply_posthoc_calibrator(cal, probs_flat)
            acc = accumulators[key]
            off = 0
            for pid, tid, gt_hw, v_hw, n_val, precomp in patch_meta:
                p_slice = probs_flat[off : off + n_val]
                off += n_val
                p_hw = np.zeros(v_hw.shape, dtype=np.float32)
                p_hw[v_hw] = p_slice.astype(np.float32, copy=False)
                pred_hw = np.zeros(v_hw.shape, dtype=bool)
                pred_hw[v_hw] = p_slice.astype(np.float64, copy=False) >= tau_star
                acc.add_patch(
                    tid,
                    gt_hw,
                    pred_hw,
                    v_hw,
                    probs=p_hw,
                    precomputed_gt=precomp,
                )
            del probs_flat

        del x_by_stage, x_m1_chunks, x_m4_chunks, rads, anns, phys_maps_batch

    if z_map:
        z_map.clear()
        del z_map
    gc.collect()
    return accumulators


def _collect_dir_size_mb(root: Path) -> float:
    if not root.exists():
        return 0.0
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 3)


def _write_csv_atomic(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)


def _write_json_atomic(payload: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, out_path)


def _assemble_summary_rows(
    fold_df: pd.DataFrame,
    *,
    stage: str,
    model_names: Sequence[str],
    manifest_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for mname in model_names:
        sub = fold_df.loc[fold_df["model_name"] == mname]
        if sub.empty:
            continue
        tot_tp = int(sub["micro_tp"].sum())
        tot_fp = int(sub["micro_fp"].sum())
        tot_fn = int(sub["micro_fn"].sum())
        pooled_bin = compute_binary_metrics_from_counts(tot_tp, tot_fp, tot_fn)
        zf_rates = sub["zero_fire_tile_fp_rate"].dropna()
        zf_fp_sum = int(sub["zero_fire_tile_fp_pixels"].sum())
        zf_val_sum = int(sub["zero_fire_tile_valid_pixels"].sum())
        summary_row: dict[str, Any] = {
            "model_stage": stage,
            "model_name": mname,
            "split_manifest_id": manifest_id,
            "metric_contract_version": METRIC_CONTRACT_VERSION,
            "n_folds": int(len(sub)),
            "fold_mean_tuned_n_trees": float(sub["tuned_n_trees"].mean()),
            "fold_mean_threshold": float(sub["threshold"].mean()),
            "fold_mean_micro_precision": float(sub["micro_precision"].mean()),
            "fold_std_micro_precision": float(sub["micro_precision"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_mean_micro_recall": float(sub["micro_recall"].mean()),
            "fold_std_micro_recall": float(sub["micro_recall"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_mean_micro_f1": float(sub["micro_f1"].mean()),
            "fold_std_micro_f1": float(sub["micro_f1"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_mean_micro_iou": float(sub["micro_iou"].mean()),
            "fold_std_micro_iou": float(sub["micro_iou"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_mean_scene_macro_f1": float(sub["scene_macro_f1"].dropna().mean()),
            "fold_std_scene_macro_f1": float(sub["scene_macro_f1"].dropna().std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_mean_scene_macro_iou": float(sub["scene_macro_iou"].dropna().mean()),
            "fold_std_scene_macro_iou": float(sub["scene_macro_iou"].dropna().std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_mean_pr_auc": float(sub["pr_auc"].dropna().mean()),
            "fold_std_pr_auc": float(sub["pr_auc"].dropna().std(ddof=1)) if len(sub) > 1 else 0.0,
            "fold_mean_iou_tiny_1_2px": float(sub["iou_tiny_1_2px"].dropna().mean()),
            "fold_mean_iou_small_3_10px": float(sub["iou_small_3_10px"].dropna().mean()),
            "fold_mean_iou_large_gt_10px": float(sub["iou_large_gt_10px"].dropna().mean()),
            "fold_mean_zero_fire_tile_fp_rate": float(zf_rates.mean()) if len(zf_rates) else None,
            "pooled_micro_precision": pooled_bin["precision"],
            "pooled_micro_recall": pooled_bin["recall"],
            "pooled_micro_f1": pooled_bin["f1"],
            "pooled_micro_iou": pooled_bin["iou"],
            "pooled_tp": tot_tp,
            "pooled_fp": tot_fp,
            "pooled_fn": tot_fn,
            "pooled_zero_fire_tile_fp_pixels": zf_fp_sum,
            "pooled_zero_fire_tile_fp_rate": (float(zf_fp_sum / zf_val_sum) if zf_val_sum > 0 else None),
        }
        for b in SIZE_BINS:
            btp = int(sub[f"tp_{b}"].sum())
            bfp = int(sub[f"fp_{b}"].sum())
            bfn = int(sub[f"fn_{b}"].sum())
            summary_row[f"pooled_iou_{b}"] = (
                float(btp / (btp + bfp + bfn)) if (btp + bfp + bfn) > 0 else None
            )
            summary_row[f"pooled_recall_{b}"] = (
                float(btp / (btp + bfn)) if (btp + bfn) > 0 else None
            )
        rows.append(summary_row)
    return rows


def run_phase3_tabular_pipeline(
    *,
    folds: Sequence[int] | None = None,
    stages: Sequence[str] = ("M1", "M4"),
    gbdt_libs: Sequence[str] = ("lightgbm", "xgboost"),
    cfg_m1: dict[str, Any] | None = None,
    cfg_m4: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
    eval_batch_size: int = 16,
    use_cuda_median: bool = True,
    xgb_fit_device: str = "cpu",
    run_tag: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run complete Phase 3 M1/M4 training, inner-OOF tuning, and full-pixel outer-test scoring."""
    if cfg_m1 is None:
        cfg_m1 = load_config("configs/m1_tabular.yaml")
    if cfg_m4 is None:
        cfg_m4 = load_config("configs/m4_hybrid.yaml")

    schema = resolve_feature_schema(cfg_m4=cfg_m4, cfg_m1=cfg_m1)
    m1_cols = list(schema["M1"])
    m4_cols = list(schema["M4"])

    stages_norm = list(dict.fromkeys(str(s).upper() for s in stages))
    if not stages_norm:
        raise ValueError("stages must be non-empty")
    for s in stages_norm:
        if s not in {"M1", "M4"}:
            raise ValueError(f"Unsupported Phase 3 stage {s!r}")
    libs_norm = list(dict.fromkeys(str(l).lower() for l in gbdt_libs))
    if not libs_norm:
        raise ValueError("gbdt_libs must be non-empty")
    for l in libs_norm:
        if l not in {"lightgbm", "xgboost"}:
            raise ValueError(f"Unsupported GBDT library {l!r}")

    cfg_by_stage = {"M1": cfg_m1, "M4": cfg_m4}
    cols_by_stage = {"M1": m1_cols, "M4": m4_cols}
    hash_by_stage = {s: compute_config_hash(cfg_by_stage[s]) for s in ("M1", "M4")}

    hw = inspect_hardware(repo_root=repo_root)
    hardware_profile = hw.hardware_profile
    seed = int(cfg_m4["project"]["seed"])
    paths_cfg = cfg_m4["paths"]
    bands_cfg = cfg_m4["bands"]
    splits_cfg = cfg_m4["splits"]
    feat_cfg = cfg_m4["features"]

    num_folds = int(splits_cfg["num_folds"])
    manifest_id = str(splits_cfg["split_manifest_id"])
    target_folds = list(range(num_folds)) if folds is None else [int(f) for f in folds]
    for f in target_folds:
        if not (0 <= f < num_folds):
            raise ValueError(f"Invalid outer_fold {f}")

    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    features_dir = resolve_repo_path(paths_cfg["features_dir"], repo_root=repo_root)
    preds_dir = resolve_repo_path(paths_cfg["predictions_dir"], repo_root=repo_root)
    ckpt_dir = resolve_repo_path(paths_cfg["checkpoints_dir"], repo_root=repo_root) / "phase3_gbdt"
    logs_dir = resolve_repo_path(paths_cfg["logs_dir"], repo_root=repo_root)
    outputs_dir = resolve_repo_path(paths_cfg["outputs_dir"], repo_root=repo_root)
    db_path = resolve_repo_path(paths_cfg["registry_db"], repo_root=repo_root)

    tables_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = tables_dir / f"split_manifest_{manifest_id}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit_split_manifest(
        manifest,
        locked_pairs=splits_cfg["locked_close_pairs"],
        expected_num_clusters=int(splits_cfg["num_clusters"]),
        expected_num_folds=num_folds,
        min_macro_holdout_km=float(splits_cfg["macro_regional_holdout_km"]),
    )

    patch_df = build_or_load_fusioka_patch_index(cfg_m4, manifest=manifest, repo_root=repo_root)
    patch_df["img_abs_path"] = patch_df["img_rel_path"].map(
        lambda p: str(resolve_repo_path(p, repo_root=repo_root))
    )
    patch_df["ann_abs_path"] = patch_df["ann_rel_path"].map(
        lambda p: str(resolve_repo_path(p, repo_root=repo_root))
    )
    all_records = patch_df.to_dict(orient="records")
    feature_source_identities = compute_feature_source_identities(
        patch_index_path=features_dir / "fusioka_patch_index.csv",
        records=all_records,
        repo_root=repo_root,
        tables_dir=tables_dir,
        split_manifest_path=manifest_path,
    )

    core_indices = (
        int(bands_cfg["fusioka_core_indices"][0]),
        int(bands_cfg["fusioka_core_indices"][1]),
        int(bands_cfg["fusioka_core_indices"][2]),
    )
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])
    eps = float(bands_cfg["eps"])
    ratio_min = float(bands_cfg["ratio_clip_min"])
    ratio_max = float(bands_cfg["ratio_clip_max"])
    local_win = int(feat_cfg["local_contrast_window_px"])
    bg_ratio = int(cfg_m4["sampling"]["background_ratio_per_pos"])
    hard_frac = float(cfg_m4["sampling"]["hard_clutter_fraction"])

    session_tag = run_tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = logs_dir / f"phase3_gbdt_{session_tag}.log"
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        line = f"[{utc_now_iso()}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    feature_table_identity_cache: dict[tuple[int, str], dict[str, Any] | None] = {}
    feature_cache_signature_cache: dict[int, dict[str, dict[str, Any]]] = {}

    def _current_feature_cache_signatures(fold_id: int) -> dict[str, dict[str, Any]]:
        if fold_id not in feature_cache_signature_cache:
            outer_train_records = [
                record
                for record in all_records
                if int(record["outer_fold"]) != int(fold_id)
                and int(record["valid_pixels"]) > 0
            ]
            sampling_plan = plan_d03_patch_samples(
                outer_train_records,
                seed=seed,
                outer_fold=int(fold_id),
                background_ratio_per_pos=bg_ratio,
                hard_clutter_fraction=hard_frac,
            )
            feature_cache_signature_cache[fold_id] = compute_expected_feature_cache_signatures(
                outer_fold=int(fold_id),
                cfg_m1=cfg_m1,
                cfg_m4=cfg_m4,
                schema=schema,
                manifest_id=manifest_id,
                source_data_identity=feature_source_identities["source_data_identity"],
                split_manifest_identity=feature_source_identities["split_manifest_identity"],
                sampling_seed=int(sampling_plan["sampling_seed"]),
                oof_parquet_path=preds_dir / f"m2_oof_dl_spatial_fold{fold_id}.parquet",
                repo_root=repo_root,
            )
        return feature_cache_signature_cache[fold_id]

    def _feature_table_identity_for_fold(fold_id: int, stage: str) -> dict[str, Any] | None:
        key = (int(fold_id), str(stage))
        if key not in feature_table_identity_cache:
            table_path = features_dir / f"{stage.lower()}_train_fold{fold_id}.parquet"
            identity = _training_feature_table_identity(
                features_dir,
                table_path,
                outer_fold=fold_id,
                stage=stage,
                repo_root=repo_root,
            )
            if identity is not None:
                feature_manifest_path = features_dir / "feature_store_manifest.json"
                if feature_manifest_path.is_file():
                    try:
                        feature_manifest = json.loads(
                            feature_manifest_path.read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError) as exc:
                        raise RuntimeError(
                            f"Cannot verify the feature-store manifest {feature_manifest_path}; "
                            "rebuild Phase 3 feature tables before training."
                        ) from exc
                    current_signature = _current_feature_cache_signatures(fold_id)[stage.lower()]
                    saved_fold = feature_manifest.get("folds", {}).get(str(fold_id), {})
                    signatures = saved_fold.get("cache_signatures", {}) if isinstance(saved_fold, dict) else {}
                    saved_signature = signatures.get(stage.lower()) if isinstance(signatures, dict) else None
                    saved_audit = saved_fold.get(stage.lower(), {}) if isinstance(saved_fold, dict) else {}
                    if not feature_cache_signature_matches(saved_signature, current_signature):
                        raise RuntimeError(
                            f"{table_path} has no current {stage} feature-cache signature. "
                            "Run src.features.build_parquet to rebuild or verify the feature table before Phase 3."
                        )
                    if (
                        not isinstance(saved_audit, dict)
                        or saved_audit.get("sha256") != identity["sha256"]
                        or int(saved_audit.get("size_bytes", -1)) != int(identity["size_bytes"])
                    ):
                        raise RuntimeError(
                            f"{table_path} does not match its recorded feature-table identity. "
                            "Run src.features.build_parquet to rebuild or verify the feature table before Phase 3."
                        )
                    identity["feature_cache_signature"] = current_signature["signature"]
                elif stage == "M4" or (features_dir / f"m4_train_fold{fold_id}.parquet").is_file():
                    raise RuntimeError(
                        f"{table_path} is missing a signed feature-store manifest. "
                        "Run src.features.build_parquet to rebuild or verify the feature table before Phase 3."
                    )
                feature_table_identity_cache[key] = identity
            else:
                feature_table_identity_cache[key] = None
        return feature_table_identity_cache[key]

    def _expected_oof_prediction_provenance(fold_id: int) -> dict[str, dict[str, Any]]:
        expected: dict[str, dict[str, Any]] = {}
        for stage in ("M1", "M4"):
            table_identity = _feature_table_identity_for_fold(fold_id, stage)
            if table_identity is None:
                continue
            for lib in ("lightgbm", "xgboost"):
                column = f"p_{stage.lower()}_{lib}"
                expected[column] = {
                    "prediction_column": column,
                    "model_stage": stage,
                    "library": lib,
                    "effective_config_hash": hash_by_stage[stage],
                    "outer_fold": int(fold_id),
                    "split_manifest_id": manifest_id,
                    "seed": seed,
                    "training_feature_table_identity": table_identity,
                }
        return expected

    _log(
        f"Starting Phase 3 GBDT pipeline (run_tag={session_tag}, hw={hardware_profile}, "
        f"stages={stages_norm}, libs={libs_norm}, folds={target_folds}, "
        f"cfg_hashes={hash_by_stage}, cuda_median={use_cuda_median}, resume={resume})"
    )

    m1_fold_rows: list[dict[str, Any]] = []
    m4_fold_rows: list[dict[str, Any]] = []
    tile_metric_rows: list[dict[str, Any]] = []
    provenance_folds: dict[str, Any] = {}
    resumed_folds: set[int] = set()

    m1_rel = "outputs/tables/m1_fold_metrics.csv"
    m4_rel = "outputs/tables/m4_fold_metrics.csv"
    m1_csv = resolve_repo_path(m1_rel, repo_root=repo_root)
    m4_csv = resolve_repo_path(m4_rel, repo_root=repo_root)
    tile_csv = tables_dir / "phase3_tile_metrics.csv"
    prov_json = tables_dir / "phase3_provenance.json"

    preserved_fold_models: dict[int, dict[str, Any]] = {}
    if resume:
        conn = init_registry(db_path)
        try:
            # Any prior Phase 3 row still marked 'running' was killed (e.g., SIGKILL 137); mark failed.
            stale_n = conn.execute(
                """
                UPDATE experiment_runs
                SET status = 'failed'
                WHERE model_stage IN ('M1', 'M4') AND status = 'running';
                """
            ).rowcount
            conn.commit()
            if stale_n:
                _log(f"Marked {stale_n} interrupted Phase 3 'running' SQLite row(s) as 'failed'.")

            sql_completed: dict[tuple[str, str, int], dict[str, Any]] = {}
            sql_completed_by_rid: set[tuple[str, str, str, int]] = set()
            for row in conn.execute(
                """
                SELECT run_id, model_stage, model_name, outer_fold, config_hash, split_manifest_id
                FROM experiment_runs
                WHERE model_stage IN ('M1', 'M4') AND status = 'completed'
                ORDER BY created_at ASC, rowid ASC;
                """
            ).fetchall():
                rec_sql = dict(row)
                sql_completed[(str(row["model_stage"]), str(row["model_name"]), int(row["outer_fold"]))] = rec_sql
                sql_completed_by_rid.add(
                    (
                        str(row["run_id"]),
                        str(row["model_stage"]),
                        str(row["model_name"]),
                        int(row["outer_fold"]),
                    )
                )
        finally:
            conn.close()

        def _resolve_ckpt_from_row(r_dict: dict[str, Any], stg: str, lb: str, fold_id: int) -> Path:
            ext = "txt" if lb == "lightgbm" else "ubj"
            rid_str = str(r_dict["run_id"])
            cfg_h8 = str(r_dict["config_hash"])[:8]
            prefix = f"{stg.lower()}_{lb}_fold{fold_id}_{cfg_h8}_"
            if rid_str.startswith(prefix):
                r_tag_part = rid_str[len(prefix) :]
            else:
                parts = rid_str.split("_", 4)
                r_tag_part = parts[4] if len(parts) >= 5 else rid_str.split("_")[-1]
            cand = ckpt_dir / f"{stg.lower()}_{lb}_fold{fold_id}_{r_tag_part}.{ext}"
            if cand.is_file():
                return cand
            fallback = ckpt_dir / f"{stg.lower()}_{lb}_fold{fold_id}_{rid_str.split('_')[-1]}.{ext}"
            return fallback if fallback.is_file() else cand

        prev_m1_df = pd.read_csv(m1_csv) if m1_csv.is_file() else pd.DataFrame()
        prev_m4_df = pd.read_csv(m4_csv) if m4_csv.is_file() else pd.DataFrame()
        prev_tile_df = pd.read_csv(tile_csv) if tile_csv.is_file() else pd.DataFrame()

        active_stage_libs = {(s, l) for s in stages_norm for l in libs_norm}
        active_stage_mnames = {(s, STAGE_VARIANT_NAMES[(s, l)]) for (s, l) in active_stage_libs}
        active_prov_keys = {f"{s}_{l}" for (s, l) in active_stage_libs}

        def _preserve_existing_for_fold(f_id: int, *, exclude_active: bool) -> None:
            kept_m1_records: list[dict[str, Any]] = []
            if not prev_m1_df.empty:
                m1_f = prev_m1_df[prev_m1_df["outer_fold"] == f_id]
                if exclude_active:
                    m1_f = m1_f[
                        ~m1_f.apply(lambda r: ("M1", str(r["model_name"])) in active_stage_mnames, axis=1)
                    ]
                if not m1_f.empty:
                    kept_m1_records = m1_f.to_dict(orient="records")
                    m1_fold_rows.extend(kept_m1_records)
            kept_m4_records: list[dict[str, Any]] = []
            if not prev_m4_df.empty:
                m4_f = prev_m4_df[prev_m4_df["outer_fold"] == f_id]
                if exclude_active:
                    m4_f = m4_f[
                        ~m4_f.apply(lambda r: ("M4", str(r["model_name"])) in active_stage_mnames, axis=1)
                    ]
                if not m4_f.empty:
                    kept_m4_records = m4_f.to_dict(orient="records")
                    m4_fold_rows.extend(kept_m4_records)
            if not prev_tile_df.empty:
                tm_f = prev_tile_df[prev_tile_df["outer_fold"] == f_id]
                if exclude_active:
                    tm_f = tm_f[
                        ~tm_f.apply(
                            lambda r: (str(r["model_stage"]), str(r["model_name"])) in active_stage_mnames,
                            axis=1,
                        )
                    ]
                if not tm_f.empty:
                    tile_metric_rows.extend(tm_f.to_dict(orient="records"))

            recov_models: dict[str, Any] = {}
            for stg_r, recs_r in (("M1", kept_m1_records), ("M4", kept_m4_records)):
                for rr in recs_r:
                    lb_r = str(rr["gbdt_lib"])
                    cp_r = _resolve_ckpt_from_row(rr, stg_r, lb_r, f_id)
                    recov_models[f"{stg_r}_{lb_r}"] = {
                        "run_id": str(rr["run_id"]),
                        "model_stage": stg_r,
                        "model_name": str(rr["model_name"]),
                        "gbdt_lib": lb_r,
                        "tuned_n_trees": int(rr["tuned_n_trees"]) if pd.notna(rr.get("tuned_n_trees")) else None,
                        "tau_star": float(rr["threshold"]) if pd.notna(rr.get("threshold")) else None,
                        "checkpoint_path": str(cp_r) if cp_r.is_file() else None,
                        "checkpoint_bytes": int(cp_r.stat().st_size) if cp_r.is_file() else None,
                    }

            f_prov_path = tables_dir / f"phase3_fold{f_id}_provenance.json"
            loaded_ok = False
            if f_prov_path.is_file():
                try:
                    loaded_p = json.loads(f_prov_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_p, dict):
                        if not exclude_active:
                            provenance_folds[str(f_id)] = loaded_p
                            loaded_ok = True
                        elif isinstance(loaded_p.get("models"), dict):
                            kept = {
                                k: v
                                for k, v in loaded_p["models"].items()
                                if k not in active_prov_keys
                            }
                            if kept:
                                preserved_fold_models[f_id] = {**recov_models, **kept}
                                loaded_ok = True
                except Exception:
                    loaded_ok = False
            if not loaded_ok and recov_models:
                if not exclude_active:
                    provenance_folds[str(f_id)] = {
                        "outer_fold": f_id,
                        "recovered_from_csv": True,
                        "models": recov_models,
                    }
                else:
                    preserved_fold_models[f_id] = recov_models

        for f_chk in range(num_folds):
            if f_chk not in target_folds:
                _preserve_existing_for_fold(f_chk, exclude_active=False)
                if (not prev_m1_df.empty and (prev_m1_df["outer_fold"] == f_chk).any()) or (
                    not prev_m4_df.empty and (prev_m4_df["outer_fold"] == f_chk).any()
                ):
                    _log(f"Preserved previously completed Fold {f_chk} in merged CSV/provenance outputs.")
                continue

            oof_pq_chk = preds_dir / f"stage2_oof_probs_fold{f_chk}.parquet"
            can_skip = oof_pq_chk.is_file()

            if can_skip:
                saved_prov, prov_error = read_stage2_oof_provenance(oof_pq_chk)
                provenance_problem: str | None = prov_error
                if saved_prov is not None:
                    saved_column_names = {
                        name
                        for name in pq.read_schema(oof_pq_chk).names
                        if str(name).startswith("p_")
                    }
                    saved_prov_columns = set(saved_prov["columns"])
                    expected_columns = _expected_oof_prediction_provenance(f_chk)
                    active_columns = {f"p_{stage.lower()}_{lib}" for stage, lib in active_stage_libs}
                    if (
                        saved_prov.get("schema_version") != OOF_PROVENANCE_SCHEMA_VERSION
                        or saved_prov.get("outer_fold") != f_chk
                        or saved_prov.get("split_manifest_id") != manifest_id
                        or saved_prov.get("seed") != seed
                    ):
                        provenance_problem = "OOF provenance header does not match the current fold/split/seed"
                    elif saved_column_names != saved_prov_columns:
                        provenance_problem = "OOF Parquet columns and provenance entries differ"
                    elif not active_columns.issubset(saved_column_names):
                        provenance_problem = "one or more active OOF probability columns are absent"
                    elif any(
                        name not in expected_columns
                        or not prediction_column_provenance_matches(
                            saved_prov["columns"].get(name), expected_columns.get(name, {})
                        )
                        for name in saved_column_names
                    ):
                        provenance_problem = "one or more saved OOF columns have stale or incomplete provenance"
                    else:
                        row_source_stage = stages_norm[0]
                        row_source_path = features_dir / f"{row_source_stage.lower()}_train_fold{f_chk}.parquet"
                        if not row_source_path.is_file():
                            provenance_problem = f"current training table is missing: {row_source_path}"
                        else:
                            saved_rows = pd.read_parquet(
                                oof_pq_chk, columns=list(OOF_ROW_IDENTITY_COLUMNS)
                            ).reset_index(drop=True)
                            current_rows = pd.read_parquet(
                                row_source_path, columns=list(OOF_ROW_IDENTITY_COLUMNS)
                            ).reset_index(drop=True)
                            if not saved_rows.equals(current_rows):
                                provenance_problem = "OOF rows do not align with the current training feature table"
                if provenance_problem is not None:
                    _log(
                        f"Fold {f_chk} cannot resume saved OOF predictions ({provenance_problem}); "
                        "the fold will be recomputed and unverified columns will be omitted."
                    )
                    can_skip = False

            if can_skip:
                for stage, lib in active_stage_libs:
                    mname = STAGE_VARIANT_NAMES[(stage, lib)]
                    rec_s = sql_completed.get((stage, mname, f_chk))
                    if (
                        rec_s is None
                        or str(rec_s["config_hash"]) != hash_by_stage[stage]
                        or str(rec_s["split_manifest_id"]) != manifest_id
                    ):
                        can_skip = False
                        break

            expected_mnames = {STAGE_VARIANT_NAMES[("M1", l)] for l in libs_norm}
            if can_skip and "M1" in stages_norm:
                if prev_m1_df.empty:
                    can_skip = False
                else:
                    sub_m1 = prev_m1_df[
                        (prev_m1_df["outer_fold"] == f_chk)
                        & (prev_m1_df["model_name"].isin(expected_mnames))
                        & (prev_m1_df["config_hash"] == hash_by_stage["M1"])
                    ]
                    if (
                        len(sub_m1) != len(libs_norm)
                        or set(sub_m1["model_name"].astype(str)) != expected_mnames
                        or not all(
                            (str(r["run_id"]), "M1", str(r["model_name"]), f_chk) in sql_completed_by_rid
                            and _resolve_ckpt_from_row(r, "M1", str(r["gbdt_lib"]), f_chk).is_file()
                            for r in sub_m1.to_dict(orient="records")
                        )
                    ):
                        can_skip = False

            expected_m4names = {STAGE_VARIANT_NAMES[("M4", l)] for l in libs_norm}
            if can_skip and "M4" in stages_norm:
                if prev_m4_df.empty:
                    can_skip = False
                else:
                    sub_m4 = prev_m4_df[
                        (prev_m4_df["outer_fold"] == f_chk)
                        & (prev_m4_df["model_name"].isin(expected_m4names))
                        & (prev_m4_df["config_hash"] == hash_by_stage["M4"])
                    ]
                    if (
                        len(sub_m4) != len(libs_norm)
                        or set(sub_m4["model_name"].astype(str)) != expected_m4names
                        or not all(
                            (str(r["run_id"]), "M4", str(r["model_name"]), f_chk) in sql_completed_by_rid
                            and _resolve_ckpt_from_row(r, "M4", str(r["gbdt_lib"]), f_chk).is_file()
                            for r in sub_m4.to_dict(orient="records")
                        )
                    ):
                        can_skip = False

            if can_skip:
                if prev_tile_df.empty:
                    can_skip = False
                else:
                    sub_tile = prev_tile_df[
                        (prev_tile_df["outer_fold"] == f_chk)
                        & (prev_tile_df["model_stage"].isin(stages_norm))
                        & (prev_tile_df["model_name"].isin({m for _, m in active_stage_mnames}))
                    ]
                    found_pairs = {
                        (str(r["model_stage"]), str(r["model_name"]))
                        for r in sub_tile[["model_stage", "model_name"]].drop_duplicates().to_dict(orient="records")
                    }
                    if not active_stage_mnames.issubset(found_pairs):
                        can_skip = False

            fold_prov_file = tables_dir / f"phase3_fold{f_chk}_provenance.json"
            if can_skip:
                has_complete_prov = False
                if fold_prov_file.is_file():
                    try:
                        loaded_prov = json.loads(fold_prov_file.read_text(encoding="utf-8"))
                        models_map = loaded_prov.get("models") if isinstance(loaded_prov, dict) else None
                        if isinstance(models_map, dict):
                            all_models_ok = True
                            for stg in stages_norm:
                                for lb in libs_norm:
                                    m_entry = models_map.get(f"{stg}_{lb}")
                                    if not isinstance(m_entry, dict):
                                        all_models_ok = False
                                        break
                                    inner_d = m_entry.get("inner_details")
                                    cp_str = m_entry.get("checkpoint_path")
                                    if (
                                        not isinstance(inner_d, dict)
                                        or len(inner_d) == 0
                                        or not cp_str
                                        or not Path(str(cp_str)).is_file()
                                    ):
                                        all_models_ok = False
                                        break
                                if not all_models_ok:
                                    break
                            if all_models_ok:
                                has_complete_prov = True
                    except Exception:
                        has_complete_prov = False
                if not has_complete_prov:
                    _log(
                        f"Fold {f_chk} lacks complete phase3_fold{f_chk}_provenance.json "
                        "(with inner_details and valid checkpoints); scheduling re-run."
                    )
                    can_skip = False

            if can_skip:
                _preserve_existing_for_fold(f_chk, exclude_active=False)
                resumed_folds.add(f_chk)
                _log(f"Resumed completed Fold {f_chk} from verified SQLite + CSVs + fold provenance (skipping re-run).")
            else:
                _preserve_existing_for_fold(f_chk, exclude_active=True)

    for outer_fold in target_folds:
        if outer_fold in resumed_folds:
            continue
        t_fold = time.monotonic()
        outer_train_recs = [
            r
            for r in all_records
            if int(r["outer_fold"]) != outer_fold and int(r["valid_pixels"]) > 0
        ]
        outer_test_all_recs = [r for r in all_records if int(r["outer_fold"]) == outer_fold]
        outer_test_valid_recs = [r for r in outer_test_all_recs if int(r["valid_pixels"]) > 0]
        outer_test_zero_recs = [r for r in outer_test_all_recs if int(r["valid_pixels"]) == 0]

        # Verify zero-valid outer_test patches genuinely have 0 valid pixels & 0 fire pixels
        for zr in outer_test_zero_recs:
            if int(zr["fire_pixels"]) != 0:
                raise RuntimeError(f"Zero-valid patch {zr['patch_id']} reports non-zero fire_pixels")

        d03_plan = plan_d03_patch_samples(
            outer_train_recs,
            seed=seed,
            outer_fold=outer_fold,
            background_ratio_per_pos=bg_ratio,
            hard_clutter_fraction=hard_frac,
        )
        n_hard_avail = int(d03_plan["n_hard_available"])
        n_ord_avail = int(d03_plan["n_ordinary_available"])
        n_hard_samp = int(d03_plan["n_hard_clutter"])
        n_ord_samp = int(d03_plan["n_ordinary_bg"])
        w_hard = float(n_hard_avail / n_hard_samp) if n_hard_samp > 0 else 1.0
        w_ord = float(n_ord_avail / n_ord_samp) if n_ord_samp > 0 else 1.0

        # Register running rows in SQLite for every active (stage, lib) on this fold
        fold_run_ids: dict[tuple[str, str], str] = {}
        conn = init_registry(db_path)
        try:
            for stage in stages_norm:
                art_rel = m1_rel if stage == "M1" else m4_rel
                for lib in libs_norm:
                    mname = STAGE_VARIANT_NAMES[(stage, lib)]
                    rid = f"{stage.lower()}_{lib}_fold{outer_fold}_{hash_by_stage[stage][:8]}_{session_tag}"
                    fold_run_ids[(stage, lib)] = rid
                    upsert_experiment_run(
                        conn,
                        {
                            "run_id": rid,
                            "model_stage": stage,
                            "model_name": mname,
                            "outer_fold": outer_fold,
                            "status": "running",
                            "config_hash": hash_by_stage[stage],
                            "seed": seed,
                            "hardware_profile": hardware_profile,
                            "split_manifest_id": manifest_id,
                            "metric_contract_version": METRIC_CONTRACT_VERSION,
                            "artifact_path": art_rel,
                        },
                    )
        finally:
            conn.close()

        try:
            # 1. Load & validate fold-isolated training Parquet tables
            train_df_by_stage: dict[str, pd.DataFrame] = {}
            feature_table_identities: dict[str, dict[str, Any] | None] = {}
            for stage in stages_norm:
                pq_path = features_dir / f"{stage.lower()}_train_fold{outer_fold}.parquet"
                if not pq_path.is_file():
                    raise FileNotFoundError(
                        f"Missing {stage} fold {outer_fold} Parquet: {pq_path}. Run src.features.build_parquet first."
                    )
                validate_feature_parquet(
                    pq_path,
                    expected_features=cols_by_stage[stage],
                    outer_fold=outer_fold,
                    manifest=manifest,
                    require_source_model_id=(stage == "M4"),
                )
                train_df_by_stage[stage] = pd.read_parquet(pq_path)
                feature_table_identities[stage] = _feature_table_identity_for_fold(outer_fold, stage)

            # M1 and M4 use the same sampled rows and order; refuse a mixed/partial feature store.
            reference_rows: pd.DataFrame | None = None
            for stage in stages_norm:
                rows = train_df_by_stage[stage][list(OOF_ROW_IDENTITY_COLUMNS)].reset_index(drop=True)
                if reference_rows is None:
                    reference_rows = rows
                elif not rows.equals(reference_rows):
                    raise RuntimeError(
                        f"M1/M4 training row identities differ on fold {outer_fold}; "
                        "rebuild the Phase 3 feature tables before training."
                    )

            # 2. Train & inner-OOF-tune each (stage, lib) strictly inside outer_train
            trained_models: dict[tuple[str, str], dict[str, Any]] = {}
            oof_probs_cols: dict[str, np.ndarray] = {}
            base_oof_df: pd.DataFrame | None = None

            for stage in stages_norm:
                df_tr = train_df_by_stage[stage]
                if base_oof_df is None:
                    base_oof_df = df_tr[list(OOF_ROW_IDENTITY_COLUMNS)].copy()
                X_tr = df_tr[cols_by_stage[stage]].to_numpy(dtype=np.float32)
                y_tr = df_tr["label"].to_numpy(dtype=np.int32)
                inf_tr = df_tr["inner_fold"].to_numpy(dtype=np.int32)
                tids_tr = df_tr["tile_id"].to_numpy()
                strata_tr = df_tr["stratum"].to_numpy()

                for lib in libs_norm:
                    ext = "txt" if lib == "lightgbm" else "ubj"
                    ckpt_p = ckpt_dir / f"{stage.lower()}_{lib}_fold{outer_fold}_{session_tag}.{ext}"
                    res_tr = _tune_and_refit_single_fold_model(
                        stage=stage,
                        gbdt_lib=lib,
                        outer_fold=outer_fold,
                        X_train=X_tr,
                        y_train=y_tr,
                        inner_folds=inf_tr,
                        tile_ids=tids_tr,
                        strata=strata_tr,
                        w_hard=w_hard,
                        w_ord=w_ord,
                        cfg=cfg_by_stage[stage],
                        ckpt_path=ckpt_p,
                        seed=seed,
                        xgb_fit_device=xgb_fit_device,
                    )
                    trained_models[(stage, lib)] = res_tr
                    oof_probs_cols[f"p_{stage.lower()}_{lib}"] = res_tr["p_oof"]
                    _log(
                        f"Fold {outer_fold} {stage} {lib}: tuned_n_trees={res_tr['tuned_n_trees']} "
                        f"(wup={res_tr['inner_warmup_best_iters']}, raw={res_tr['inner_raw_best_iters']}) | "
                        f"tau*={res_tr['tau_star']:.3f} (HT_macro_f1={res_tr['oof_ht_scene_macro_f1']:.4f}, "
                        f"unw_tau_diag={res_tr['tau_unweighted_diagnostic']:.3f})"
                    )
                del X_tr
            del train_df_by_stage
            gc.collect()

            # Save compact Stage-2 inner-OOF probabilities for Phase 5 M5a calibration
            assert base_oof_df is not None
            oof_prob_pq = preds_dir / f"stage2_oof_probs_fold{outer_fold}.parquet"
            for stage in ("M1", "M4"):
                feature_table_identities.setdefault(
                    stage, _feature_table_identity_for_fold(outer_fold, stage)
                )
            expected_prediction_provenance: dict[str, dict[str, Any]] = {}
            for stage in ("M1", "M4"):
                table_identity = feature_table_identities.get(stage)
                if table_identity is None:
                    continue
                for lib in ("lightgbm", "xgboost"):
                    column = f"p_{stage.lower()}_{lib}"
                    expected_prediction_provenance[column] = {
                        "prediction_column": column,
                        "model_stage": stage,
                        "library": lib,
                        "effective_config_hash": hash_by_stage[stage],
                        "outer_fold": int(outer_fold),
                        "split_manifest_id": manifest_id,
                        "seed": seed,
                        "training_feature_table_identity": table_identity,
                    }

            previous_oof_df: pd.DataFrame | None = None
            previous_oof_provenance: dict[str, Any] | None = None
            previous_provenance_error: str | None = None
            if resume and oof_prob_pq.is_file():
                previous_oof_provenance, previous_provenance_error = read_stage2_oof_provenance(
                    oof_prob_pq
                )
                try:
                    previous_oof_df = pd.read_parquet(oof_prob_pq)
                except Exception as exc:
                    _log(
                        f"Could not read prior OOF Parquet {oof_prob_pq}; its predictions are omitted "
                        f"and recomputed active columns will be saved ({type(exc).__name__}: {exc})."
                    )

            if previous_oof_provenance is not None and (
                previous_oof_provenance.get("schema_version") != OOF_PROVENANCE_SCHEMA_VERSION
                or previous_oof_provenance.get("outer_fold") != outer_fold
                or previous_oof_provenance.get("split_manifest_id") != manifest_id
                or previous_oof_provenance.get("seed") != seed
            ):
                previous_provenance_error = "prior OOF provenance header does not match current fold/split/seed"
                previous_oof_provenance = None
            if previous_provenance_error is not None and previous_oof_df is not None:
                _log(
                    f"Prior OOF columns in {oof_prob_pq} are unverified ({previous_provenance_error}); "
                    "they will not be reused."
                )

            base_oof_df, reuse_status = reuse_compatible_oof_prediction_columns(
                base_oof_df,
                previous_oof_df,
                previous_oof_provenance,
                expected_prediction_provenance,
                recomputed_columns=set(oof_probs_cols),
            )
            if reuse_status["reused"] or reuse_status["rejected"]:
                _log(
                    f"Fold {outer_fold} Phase 3 OOF column reuse: reused={reuse_status['reused']}; "
                    f"rejected={reuse_status['rejected']}; recomputed={sorted(oof_probs_cols)}."
                )
            for cname, arr in oof_probs_cols.items():
                base_oof_df[cname] = arr

            column_provenance: dict[str, dict[str, Any]] = {}
            reused_names = set(reuse_status["reused"])
            prior_columns_provenance = (
                previous_oof_provenance.get("columns", {})
                if isinstance(previous_oof_provenance, dict)
                else {}
            )
            for column in (c for c in base_oof_df.columns if str(c).startswith("p_")):
                name = str(column)
                if name in oof_probs_cols:
                    expected = expected_prediction_provenance.get(name)
                    if expected is None:
                        raise RuntimeError(
                            f"Cannot record provenance for {name}: training feature table identity is unavailable"
                        )
                    stage = str(expected["model_stage"])
                    lib = str(expected["library"])
                    column_provenance[name] = {
                        **expected,
                        "run_id": fold_run_ids[(stage, lib)],
                        "generated_at": utc_now_iso(),
                    }
                elif name in reused_names:
                    column_provenance[name] = dict(prior_columns_provenance[name])

            oof_prediction_provenance = {
                "schema_version": OOF_PROVENANCE_SCHEMA_VERSION,
                "outer_fold": int(outer_fold),
                "split_manifest_id": manifest_id,
                "seed": seed,
                "columns": column_provenance,
                "written_at": utc_now_iso(),
            }
            write_stage2_oof_probabilities_atomic(
                base_oof_df,
                oof_prob_pq,
                provenance_payload=oof_prediction_provenance,
            )
            oof_prediction_provenance["artifact_identity"] = file_identity(
                oof_prob_pq,
                display_path=oof_prob_pq.relative_to(repo_root).as_posix()
                if oof_prob_pq.is_relative_to(repo_root)
                else oof_prob_pq.name,
            )
            del base_oof_df, oof_probs_cols
            gc.collect()

            # 3-4. Evaluate trained (M1, M4) models across ALL valid native 20 m pixels of untouched outer_test
            models_spec = {
                (stage, lib): {
                    "stage": stage,
                    "gbdt_lib": lib,
                    "model": tr_info["model"],
                    "tau_star": tr_info["tau_star"],
                    "calibrator": tr_info.get("calibrator"),
                }
                for (stage, lib), tr_info in trained_models.items()
            }
            accumulators = evaluate_models_on_outer_test(
                models_spec,
                outer_fold=outer_fold,
                outer_test_valid_recs=outer_test_valid_recs,
                features_dir=features_dir,
                m1_cols=m1_cols,
                m4_cols=m4_cols,
                core_indices=core_indices,
                scale=scale,
                r_floor=r_floor,
                nodata_dn=nodata_dn,
                sat_dn=sat_dn,
                eps=eps,
                ratio_min=ratio_min,
                ratio_max=ratio_max,
                local_win=local_win,
                eval_batch_size=eval_batch_size,
                use_cuda_median=use_cuda_median,
            )

            # 5. Evaluate outer_test metrics sequentially to bound peak RAM
            fold_prov_models: dict[str, Any] = {}
            completed_records: list[dict[str, Any]] = []
            created_at = utc_now_iso()

            for key in list(trained_models.keys()):
                stage, lib = key
                tr_info = trained_models[key]
                acc = accumulators.pop(key)
                m = acc.evaluate_tiles()

                # Capture per-tile summary rows for fold variability & tiny-fire analysis
                for tid, ts in sorted(acc.tiles.items()):
                    tm = compute_binary_metrics_from_counts(ts.tp, ts.fp, ts.fn)
                    trow = {
                        "run_id": fold_run_ids[key],
                        "model_stage": stage,
                        "model_name": STAGE_VARIANT_NAMES[key],
                        "gbdt_lib": lib,
                        "outer_fold": outer_fold,
                        "tile_id": tid,
                        "cluster_id": manifest["tile_to_cluster"][tid],
                        "is_zero_fire_tile": ts.gt_fire_pixels == 0,
                        "valid_pixels": ts.valid_pixels,
                        "gt_fire_pixels": ts.gt_fire_pixels,
                        "tp": ts.tp,
                        "fp": ts.fp,
                        "fn": ts.fn,
                        "precision": tm["precision"],
                        "recall": tm["recall"],
                        "f1": tm["f1"] if ts.gt_fire_pixels > 0 else None,
                        "iou": tm["iou"] if ts.gt_fire_pixels > 0 else None,
                        "fp_rate": float(ts.fp / ts.valid_pixels) if ts.valid_pixels > 0 else None,
                    }
                    for b in SIZE_BINS:
                        bt = ts.bin_counts[b]
                        denom_i = bt["tp"] + bt["fp"] + bt["fn"]
                        denom_r = bt["tp"] + bt["fn"]
                        trow[f"iou_{b}"] = float(bt["tp"] / denom_i) if denom_i > 0 else None
                        trow[f"recall_{b}"] = float(bt["tp"] / denom_r) if denom_r > 0 else None
                        trow[f"tp_{b}"] = bt["tp"]
                        trow[f"fp_{b}"] = bt["fp"]
                        trow[f"fn_{b}"] = bt["fn"]
                    tile_metric_rows.append(trow)

                del acc
                gc.collect()

                mname = STAGE_VARIANT_NAMES[key]
                rid = fold_run_ids[key]
                art_rel = m1_rel if stage == "M1" else m4_rel

                row_out = {
                    "run_id": rid,
                    "model_stage": stage,
                    "model_name": mname,
                    "gbdt_lib": lib,
                    "outer_fold": outer_fold,
                    "config_hash": hash_by_stage[stage],
                    "seed": seed,
                    "hardware_profile": hardware_profile,
                    "split_manifest_id": manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "tuned_n_trees": tr_info["tuned_n_trees"],
                    "threshold": tr_info["tau_star"],
                    "threshold_selection_method": "inner_cluster_4fold_oof_ht_scene_macro_f1",
                    "tuning_split": "outer_train",
                    "oof_ht_scene_macro_f1": tr_info["oof_ht_scene_macro_f1"],
                    "tau_unweighted_diagnostic": tr_info["tau_unweighted_diagnostic"],
                    "oof_unweighted_scene_macro_f1": tr_info["oof_unweighted_scene_macro_f1"],
                    **{k: v for k, v in m.items() if k != "metric_contract_version"},
                }
                if stage == "M1":
                    m1_fold_rows.append(row_out)
                else:
                    m4_fold_rows.append(row_out)

                completed_records.append(
                    {
                        "run_id": rid,
                        "model_stage": stage,
                        "model_name": mname,
                        "outer_fold": outer_fold,
                        "status": "completed",
                        "config_hash": hash_by_stage[stage],
                        "seed": seed,
                        "hardware_profile": hardware_profile,
                        "split_manifest_id": manifest_id,
                        "metric_contract_version": METRIC_CONTRACT_VERSION,
                        "threshold": tr_info["tau_star"],
                        "threshold_selection_method": "inner_cluster_4fold_oof_ht_scene_macro_f1",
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
                        "artifact_path": art_rel,
                        "created_at": created_at,
                    }
                )

                fold_prov_models[f"{stage}_{lib}"] = {
                    "run_id": rid,
                    "model_stage": stage,
                    "model_name": mname,
                    "gbdt_lib": lib,
                    "tuned_n_trees": tr_info["tuned_n_trees"],
                    "inner_warmup_best_iters": tr_info["inner_warmup_best_iters"],
                    "inner_raw_best_iters": tr_info["inner_raw_best_iters"],
                    "inner_details": tr_info["inner_details"],
                    "tau_star": tr_info["tau_star"],
                    "oof_ht_scene_macro_f1": tr_info["oof_ht_scene_macro_f1"],
                    "tau_unweighted_diagnostic": tr_info["tau_unweighted_diagnostic"],
                    "oof_unweighted_scene_macro_f1": tr_info["oof_unweighted_scene_macro_f1"],
                    "checkpoint_path": tr_info["checkpoint_path"],
                    "checkpoint_bytes": tr_info["checkpoint_bytes"],
                }

                def _fmt_opt(val: float | None) -> str:
                    return f"{float(val):.4f}" if val is not None else "None"

                _log(
                    f"Fold {outer_fold} {stage} {lib} outer_test: "
                    f"micro_f1={_fmt_opt(m['micro_f1'])} (P={_fmt_opt(m['micro_precision'])}, R={_fmt_opt(m['micro_recall'])}), "
                    f"scene_macro_f1={_fmt_opt(m['scene_macro_f1'])}, pr_auc={_fmt_opt(m['pr_auc'])}, "
                    f"tiny_iou={_fmt_opt(m['iou_tiny_1_2px'])}, small_iou={_fmt_opt(m['iou_small_3_10px'])}, "
                    f"large_iou={_fmt_opt(m['iou_large_gt_10px'])}, zf_fpr={_fmt_opt(m['zero_fire_tile_fp_rate'])}"
                )

            del trained_models
            gc.collect()

            # Write incremental CSVs BEFORE flipping SQLite rows to completed
            if m1_fold_rows:
                _write_csv_atomic(pd.DataFrame(m1_fold_rows), m1_csv)
            if m4_fold_rows:
                _write_csv_atomic(pd.DataFrame(m4_fold_rows), m4_csv)
            if tile_metric_rows:
                _write_csv_atomic(pd.DataFrame(tile_metric_rows), tile_csv)

            conn = init_registry(db_path)
            try:
                for rec_sql in completed_records:
                    upsert_experiment_run(conn, rec_sql)
            finally:
                conn.close()

            merged_fold_models = {
                **preserved_fold_models.get(outer_fold, {}),
                **fold_prov_models,
            }
            provenance_folds[str(outer_fold)] = {
                "outer_fold": outer_fold,
                "elapsed_sec": round(time.monotonic() - t_fold, 2),
                "outer_train_ht_weights": {
                    "w_pos": 1.0,
                    "w_hard_clutter": w_hard,
                    "w_ordinary_bg": w_ord,
                    "n_hard_avail": n_hard_avail,
                    "n_ordinary_avail": n_ord_avail,
                    "n_hard_sampled": n_hard_samp,
                    "n_ordinary_sampled": n_ord_samp,
                },
                "m2_feature_distinction": (
                    "M4 training rows use single held-out M2 inner-fold OOF features from "
                    "outputs/predictions/m2_oof_dl_spatial_fold*.parquet; outer_test inference "
                    "uses the 4-model M2 ensemble logits from data/features/m2_handoff/outer_test_fold*_zdl_f16.parquet."
                ),
                "stage2_oof_probs_parquet": str(oof_prob_pq),
                "stage2_oof_prediction_provenance": oof_prediction_provenance,
                "models": merged_fold_models,
            }
            _write_json_atomic(
                provenance_folds[str(outer_fold)],
                tables_dir / f"phase3_fold{outer_fold}_provenance.json",
            )
            _log(f"Fold {outer_fold} finished in {time.monotonic() - t_fold:.1f}s.")

        except BaseException:
            conn = init_registry(db_path)
            try:
                for (stage, lib), rid in fold_run_ids.items():
                    art_rel = m1_rel if stage == "M1" else m4_rel
                    upsert_experiment_run(
                        conn,
                        {
                            "run_id": rid,
                            "model_stage": stage,
                            "model_name": STAGE_VARIANT_NAMES[(stage, lib)],
                            "outer_fold": outer_fold,
                            "status": "failed",
                            "config_hash": hash_by_stage[stage],
                            "seed": seed,
                            "hardware_profile": hardware_profile,
                            "split_manifest_id": manifest_id,
                            "metric_contract_version": METRIC_CONTRACT_VERSION,
                            "artifact_path": art_rel,
                        },
                    )
            finally:
                conn.close()
            raise

    # 6. Write summary CSVs, provenance JSON, and verify budget + SQLite audit
    m1_summary_csv = tables_dir / "m1_summary.csv"
    m4_summary_csv = tables_dir / "m4_summary.csv"
    m1_summary_rows: list[dict[str, Any]] = []
    m4_summary_rows: list[dict[str, Any]] = []

    if tile_metric_rows:
        tile_metric_rows.sort(
            key=lambda r: (
                int(r["outer_fold"]),
                str(r["model_stage"]),
                str(r["model_name"]),
                str(r["tile_id"]),
            )
        )
        _write_csv_atomic(pd.DataFrame(tile_metric_rows), tile_csv)

    if m1_fold_rows:
        m1_fold_rows.sort(key=lambda r: (int(r["outer_fold"]), str(r["model_name"])))
        m1_df = pd.DataFrame(m1_fold_rows)
        _write_csv_atomic(m1_df, m1_csv)
        m1_present = set(m1_df["model_name"].astype(str))
        m1_ordered = [
            STAGE_VARIANT_NAMES[("M1", lb)]
            for lb in ("lightgbm", "xgboost")
            if STAGE_VARIANT_NAMES[("M1", lb)] in m1_present
        ]
        m1_summary_rows = _assemble_summary_rows(
            m1_df,
            stage="M1",
            model_names=m1_ordered,
            manifest_id=manifest_id,
        )
        _write_csv_atomic(pd.DataFrame(m1_summary_rows), m1_summary_csv)

    if m4_fold_rows:
        m4_fold_rows.sort(key=lambda r: (int(r["outer_fold"]), str(r["model_name"])))
        m4_df = pd.DataFrame(m4_fold_rows)
        _write_csv_atomic(m4_df, m4_csv)
        m4_present = set(m4_df["model_name"].astype(str))
        m4_ordered = [
            STAGE_VARIANT_NAMES[("M4", lb)]
            for lb in ("lightgbm", "xgboost")
            if STAGE_VARIANT_NAMES[("M4", lb)] in m4_present
        ]
        m4_summary_rows = _assemble_summary_rows(
            m4_df,
            stage="M4",
            model_names=m4_ordered,
            manifest_id=manifest_id,
        )
        _write_csv_atomic(pd.DataFrame(m4_summary_rows), m4_summary_csv)

    outputs_mb = _collect_dir_size_mb(outputs_dir)
    logs_mb = _collect_dir_size_mb(logs_dir)
    features_mb = _collect_dir_size_mb(features_dir)

    max_out_mb = float(cfg_m4["runtime"].get("max_active_outputs_mb", 200.0))
    if outputs_mb >= max_out_mb:
        raise RuntimeError(
            f"Retained outputs/ size {outputs_mb:.2f} MB exceeds {max_out_mb:.1f} MB cap!"
        )
    if logs_mb >= 5.0:
        raise RuntimeError(f"outputs/logs size {logs_mb:.2f} MB exceeds 5.0 MB cap!")
    if features_mb >= 2048.0:
        raise RuntimeError(f"data/features size {features_mb:.2f} MB exceeds 2048.0 MB cap!")

    prov_payload = {
        "phase": "phase3",
        "run_tag": session_tag,
        "seed": seed,
        "hardware_profile": hardware_profile,
        "split_manifest_id": manifest_id,
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "config_hashes": hash_by_stage,
        "feature_schema": {
            "M1": m1_cols,
            "M4": m4_cols,
        },
        "d07_protocol": {
            "min_early_stopping_warmup_rounds": int(
                cfg_m4["cv_for_trees_and_threshold"]["min_early_stopping_warmup_rounds"]
            ),
            "oof_tree_count_refit": bool(
                cfg_m4["cv_for_trees_and_threshold"]["oof_tree_count_refit"]
            ),
            "oof_stratum_weighting": str(
                cfg_m4["cv_for_trees_and_threshold"]["oof_stratum_weighting"]
            ),
        },
        "outputs_total_mb": outputs_mb,
        "logs_total_mb": logs_mb,
        "features_total_mb": features_mb,
        "folds": provenance_folds,
        "completed_at": utc_now_iso(),
    }
    _write_json_atomic(prov_payload, prov_json)

    conn = init_registry(db_path)
    try:
        reg_audit = audit_registry(conn, repo_root=repo_root, require_empty_normalization_stats=False)
    finally:
        conn.close()

    _log(
        f"Phase 3 completed cleanly. outputs={outputs_mb:.2f} MB (<200 MB), "
        f"features={features_mb:.2f} MB (<2048 MB), logs={logs_mb:.3f} MB (<5 MB)."
    )

    return {
        "run_tag": session_tag,
        "m1_fold_metrics_csv": str(m1_csv) if m1_fold_rows else None,
        "m1_summary_csv": str(m1_summary_csv) if m1_fold_rows else None,
        "m4_fold_metrics_csv": str(m4_csv) if m4_fold_rows else None,
        "m4_summary_csv": str(m4_summary_csv) if m4_fold_rows else None,
        "tile_metrics_csv": str(tile_csv),
        "provenance_json": str(prov_json),
        "log_path": str(log_path),
        "outputs_total_mb": outputs_mb,
        "logs_total_mb": logs_mb,
        "features_total_mb": features_mb,
        "registry_audit": reg_audit,
        "m1_summary": m1_summary_rows,
        "m4_summary": m4_summary_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 Stage-2 M1 & M4 LightGBM/XGBoost training and 5-fold CV scoring."
    )
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument("--stages", type=str, nargs="+", default=["M1", "M4"])
    parser.add_argument("--libs", type=str, nargs="+", default=["lightgbm", "xgboost"])
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--cuda-median", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--xgb-fit-device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    res = run_phase3_tabular_pipeline(
        folds=args.folds,
        stages=args.stages,
        gbdt_libs=args.libs,
        eval_batch_size=args.eval_batch_size,
        use_cuda_median=args.cuda_median,
        xgb_fit_device=args.xgb_fit_device,
        run_tag=args.run_tag,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
