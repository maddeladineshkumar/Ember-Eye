"""Phase 6 (M5b): Matched Phase-3 M1 vs. M4 grouped TreeSHAP, Leave-One-Group-Out ΔPR-AUC, and collinearity audit.

Strictly evaluates the **matched Phase 3** M1 (13-feature physics+texture) and M4 (18-feature DL+ML)
five-fold LightGBM and XGBoost checkpoints from ``outputs/checkpoints/phase3_gbdt/``. Never mixes the
separate Phase 5 ``nested_v2`` M4 clean-rebuild models with older M1 models, and explicitly documents
both (a) the M5a ``nested_v2`` model-package distinction and (b) the Stage-1 M2 inner-fold OOF vs.
4-model ensemble feature-generation distinction.

Key invariants enforced at runtime:
1. Held-out only explanation pool: samples come strictly from ``fusioka_cv_test``,
   ``fusioka_seamlines`` (1,278 patches), and ``calfire_233_test`` (233 analyst-reviewed chips with
   ``mask != 255``), with ``N >= 10,000`` deduplicated pixels per ``(model_stage, gbdt_lib)``.
2. Exact ``tree_path_dependent`` TreeSHAP in raw log-odds space with mandatory additivity assertion
   ``max(|expected_value + sum(shap_values) - raw_margin|) <= 1e-4`` (run fails if exceeded).
3. M1 ``dl_spatial`` is explicitly reported as ``N/A`` (not applicable), never as ``0.0``.
4. Leave-One-Group-Out (LOGO) ablations retrain strictly inside ``outer_train`` via the frozen
   D-07 protocol and evaluate on full native-20 m pixels of each fold's untouched ``outer_test``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label as ndimage_label
from scipy.stats import spearmanr
import shap
import tifffile
import torch
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.normalization import build_or_load_fusioka_patch_index  # noqa: E402
from src.data.radiometry import (  # noqa: E402
    CALFIRE_STRETCH_MAX,
    extract_core_bands,
    process_calfire_l2a,
    process_fusioka_l1c,
    validate_label_values,
)
from src.data.registry import (  # noqa: E402
    audit_registry,
    connect_registry,
    init_registry,
    upsert_experiment_run,
    utc_now_iso,
)
from src.data.splits import audit_split_manifest  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    METRIC_CONTRACT_VERSION,
    SIZE_BINS,
    STRUCT_8,
    TileMetricsAccumulator,
    classify_size_bin,
    compute_binary_metrics_from_counts,
)
from src.eval.phase4_external import (  # noqa: E402
    CALFIRE_REVIEW_EXPECTED_CHIPS,
    CALFIRE_TEST_EXPECTED_CHIPS,
    CALFIRE_TEST_FIRES,
    SEAMLINES_EXPECTED_PATCHES,
    _discover_calfire_test_samples,
    _discover_seamlines_samples,
    _load_gbdt_predictor,
    _predict_gbdt,
    compute_exact_pr_auc_from_files,
    verify_phase4_provenance,
)
from src.features.build_parquet import file_identity, sha256_file, validate_feature_parquet  # noqa: E402
from src.features.swir_physics import (  # noqa: E402
    DL_SPATIAL_FEATURES,
    LOCAL_CONTRAST_TEXTURE_FEATURES,
    M1_FEATURE_NAMES,
    M4_FEATURE_NAMES,
    SWIR_PHYSICS_FEATURES,
    build_feature_matrix_at_mask,
    compute_batch_physics_and_texture_maps,
    resolve_feature_schema,
)
from src.models.m2_unet import (  # noqa: E402
    compute_dl_spatial_from_logits,
    load_handoff_logit_archive,
    plan_d03_patch_samples,
)
from src.models.tabular_gbdt import (  # noqa: E402
    OOF_ROW_IDENTITY_COLUMNS,
    _predict_probs,
    _tune_and_refit_single_fold_model,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config, resolve_repo_path  # noqa: E402
from src.utils.preflight import inspect_hardware  # noqa: E402

FEATURE_GROUPS: tuple[str, ...] = ("dl_spatial", "swir_physics", "local_contrast_texture")
GROUP_TO_FEATURES: dict[str, tuple[str, ...]] = {
    "dl_spatial": DL_SPATIAL_FEATURES,
    "swir_physics": SWIR_PHYSICS_FEATURES,
    "local_contrast_texture": LOCAL_CONTRAST_TEXTURE_FEATURES,
}
STAGE_APPLICABLE_GROUPS: dict[str, tuple[str, ...]] = {
    "M1": ("swir_physics", "local_contrast_texture"),
    "M4": ("dl_spatial", "swir_physics", "local_contrast_texture"),
}
MATCHED_MODEL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("M1", "pure_physics_20m_lightgbm", "lightgbm", "M1_lightgbm"),
    ("M1", "pure_physics_20m_xgboost", "xgboost", "M1_xgboost"),
    ("M4", "hybrid_unet_20m_lightgbm", "lightgbm", "M4_lightgbm"),
    ("M4", "hybrid_unet_20m_xgboost", "xgboost", "M4_xgboost"),
)

DEFAULT_ADDITIVITY_ATOL = 1e-4
DEFAULT_MIN_SAMPLES_PER_MODEL = 10_000
M2_FEATURE_DISTINCTION_NOTE = (
    "Matched Phase 3 M4 training Parquets (data/features/m4_train_fold*.parquet) use single "
    "held-out inner-fold M2 OOF dl_spatial predictions from outputs/predictions/m2_oof_dl_spatial_fold*.parquet, "
    "whereas held-out Fusioka outer_test, Fusioka Seamlines, and CalFire 233-chip evaluation & M5b TreeSHAP "
    "features use the 4-model inner-fold M2 ensemble logits from data/features/m2_handoff/*_zdl_f16.parquet."
)
M5A_MODEL_PACKAGE_NOTE = (
    "Phase 5 M5a clean-rebuild conformal triage results (outputs/tables/phase5_m5a_*.csv and "
    "outputs/tables/m5_clean_v2/) use the separate nested_v2 M4 model package trained on fixed 40-epoch "
    "nested Stage-1 M2 without validation early stopping. Phase 6 M5b primary M1 vs. M4 comparison uses "
    "the matched 5-fold Phase 3 M1 and M4 checkpoints (outputs/checkpoints/phase3_gbdt/) because no "
    "matching nested_v2 M1 checkpoint set exists."
)


@dataclass(frozen=True)
class LogoAblationSpec:
    """Definition of one Leave-One-Group-Out (LOGO) retrained feature ablation."""

    stage: str
    base_model_name: str
    gbdt_lib: str
    base_key: str
    dropped_group: str
    retained_groups: tuple[str, ...]
    retained_features: tuple[str, ...]
    ablation_key: str


def build_logo_ablation_specs(schema: dict[str, tuple[str, ...]]) -> list[LogoAblationSpec]:
    """Enumerate exact LOGO ablations (2 groups for M1, 3 groups for M4) preserving schema order."""
    specs: list[LogoAblationSpec] = []
    for stage, base_model_name, gbdt_lib, base_key in MATCHED_MODEL_SPECS:
        app_groups = STAGE_APPLICABLE_GROUPS[stage]
        full_feats = tuple(schema[stage])
        for dropped in app_groups:
            dropped_set = set(GROUP_TO_FEATURES[dropped])
            retained_groups = tuple(g for g in app_groups if g != dropped)
            retained_feats = tuple(f for f in full_feats if f not in dropped_set)
            specs.append(
                LogoAblationSpec(
                    stage=stage,
                    base_model_name=base_model_name,
                    gbdt_lib=gbdt_lib,
                    base_key=base_key,
                    dropped_group=dropped,
                    retained_groups=retained_groups,
                    retained_features=retained_feats,
                    ablation_key=f"{stage}_{gbdt_lib}_drop_{dropped}",
                )
            )
    return specs


def _atomic_write_csv(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)


def _atomic_write_json(payload: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, out_path)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 3)


def _resolve(path_like: str | Path, root: Path) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (root / p)


def _rel_str(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def verify_phase6_provenance(
    root: Path = REPO_ROOT,
    *,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    db_path: Path | None = None,
    require_seamlines: bool = True,
    require_calfire: bool = True,
    expected_seamlines_count: int = SEAMLINES_EXPECTED_PATCHES,
    expected_calfire_fires: tuple[str, ...] = CALFIRE_TEST_FIRES,
    expected_calfire_test_count: int = CALFIRE_TEST_EXPECTED_CHIPS,
    expected_calfire_review_count: int = CALFIRE_REVIEW_EXPECTED_CHIPS,
) -> dict[str, Any]:
    """Verify matched Phase 3 M1/M4 checkpoints, training Parquets, M2 handoffs, and config contracts."""
    root = Path(root)
    cfg_base = load_config(root / "configs" / "base.yaml")
    cfg_m1 = load_config(root / "configs" / "m1_tabular.yaml", root / "configs" / "base.yaml")
    cfg_m2 = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    cfg_m4 = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")
    cfg_m5 = load_config(root / "configs" / "m5_uq_xai.yaml", root / "configs" / "base.yaml")

    t_cfg = cfg_m5["treeshap"]
    if str(t_cfg.get("feature_perturbation")) != "tree_path_dependent":
        raise RuntimeError(f"Unexpected treeshap.feature_perturbation: {t_cfg.get('feature_perturbation')!r}")
    if float(t_cfg.get("additivity_atol", -1.0)) > DEFAULT_ADDITIVITY_ATOL:
        raise RuntimeError(f"treeshap.additivity_atol exceeds 1e-4: {t_cfg.get('additivity_atol')}")
    if list(t_cfg.get("compare_stages", [])) != ["M1", "M4"]:
        raise RuntimeError(f"treeshap.compare_stages mismatch: {t_cfg.get('compare_stages')}")
    if list(t_cfg.get("models_to_audit", [])) != ["lightgbm", "xgboost"]:
        raise RuntimeError(f"treeshap.models_to_audit mismatch: {t_cfg.get('models_to_audit')}")
    if not bool(t_cfg.get("leave_one_group_out_ablation", False)):
        raise RuntimeError("treeshap.leave_one_group_out_ablation must be true")

    base_prov = verify_phase4_provenance(
        root=root,
        require_seamlines=require_seamlines,
        require_calfire=require_calfire,
        db_path=db_path,
        expected_seamlines_count=expected_seamlines_count,
        expected_calfire_fires=expected_calfire_fires,
        expected_calfire_test_count=expected_calfire_test_count,
        expected_calfire_review_count=expected_calfire_review_count,
    )

    schema = resolve_feature_schema(cfg_m4, cfg_m1)
    tables_dir = resolve_repo_path(cfg_base["paths"]["tables_dir"], repo_root=root)
    features_dir = resolve_repo_path(cfg_base["paths"]["features_dir"], repo_root=root)
    split_manifest_id = str(cfg_base["splits"]["split_manifest_id"])
    split_path = tables_dir / f"split_manifest_{split_manifest_id}.json"
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    audit_split_manifest(
        manifest,
        locked_pairs=cfg_base["splits"]["locked_close_pairs"],
        expected_num_clusters=int(cfg_base["splits"]["num_clusters"]),
        expected_num_folds=int(cfg_base["splits"]["num_folds"]),
        min_macro_holdout_km=float(cfg_base["splits"]["macro_regional_holdout_km"]),
    )

    m2p = json.loads((tables_dir / "m2_oof_provenance.json").read_text(encoding="utf-8"))
    p3 = json.loads((tables_dir / "phase3_provenance.json").read_text(encoding="utf-8"))
    m1_df = pd.read_csv(tables_dir / "m1_fold_metrics.csv")
    m4_df = pd.read_csv(tables_dir / "m4_fold_metrics.csv")

    resolved_db = db_path or _resolve(cfg_base["paths"]["registry_db"], root)
    conn = connect_registry(resolved_db)
    try:
        db_runs = {
            str(r["run_id"]): dict(r)
            for r in conn.execute(
                "SELECT * FROM experiment_runs WHERE model_stage IN ('M1', 'M4') AND status = 'completed';"
            ).fetchall()
        }
    finally:
        conn.close()

    # Verify per-fold outer_test M2 handoffs, aligned M1/M4 training Parquets, and matched Phase 3 checkpoints
    folds_meta: dict[int, dict[str, Any]] = {}
    for f in folds:
        f_int = int(f)
        f_str = str(f_int)
        m1_pq = features_dir / f"m1_train_fold{f_int}.parquet"
        m4_pq = features_dir / f"m4_train_fold{f_int}.parquet"
        validate_feature_parquet(
            m1_pq, expected_features=schema["M1"], outer_fold=f_int, manifest=manifest, require_source_model_id=False
        )
        validate_feature_parquet(
            m4_pq, expected_features=schema["M4"], outer_fold=f_int, manifest=manifest, require_source_model_id=True
        )
        m1_ids = pd.read_parquet(m1_pq, columns=list(OOF_ROW_IDENTITY_COLUMNS)).reset_index(drop=True)
        m4_ids = pd.read_parquet(m4_pq, columns=list(OOF_ROW_IDENTITY_COLUMNS)).reset_index(drop=True)
        if not m1_ids.equals(m4_ids):
            raise RuntimeError(f"M1/M4 training Parquet row mismatch on fold {f_int}")

        m2_he = m2p["folds"][f_str]["handoff_export"]
        ot_pq = _resolve(m2_he["outer_test_parquet"], root)
        ot_idx = _resolve(m2_he["outer_test_index"], root)
        if not ot_pq.is_file() or not ot_idx.is_file():
            raise RuntimeError(f"Missing outer_test M2 handoff for fold {f_int}: {ot_pq}")

        p3_f = p3["folds"][f_str]
        matched_models: dict[str, dict[str, Any]] = {}
        for stage, mname, lib, mkey in MATCHED_MODEL_SPECS:
            base_m = dict(base_prov["folds"][f_int]["models"][mkey])
            ckpt_p = Path(base_m["checkpoint_path"])
            if "m5_clean_v2" in ckpt_p.as_posix() or "nested_v2" in str(base_m["run_id"]):
                raise RuntimeError(f"Refusing non-Phase-3 checkpoint for primary M1/M4 comparison: {ckpt_p}")
            src_df = m1_df if stage == "M1" else m4_df
            row_df = src_df[(src_df["outer_fold"] == f_int) & (src_df["model_name"] == mname)]
            if len(row_df) != 1:
                raise RuntimeError(f"Expected 1 CSV row for {mkey} fold {f_int}, got {len(row_df)}")
            row_dict = row_df.iloc[0].to_dict()
            rid = str(base_m["run_id"])
            if rid not in db_runs:
                raise RuntimeError(f"Matched Phase 3 run_id missing from SQLite: {rid}")
            p3_m = p3_f["models"][mkey]
            matched_models[mkey] = {
                **base_m,
                "gbdt_lib": lib,
                "tuned_n_trees": int(p3_m["tuned_n_trees"]),
                "tau_star": float(p3_m["tau_star"]),
                "phase3_metrics": {k: row_dict.get(k) for k in row_dict},
                "db_row": db_runs[rid],
            }

        folds_meta[f_int] = {
            "outer_fold": f_int,
            "normalization": base_prov["folds"][f_int]["normalization"],
            "m1_train_parquet": m1_pq,
            "m4_train_parquet": m4_pq,
            "outer_test_handoff_parquet": ot_pq,
            "outer_test_handoff_index": ot_idx,
            "seamlines_handoff": base_prov["folds"][f_int]["models"]["M2_unet"]["handoff_source"].get("seamlines"),
            "calfire_handoff": base_prov["folds"][f_int]["models"]["M2_unet"]["handoff_source"].get("calfire_test"),
            "ht_weights": p3_f.get("outer_train_ht_weights", {}),
            "models": matched_models,
        }

    # Read optional Phase 5 clean_rebuild distinction metadata (never mixed into primary M5b models)
    p5_prov_path = tables_dir / "phase5_m5a_provenance.json"
    p5_package_info: dict[str, Any] | None = None
    if p5_prov_path.is_file():
        p5_raw = json.loads(p5_prov_path.read_text(encoding="utf-8"))
        p5_package_info = {
            "clean_rebuild_tag": p5_raw.get("clean_rebuild_tag"),
            "cal_prediction_source": p5_raw.get("cal_prediction_source"),
            "eval_prediction_source": p5_raw.get("eval_prediction_source"),
            "cfg_m4_hash": p5_raw.get("cfg_m4_hash"),
            "cfg_m5_hash": p5_raw.get("cfg_m5_hash"),
            "generated_at": p5_raw.get("generated_at"),
            "note": M5A_MODEL_PACKAGE_NOTE,
        }

    return {
        "verified_at": utc_now_iso(),
        "cfg_base": cfg_base,
        "cfg_m1": cfg_m1,
        "cfg_m2": cfg_m2,
        "cfg_m4": cfg_m4,
        "cfg_m5": cfg_m5,
        "config_hashes": {
            "M1": compute_config_hash(cfg_m1),
            "M2": compute_config_hash(cfg_m2),
            "M4": compute_config_hash(cfg_m4),
            "M5": compute_config_hash(cfg_m5),
        },
        "seed": int(cfg_base["project"]["seed"]),
        "split_manifest_id": split_manifest_id,
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "manifest": manifest,
        "schema": schema,
        "folds": folds_meta,
        "seamlines_samples": base_prov["seamlines_samples"],
        "calfire_samples": base_prov["calfire_samples"],
        "calfire_review_samples": [s for s in base_prov["calfire_samples"] if s.hand_mask_path is not None],
        "m5a_clean_rebuild_package": p5_package_info,
        "registry_audit": base_prov["registry_audit"],
    }


def compute_treeshap_log_odds(
    model_obj: Any,
    gbdt_lib: str,
    X_f32: np.ndarray,
    *,
    additivity_atol: float = DEFAULT_ADDITIVITY_ATOL,
) -> dict[str, Any]:
    """Compute exact `tree_path_dependent` TreeSHAP values in raw log-odds and assert additivity."""
    X_arr = np.ascontiguousarray(X_f32, dtype=np.float32)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array for TreeSHAP, got shape {X_arr.shape}")
    if not np.isfinite(X_arr).all():
        raise ValueError("Non-finite features passed to compute_treeshap_log_odds")

    if gbdt_lib == "lightgbm":
        explainer = shap.TreeExplainer(model_obj, feature_perturbation="tree_path_dependent")
        raw_sv = explainer.shap_values(X_arr)
        if isinstance(raw_sv, list):
            sv = np.asarray(raw_sv[-1], dtype=np.float64)
        else:
            sv_arr = np.asarray(raw_sv, dtype=np.float64)
            sv = sv_arr[:, :, -1] if sv_arr.ndim == 3 else sv_arr
        ev = float(np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)[-1])
        raw_margin = np.asarray(model_obj.predict(X_arr, raw_score=True), dtype=np.float64).reshape(-1)
    elif gbdt_lib == "xgboost":
        if hasattr(model_obj, "set_params"):
            model_obj.set_params(device="cpu")
        if hasattr(model_obj, "get_booster"):
            model_obj.get_booster().set_param({"device": "cpu"})
        explainer = shap.TreeExplainer(model_obj, feature_perturbation="tree_path_dependent")
        raw_sv = explainer.shap_values(X_arr)
        sv_arr = np.asarray(raw_sv, dtype=np.float64)
        sv = sv_arr[:, :, -1] if sv_arr.ndim == 3 else sv_arr
        ev = float(np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)[0])
        raw_margin = np.asarray(model_obj.predict(X_arr, output_margin=True), dtype=np.float64).reshape(-1)
    else:
        raise ValueError(f"Unsupported gbdt_lib for TreeSHAP: {gbdt_lib!r}")

    if sv.shape != X_arr.shape:
        raise RuntimeError(f"TreeSHAP shape mismatch: {sv.shape} vs X={X_arr.shape}")
    if not np.isfinite(sv).all() or not np.isfinite(raw_margin).all() or not np.isfinite(ev):
        raise RuntimeError(f"Non-finite TreeSHAP or raw_margin values encountered for {gbdt_lib}")

    residuals = np.abs(ev + sv.sum(axis=1) - raw_margin)
    max_abs_res = float(np.max(residuals))
    mean_abs_res = float(np.mean(residuals))
    p99_abs_res = float(np.quantile(residuals, 0.99))

    if max_abs_res > float(additivity_atol):
        raise AssertionError(
            f"TreeSHAP log-odds additivity violated for {gbdt_lib}: "
            f"max_abs_residual={max_abs_res:.6e} > atol={additivity_atol:.6e}"
        )

    return {
        "shap_values": sv,
        "expected_value": ev,
        "raw_margin": raw_margin,
        "residuals": residuals,
        "max_abs_residual": max_abs_res,
        "mean_abs_residual": mean_abs_res,
        "p99_abs_residual": p99_abs_res,
    }


class _VectorReservoir:
    """Streaming uniform-without-replacement reservoir using randomized priority keys."""

    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(int(seed))
        self.population_count = 0
        self._keys = np.empty(0, dtype=np.float64)
        self._rows: list[dict[str, Any]] = []

    def add_batch(self, candidates: Sequence[dict[str, Any]], *, extra_population: int = 0) -> None:
        """Observe `len(candidates) + extra_population` items and keep up to `capacity` uniformly."""
        m = len(candidates)
        total_new = m + int(extra_population)
        self.population_count += total_new
        if self.capacity <= 0 or m == 0:
            if extra_population > 0:
                _ = self.rng.random()
            return

        new_keys = self.rng.random(m)
        if len(self._rows) == 0 and m <= self.capacity:
            self._keys = new_keys
            self._rows = list(candidates)
            return

        comb_keys = np.concatenate([self._keys, new_keys])
        comb_rows = self._rows + list(candidates)
        if len(comb_rows) <= self.capacity:
            self._keys = comb_keys
            self._rows = comb_rows
            return

        keep_idx = np.argpartition(comb_keys, self.capacity - 1)[: self.capacity]
        keep_idx_sorted = keep_idx[np.argsort(comb_keys[keep_idx])]
        self._keys = comb_keys[keep_idx_sorted]
        self._rows = [comb_rows[int(i)] for i in keep_idx_sorted]

    def add_masked_array_batch(
        self,
        mask: np.ndarray,
        row_builder: Any,
    ) -> None:
        """Select uniform candidates from a boolean mask before materializing row dicts."""
        idx = np.flatnonzero(mask)
        n_cand = int(idx.size)
        if n_cand == 0:
            return
        if self.capacity <= 0:
            self.population_count += n_cand
            return

        keys = self.rng.random(n_cand)
        if n_cand > self.capacity:
            top_local = np.argpartition(keys, self.capacity - 1)[: self.capacity]
            sel_idx = idx[top_local]
            sel_keys = keys[top_local]
        else:
            sel_idx = idx
            sel_keys = keys

        if len(self._rows) < self.capacity:
            # All sel_idx potentially competitive; materialize only those beating current max key if full
            rows_new = row_builder(sel_idx)
        else:
            max_kept = float(np.max(self._keys))
            better = sel_keys < max_kept
            if not np.any(better):
                self.population_count += n_cand
                return
            sel_idx = sel_idx[better]
            sel_keys = sel_keys[better]
            rows_new = row_builder(sel_idx)

        self.population_count += n_cand
        comb_keys = np.concatenate([self._keys, sel_keys])
        comb_rows = self._rows + rows_new
        if len(comb_rows) <= self.capacity:
            self._keys = comb_keys
            self._rows = comb_rows
        else:
            keep_idx = np.argpartition(comb_keys, self.capacity - 1)[: self.capacity]
            keep_idx_sorted = keep_idx[np.argsort(comb_keys[keep_idx])]
            self._keys = comb_keys[keep_idx_sorted]
            self._rows = [comb_rows[int(i)] for i in keep_idx_sorted]

    @property
    def rows(self) -> list[dict[str, Any]]:
        return self._rows


def _component_size_bin_map(mask_hw: np.ndarray) -> np.ndarray:
    """Return 2D uint8 array: 0=none, 1=tiny_1_2px, 2=small_3_10px, 3=large_gt_10px (8-CC)."""
    out = np.zeros(mask_hw.shape, dtype=np.uint8)
    if not np.any(mask_hw):
        return out
    lbl, n_comp = ndimage_label(mask_hw, structure=STRUCT_8)
    areas = np.bincount(lbl.ravel(), minlength=n_comp + 1)
    code_lut = np.zeros(n_comp + 1, dtype=np.uint8)
    for cid in range(1, n_comp + 1):
        sz = int(areas[cid])
        code_lut[cid] = 1 if sz <= 2 else (2 if sz <= 10 else 3)
    return code_lut[lbl]


_SIZE_CODE_TO_STR = {0: "none", 1: "tiny_1_2px", 2: "small_3_10px", 3: "large_gt_10px"}


def _evaluate_and_sample_fold(
    *,
    outer_fold: int,
    prov: dict[str, Any],
    ablation_specs: Sequence[LogoAblationSpec],
    repo_root: Path,
    eval_batch_size: int = 16,
    use_cuda: bool = True,
    xgb_fit_device: str = "cpu",
    tmp_fold_dir: Path,
    quotas: dict[str, int],
) -> dict[str, Any]:
    """Train & evaluate all LOGO ablations + stream held-out Fusioka/Seamlines/CalFire samples for one fold."""
    t_fold = time.monotonic()
    cfg_m1 = prov["cfg_m1"]
    cfg_m4 = prov["cfg_m4"]
    cfg_base = prov["cfg_base"]
    manifest = prov["manifest"]
    schema = prov["schema"]
    seed = int(prov["seed"])
    fmeta = prov["folds"][outer_fold]

    m1_cols = list(schema["M1"])
    m4_cols = list(schema["M4"])
    m4_col_idx = {name: i for i, name in enumerate(m4_cols)}

    # 1. Load fold-isolated outer_train Parquets strictly from outer_train
    df_m1_tr = pd.read_parquet(fmeta["m1_train_parquet"])
    df_m4_tr = pd.read_parquet(fmeta["m4_train_parquet"])
    y_tr = df_m4_tr["label"].to_numpy(dtype=np.int32)
    inf_tr = df_m4_tr["inner_fold"].to_numpy(dtype=np.int32)
    tids_tr = df_m4_tr["tile_id"].to_numpy()
    strata_tr = df_m4_tr["stratum"].to_numpy()

    ht_w = fmeta["ht_weights"]
    w_hard = float(ht_w.get("w_hard_clutter", 1.0))
    w_ord = float(ht_w.get("w_ordinary_bg", 1.0))

    # 2. Train each LOGO ablation strictly on outer_train (temporary ckpts cleaned after fold)
    ablation_models: dict[str, dict[str, Any]] = {}
    tmp_ckpt_dir = tmp_fold_dir / "logo_ckpts"
    tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

    for idx_sp, spec in enumerate(ablation_specs):
        df_src = df_m1_tr if spec.stage == "M1" else df_m4_tr
        cfg_src = cfg_m1 if spec.stage == "M1" else cfg_m4
        X_sub = df_src[list(spec.retained_features)].to_numpy(dtype=np.float32)
        ext = "txt" if spec.gbdt_lib == "lightgbm" else "ubj"
        ckpt_p = tmp_ckpt_dir / f"{spec.ablation_key}_fold{outer_fold}.{ext}"
        res_tr = _tune_and_refit_single_fold_model(
            stage=spec.stage,
            gbdt_lib=spec.gbdt_lib,
            outer_fold=outer_fold,
            X_train=X_sub,
            y_train=y_tr,
            inner_folds=inf_tr,
            tile_ids=tids_tr,
            strata=strata_tr,
            w_hard=w_hard,
            w_ord=w_ord,
            cfg=cfg_src,
            ckpt_path=ckpt_p,
            seed=seed,
            xgb_fit_device=xgb_fit_device,
        )
        col_indices = [m4_col_idx[c] for c in spec.retained_features]
        ablation_models[spec.ablation_key] = {
            "spec": spec,
            "model": res_tr["model"],
            "tau_star": float(res_tr["tau_star"]),
            "tuned_n_trees": int(res_tr["tuned_n_trees"]),
            "oof_ht_scene_macro_f1": float(res_tr["oof_ht_scene_macro_f1"]),
            "col_indices": col_indices,
        }
        del X_sub

    del df_m1_tr, df_m4_tr
    gc.collect()

    # Load matched Phase 3 baseline models
    base_models: dict[str, dict[str, Any]] = {}
    for stage, mname, lib, mkey in MATCHED_MODEL_SPECS:
        mi = fmeta["models"][mkey]
        pred_obj = _load_gbdt_predictor(Path(mi["checkpoint_path"]), lib)
        base_models[mkey] = {
            "stage": stage,
            "model_name": mname,
            "gbdt_lib": lib,
            "model": pred_obj,
            "tau_star": float(mi["tau_star"]),
            "run_id": str(mi["run_id"]),
            "config_hash": str(mi["config_hash"]),
            "checkpoint_path": str(mi["checkpoint_path"]),
            "checkpoint_sha256": str(mi["checkpoint_identity"]["sha256"]),
            "col_indices": [m4_col_idx[c] for c in schema[stage]],
            "phase3_metrics": mi["phase3_metrics"],
        }

    # 3. Prepare Fusioka outer_test records & reservoirs
    patch_df = build_or_load_fusioka_patch_index(cfg_m4, manifest=manifest, repo_root=repo_root)
    patch_df["img_abs_path"] = patch_df["img_rel_path"].map(lambda p: str(resolve_repo_path(p, repo_root=repo_root)))
    patch_df["ann_abs_path"] = patch_df["ann_rel_path"].map(lambda p: str(resolve_repo_path(p, repo_root=repo_root)))
    ot_records = sorted(
        [
            r
            for r in patch_df.to_dict(orient="records")
            if int(r["outer_fold"]) == outer_fold and int(r["valid_pixels"]) > 0
        ],
        key=lambda r: str(r["patch_id"]),
    )

    z_ot = load_handoff_logit_archive(fmeta["outer_test_handoff_parquet"], fmeta["outer_test_handoff_index"])
    if set(z_ot.keys()) != {str(r["patch_id"]) for r in ot_records}:
        raise RuntimeError(f"outer_test M2 handoff patch_id mismatch on fold {outer_fold}")

    bands_cfg = cfg_base["bands"]
    core_indices = tuple(int(i) for i in bands_cfg["fusioka_core_indices"])
    scale = float(bands_cfg["l1c_reflectance_scale"])
    r_floor = float(bands_cfg["reflectance_floor"])
    nodata_dn = int(bands_cfg["nodata_dn"])
    sat_dn = int(bands_cfg["l1c_saturation_dn"])
    eps = float(bands_cfg["eps"])
    ratio_min = float(bands_cfg["ratio_clip_min"])
    ratio_max = float(bands_cfg["ratio_clip_max"])
    local_win = int(cfg_m4["features"]["local_contrast_window_px"])
    use_cuda_med = bool(use_cuda and torch.cuda.is_available())

    # Accumulators & flat binary PR-AUC streaming files
    logo_accs: dict[str, TileMetricsAccumulator] = {k: TileMetricsAccumulator() for k in ablation_models}
    base_accs: dict[str, TileMetricsAccumulator] = {k: TileMetricsAccumulator() for k in base_models}

    bin_dir = tmp_fold_dir / "pr_bins"
    bin_dir.mkdir(parents=True, exist_ok=True)
    y_bin_path = bin_dir / "y_ot.u8.bin"
    p_bin_paths: dict[str, Path] = {}
    p_bin_handles: dict[str, Any] = {}
    for k in list(ablation_models.keys()) + list(base_models.keys()):
        bp = bin_dir / f"{k}.f32.bin"
        p_bin_paths[k] = bp
        p_bin_handles[k] = bp.open("wb")
    y_bin_handle = y_bin_path.open("wb")

    # Per-model Fusioka reservoirs
    fusioka_buckets = (
        "tp_tiny_1_2px",
        "tp_small_3_10px",
        "tp_large_gt_10px",
        "fn_all",
        "sat_swir_1",
        "fp_tiny_1_2px",
        "fp_small_3_10px",
        "fp_large_gt_10px",
        "tn_hard_clutter",
        "tn_ordinary_bg",
    )
    fusioka_res: dict[tuple[str, str], _VectorReservoir] = {}
    for m_idx, (_, _, _, mkey) in enumerate(MATCHED_MODEL_SPECS):
        for b_idx, bname in enumerate(fusioka_buckets):
            b_seed = seed + 10_000 + outer_fold * 1000 + m_idx * 100 + b_idx
            fusioka_res[(mkey, bname)] = _VectorReservoir(quotas[bname], b_seed)

    def _build_fusioka_rows(
        sel_idx: np.ndarray,
        *,
        X_batch: np.ndarray,
        pids_b: np.ndarray,
        tids_b: np.ndarray,
        rows_b: np.ndarray,
        cols_b: np.ndarray,
        y_b: np.ndarray,
        gt_sz_b: np.ndarray,
        sat_b: np.ndarray,
        hard_b: np.ndarray,
        probs_b_map: dict[str, np.ndarray],
        preds_b_map: dict[str, np.ndarray],
        fp_sz_b_map: dict[str, np.ndarray],
    ) -> list[dict[str, Any]]:
        out_rows: list[dict[str, Any]] = []
        for ii in sel_idx.tolist():
            row_d: dict[str, Any] = {
                "outer_fold": int(outer_fold),
                "dataset": "fusioka_cv_test",
                "patch_id": str(pids_b[ii]),
                "scene_or_fire_id": str(tids_b[ii]),
                "row": int(rows_b[ii]),
                "col": int(cols_b[ii]),
                "y_gt": int(y_b[ii]),
                "gt_size_bin": _SIZE_CODE_TO_STR[int(gt_sz_b[ii])],
                "sat_swir": int(sat_b[ii]),
                "is_hard_clutter": int(hard_b[ii]),
                "calfire_hand_chip_pos": -1,
                "calfire_in_hand_mask": -1,
                "calfire_in_matched_comp": -1,
                "calfire_rule_mask_diag": -1,
            }
            for fi, fname in enumerate(m4_cols):
                row_d[fname] = float(X_batch[ii, fi])
            for mk in probs_b_map:
                yv = int(y_b[ii])
                pv = bool(preds_b_map[mk][ii])
                row_d[f"prob_{mk}"] = float(probs_b_map[mk][ii])
                row_d[f"pred_{mk}"] = int(pv)
                if yv == 1 and pv:
                    outcome = "TP"
                elif yv == 0 and pv:
                    outcome = "FP"
                elif yv == 1 and not pv:
                    outcome = "FN"
                else:
                    outcome = "TN"
                row_d[f"outcome_{mk}"] = outcome
                row_d[f"fp_size_bin_{mk}"] = _SIZE_CODE_TO_STR[int(fp_sz_b_map[mk][ii])]
            out_rows.append(row_d)
        return out_rows

    # Stream Fusioka outer_test once
    try:
        for b0 in range(0, len(ot_records), eval_batch_size):
            batch_recs = ot_records[b0 : b0 + eval_batch_size]
            rads = []
            anns = []
            for rec in batch_recs:
                raw_img = tifffile.imread(rec["img_abs_path"])
                core_dn = extract_core_bands(raw_img, core_indices) if raw_img.shape[-1] != 3 else raw_img
                rad = process_fusioka_l1c(
                    core_dn, scale=scale, reflectance_floor=r_floor, nodata_dn=nodata_dn, saturation_dn=sat_dn
                )
                if rad.has_nan or rad.has_inf:
                    raise RuntimeError(f"Non-finite reflectance on outer_test {rec['patch_id']}")
                ann_arr = tifffile.imread(rec["ann_abs_path"])
                validate_label_values(ann_arr, {0, 1}, expected_dtype=np.uint8, context=str(rec["patch_id"]))
                rads.append(rad)
                anns.append(ann_arr)

            phys_batch = compute_batch_physics_and_texture_maps(
                rads,
                eps=eps,
                ratio_clip_min=ratio_min,
                ratio_clip_max=ratio_max,
                local_contrast_window=local_win,
                use_cuda=use_cuda_med,
                gpu_batch_size=eval_batch_size,
            )

            x_m4_chunks: list[np.ndarray] = []
            y_chunks: list[np.ndarray] = []
            sat_chunks: list[np.ndarray] = []
            hard_chunks: list[np.ndarray] = []
            gt_sz_chunks: list[np.ndarray] = []
            row_chunks: list[np.ndarray] = []
            col_chunks: list[np.ndarray] = []
            pid_chunks: list[np.ndarray] = []
            tid_chunks: list[np.ndarray] = []
            patch_meta: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, int, Any]] = []

            for rec, rad, ann_arr, pmap in zip(batch_recs, rads, anns, phys_batch):
                v_hw = rad.valid_mask
                n_val = int(np.count_nonzero(v_hw))
                if n_val == 0:
                    continue
                pid = str(rec["patch_id"])
                tid = str(rec["tile_id"])
                dl_map = compute_dl_spatial_from_logits(z_ot[pid], v_hw)
                merged_map = {**dl_map, **pmap}
                x_m4_chunks.append(build_feature_matrix_at_mask(merged_map, v_hw, m4_cols))

                rr, cc = np.nonzero(v_hw)
                gt_hw = ann_arr > 0
                gt_v = gt_hw & v_hw
                if gt_v.any():
                    gt_lbl, n_gt = ndimage_label(gt_v, structure=STRUCT_8)
                    gt_areas = np.bincount(gt_lbl.ravel(), minlength=n_gt + 1)
                    precomp = (gt_lbl, n_gt, gt_areas)
                    gt_sz_hw = _component_size_bin_map(gt_v)
                else:
                    precomp = None
                    gt_sz_hw = np.zeros(v_hw.shape, dtype=np.uint8)

                r12 = pmap["b12_swir2"][v_hw]
                r_ratio = pmap["swir_nir_ratio_12_8a"][v_hw]
                hard_1d = (r12 >= 0.25) & (r_ratio < 2.0)

                y_chunks.append(gt_hw[v_hw].astype(np.uint8))
                sat_chunks.append(rad.sat_swir[v_hw].astype(np.uint8))
                hard_chunks.append(hard_1d.astype(np.uint8))
                gt_sz_chunks.append(gt_sz_hw[v_hw])
                row_chunks.append(rr.astype(np.int16))
                col_chunks.append(cc.astype(np.int16))
                pid_chunks.append(np.full(n_val, pid, dtype=object))
                tid_chunks.append(np.full(n_val, tid, dtype=object))
                patch_meta.append((pid, tid, ann_arr, gt_hw, v_hw, n_val, precomp))

            if not patch_meta:
                continue

            X_m4_b = np.vstack(x_m4_chunks)
            y_b = np.concatenate(y_chunks)
            sat_b = np.concatenate(sat_chunks)
            hard_b = np.concatenate(hard_chunks)
            gt_sz_b = np.concatenate(gt_sz_chunks)
            rows_b = np.concatenate(row_chunks)
            cols_b = np.concatenate(col_chunks)
            pids_b = np.concatenate(pid_chunks)
            tids_b = np.concatenate(tid_chunks)

            y_b.tofile(y_bin_handle)

            # Evaluate all 10 LOGO ablations on full outer_test
            for ab_key, ab_info in ablation_models.items():
                X_sl = X_m4_b[:, ab_info["col_indices"]]
                probs_1d = _predict_probs(ab_info["model"], ab_info["spec"].gbdt_lib, X_sl).astype(
                    np.float32, copy=False
                )
                if not np.isfinite(probs_1d).all():
                    raise RuntimeError(f"Non-finite LOGO prediction for {ab_key} fold {outer_fold}")
                probs_1d.tofile(p_bin_handles[ab_key])
                tau_ab = ab_info["tau_star"]
                acc = logo_accs[ab_key]
                off = 0
                for _, tid, _, gt_hw, v_hw, n_val, precomp in patch_meta:
                    ps = probs_1d[off : off + n_val]
                    off += n_val
                    pred_hw = np.zeros(v_hw.shape, dtype=bool)
                    pred_hw[v_hw] = ps.astype(np.float64, copy=False) >= tau_ab
                    acc.add_patch(tid, gt_hw, pred_hw, v_hw, probs=None, precomputed_gt=precomp)

            # Evaluate all 4 matched Phase 3 baseline models & collect stratified Fusioka samples
            probs_b_map: dict[str, np.ndarray] = {}
            preds_b_map: dict[str, np.ndarray] = {}
            fp_sz_b_map: dict[str, np.ndarray] = {}

            for mkey, b_info in base_models.items():
                X_sl = X_m4_b[:, b_info["col_indices"]]
                probs_1d = _predict_gbdt(b_info["model"], b_info["gbdt_lib"], X_sl)
                probs_1d.tofile(p_bin_handles[mkey])
                tau_b = b_info["tau_star"]
                pred_1d = probs_1d.astype(np.float64, copy=False) >= tau_b
                probs_b_map[mkey] = probs_1d
                preds_b_map[mkey] = pred_1d

                fp_sz_chunks: list[np.ndarray] = []
                acc = base_accs[mkey]
                off = 0
                for _, tid, _, gt_hw, v_hw, n_val, precomp in patch_meta:
                    ps = probs_1d[off : off + n_val]
                    off += n_val
                    pred_hw = np.zeros(v_hw.shape, dtype=bool)
                    pred_hw[v_hw] = ps.astype(np.float64, copy=False) >= tau_b
                    acc.add_patch(tid, gt_hw, pred_hw, v_hw, probs=None, precomputed_gt=precomp)
                    fp_hw = pred_hw & (~gt_hw) & v_hw
                    if np.any(fp_hw):
                        fp_sz_hw = _component_size_bin_map(fp_hw)
                        fp_sz_chunks.append(fp_sz_hw[v_hw])
                    else:
                        fp_sz_chunks.append(np.zeros(n_val, dtype=np.uint8))
                fp_sz_b_map[mkey] = np.concatenate(fp_sz_chunks)

            # Populate Fusioka reservoirs per model
            y_pos_b = y_b == 1
            sat_pos_b = sat_b == 1
            hard_pos_b = hard_b == 1
            builder = lambda idx: _build_fusioka_rows(
                idx,
                X_batch=X_m4_b,
                pids_b=pids_b,
                tids_b=tids_b,
                rows_b=rows_b,
                cols_b=cols_b,
                y_b=y_b,
                gt_sz_b=gt_sz_b,
                sat_b=sat_b,
                hard_b=hard_b,
                probs_b_map=probs_b_map,
                preds_b_map=preds_b_map,
                fp_sz_b_map=fp_sz_b_map,
            )
            for mkey in base_models:
                pr = preds_b_map[mkey]
                fsz = fp_sz_b_map[mkey]
                tp_m = y_pos_b & pr
                fp_m = (~y_pos_b) & pr
                fn_m = y_pos_b & (~pr)
                tn_m = (~y_pos_b) & (~pr)

                fusioka_res[(mkey, "tp_tiny_1_2px")].add_masked_array_batch(tp_m & (gt_sz_b == 1), builder)
                fusioka_res[(mkey, "tp_small_3_10px")].add_masked_array_batch(tp_m & (gt_sz_b == 2), builder)
                fusioka_res[(mkey, "tp_large_gt_10px")].add_masked_array_batch(tp_m & (gt_sz_b == 3), builder)
                fusioka_res[(mkey, "fn_all")].add_masked_array_batch(fn_m, builder)
                fusioka_res[(mkey, "sat_swir_1")].add_masked_array_batch(sat_pos_b, builder)
                fusioka_res[(mkey, "fp_tiny_1_2px")].add_masked_array_batch(fp_m & (fsz == 1), builder)
                fusioka_res[(mkey, "fp_small_3_10px")].add_masked_array_batch(fp_m & (fsz == 2), builder)
                fusioka_res[(mkey, "fp_large_gt_10px")].add_masked_array_batch(fp_m & (fsz == 3), builder)
                fusioka_res[(mkey, "tn_hard_clutter")].add_masked_array_batch(tn_m & hard_pos_b, builder)
                fusioka_res[(mkey, "tn_ordinary_bg")].add_masked_array_batch(tn_m & (~hard_pos_b), builder)

            del X_m4_b, x_m4_chunks, phys_batch, rads, anns
    finally:
        y_bin_handle.close()
        for fh in p_bin_handles.values():
            fh.close()

    del z_ot
    gc.collect()

    # Finalize LOGO & baseline outer_test metrics using streaming exact PR-AUC
    logo_fold_rows: list[dict[str, Any]] = []
    for ab_key, ab_info in ablation_models.items():
        spec: LogoAblationSpec = ab_info["spec"]
        m_eval = logo_accs[ab_key].evaluate_tiles()
        pr_auc_ab = compute_exact_pr_auc_from_files(y_bin_path, p_bin_paths[ab_key])
        if pr_auc_ab is None:
            raise RuntimeError(f"LOGO PR-AUC returned None on {ab_key} fold {outer_fold}")

        base_m = base_models[spec.base_key]["phase3_metrics"]
        # Verify baseline recheck parity against Phase 3 CSV
        base_recheck = base_accs[spec.base_key].evaluate_tiles()
        base_pr_recheck = compute_exact_pr_auc_from_files(y_bin_path, p_bin_paths[spec.base_key])
        base_pr_csv = float(base_m["pr_auc"])
        if base_pr_recheck is None or abs(base_pr_recheck - base_pr_csv) > 1e-5:
            raise RuntimeError(
                f"Baseline PR-AUC verification mismatch for {spec.base_key} fold {outer_fold}: "
                f"recheck={base_pr_recheck} vs csv={base_pr_csv}"
            )
        if abs(float(base_recheck["micro_f1"]) - float(base_m["micro_f1"])) > 1e-6:
            raise RuntimeError(f"Baseline micro_f1 mismatch for {spec.base_key} fold {outer_fold}")

        base_tiny = None if pd.isna(base_m.get("iou_tiny_1_2px")) else float(base_m["iou_tiny_1_2px"])
        ab_tiny = m_eval.get("iou_tiny_1_2px")
        delta_tiny = (float(ab_tiny) - base_tiny) if (ab_tiny is not None and base_tiny is not None) else None
        base_macro_f1 = float(base_m["scene_macro_f1"])
        ab_macro_f1 = float(m_eval["scene_macro_f1"])
        base_micro_f1 = float(base_m["micro_f1"])
        ab_micro_f1 = float(m_eval["micro_f1"])

        logo_fold_rows.append(
            {
                "model_stage": spec.stage,
                "base_model_name": spec.base_model_name,
                "gbdt_lib": spec.gbdt_lib,
                "outer_fold": int(outer_fold),
                "dropped_group": spec.dropped_group,
                "retained_groups": ",".join(spec.retained_groups),
                "n_features_retained": len(spec.retained_features),
                "retained_features": ",".join(spec.retained_features),
                "tuned_n_trees": int(ab_info["tuned_n_trees"]),
                "threshold": float(ab_info["tau_star"]),
                "tuning_split": "outer_train",
                "base_pr_auc": base_pr_csv,
                "ablated_pr_auc": float(pr_auc_ab),
                "delta_pr_auc": float(pr_auc_ab - base_pr_csv),
                "drop_pr_auc": float(base_pr_csv - pr_auc_ab),
                "base_micro_f1": base_micro_f1,
                "ablated_micro_f1": ab_micro_f1,
                "delta_micro_f1": float(ab_micro_f1 - base_micro_f1),
                "ablated_micro_precision": float(m_eval["micro_precision"]),
                "ablated_micro_recall": float(m_eval["micro_recall"]),
                "ablated_micro_iou": float(m_eval["micro_iou"]),
                "base_scene_macro_f1": base_macro_f1,
                "ablated_scene_macro_f1": ab_macro_f1,
                "delta_scene_macro_f1": float(ab_macro_f1 - base_macro_f1),
                "ablated_scene_macro_iou": float(m_eval["scene_macro_iou"]),
                "base_iou_tiny_1_2px": base_tiny,
                "ablated_iou_tiny_1_2px": ab_tiny,
                "delta_iou_tiny_1_2px": delta_tiny,
                "ablated_iou_small_3_10px": m_eval.get("iou_small_3_10px"),
                "ablated_iou_large_gt_10px": m_eval.get("iou_large_gt_10px"),
                "base_zero_fire_tile_fp_rate": base_m.get("zero_fire_tile_fp_rate"),
                "ablated_zero_fire_tile_fp_rate": m_eval.get("zero_fire_tile_fp_rate"),
                "config_hash": str(prov["config_hashes"]["M5"]),
                "base_config_hash": str(prov["config_hashes"][spec.stage]),
                "seed": seed,
                "split_manifest_id": str(prov["split_manifest_id"]),
                "metric_contract_version": METRIC_CONTRACT_VERSION,
            }
        )

    # Free temp PR-AUC binary files & LOGO checkpoints immediately
    del ablation_models, logo_accs, base_accs
    shutil.rmtree(bin_dir, ignore_errors=True)
    shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)
    gc.collect()

    # 4. Stream Fusioka Seamlines (1,278 patches) zero-fine-tuning for Seamline FP & TN samples
    sl_samples = prov["seamlines_samples"]
    z_sl = load_handoff_logit_archive(
        fmeta["seamlines_handoff"]["parquet_path"], fmeta["seamlines_handoff"]["index_path"]
    )
    sl_buckets = (
        "seamline_fp_sat",
        "seamline_fp_tiny",
        "seamline_fp_small",
        "seamline_fp_large",
        "seamline_tn_hard",
        "seamline_tn_ord",
    )
    sl_res: dict[tuple[str, str], _VectorReservoir] = {}
    for m_idx, (_, _, _, mkey) in enumerate(MATCHED_MODEL_SPECS):
        for b_idx, bname in enumerate(sl_buckets):
            b_seed = seed + 20_000 + outer_fold * 1000 + m_idx * 100 + b_idx
            sl_res[(mkey, bname)] = _VectorReservoir(quotas[bname], b_seed)

    sl_batch = max(eval_batch_size, 32)
    for start in range(0, len(sl_samples), sl_batch):
        batch = sl_samples[start : start + sl_batch]
        rads = [process_fusioka_l1c(tifffile.imread(s.image_path), scale=scale, reflectance_floor=r_floor, nodata_dn=nodata_dn, saturation_dn=sat_dn) for s in batch]
        fmaps = compute_batch_physics_and_texture_maps(
            rads, eps=eps, ratio_clip_min=ratio_min, ratio_clip_max=ratio_max,
            local_contrast_window=local_win, use_cuda=use_cuda_med, gpu_batch_size=sl_batch,
        )
        x_m4_chunks, sat_chunks, hard_chunks, row_chunks, col_chunks, pid_chunks = [], [], [], [], [], []
        p_meta: list[tuple[str, np.ndarray, int]] = []
        for s, rad, fm in zip(batch, rads, fmaps):
            v_hw = rad.valid_mask
            n_val = int(np.count_nonzero(v_hw))
            if n_val == 0:
                continue
            dl_map = compute_dl_spatial_from_logits(z_sl[s.patch_id], v_hw)
            merged = {**dl_map, **fm}
            x_m4_chunks.append(build_feature_matrix_at_mask(merged, v_hw, m4_cols))
            rr, cc = np.nonzero(v_hw)
            hard_1d = (fm["b12_swir2"][v_hw] >= 0.25) & (fm["swir_nir_ratio_12_8a"][v_hw] < 2.0)
            sat_chunks.append(rad.sat_swir[v_hw].astype(np.uint8))
            hard_chunks.append(hard_1d.astype(np.uint8))
            row_chunks.append(rr.astype(np.int16))
            col_chunks.append(cc.astype(np.int16))
            pid_chunks.append(np.full(n_val, s.patch_id, dtype=object))
            p_meta.append((s.patch_id, v_hw, n_val))
        if not p_meta:
            continue
        X_m4_b = np.vstack(x_m4_chunks)
        sat_b = np.concatenate(sat_chunks)
        hard_b = np.concatenate(hard_chunks)
        rows_b = np.concatenate(row_chunks)
        cols_b = np.concatenate(col_chunks)
        pids_b = np.concatenate(pid_chunks)

        probs_b_map: dict[str, np.ndarray] = {}
        preds_b_map: dict[str, np.ndarray] = {}
        fp_sz_b_map: dict[str, np.ndarray] = {}
        for mkey, b_info in base_models.items():
            p_1d = _predict_gbdt(b_info["model"], b_info["gbdt_lib"], X_m4_b[:, b_info["col_indices"]])
            tau_b = b_info["tau_star"]
            pr_1d = p_1d.astype(np.float64, copy=False) >= tau_b
            probs_b_map[mkey] = p_1d
            preds_b_map[mkey] = pr_1d
            fp_sz_chunks = []
            off = 0
            for _, v_hw, n_val in p_meta:
                ps = p_1d[off : off + n_val]
                off += n_val
                pred_hw = np.zeros(v_hw.shape, dtype=bool)
                pred_hw[v_hw] = ps.astype(np.float64, copy=False) >= tau_b
                if np.any(pred_hw):
                    fp_sz_chunks.append(_component_size_bin_map(pred_hw)[v_hw])
                else:
                    fp_sz_chunks.append(np.zeros(n_val, dtype=np.uint8))
            fp_sz_b_map[mkey] = np.concatenate(fp_sz_chunks)

        def _build_sl_rows(sel_idx: np.ndarray) -> list[dict[str, Any]]:
            out_r: list[dict[str, Any]] = []
            for ii in sel_idx.tolist():
                row_d: dict[str, Any] = {
                    "outer_fold": int(outer_fold),
                    "dataset": "fusioka_seamlines",
                    "patch_id": str(pids_b[ii]),
                    "scene_or_fire_id": "seamlines_ood",
                    "row": int(rows_b[ii]),
                    "col": int(cols_b[ii]),
                    "y_gt": 0,
                    "gt_size_bin": "none",
                    "sat_swir": int(sat_b[ii]),
                    "is_hard_clutter": int(hard_b[ii]),
                    "calfire_hand_chip_pos": -1,
                    "calfire_in_hand_mask": -1,
                    "calfire_in_matched_comp": -1,
                    "calfire_rule_mask_diag": -1,
                }
                for fi, fname in enumerate(m4_cols):
                    row_d[fname] = float(X_m4_b[ii, fi])
                for mk in probs_b_map:
                    pv = bool(preds_b_map[mk][ii])
                    row_d[f"prob_{mk}"] = float(probs_b_map[mk][ii])
                    row_d[f"pred_{mk}"] = int(pv)
                    row_d[f"outcome_{mk}"] = "seamline_fp" if pv else "seamline_tn"
                    row_d[f"fp_size_bin_{mk}"] = _SIZE_CODE_TO_STR[int(fp_sz_b_map[mk][ii])]
                out_r.append(row_d)
            return out_r

        sat_pos_b = sat_b == 1
        hard_pos_b = hard_b == 1
        for mkey in base_models:
            pr = preds_b_map[mkey]
            fsz = fp_sz_b_map[mkey]
            sl_res[(mkey, "seamline_fp_sat")].add_masked_array_batch(pr & sat_pos_b, _build_sl_rows)
            sl_res[(mkey, "seamline_fp_tiny")].add_masked_array_batch(pr & (fsz == 1), _build_sl_rows)
            sl_res[(mkey, "seamline_fp_small")].add_masked_array_batch(pr & (fsz == 2), _build_sl_rows)
            sl_res[(mkey, "seamline_fp_large")].add_masked_array_batch(pr & (fsz == 3), _build_sl_rows)
            sl_res[(mkey, "seamline_tn_hard")].add_masked_array_batch((~pr) & hard_pos_b, _build_sl_rows)
            sl_res[(mkey, "seamline_tn_ord")].add_masked_array_batch((~pr) & (~hard_pos_b), _build_sl_rows)
        del X_m4_b, fmaps, rads

    del z_sl
    gc.collect()

    # 5. Stream CalFire 233 analyst-reviewed test chips (mask != 255) zero-shot
    cf_rev_samples = prov["calfire_review_samples"]
    z_cf = load_handoff_logit_archive(
        fmeta["calfire_handoff"]["parquet_path"], fmeta["calfire_handoff"]["index_path"]
    )
    cf_buckets = (
        "calfire_review_pred_hand_pos",
        "calfire_review_fp_hand_neg",
        "calfire_review_sat_swir",
        "calfire_review_bg_hand_neg",
    )
    cf_res: dict[tuple[str, str], _VectorReservoir] = {}
    for m_idx, (_, _, _, mkey) in enumerate(MATCHED_MODEL_SPECS):
        for b_idx, bname in enumerate(cf_buckets):
            b_seed = seed + 30_000 + outer_fold * 1000 + m_idx * 100 + b_idx
            cf_res[(mkey, bname)] = _VectorReservoir(quotas[bname], b_seed)

    for start in range(0, len(cf_rev_samples), eval_batch_size):
        batch = cf_rev_samples[start : start + eval_batch_size]
        rads = []
        rule_masks = []
        hand_masks = []
        for s in batch:
            img = np.asarray(Image.open(s.image_path))
            msk = np.asarray(Image.open(s.mask_path))
            hm = np.asarray(Image.open(s.hand_mask_path))
            validate_label_values(msk, {0, 1, 255}, context=f"CalFire mask {s.file_name}")
            validate_label_values(hm, {0, 1}, context=f"CalFire hand_mask {s.file_name}")
            rad = process_calfire_l2a(img, msk, stretch_max=CALFIRE_STRETCH_MAX)
            rads.append(rad)
            rule_masks.append((msk == 1) & rad.valid_mask)
            hand_masks.append(hm > 0)

        fmaps = compute_batch_physics_and_texture_maps(
            rads, eps=eps, ratio_clip_min=ratio_min, ratio_clip_max=ratio_max,
            local_contrast_window=local_win, use_cuda=use_cuda_med, gpu_batch_size=min(eval_batch_size, 8),
        )
        x_m4_chunks, sat_chunks, hard_chunks = [], [], []
        hchip_chunks, inh_chunks, rule_chunks = [], [], []
        row_chunks, col_chunks, pid_chunks, fire_chunks = [], [], [], []
        c_meta: list[tuple[str, np.ndarray, np.ndarray, int]] = []
        for s, rad, r_hw, h_hw, fm in zip(batch, rads, rule_masks, hand_masks, fmaps):
            v_hw = rad.valid_mask
            n_val = int(np.count_nonzero(v_hw))
            if n_val == 0:
                continue
            dl_map = compute_dl_spatial_from_logits(z_cf[s.patch_id], v_hw)
            merged = {**dl_map, **fm}
            x_m4_chunks.append(build_feature_matrix_at_mask(merged, v_hw, m4_cols))
            rr, cc = np.nonzero(v_hw)
            hard_1d = (fm["b12_swir2"][v_hw] >= 0.25) & (fm["swir_nir_ratio_12_8a"][v_hw] < 2.0)
            sat_chunks.append(rad.sat_swir[v_hw].astype(np.uint8))
            hard_chunks.append(hard_1d.astype(np.uint8))
            hchip_chunks.append(np.full(n_val, int(bool(np.any(h_hw))), dtype=np.int8))
            inh_chunks.append(h_hw[v_hw].astype(np.int8))
            rule_chunks.append(r_hw[v_hw].astype(np.int8))
            row_chunks.append(rr.astype(np.int16))
            col_chunks.append(cc.astype(np.int16))
            pid_chunks.append(np.full(n_val, s.patch_id, dtype=object))
            fire_chunks.append(np.full(n_val, s.fire, dtype=object))
            c_meta.append((s.patch_id, v_hw, h_hw, n_val))
        if not c_meta:
            continue
        X_m4_b = np.vstack(x_m4_chunks)
        sat_b = np.concatenate(sat_chunks)
        hard_b = np.concatenate(hard_chunks)
        hchip_b = np.concatenate(hchip_chunks)
        inh_b = np.concatenate(inh_chunks)
        rule_b = np.concatenate(rule_chunks)
        rows_b = np.concatenate(row_chunks)
        cols_b = np.concatenate(col_chunks)
        pids_b = np.concatenate(pid_chunks)
        fires_b = np.concatenate(fire_chunks)

        probs_b_map: dict[str, np.ndarray] = {}
        preds_b_map: dict[str, np.ndarray] = {}
        matched_b_map: dict[str, np.ndarray] = {}
        fp_sz_b_map: dict[str, np.ndarray] = {}
        for mkey, b_info in base_models.items():
            p_1d = _predict_gbdt(b_info["model"], b_info["gbdt_lib"], X_m4_b[:, b_info["col_indices"]])
            tau_b = b_info["tau_star"]
            pr_1d = p_1d.astype(np.float64, copy=False) >= tau_b
            probs_b_map[mkey] = p_1d
            preds_b_map[mkey] = pr_1d
            match_chunks = []
            sz_chunks = []
            off = 0
            for _, v_hw, h_hw, n_val in c_meta:
                ps = p_1d[off : off + n_val]
                off += n_val
                pred_hw = np.zeros(v_hw.shape, dtype=bool)
                pred_hw[v_hw] = ps.astype(np.float64, copy=False) >= tau_b
                if np.any(pred_hw):
                    sz_chunks.append(_component_size_bin_map(pred_hw)[v_hw])
                    if np.any(h_hw):
                        p_lab, _ = ndimage_label(pred_hw, structure=STRUCT_8)
                        matched_ids = np.unique(p_lab[(p_lab > 0) & h_hw])
                        m_hw = np.isin(p_lab, matched_ids) if matched_ids.size > 0 else np.zeros_like(pred_hw)
                        match_chunks.append(m_hw[v_hw].astype(np.int8))
                    else:
                        match_chunks.append(np.zeros(n_val, dtype=np.int8))
                else:
                    sz_chunks.append(np.zeros(n_val, dtype=np.uint8))
                    match_chunks.append(np.zeros(n_val, dtype=np.int8))
            matched_b_map[mkey] = np.concatenate(match_chunks)
            fp_sz_b_map[mkey] = np.concatenate(sz_chunks)

        def _build_cf_rows(sel_idx: np.ndarray) -> list[dict[str, Any]]:
            out_r: list[dict[str, Any]] = []
            for ii in sel_idx.tolist():
                hpos = int(hchip_b[ii])
                row_d: dict[str, Any] = {
                    "outer_fold": int(outer_fold),
                    "dataset": "calfire_review_233",
                    "patch_id": str(pids_b[ii]),
                    "scene_or_fire_id": str(fires_b[ii]),
                    "row": int(rows_b[ii]),
                    "col": int(cols_b[ii]),
                    "y_gt": -1,  # CalFire pixel masks are NOT human ground truth per D-05
                    "gt_size_bin": "none",
                    "sat_swir": int(sat_b[ii]),
                    "is_hard_clutter": int(hard_b[ii]),
                    "calfire_hand_chip_pos": hpos,
                    "calfire_in_hand_mask": int(inh_b[ii]),
                    "calfire_in_matched_comp": int(max(int(matched_b_map[mk][ii]) for mk in matched_b_map)),
                    "calfire_rule_mask_diag": int(rule_b[ii]),
                }
                for fi, fname in enumerate(m4_cols):
                    row_d[fname] = float(X_m4_b[ii, fi])
                for mk in probs_b_map:
                    pv = bool(preds_b_map[mk][ii])
                    row_d[f"prob_{mk}"] = float(probs_b_map[mk][ii])
                    row_d[f"pred_{mk}"] = int(pv)
                    if hpos == 1:
                        outcome = "calfire_pred_hand_pos" if pv else "calfire_bg_hand_pos"
                    else:
                        outcome = "calfire_fp_hand_neg" if pv else "calfire_bg_hand_neg"
                    row_d[f"outcome_{mk}"] = outcome
                    row_d[f"fp_size_bin_{mk}"] = _SIZE_CODE_TO_STR[int(fp_sz_b_map[mk][ii])]
                out_r.append(row_d)
            return out_r

        sat_pos_b = sat_b == 1
        hpos_b = hchip_b == 1
        for mkey in base_models:
            pr = preds_b_map[mkey]
            cf_res[(mkey, "calfire_review_pred_hand_pos")].add_masked_array_batch(pr & hpos_b, _build_cf_rows)
            cf_res[(mkey, "calfire_review_fp_hand_neg")].add_masked_array_batch(pr & (~hpos_b), _build_cf_rows)
            cf_res[(mkey, "calfire_review_sat_swir")].add_masked_array_batch(sat_pos_b, _build_cf_rows)
            cf_res[(mkey, "calfire_review_bg_hand_neg")].add_masked_array_batch((~pr) & (~hpos_b), _build_cf_rows)

        del X_m4_b, fmaps, rads

    del z_cf, base_models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Merge & deduplicate samples per (dataset, patch_id, row, col), recording provenance & in_sample_{mkey}
    all_reservoirs: dict[str, tuple[str, str, _VectorReservoir]] = {}
    for (mk, bn), res in fusioka_res.items():
        all_reservoirs[f"{mk}::{bn}"] = ("fusioka_cv_test", bn, res)
    for (mk, bn), res in sl_res.items():
        all_reservoirs[f"{mk}::{bn}"] = ("fusioka_seamlines", bn, res)
    for (mk, bn), res in cf_res.items():
        all_reservoirs[f"{mk}::{bn}"] = ("calfire_review_233", bn, res)

    dedup: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    manifest_rows: list[dict[str, Any]] = []
    for (_, _, _, mkey) in MATCHED_MODEL_SPECS:
        stage = "M1" if mkey.startswith("M1_") else "M4"
        mname = next(x[1] for x in MATCHED_MODEL_SPECS if x[3] == mkey)
        lib = next(x[2] for x in MATCHED_MODEL_SPECS if x[3] == mkey)
        for full_key, (ds_name, bname, res) in all_reservoirs.items():
            if not full_key.startswith(f"{mkey}::"):
                continue
            for r in res.rows:
                uid = (str(r["dataset"]), str(r["patch_id"]), int(r["row"]), int(r["col"]))
                if uid not in dedup:
                    rec_new = dict(r)
                    for _, _, _, mk2 in MATCHED_MODEL_SPECS:
                        rec_new[f"in_sample_{mk2}"] = False
                        rec_new[f"primary_bucket_{mk2}"] = ""
                    dedup[uid] = rec_new
                dedup[uid][f"in_sample_{mkey}"] = True
                if not dedup[uid][f"primary_bucket_{mkey}"]:
                    dedup[uid][f"primary_bucket_{mkey}"] = bname
            manifest_rows.append(
                {
                    "model_stage": stage,
                    "model_name": mname,
                    "gbdt_lib": lib,
                    "outer_fold": int(outer_fold),
                    "dataset": ds_name,
                    "stratum": bname,
                    "stratum_dimension": "sampling_reservoir",
                    "n_sampled": len(res.rows),
                    "n_population_available": int(res.population_count),
                    "sampling_quota": int(quotas[bname]),
                    "sampling_rule": "uniform_reservoir_without_replacement",
                    "sampling_seed": int(seed + (10_000 if ds_name == "fusioka_cv_test" else (20_000 if ds_name == "fusioka_seamlines" else 30_000)) + outer_fold * 1000),
                    "label_provenance": (
                        "fusioka_mask1_human_gt"
                        if ds_name == "fusioka_cv_test"
                        else ("seamlines_zero_fire_ood" if ds_name == "fusioka_seamlines" else "calfire_analyst_review_233_chip_component_plus_rule_diag")
                    ),
                    "m2_feature_source": "4model_ensemble_handoff",
                    "normalization_profile": "fusioka_3band_outer_train",
                }
            )

    samples_df = pd.DataFrame(list(dedup.values()))
    elapsed = round(time.monotonic() - t_fold, 2)
    return {
        "outer_fold": int(outer_fold),
        "elapsed_sec": elapsed,
        "logo_fold_rows": logo_fold_rows,
        "samples_df": samples_df,
        "sampling_manifest_rows": manifest_rows,
    }


def _compute_treeshap_and_residuals_for_samples(
    *,
    samples_df: pd.DataFrame,
    prov: dict[str, Any],
    root: Path = REPO_ROOT,
    additivity_atol: float = DEFAULT_ADDITIVITY_ATOL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run TreeSHAP across all 20 matched Phase 3 models on deduplicated held-out samples."""
    schema = prov["schema"]
    additivity_rows: list[dict[str, Any]] = []
    group_fold_rows: list[dict[str, Any]] = []
    feat_fold_rows: list[dict[str, Any]] = []
    pooled_store: dict[str, Any] = {}

    for stage, mname, lib, mkey in MATCHED_MODEL_SPECS:
        in_col = f"in_sample_{mkey}"
        sub_all = samples_df[samples_df[in_col].astype(bool)].reset_index(drop=True)
        n_total_m = int(len(sub_all))
        pooled_store[mkey] = {"n_total_samples": n_total_m}

        cols_stage = list(schema[stage])
        group_col_idx = {
            g: [cols_stage.index(c) for c in GROUP_TO_FEATURES[g]]
            for g in STAGE_APPLICABLE_GROUPS[stage]
        }

        for f in sorted(int(k) for k in prov["folds"].keys()):
            sub_f = sub_all[sub_all["outer_fold"].astype(int) == f].reset_index(drop=True)
            if sub_f.empty:
                raise RuntimeError(f"Zero explanation samples for {mkey} on fold {f}")
            mi = prov["folds"][f]["models"][mkey]
            model_obj = _load_gbdt_predictor(Path(mi["checkpoint_path"]), lib)
            X_f = sub_f[cols_stage].to_numpy(dtype=np.float32)

            ts_res = compute_treeshap_log_odds(model_obj, lib, X_f, additivity_atol=additivity_atol)
            sv = ts_res["shap_values"]
            ev = float(ts_res["expected_value"])
            residuals = ts_res["residuals"]

            additivity_rows.append(
                {
                    "run_id": str(mi["run_id"]),
                    "model_stage": stage,
                    "model_name": mname,
                    "gbdt_lib": lib,
                    "outer_fold": f,
                    "dataset": "all_held_out_combined",
                    "n_samples": int(len(sub_f)),
                    "expected_value_log_odds": ev,
                    "mean_abs_residual": float(ts_res["mean_abs_residual"]),
                    "max_abs_residual": float(ts_res["max_abs_residual"]),
                    "p99_abs_residual": float(ts_res["p99_abs_residual"]),
                    "additivity_atol": float(additivity_atol),
                    "passed_atol": bool(ts_res["max_abs_residual"] <= additivity_atol),
                    "checkpoint_path": _rel_str(Path(mi["checkpoint_path"]), root),
                    "checkpoint_sha256": str(mi["checkpoint_identity"]["sha256"]),
                    "config_hash": str(mi["config_hash"]),
                    "seed": int(prov["seed"]),
                    "split_manifest_id": str(prov["split_manifest_id"]),
                    "m2_feature_source": "4model_ensemble_handoff",
                }
            )
            for ds_name in ("fusioka_cv_test", "fusioka_seamlines", "calfire_review_233"):
                ds_mask = (sub_f["dataset"].astype(str) == ds_name).to_numpy()
                if np.any(ds_mask):
                    ds_res = residuals[ds_mask]
                    ds_max = float(np.max(ds_res))
                    if ds_max > additivity_atol:
                        raise AssertionError(f"Additivity failed on {mkey} fold {f} {ds_name}: {ds_max}")
                    additivity_rows.append(
                        {
                            "run_id": str(mi["run_id"]),
                            "model_stage": stage,
                            "model_name": mname,
                            "gbdt_lib": lib,
                            "outer_fold": f,
                            "dataset": ds_name,
                            "n_samples": int(np.count_nonzero(ds_mask)),
                            "expected_value_log_odds": ev,
                            "mean_abs_residual": float(np.mean(ds_res)),
                            "max_abs_residual": ds_max,
                            "p99_abs_residual": float(np.quantile(ds_res, 0.99)),
                            "additivity_atol": float(additivity_atol),
                            "passed_atol": True,
                            "checkpoint_path": _rel_str(Path(mi["checkpoint_path"]), root),
                            "checkpoint_sha256": str(mi["checkpoint_identity"]["sha256"]),
                            "config_hash": str(mi["config_hash"]),
                            "seed": int(prov["seed"]),
                            "split_manifest_id": str(prov["split_manifest_id"]),
                            "m2_feature_source": "4model_ensemble_handoff",
                        }
                    )

            # Define scopes on fold `f` samples
            outcome_col = sub_f[f"outcome_{mkey}"].astype(str)
            ds_col = sub_f["dataset"].astype(str)
            gt_sz_col = sub_f["gt_size_bin"].astype(str)
            fp_sz_col = sub_f[f"fp_size_bin_{mkey}"].astype(str)
            sat_col = sub_f["sat_swir"].astype(int)

            scopes: list[tuple[str, str, np.ndarray]] = [
                ("overall", "all_stratified_samples", np.ones(len(sub_f), dtype=bool)),
                ("dataset", "fusioka_cv_test", (ds_col == "fusioka_cv_test").to_numpy()),
                ("dataset", "fusioka_seamlines", (ds_col == "fusioka_seamlines").to_numpy()),
                ("dataset", "calfire_review_233", (ds_col == "calfire_review_233").to_numpy()),
                ("fusioka_outcome", "TP", ((ds_col == "fusioka_cv_test") & (outcome_col == "TP")).to_numpy()),
                ("fusioka_outcome", "FP", ((ds_col == "fusioka_cv_test") & (outcome_col == "FP")).to_numpy()),
                ("fusioka_outcome", "FN", ((ds_col == "fusioka_cv_test") & (outcome_col == "FN")).to_numpy()),
                ("fusioka_outcome", "TN", ((ds_col == "fusioka_cv_test") & (outcome_col == "TN")).to_numpy()),
                (
                    "fusioka_fire_size",
                    "tiny_1_2px",
                    ((ds_col == "fusioka_cv_test") & (sub_f["y_gt"].astype(int) == 1) & (gt_sz_col == "tiny_1_2px")).to_numpy(),
                ),
                (
                    "fusioka_fire_size",
                    "small_3_10px",
                    ((ds_col == "fusioka_cv_test") & (sub_f["y_gt"].astype(int) == 1) & (gt_sz_col == "small_3_10px")).to_numpy(),
                ),
                (
                    "fusioka_fire_size",
                    "large_gt_10px",
                    ((ds_col == "fusioka_cv_test") & (sub_f["y_gt"].astype(int) == 1) & (gt_sz_col == "large_gt_10px")).to_numpy(),
                ),
                (
                    "saturation",
                    "fusioka_sat_swir_1",
                    ((ds_col == "fusioka_cv_test") & (sat_col == 1)).to_numpy(),
                ),
                (
                    "external_stratum",
                    "seamline_fp",
                    ((ds_col == "fusioka_seamlines") & (outcome_col == "seamline_fp")).to_numpy(),
                ),
                (
                    "external_stratum",
                    "calfire_review_pred_hand_pos",
                    ((ds_col == "calfire_review_233") & (outcome_col == "calfire_pred_hand_pos")).to_numpy(),
                ),
                (
                    "external_stratum",
                    "calfire_review_fp_hand_neg",
                    ((ds_col == "calfire_review_233") & (outcome_col == "calfire_fp_hand_neg")).to_numpy(),
                ),
                (
                    "external_stratum",
                    "calfire_review_sat_swir",
                    ((ds_col == "calfire_review_233") & (sat_col == 1)).to_numpy(),
                ),
            ]
            # Also include FP size strata
            for sbin in SIZE_BINS:
                scopes.append(
                    (
                        "fusioka_fp_size",
                        f"fp_{sbin}",
                        ((ds_col == "fusioka_cv_test") & (outcome_col == "FP") & (fp_sz_col == sbin)).to_numpy(),
                    )
                )

            abs_sv = np.abs(sv)
            total_abs_per_row = np.sum(abs_sv, axis=1)

            for scope_type, scope_val, mask in scopes:
                n_sc = int(np.count_nonzero(mask))
                if n_sc == 0:
                    continue
                sv_s = sv[mask]
                abs_s = abs_sv[mask]
                tot_abs_mean = float(np.mean(total_abs_per_row[mask]))

                # Group rows (explicit N/A for dl_spatial in M1, NEVER 0.0!)
                for gname in FEATURE_GROUPS:
                    if gname not in STAGE_APPLICABLE_GROUPS[stage]:
                        group_fold_rows.append(
                            {
                                "model_stage": stage,
                                "model_name": mname,
                                "gbdt_lib": lib,
                                "outer_fold": f,
                                "feature_group": gname,
                                "applicable": False,
                                "status": "N/A (not in M1 schema)",
                                "scope_type": scope_type,
                                "scope_value": scope_val,
                                "n_samples": n_sc,
                                "mean_signed_group_shap": None,
                                "mean_abs_group_net_shap": None,
                                "mean_sum_abs_feat_shap": None,
                                "share_of_total_abs_shap_pct": None,
                            }
                        )
                    else:
                        idxs = group_col_idx[gname]
                        g_signed = np.sum(sv_s[:, idxs], axis=1)
                        g_sum_abs = np.sum(abs_s[:, idxs], axis=1)
                        mean_g_sum_abs = float(np.mean(g_sum_abs))
                        share = (100.0 * mean_g_sum_abs / tot_abs_mean) if tot_abs_mean > 0.0 else None
                        group_fold_rows.append(
                            {
                                "model_stage": stage,
                                "model_name": mname,
                                "gbdt_lib": lib,
                                "outer_fold": f,
                                "feature_group": gname,
                                "applicable": True,
                                "status": "applicable",
                                "scope_type": scope_type,
                                "scope_value": scope_val,
                                "n_samples": n_sc,
                                "mean_signed_group_shap": float(np.mean(g_signed)),
                                "mean_abs_group_net_shap": float(np.mean(np.abs(g_signed))),
                                "mean_sum_abs_feat_shap": mean_g_sum_abs,
                                "share_of_total_abs_shap_pct": share,
                            }
                        )

                # Individual feature rows across all 18 canonical features
                for f_ord, fname in enumerate(M4_FEATURE_NAMES):
                    f_grp = next(g for g, fs in GROUP_TO_FEATURES.items() if fname in fs)
                    if fname not in cols_stage:
                        feat_fold_rows.append(
                            {
                                "model_stage": stage,
                                "model_name": mname,
                                "gbdt_lib": lib,
                                "outer_fold": f,
                                "feature_group": f_grp,
                                "feature_order_index": f_ord,
                                "feature_name": fname,
                                "applicable": False,
                                "status": "N/A (not in M1 schema)",
                                "scope_type": scope_type,
                                "scope_value": scope_val,
                                "n_samples": n_sc,
                                "mean_abs_shap": None,
                                "mean_signed_shap": None,
                                "share_of_total_abs_shap_pct": None,
                            }
                        )
                    else:
                        j = cols_stage.index(fname)
                        m_abs = float(np.mean(abs_s[:, j]))
                        m_sig = float(np.mean(sv_s[:, j]))
                        share_f = (100.0 * m_abs / tot_abs_mean) if tot_abs_mean > 0.0 else None
                        feat_fold_rows.append(
                            {
                                "model_stage": stage,
                                "model_name": mname,
                                "gbdt_lib": lib,
                                "outer_fold": f,
                                "feature_group": f_grp,
                                "feature_order_index": f_ord,
                                "feature_name": fname,
                                "applicable": True,
                                "status": "applicable",
                                "scope_type": scope_type,
                                "scope_value": scope_val,
                                "n_samples": n_sc,
                                "mean_abs_shap": m_abs,
                                "mean_signed_shap": m_sig,
                                "share_of_total_abs_shap_pct": share_f,
                            }
                        )

            del model_obj
            gc.collect()

    additivity_df = pd.DataFrame(additivity_rows)
    group_fold_df = pd.DataFrame(group_fold_rows)
    feat_fold_df = pd.DataFrame(feat_fold_rows)
    return additivity_df, group_fold_df, feat_fold_df, pooled_store


def _summarize_group_treeshap(group_fold_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grp_cols = [
        "model_stage",
        "model_name",
        "gbdt_lib",
        "feature_group",
        "applicable",
        "status",
        "scope_type",
        "scope_value",
    ]
    for keys, sub in group_fold_df.groupby(grp_cols, dropna=False, sort=False):
        row = dict(zip(grp_cols, keys))
        row["n_folds"] = int(sub["outer_fold"].nunique())
        row["n_samples_total"] = int(sub["n_samples"].sum())
        if not bool(row["applicable"]):
            row["mean_signed_group_shap_mean"] = None
            row["mean_signed_group_shap_std"] = None
            row["mean_abs_group_net_shap_mean"] = None
            row["mean_abs_group_net_shap_std"] = None
            row["mean_sum_abs_feat_shap_mean"] = None
            row["mean_sum_abs_feat_shap_std"] = None
            row["share_of_total_abs_shap_pct_mean"] = None
            row["share_of_total_abs_shap_pct_std"] = None
            row["note"] = "Not applicable in M1 (no dl_spatial features; never reported as zero)"
        else:
            for mc in (
                "mean_signed_group_shap",
                "mean_abs_group_net_shap",
                "mean_sum_abs_feat_shap",
                "share_of_total_abs_shap_pct",
            ):
                vals = pd.to_numeric(sub[mc], errors="coerce").dropna().to_numpy(dtype=np.float64)
                row[f"{mc}_mean"] = float(np.mean(vals)) if vals.size > 0 else None
                row[f"{mc}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else (0.0 if vals.size == 1 else None)
            row["note"] = "TreeSHAP tree_path_dependent raw log-odds"
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_feature_treeshap(feat_fold_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grp_cols = [
        "model_stage",
        "model_name",
        "gbdt_lib",
        "feature_group",
        "feature_order_index",
        "feature_name",
        "applicable",
        "status",
        "scope_type",
        "scope_value",
    ]
    for keys, sub in feat_fold_df.groupby(grp_cols, dropna=False, sort=False):
        row = dict(zip(grp_cols, keys))
        row["n_folds"] = int(sub["outer_fold"].nunique())
        row["n_samples_total"] = int(sub["n_samples"].sum())
        if not bool(row["applicable"]):
            row["mean_abs_shap_fold_mean"] = None
            row["mean_abs_shap_fold_std"] = None
            row["mean_signed_shap_fold_mean"] = None
            row["mean_signed_shap_fold_std"] = None
            row["share_of_total_abs_shap_pct_mean"] = None
            row["note"] = "Not applicable in M1 (never zero)"
        else:
            for mc, out_prefix in (
                ("mean_abs_shap", "mean_abs_shap_fold"),
                ("mean_signed_shap", "mean_signed_shap_fold"),
            ):
                vals = pd.to_numeric(sub[mc], errors="coerce").dropna().to_numpy(dtype=np.float64)
                row[f"{out_prefix}_mean"] = float(np.mean(vals)) if vals.size > 0 else None
                row[f"{out_prefix}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else (0.0 if vals.size == 1 else None)
            s_vals = pd.to_numeric(sub["share_of_total_abs_shap_pct"], errors="coerce").dropna().to_numpy(dtype=np.float64)
            row["share_of_total_abs_shap_pct_mean"] = float(np.mean(s_vals)) if s_vals.size > 0 else None
            row["note"] = "TreeSHAP tree_path_dependent raw log-odds"
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_logo_ablation(logo_fold_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grp_cols = ["model_stage", "base_model_name", "gbdt_lib", "dropped_group", "retained_groups", "n_features_retained", "retained_features"]
    for keys, sub in logo_fold_df.groupby(grp_cols, dropna=False, sort=False):
        row = dict(zip(grp_cols, keys))
        row["applicable"] = True
        row["status"] = "evaluated"
        row["n_folds"] = int(len(sub))
        for col in (
            "base_pr_auc",
            "ablated_pr_auc",
            "delta_pr_auc",
            "drop_pr_auc",
            "base_micro_f1",
            "ablated_micro_f1",
            "delta_micro_f1",
            "base_scene_macro_f1",
            "ablated_scene_macro_f1",
            "delta_scene_macro_f1",
            "base_iou_tiny_1_2px",
            "ablated_iou_tiny_1_2px",
            "delta_iou_tiny_1_2px",
            "tuned_n_trees",
            "threshold",
        ):
            vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals)) if vals.size > 0 else None
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else (0.0 if vals.size == 1 else None)
        row["note"] = "Retrained strictly on outer_train; delta = ablated - base; drop = base - ablated"
        rows.append(row)

    # Explicit N/A rows for M1 dl_spatial so reporting never omits or zeroes it
    for stage, mname, lib, _ in MATCHED_MODEL_SPECS:
        if stage != "M1":
            continue
        rows.append(
            {
                "model_stage": "M1",
                "base_model_name": mname,
                "gbdt_lib": lib,
                "dropped_group": "dl_spatial",
                "retained_groups": "swir_physics,local_contrast_texture",
                "n_features_retained": 13,
                "retained_features": ",".join(M1_FEATURE_NAMES),
                "applicable": False,
                "status": "N/A (dl_spatial not in M1)",
                "n_folds": 5,
                "note": "Not applicable in M1 (no dl_spatial features; never zero)",
            }
        )
    return pd.DataFrame(rows)


def compute_collinearity_disclosure(
    samples_df: pd.DataFrame,
    prov: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify cross-group collinearity (dl_spatial vs. swir_physics / local_contrast_texture)."""
    m4_cols = list(prov["schema"]["M4"])
    dl_cols = list(DL_SPATIAL_FEATURES)
    phys_cols = list(SWIR_PHYSICS_FEATURES) + list(LOCAL_CONTRAST_TEXTURE_FEATURES)

    if "in_sample_M4_lightgbm" in samples_df.columns and "in_sample_M4_xgboost" in samples_df.columns:
        m4_mask = samples_df["in_sample_M4_lightgbm"].astype(bool) | samples_df["in_sample_M4_xgboost"].astype(bool)
        df_m4_held = samples_df[m4_mask]
    else:
        df_m4_held = samples_df
    subsets: list[tuple[str, str, pd.DataFrame]] = [
        ("held_out_all_m4", "4model_ensemble_handoff", df_m4_held),
        ("held_out_fusioka_cv_test", "4model_ensemble_handoff", samples_df[samples_df["dataset"] == "fusioka_cv_test"]),
        ("held_out_seamlines", "4model_ensemble_handoff", samples_df[samples_df["dataset"] == "fusioka_seamlines"]),
        ("held_out_calfire_review_233", "4model_ensemble_handoff", samples_df[samples_df["dataset"] == "calfire_review_233"]),
    ]

    # Add outer_train OOF Parquet sample (sampled cleanly across all 5 folds)
    tr_frames: list[pd.DataFrame] = []
    for f in sorted(int(k) for k in prov["folds"].keys()):
        df_tr = pd.read_parquet(prov["folds"][f]["m4_train_parquet"], columns=m4_cols)
        if len(df_tr) > 4000:
            df_tr = df_tr.sample(n=4000, random_state=int(prov["seed"]) + f)
        tr_frames.append(df_tr)
    if tr_frames:
        subsets.append(("outer_train_d03_oof_sampled", "single_inner_model_oof", pd.concat(tr_frames, ignore_index=True)))

    pair_rows: list[dict[str, Any]] = []
    r2_rows: list[dict[str, Any]] = []

    for scope_name, dl_src, df_sub in subsets:
        if len(df_sub) < 10:
            continue
        X_dl = df_sub[dl_cols].to_numpy(dtype=np.float64)
        X_ph = df_sub[phys_cols].to_numpy(dtype=np.float64)

        for i_d, dname in enumerate(dl_cols):
            vd = X_dl[:, i_d]
            std_d = float(np.std(vd))
            for i_p, pname in enumerate(phys_cols):
                vp = X_ph[:, i_p]
                std_p = float(np.std(vp))
                p_grp = "swir_physics" if pname in SWIR_PHYSICS_FEATURES else "local_contrast_texture"
                if std_d < 1e-12 or std_p < 1e-12:
                    pear = np.nan
                    spear = np.nan
                else:
                    pear = float(np.corrcoef(vd, vp)[0, 1])
                    spear = float(spearmanr(vd, vp).statistic)
                pair_rows.append(
                    {
                        "scope": scope_name,
                        "dl_feature_source": dl_src,
                        "n_rows": int(len(df_sub)),
                        "dl_feature": dname,
                        "other_group": p_grp,
                        "other_feature": pname,
                        "pearson_r": pear,
                        "abs_pearson_r": None if np.isnan(pear) else abs(pear),
                        "spearman_rho": spear,
                        "abs_spearman_rho": None if np.isnan(spear) else abs(spear),
                    }
                )

        # Cross-group OLS R^2 & VIF predicting each dl_spatial feature from the 13 physics+texture cols
        ph_std = np.std(X_ph, axis=0)
        keep_ph = ph_std > 1e-12
        X_ph_clean = X_ph[:, keep_ph]
        if X_ph_clean.shape[1] > 0:
            X_ph_z = (X_ph_clean - X_ph_clean.mean(axis=0)) / ph_std[keep_ph]
            X_design = np.column_stack([np.ones(len(X_ph_z)), X_ph_z])
            for i_d, dname in enumerate(dl_cols):
                y_d = X_dl[:, i_d]
                y_std = float(np.std(y_d))
                if y_std < 1e-12:
                    r2 = 0.0
                else:
                    coef, *_ = np.linalg.lstsq(X_design, y_d, rcond=None)
                    pred = X_design @ coef
                    ss_res = float(np.sum((y_d - pred) ** 2))
                    ss_tot = float(np.sum((y_d - np.mean(y_d)) ** 2))
                    r2 = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0)) if ss_tot > 0 else 0.0
                vif = float(1.0 / max(1.0 - r2, 1e-6))
                r2_rows.append(
                    {
                        "scope": scope_name,
                        "dl_feature_source": dl_src,
                        "n_rows": int(len(df_sub)),
                        "target_dl_feature": dname,
                        "predictor_set": "swir_physics_plus_local_contrast_13",
                        "ols_r2": r2,
                        "cross_group_vif": vif,
                    }
                )

    return pd.DataFrame(pair_rows), pd.DataFrame(r2_rows)


def generate_phase6_figures(
    *,
    group_summary_df: pd.DataFrame,
    feat_summary_df: pd.DataFrame,
    logo_summary_df: pd.DataFrame,
    collinearity_pairs_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate compact publication-quality Phase 6 M5b figures under outputs/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Figure 1: Grouped TreeSHAP M1 vs M4 + Top Features + Critical Strata
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=200)

    # Panel A: Grouped Share (%) overall
    ax = axes[0]
    ov = group_summary_df[
        (group_summary_df["scope_type"] == "overall") & (group_summary_df["scope_value"] == "all_stratified_samples")
    ].copy()
    models_ord = [
        ("M1", "lightgbm", "M1 LGBM\n(dl=N/A)"),
        ("M1", "xgboost", "M1 XGB\n(dl=N/A)"),
        ("M4", "lightgbm", "M4 LGBM"),
        ("M4", "xgboost", "M4 XGB"),
    ]
    x = np.arange(len(models_ord))
    g_colors = {
        "dl_spatial": "#4285f4",
        "swir_physics": "#ea4335",
        "local_contrast_texture": "#34a853",
    }
    g_labels = {
        "dl_spatial": "dl_spatial (5 feats; M1=N/A)",
        "swir_physics": "swir_physics (8 feats)",
        "local_contrast_texture": "local_contrast_texture (5 feats)",
    }
    bottom = np.zeros(len(models_ord), dtype=np.float64)
    for gname in FEATURE_GROUPS:
        vals = []
        for stg, lib, _ in models_ord:
            sub = ov[(ov["model_stage"] == stg) & (ov["gbdt_lib"] == lib) & (ov["feature_group"] == gname)]
            if sub.empty or not bool(sub.iloc[0]["applicable"]):
                vals.append(0.0)
            else:
                vals.append(float(sub.iloc[0]["share_of_total_abs_shap_pct_mean"]))
        v_arr = np.asarray(vals, dtype=np.float64)
        ax.bar(x, v_arr, bottom=bottom, label=g_labels[gname], color=g_colors[gname], edgecolor="#202124", linewidth=0.6)
        for xi, v in enumerate(v_arr):
            if v >= 6.0:
                ax.text(xi, bottom[xi] + v / 2.0, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottom += v_arr
    ax.set_xticks(x)
    ax.set_xticklabels([m[2] for m in models_ord], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of Total |TreeSHAP| (%)")
    ax.set_title("A. Grouped TreeSHAP Attribution Share\n(Matched Phase 3 M1 vs. M4; dl_spatial N/A in M1)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: Top Features in M4 vs M1 (LightGBM)
    ax = axes[1]
    fov = feat_summary_df[
        (feat_summary_df["scope_type"] == "overall")
        & (feat_summary_df["scope_value"] == "all_stratified_samples")
        & (feat_summary_df["gbdt_lib"] == "lightgbm")
    ].copy()
    m4_top = (
        fov[(fov["model_stage"] == "M4") & (fov["applicable"])]
        .sort_values("mean_abs_shap_fold_mean", ascending=True)
        .tail(10)
    )
    top_names = m4_top["feature_name"].tolist()
    y_pos = np.arange(len(top_names))
    m1_vals = []
    m4_vals = m4_top["mean_abs_shap_fold_mean"].to_numpy(dtype=np.float64)
    for fn in top_names:
        r1 = fov[(fov["model_stage"] == "M1") & (fov["feature_name"] == fn)]
        if r1.empty or not bool(r1.iloc[0]["applicable"]):
            m1_vals.append(np.nan)
        else:
            m1_vals.append(float(r1.iloc[0]["mean_abs_shap_fold_mean"]))
    h = 0.36
    ax.barh(y_pos + h / 2, m4_vals, height=h, color="#138a8a", label="M4 LightGBM", edgecolor="#202124", linewidth=0.5)
    m1_plot = np.nan_to_num(np.asarray(m1_vals, dtype=np.float64), nan=0.0)
    na_x = 0.015 * max(float(np.max(m4_vals)) if m4_vals.size else 1.0, 1e-3)
    for yi, v_raw in enumerate(m1_vals):
        if np.isnan(v_raw):
            ax.text(na_x, yi - h / 2, "N/A (M1)", va="center", ha="left", fontsize=7, color="#5f6368", style="italic")
        else:
            ax.barh(yi - h / 2, v_raw, height=h, color="#2980b9", edgecolor="#202124", linewidth=0.5)
    ax.barh([], [], height=h, color="#2980b9", label="M1 LightGBM (N/A for dl_spatial)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=8)
    ax.set_xlabel("Mean |TreeSHAP| (Log-Odds)")
    ax.set_title("B. Top-10 Features (M4 vs. M1 LightGBM)\n(Residual Physics Retained Alongside DL)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    # Panel C: Critical Strata Group Shares in M4 LightGBM
    ax = axes[2]
    strata_defs = [
        ("fusioka_fire_size", "tiny_1_2px", "Tiny\n1-2px"),
        ("fusioka_fire_size", "large_gt_10px", "Large\n>10px"),
        ("saturation", "fusioka_sat_swir_1", "Sat SWIR\n(Fusioka)"),
        ("fusioka_outcome", "FP", "Fusioka\nFP"),
        ("external_stratum", "seamline_fp", "Seamlines\nFP"),
        ("external_stratum", "calfire_review_fp_hand_neg", "CalFire\nRev FP"),
        ("external_stratum", "calfire_review_sat_swir", "CalFire\nSat SWIR"),
    ]
    m4_st = group_summary_df[
        (group_summary_df["model_stage"] == "M4") & (group_summary_df["gbdt_lib"] == "lightgbm")
    ]
    x3 = np.arange(len(strata_defs))
    bot3 = np.zeros(len(strata_defs), dtype=np.float64)
    for gname in FEATURE_GROUPS:
        vals3 = []
        for stype, sval, _ in strata_defs:
            sub = m4_st[(m4_st["scope_type"] == stype) & (m4_st["scope_value"] == sval) & (m4_st["feature_group"] == gname)]
            vals3.append(float(sub.iloc[0]["share_of_total_abs_shap_pct_mean"]) if len(sub) else 0.0)
        v3 = np.asarray(vals3, dtype=np.float64)
        ax.bar(x3, v3, bottom=bot3, color=g_colors[gname], label=gname, edgecolor="#202124", linewidth=0.5)
        bot3 += v3
    ax.set_xticks(x3)
    ax.set_xticklabels([s[2] for s in strata_defs], fontsize=7.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Group |TreeSHAP| Share (%)")
    ax.set_title("C. M4 LightGBM Group Share by Stratum\n(Tiny Fires, Saturated Cores & OOD FPs)", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    out1 = figures_dir / "phase6_m5b_treeshap_m1_vs_m4.png"
    tmp1 = out1.with_name(f".{out1.name}.tmp.png")
    fig.savefig(tmp1, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp1, out1)
    written.append(out1)

    # Figure 2: Leave-One-Group-Out ΔPR-AUC, ΔTiny IoU, and Cross-Group Collinearity Heatmap
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=200)

    # Panel A: LOGO ΔPR-AUC (ablated - full; negative = dropping group harms PR-AUC)
    ax = axes[0]
    logo_app = logo_summary_df[logo_summary_df["applicable"].astype(bool)].copy()
    bar_specs = [
        ("M1", "lightgbm", "swir_physics", "M1 LGB\n-swir"),
        ("M1", "lightgbm", "local_contrast_texture", "M1 LGB\n-tex"),
        ("M1", "xgboost", "swir_physics", "M1 XGB\n-swir"),
        ("M1", "xgboost", "local_contrast_texture", "M1 XGB\n-tex"),
        ("M4", "lightgbm", "dl_spatial", "M4 LGB\n-dl"),
        ("M4", "lightgbm", "swir_physics", "M4 LGB\n-swir"),
        ("M4", "lightgbm", "local_contrast_texture", "M4 LGB\n-tex"),
        ("M4", "xgboost", "dl_spatial", "M4 XGB\n-dl"),
        ("M4", "xgboost", "swir_physics", "M4 XGB\n-swir"),
        ("M4", "xgboost", "local_contrast_texture", "M4 XGB\n-tex"),
    ]
    d_means, d_stds, b_colors, b_labels = [], [], [], []
    for stg, lib, grp, lbl in bar_specs:
        sub = logo_app[(logo_app["model_stage"] == stg) & (logo_app["gbdt_lib"] == lib) & (logo_app["dropped_group"] == grp)]
        d_means.append(float(sub.iloc[0]["delta_pr_auc_mean"]) if len(sub) else 0.0)
        d_stds.append(float(sub.iloc[0]["delta_pr_auc_std"]) if len(sub) else 0.0)
        b_colors.append(g_colors[grp])
        b_labels.append(lbl)
    xa = np.arange(len(bar_specs))
    ax.bar(xa, d_means, yerr=d_stds, capsize=2.5, color=b_colors, edgecolor="#202124", linewidth=0.5)
    ax.axhline(0.0, color="#202124", linewidth=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels(b_labels, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("ΔPR-AUC (Ablated − Full)")
    ax.set_title("A. Leave-One-Group-Out ΔPR-AUC (5-Fold)\n(Negative = Dropping Group Hurts Held-Out PR-AUC)", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: LOGO ΔTiny (1-2 px) IoU
    ax = axes[1]
    t_means, t_stds = [], []
    for stg, lib, grp, _ in bar_specs:
        sub = logo_app[(logo_app["model_stage"] == stg) & (logo_app["gbdt_lib"] == lib) & (logo_app["dropped_group"] == grp)]
        val = sub.iloc[0]["delta_iou_tiny_1_2px_mean"] if len(sub) else np.nan
        err = sub.iloc[0]["delta_iou_tiny_1_2px_std"] if len(sub) else 0.0
        t_means.append(0.0 if pd.isna(val) else float(val))
        t_stds.append(0.0 if pd.isna(err) else float(err))
    ax.bar(xa, t_means, yerr=t_stds, capsize=2.5, color=b_colors, edgecolor="#202124", linewidth=0.5)
    ax.axhline(0.0, color="#202124", linewidth=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels(b_labels, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("ΔTiny IoU (1–2 px) (Ablated − Full)")
    ax.set_title("B. Leave-One-Group-Out ΔTiny (1–2 px) IoU\n(Impact on Single/Double-Pixel Fire Cores)", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel C: Cross-Group Spearman Correlation Heatmap (dl_spatial vs 13 Physics+Texture)
    ax = axes[2]
    hm_src = collinearity_pairs_df[collinearity_pairs_df["scope"] == "held_out_fusioka_cv_test"]
    if hm_src.empty:
        hm_src = collinearity_pairs_df[collinearity_pairs_df["scope"] == "held_out_all_m4"]
    dl_list = list(DL_SPATIAL_FEATURES)
    phys_list = list(SWIR_PHYSICS_FEATURES) + list(LOCAL_CONTRAST_TEXTURE_FEATURES)
    mat = np.zeros((len(phys_list), len(dl_list)), dtype=np.float64)
    for i_p, pn in enumerate(phys_list):
        for i_d, dn in enumerate(dl_list):
            sub = hm_src[(hm_src["other_feature"] == pn) & (hm_src["dl_feature"] == dn)]
            mat[i_p, i_d] = 0.0 if (sub.empty or pd.isna(sub.iloc[0]["spearman_rho"])) else float(sub.iloc[0]["spearman_rho"])
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(dl_list)))
    ax.set_xticklabels(dl_list, rotation=35, ha="right", fontsize=7.5)
    ax.set_yticks(np.arange(len(phys_list)))
    ax.set_yticklabels(phys_list, fontsize=7.5)
    ax.axhline(len(SWIR_PHYSICS_FEATURES) - 0.5, color="#202124", linewidth=1.2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman ρ", fontsize=8)
    ax.set_title("C. Cross-Group Collinearity (Fusioka Held-Out)\n(dl_spatial vs. SWIR Physics & Local Contrast)", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    out2 = figures_dir / "phase6_m5b_logo_ablation_and_collinearity.png"
    tmp2 = out2.with_name(f".{out2.name}.tmp.png")
    fig.savefig(tmp2, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp2, out2)
    written.append(out2)

    return written


def _log_phase6_registry_runs(
    *,
    db_path: Path,
    prov: dict[str, Any],
    logo_fold_df: pd.DataFrame,
    group_summary_df: pd.DataFrame,
    root: Path,
) -> dict[str, int]:
    """Log completed M5b TreeSHAP audit runs and LOGO ablation runs into SQLite active_fire_registry.db."""
    hw = inspect_hardware(repo_root=root)
    hw_profile = str(hw.hardware_profile)
    cfg_m5_hash = str(prov["config_hashes"]["M5"])
    seed = int(prov["seed"])
    split_manifest_id = str(prov["split_manifest_id"])
    created_at = utc_now_iso()

    conn = init_registry(db_path)
    n_treeshap_runs = 0
    n_logo_runs = 0
    try:
        for f in sorted(int(k) for k in prov["folds"].keys()):
            fmeta = prov["folds"][f]
            for stage, mname, lib, mkey in MATCHED_MODEL_SPECS:
                mi = fmeta["models"][mkey]
                pm = mi["phase3_metrics"]
                db_r = mi["db_row"]
                rid = f"m5b_treeshap_{stage.lower()}_{lib}_fold{f}_{cfg_m5_hash[:8]}"
                upsert_experiment_run(
                    conn,
                    {
                        "run_id": rid,
                        "model_stage": "M5",
                        "model_name": f"m5b_treeshap_{mname}",
                        "outer_fold": f,
                        "status": "completed",
                        "config_hash": cfg_m5_hash,
                        "seed": seed,
                        "hardware_profile": hw_profile,
                        "split_manifest_id": split_manifest_id,
                        "metric_contract_version": METRIC_CONTRACT_VERSION,
                        "threshold": float(pm["threshold"]),
                        "threshold_selection_method": "phase3_matched_treeshap_tree_path_dependent",
                        "tuning_split": "outer_train",
                        "micro_precision": float(pm["micro_precision"]),
                        "micro_recall": float(pm["micro_recall"]),
                        "micro_f1": float(pm["micro_f1"]),
                        "micro_iou": float(pm["micro_iou"]),
                        "scene_macro_f1": float(pm["scene_macro_f1"]),
                        "scene_macro_iou": float(pm["scene_macro_iou"]),
                        "pr_auc": float(pm["pr_auc"]),
                        "iou_tiny_1_2px": None if pd.isna(pm.get("iou_tiny_1_2px")) else float(pm["iou_tiny_1_2px"]),
                        "iou_small_3_10px": None if pd.isna(pm.get("iou_small_3_10px")) else float(pm["iou_small_3_10px"]),
                        "iou_large_gt_10px": None if pd.isna(pm.get("iou_large_gt_10px")) else float(pm["iou_large_gt_10px"]),
                        "seamline_fp_rate": db_r.get("seamline_fp_rate"),
                        "calfire_rule_mask_f1": db_r.get("calfire_rule_mask_f1"),
                        "calfire_rule_mask_iou": db_r.get("calfire_rule_mask_iou"),
                        "calfire_review_chip_agreement": db_r.get("calfire_review_chip_agreement"),
                        "calfire_review_component_agreement": db_r.get("calfire_review_component_agreement"),
                        "artifact_path": "outputs/tables/phase6_m5b_treeshap_group_summary.csv",
                        "created_at": created_at,
                    },
                )
                n_treeshap_runs += 1

        for _, row in logo_fold_df.iterrows():
            f = int(row["outer_fold"])
            stg = str(row["model_stage"]).lower()
            lib = str(row["gbdt_lib"])
            drp = str(row["dropped_group"])
            rid = f"m5b_logo_{stg}_drop_{drp}_{lib}_fold{f}_{cfg_m5_hash[:8]}"
            upsert_experiment_run(
                conn,
                {
                    "run_id": rid,
                    "model_stage": "M5",
                    "model_name": f"m5b_logo_{stg}_drop_{drp}_{lib}",
                    "outer_fold": f,
                    "status": "completed",
                    "config_hash": cfg_m5_hash,
                    "seed": seed,
                    "hardware_profile": hw_profile,
                    "split_manifest_id": split_manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "threshold": float(row["threshold"]),
                    "threshold_selection_method": "inner_cluster_4fold_oof_ht_scene_macro_f1_logo",
                    "tuning_split": "outer_train",
                    "micro_precision": float(row["ablated_micro_precision"]),
                    "micro_recall": float(row["ablated_micro_recall"]),
                    "micro_f1": float(row["ablated_micro_f1"]),
                    "micro_iou": float(row["ablated_micro_iou"]),
                    "scene_macro_f1": float(row["ablated_scene_macro_f1"]),
                    "scene_macro_iou": float(row["ablated_scene_macro_iou"]),
                    "pr_auc": float(row["ablated_pr_auc"]),
                    "iou_tiny_1_2px": None if pd.isna(row["ablated_iou_tiny_1_2px"]) else float(row["ablated_iou_tiny_1_2px"]),
                    "iou_small_3_10px": None if pd.isna(row["ablated_iou_small_3_10px"]) else float(row["ablated_iou_small_3_10px"]),
                    "iou_large_gt_10px": None if pd.isna(row["ablated_iou_large_gt_10px"]) else float(row["ablated_iou_large_gt_10px"]),
                    "seamline_fp_rate": None,
                    "calfire_rule_mask_f1": None,
                    "calfire_rule_mask_iou": None,
                    "calfire_review_chip_agreement": None,
                    "calfire_review_component_agreement": None,
                    "artifact_path": "outputs/tables/phase6_m5b_logo_ablation_fold.csv",
                    "created_at": created_at,
                },
            )
            n_logo_runs += 1

        reg_audit = audit_registry(conn, repo_root=root, require_empty_normalization_stats=False)
    finally:
        conn.close()
    return {"treeshap_runs_logged": n_treeshap_runs, "logo_runs_logged": n_logo_runs, "registry_audit": reg_audit}


def run_phase6_m5b(
    *,
    root: Path = REPO_ROOT,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    db_path: Path | None = None,
    eval_batch_size: int = 16,
    use_cuda: bool = True,
    xgb_fit_device: str = "cpu",
    min_samples_per_model: int = DEFAULT_MIN_SAMPLES_PER_MODEL,
    additivity_atol: float = DEFAULT_ADDITIVITY_ATOL,
    expected_seamlines_count: int = SEAMLINES_EXPECTED_PATCHES,
    expected_calfire_test_count: int = CALFIRE_TEST_EXPECTED_CHIPS,
    expected_calfire_review_count: int = CALFIRE_REVIEW_EXPECTED_CHIPS,
    quotas: dict[str, int] | None = None,
    update_registry: bool = True,
) -> dict[str, Any]:
    """Execute complete Phase 6 M5b grouped TreeSHAP, LOGO ablation, collinearity audit, and reporting."""
    root = Path(root)
    t_start = time.monotonic()
    prov = verify_phase6_provenance(
        root=root,
        folds=folds,
        db_path=db_path,
        require_seamlines=True,
        require_calfire=True,
        expected_seamlines_count=expected_seamlines_count,
        expected_calfire_test_count=expected_calfire_test_count,
        expected_calfire_review_count=expected_calfire_review_count,
    )
    cfg_base = prov["cfg_base"]
    tables_dir = resolve_repo_path(cfg_base["paths"]["tables_dir"], repo_root=root)
    features_dir = resolve_repo_path(cfg_base["paths"]["features_dir"], repo_root=root)
    figures_dir = resolve_repo_path(cfg_base["paths"]["figures_dir"], repo_root=root)
    logs_dir = resolve_repo_path(cfg_base["paths"]["logs_dir"], repo_root=root)
    outputs_dir = resolve_repo_path(cfg_base["paths"]["outputs_dir"], repo_root=root)
    resolved_db = db_path or resolve_repo_path(cfg_base["paths"]["registry_db"], repo_root=root)

    default_quotas = {
        "tp_tiny_1_2px": 350,
        "tp_small_3_10px": 250,
        "tp_large_gt_10px": 250,
        "fn_all": 450,
        "sat_swir_1": 380,
        "fp_tiny_1_2px": 140,
        "fp_small_3_10px": 140,
        "fp_large_gt_10px": 140,
        "tn_hard_clutter": 250,
        "tn_ordinary_bg": 250,
        "seamline_fp_sat": 100,
        "seamline_fp_tiny": 200,
        "seamline_fp_small": 160,
        "seamline_fp_large": 100,
        "seamline_tn_hard": 150,
        "seamline_tn_ord": 100,
        "calfire_review_pred_hand_pos": 220,
        "calfire_review_fp_hand_neg": 220,
        "calfire_review_sat_swir": 180,
        "calfire_review_bg_hand_neg": 150,
    }
    if quotas:
        default_quotas.update({k: int(v) for k, v in quotas.items()})

    ablation_specs = build_logo_ablation_specs(prov["schema"])
    tmp_root = features_dir / "_tmp_m5b"
    tmp_root.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "phase6_m5b.log"
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        line = f"[{utc_now_iso()}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    _log(
        f"Starting Phase 6 M5b (folds={list(folds)}, min_samples_per_model={min_samples_per_model}, "
        f"atol={additivity_atol}, xgb_fit_device={xgb_fit_device})"
    )

    logo_all_rows: list[dict[str, Any]] = []
    manifest_all_rows: list[dict[str, Any]] = []
    fold_samples_frames: list[pd.DataFrame] = []

    try:
        for f in folds:
            f_int = int(f)
            tmp_fold = tmp_root / f"fold{f_int}"
            tmp_fold.mkdir(parents=True, exist_ok=True)
            try:
                f_res = _evaluate_and_sample_fold(
                    outer_fold=f_int,
                    prov=prov,
                    ablation_specs=ablation_specs,
                    repo_root=root,
                    eval_batch_size=eval_batch_size,
                    use_cuda=use_cuda,
                    xgb_fit_device=xgb_fit_device,
                    tmp_fold_dir=tmp_fold,
                    quotas=default_quotas,
                )
            finally:
                shutil.rmtree(tmp_fold, ignore_errors=True)

            logo_all_rows.extend(f_res["logo_fold_rows"])
            manifest_all_rows.extend(f_res["sampling_manifest_rows"])
            fold_samples_frames.append(f_res["samples_df"])
            _log(
                f"Fold {f_int} finished in {f_res['elapsed_sec']:.1f}s | "
                f"unique_samples={len(f_res['samples_df'])} | logo_rows={len(f_res['logo_fold_rows'])}"
            )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    samples_df = pd.concat(fold_samples_frames, ignore_index=True)
    for _, _, _, mkey in MATCHED_MODEL_SPECS:
        n_m = int(samples_df[f"in_sample_{mkey}"].astype(bool).sum())
        if n_m < int(min_samples_per_model):
            raise RuntimeError(
                f"Explanation sample count for {mkey} is {n_m} < required minimum {min_samples_per_model}"
            )
    _log(
        "Explanation sample counts verified: "
        + ", ".join(f"{mk}={int(samples_df[f'in_sample_{mk}'].sum())}" for _, _, _, mk in MATCHED_MODEL_SPECS)
    )

    # Save regenerable explanation sample Parquet under data/features/ (<2 GB cache)
    samples_pq = features_dir / "phase6_m5b_explanation_samples.parquet"
    tmp_pq = samples_pq.with_suffix(".parquet.tmp")
    samples_df.to_parquet(tmp_pq, index=False, compression="zstd")
    os.replace(tmp_pq, samples_pq)

    # Compute TreeSHAP & strictly assert additivity <= 1e-4
    additivity_df, group_fold_df, feat_fold_df, pooled_store = _compute_treeshap_and_residuals_for_samples(
        samples_df=samples_df, prov=prov, root=root, additivity_atol=additivity_atol
    )
    max_res_global = float(additivity_df["max_abs_residual"].max())
    if not np.isfinite(max_res_global) or max_res_global > float(additivity_atol):
        raise AssertionError(f"Global TreeSHAP additivity failure: {max_res_global:.6e} > {additivity_atol}")
    _log(f"TreeSHAP additivity verified across all folds/models: global max_abs_residual={max_res_global:.3e} <= {additivity_atol:.1e}")

    group_summary_df = _summarize_group_treeshap(group_fold_df)
    feat_summary_df = _summarize_feature_treeshap(feat_fold_df)

    logo_fold_df = pd.DataFrame(logo_all_rows)
    logo_summary_df = _summarize_logo_ablation(logo_fold_df)

    col_pairs_df, col_r2_df = compute_collinearity_disclosure(samples_df, prov)
    col_r2_summary = (
        col_r2_df.sort_values(["scope", "ols_r2"], ascending=[True, False]).reset_index(drop=True)
        if not col_r2_df.empty
        else col_r2_df
    )

    manifest_df = pd.DataFrame(manifest_all_rows)

    # Export compact CSV tables under outputs/tables/
    p_sample_manifest = tables_dir / "phase6_m5b_sample_manifest.csv"
    p_additivity = tables_dir / "phase6_m5b_additivity_residuals.csv"
    p_group_fold = tables_dir / "phase6_m5b_treeshap_group_fold.csv"
    p_group_sum = tables_dir / "phase6_m5b_treeshap_group_summary.csv"
    p_feat_sum = tables_dir / "phase6_m5b_treeshap_feature_summary.csv"
    p_logo_fold = tables_dir / "phase6_m5b_logo_ablation_fold.csv"
    p_logo_sum = tables_dir / "phase6_m5b_logo_ablation_summary.csv"
    p_col_pairs = tables_dir / "phase6_m5b_collinearity_disclosure.csv"
    p_col_r2 = tables_dir / "phase6_m5b_collinearity_r2_vif.csv"

    _atomic_write_csv(manifest_df, p_sample_manifest)
    _atomic_write_csv(additivity_df, p_additivity)
    _atomic_write_csv(group_fold_df, p_group_fold)
    _atomic_write_csv(group_summary_df, p_group_sum)
    _atomic_write_csv(feat_summary_df, p_feat_sum)
    _atomic_write_csv(logo_fold_df, p_logo_fold)
    _atomic_write_csv(logo_summary_df, p_logo_sum)
    _atomic_write_csv(col_pairs_df, p_col_pairs)
    _atomic_write_csv(col_r2_summary, p_col_r2)

    written_figs = generate_phase6_figures(
        group_summary_df=group_summary_df,
        feat_summary_df=feat_summary_df,
        logo_summary_df=logo_summary_df,
        collinearity_pairs_df=col_pairs_df,
        figures_dir=figures_dir,
    )

    # Storage caps check
    outputs_mb = _dir_size_mb(outputs_dir)
    logs_mb = _dir_size_mb(logs_dir)
    features_mb = _dir_size_mb(features_dir)
    max_out_mb = float(cfg_base["runtime"].get("max_active_outputs_mb", 200.0))
    if outputs_mb >= max_out_mb:
        raise RuntimeError(f"outputs/ size {outputs_mb:.2f} MB exceeds {max_out_mb:.1f} MB cap")
    if logs_mb >= 5.0:
        raise RuntimeError(f"outputs/logs/ size {logs_mb:.2f} MB exceeds 5.0 MB cap")
    if features_mb >= 2048.0:
        raise RuntimeError(f"data/features/ size {features_mb:.2f} MB exceeds 2048.0 MB cap")

    # Log to SQLite registry
    reg_info: dict[str, Any] = {"treeshap_runs_logged": 0, "logo_runs_logged": 0}
    if update_registry:
        reg_info = _log_phase6_registry_runs(
            db_path=resolved_db,
            prov=prov,
            logo_fold_df=logo_fold_df,
            group_summary_df=group_summary_df,
            root=root,
        )

    # Write final provenance JSON
    matched_prov = {
        str(f): {
            mkey: {
                "run_id": str(prov["folds"][f]["models"][mkey]["run_id"]),
                "checkpoint_path": _rel_str(Path(prov["folds"][f]["models"][mkey]["checkpoint_path"]), root),
                "checkpoint_sha256": str(prov["folds"][f]["models"][mkey]["checkpoint_identity"]["sha256"]),
                "threshold": float(prov["folds"][f]["models"][mkey]["tau_star"]),
                "tuned_n_trees": int(prov["folds"][f]["models"][mkey]["tuned_n_trees"]),
                "config_hash": str(prov["folds"][f]["models"][mkey]["config_hash"]),
            }
            for _, _, _, mkey in MATCHED_MODEL_SPECS
        }
        for f in sorted(int(k) for k in prov["folds"].keys())
    }
    prov_json = tables_dir / "phase6_m5b_provenance.json"
    prov_payload = {
        "phase": "phase6_m5b_treeshap_and_logo_ablation",
        "completed_at": utc_now_iso(),
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "split_manifest_id": str(prov["split_manifest_id"]),
        "seed": int(prov["seed"]),
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "config_hashes": prov["config_hashes"],
        "feature_groups": {k: list(v) for k, v in GROUP_TO_FEATURES.items()},
        "feature_ordering": {
            "M1": list(prov["schema"]["M1"]),
            "M4": list(prov["schema"]["M4"]),
        },
        "m1_dl_spatial_policy": "N/A (not applicable; never reported as 0.0)",
        "m2_oof_vs_ensemble_distinction": M2_FEATURE_DISTINCTION_NOTE,
        "m5a_model_package_distinction": M5A_MODEL_PACKAGE_NOTE,
        "m5a_clean_rebuild_package": prov["m5a_clean_rebuild_package"],
        "matched_phase3_models": matched_prov,
        "treeshap_protocol": {
            "feature_perturbation": "tree_path_dependent",
            "space": "raw_log_odds",
            "additivity_atol": float(additivity_atol),
            "global_max_abs_residual": max_res_global,
            "all_additivity_checks_passed": True,
            "sample_counts_by_model": pooled_store,
            "min_samples_required_per_model": int(min_samples_per_model),
            "explanation_samples_parquet": _rel_str(samples_pq, root),
        },
        "collinearity_disclosure": {
            "note": (
                "Cross-group collinearity between dl_spatial and SWIR physics/local contrast features means "
                "marginal TreeSHAP splits attribution across correlated predictors while Leave-One-Group-Out "
                "ΔPR-AUC measures unique non-redundant group information."
            ),
            "r2_vif_table": _rel_str(p_col_r2, root),
            "pairwise_table": _rel_str(p_col_pairs, root),
        },
        "outputs": {
            "sample_manifest_csv": _rel_str(p_sample_manifest, root),
            "additivity_residuals_csv": _rel_str(p_additivity, root),
            "treeshap_group_fold_csv": _rel_str(p_group_fold, root),
            "treeshap_group_summary_csv": _rel_str(p_group_sum, root),
            "treeshap_feature_summary_csv": _rel_str(p_feat_sum, root),
            "logo_ablation_fold_csv": _rel_str(p_logo_fold, root),
            "logo_ablation_summary_csv": _rel_str(p_logo_sum, root),
            "collinearity_disclosure_csv": _rel_str(p_col_pairs, root),
            "collinearity_r2_vif_csv": _rel_str(p_col_r2, root),
            "figures": [_rel_str(p, root) for p in written_figs],
        },
        "registry_updates": reg_info,
        "storage_audit": {
            "outputs_total_mb": outputs_mb,
            "outputs_cap_mb": max_out_mb,
            "logs_total_mb": logs_mb,
            "logs_cap_mb": 5.0,
            "features_total_mb": features_mb,
            "features_cap_mb": 2048.0,
        },
    }
    _atomic_write_json(prov_payload, prov_json)
    _log(
        f"Phase 6 M5b completed cleanly in {prov_payload['elapsed_sec']}s. "
        f"outputs={outputs_mb:.2f} MB (<{max_out_mb:.0f} MB), features={features_mb:.2f} MB (<2048 MB), "
        f"logs={logs_mb:.3f} MB (<5 MB)."
    )

    return {
        "status": "completed",
        "provenance_json": str(prov_json),
        "global_max_abs_residual": max_res_global,
        "sample_counts_by_model": pooled_store,
        "outputs": prov_payload["outputs"],
        "registry_updates": reg_info,
        "storage_audit": prov_payload["storage_audit"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 6 M5b: matched Phase 3 M1 vs M4 TreeSHAP, LOGO ΔPR-AUC, and collinearity audit."
    )
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--cpu-only", action="store_true", default=False)
    parser.add_argument("--xgb-fit-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--min-samples-per-model", type=int, default=DEFAULT_MIN_SAMPLES_PER_MODEL)
    parser.add_argument("--skip-registry-update", action="store_true", default=False)
    args = parser.parse_args(argv)

    res = run_phase6_m5b(
        folds=args.folds,
        eval_batch_size=args.eval_batch_size,
        use_cuda=not args.cpu_only,
        xgb_fit_device=args.xgb_fit_device,
        min_samples_per_model=args.min_samples_per_model,
        update_registry=not args.skip_registry_update,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
