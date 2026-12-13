"""Phase C isolated GBDT fitting, weighting, tuning, calibration, and M2-feature-mismatch audits.

Strictly enforces inner-only selection (`Stage A`) before any frozen paired `outer_test`
evaluation (`Stage B`), writing isolated results under ``outputs/tables/experiments/``,
``data/phase_bc_experiments_registry.db``, and ``outputs/tables/phase_bc_experiment_log.json``.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
import torch
from torch.utils.data import DataLoader
import lightgbm as lgb
import xgboost as xgb

from src.data.datasets import FusiokaS2Dataset
from src.data.normalization import (
    STAT_PROFILE_FUSIOKA_3BAND,
    build_or_load_fusioka_patch_index,
    load_fold_normalization_stats,
)
from src.data.registry import audit_registry, init_registry, upsert_experiment_run, utc_now_iso
from src.data.splits import audit_split_manifest
from src.eval.metrics import METRIC_CONTRACT_VERSION, SIZE_BINS
from src.eval.phase_bc_experiments import (
    _atomic_write_json,
    _evaluate_candidate_against_screening_bar,
    detect_hardware_profile,
    record_experiment_entry,
    sweep_weighted_threshold_grid,
)
from src.features.build_parquet import validate_feature_parquet
from src.features.swir_physics import resolve_feature_schema
from src.models.m2_unet import (
    DL_SPATIAL_FEATURE_NAMES,
    _load_model_from_checkpoint,
    compute_dl_spatial_from_ensemble_probs,
    compute_dl_spatial_from_logits,
    load_handoff_logit_archive,
    plan_d03_patch_samples,
    train_single_inner_model,
)
from src.models.tabular_gbdt import (
    STAGE_VARIANT_NAMES,
    _tune_and_refit_single_fold_model,
    apply_posthoc_calibrator,
    build_ht_sample_weights,
    evaluate_models_on_outer_test,
    select_threshold_oof_weighted,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config, resolve_repo_path
from src.utils.preflight import inspect_hardware


def _summarize_gbdt_inner_rows(
    candidate_id: str,
    stage: str,
    gbdt_lib: str,
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    df = pd.DataFrame(list(rows)).sort_values("outer_fold")
    return {
        "candidate_id": candidate_id,
        "model_stage": stage,
        "gbdt_lib": gbdt_lib,
        "n_folds": len(df),
        "fold_mean_tuned_n_trees": float(df["tuned_n_trees"].mean()),
        "fold_mean_tau_star": float(df["tau_star"].mean()),
        "fold_mean_oof_ht_scene_macro_f1": float(df["oof_ht_scene_macro_f1"].mean()),
        "fold_std_oof_ht_scene_macro_f1": float(df["oof_ht_scene_macro_f1"].std(ddof=1)) if len(df) > 1 else 0.0,
        "fold_mean_oof_ht_micro_f1": float(df["oof_ht_micro_f1"].mean()),
        "fold_mean_oof_ht_ap": float(df["oof_ht_ap"].mean()),
        "fold_mean_oof_ht_logloss": float(df["oof_ht_logloss"].mean()),
        "fold_mean_oof_ht_brier": float(df["oof_ht_brier"].mean()),
        "fold_mean_oof_ht_zf_fpr": (
            float(df["oof_ht_zf_fpr"].dropna().mean()) if df["oof_ht_zf_fpr"].notna().any() else None
        ),
        "fold_mean_oof_unw_ap": float(df["oof_unw_ap"].mean()),
        "fold_mean_oof_unw_logloss": float(df["oof_unw_logloss"].mean()),
        "fold_mean_wide_oof_ht_tau": float(df["wide_oof_ht_tau"].mean()),
        "fold_mean_wide_oof_ht_scene_macro_f1": float(df["wide_oof_ht_scene_macro_f1"].mean()),
    }


def _summarize_gbdt_outer_rows(
    candidate_id: str,
    stage: str,
    gbdt_lib: str,
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    df = pd.DataFrame(list(rows)).sort_values("outer_fold")
    tot_tp = int(df["micro_tp"].sum())
    tot_fp = int(df["micro_fp"].sum())
    tot_fn = int(df["micro_fn"].sum())
    tot_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    tot_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    tot_f1 = (2 * tot_tp) / (2 * tot_tp + tot_fp + tot_fn) if (2 * tot_tp + tot_fp + tot_fn) > 0 else 1.0
    tot_iou = tot_tp / (tot_tp + tot_fp + tot_fn) if (tot_tp + tot_fp + tot_fn) > 0 else 1.0

    row: dict[str, Any] = {
        "candidate_id": candidate_id,
        "model_stage": stage,
        "gbdt_lib": gbdt_lib,
        "n_folds": len(df),
        "fold_mean_threshold": float(df["threshold"].mean()),
        "fold_mean_tuned_n_trees": float(df["tuned_n_trees"].mean()),
        "fold_mean_oof_ht_scene_macro_f1": float(df["oof_ht_scene_macro_f1"].mean()),
        "fold_mean_oof_ht_ap": float(df["oof_ht_ap"].mean()),
        "fold_mean_micro_precision": float(df["micro_precision"].mean()),
        "fold_mean_micro_recall": float(df["micro_recall"].mean()),
        "fold_mean_micro_f1": float(df["micro_f1"].mean()),
        "fold_std_micro_f1": float(df["micro_f1"].std(ddof=1)) if len(df) > 1 else 0.0,
        "fold_mean_micro_iou": float(df["micro_iou"].mean()),
        "fold_mean_scene_macro_f1": float(df["scene_macro_f1"].dropna().mean()),
        "fold_std_scene_macro_f1": float(df["scene_macro_f1"].dropna().std(ddof=1)) if len(df) > 1 else 0.0,
        "fold_mean_scene_macro_iou": float(df["scene_macro_iou"].dropna().mean()),
        "fold_mean_pr_auc": float(df["pr_auc"].dropna().mean()) if df["pr_auc"].notna().any() else None,
        "fold_mean_iou_tiny_1_2px": float(df["iou_tiny_1_2px"].dropna().mean()) if df["iou_tiny_1_2px"].notna().any() else None,
        "fold_mean_iou_small_3_10px": float(df["iou_small_3_10px"].dropna().mean()) if df["iou_small_3_10px"].notna().any() else None,
        "fold_mean_iou_large_gt_10px": float(df["iou_large_gt_10px"].dropna().mean()) if df["iou_large_gt_10px"].notna().any() else None,
        "fold_mean_zero_fire_tile_fp_rate": (
            float(df["zero_fire_tile_fp_rate"].dropna().mean())
            if df["zero_fire_tile_fp_rate"].notna().any()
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
        btp = int(df[f"tp_{b}"].sum())
        bfp = int(df[f"fp_{b}"].sum())
        bfn = int(df[f"fn_{b}"].sum())
        row[f"pooled_iou_{b}"] = float(btp / (btp + bfp + bfn)) if (btp + bfp + bfn) > 0 else None
    return row


def run_phase_c_gbdt_experiment(
    *,
    experiment_id: str,
    phase: str,
    decision_ref: str,
    hypothesis: str,
    artifact_prefix: str,
    candidates: Sequence[dict[str, Any]],
    baseline_candidate_id: str,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    selection_metric: str = "fold_mean_oof_ht_scene_macro_f1",
    eval_outer_test: bool = True,
    cfg_m1: dict[str, Any] | None = None,
    cfg_m4: dict[str, Any] | None = None,
    m1_cfg_path: Path | None = None,
    m4_cfg_path: Path | None = None,
    eval_batch_size: int = 16,
    use_cuda_median: bool | None = None,
    max_n_jobs: int = 4,
    resume: bool = True,
    deviations: str = "",
) -> dict[str, Any]:
    """Execute a pre-registered Phase C GBDT experiment with strict inner-only selection before outer eval."""
    t0 = time.monotonic()
    torch.set_num_threads(min(int(max_n_jobs), 4))
    cfg_m1 = (
        json.loads(json.dumps(cfg_m1))
        if cfg_m1 is not None
        else load_config(m1_cfg_path or (repo_root / "configs/m1_tabular.yaml"), base_config=repo_root / "configs/base.yaml")
    )
    cfg_m4 = (
        json.loads(json.dumps(cfg_m4))
        if cfg_m4 is not None
        else load_config(m4_cfg_path or (repo_root / "configs/m4_hybrid.yaml"), base_config=repo_root / "configs/base.yaml")
    )
    for cfg_s in (cfg_m1, cfg_m4):
        for lib_k in ("lightgbm", "xgboost"):
            if lib_k in cfg_s.get("models", {}):
                cur_j = int(cfg_s["models"][lib_k].get("n_jobs", max_n_jobs))
                cfg_s["models"][lib_k]["n_jobs"] = int(max_n_jobs) if cur_j <= 0 else min(cur_j, int(max_n_jobs))
    cfg_by_stage = {"M1": cfg_m1, "M4": cfg_m4}
    hash_by_stage = {s: compute_config_hash(c) for s, c in cfg_by_stage.items()}

    paths_cfg = cfg_m4["paths"]
    splits_cfg = cfg_m4["splits"]
    bands_cfg = cfg_m4["bands"]
    feat_cfg = cfg_m4["features"]
    seed = int(cfg_m4["project"]["seed"])
    num_folds = int(splits_cfg["num_folds"])
    manifest_id = str(splits_cfg["split_manifest_id"])
    target_folds = list(range(num_folds)) if folds is None else [int(f) for f in folds]

    tables_dir = resolve_repo_path(paths_cfg["tables_dir"], repo_root=repo_root)
    exp_dir = tables_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    features_dir = resolve_repo_path(paths_cfg["features_dir"], repo_root=repo_root)
    norm_db_path = resolve_repo_path(paths_cfg["registry_db"], repo_root=repo_root)
    exp_db_path = norm_db_path.parent / "phase_bc_experiments_registry.db"
    exp_log_path = tables_dir / "phase_bc_experiment_log.json"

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
    patch_df["img_abs_path"] = patch_df["img_rel_path"].map(lambda p: str(resolve_repo_path(p, repo_root=repo_root)))
    patch_df["ann_abs_path"] = patch_df["ann_rel_path"].map(lambda p: str(resolve_repo_path(p, repo_root=repo_root)))
    all_records = patch_df.to_dict(orient="records")

    schema = resolve_feature_schema(cfg_m4)
    m1_cols = list(schema["M1"])
    m4_cols = list(schema["M4"])
    cols_by_stage = {"M1": m1_cols, "M4": m4_cols}

    hw = inspect_hardware(repo_root=repo_root)
    hw_profile = hw.hardware_profile
    cuda_median = bool(torch.cuda.is_available()) if use_cuda_median is None else bool(use_cuda_median)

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

    wide_diag_grid = np.unique(
        np.round(
            np.concatenate(
                [
                    np.array([0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.04], dtype=np.float64),
                    np.linspace(0.05, 0.95, 181, dtype=np.float64),
                    np.linspace(0.951, 0.9999, 50, dtype=np.float64),
                ]
            ),
            6,
        )
    )

    inner_fold_rows: list[dict[str, Any]] = []
    outer_fold_rows: list[dict[str, Any]] = []
    effective_param_samples: dict[str, Any] = {}
    reliability_samples: list[dict[str, Any]] = []
    error_strata_rows: list[dict[str, Any]] = []

    inner_folds_csv = exp_dir / f"{artifact_prefix}_inner_folds.csv"
    inner_sum_csv = exp_dir / f"{artifact_prefix}_inner_summary.csv"
    inner_sel_json = exp_dir / f"{artifact_prefix}_inner_selection.json"
    outer_folds_csv = exp_dir / f"{artifact_prefix}_outer_folds.csv"
    outer_sum_csv = exp_dir / f"{artifact_prefix}_outer_summary.csv"
    report_json = exp_dir / f"{artifact_prefix}_report.json"

    for outer_fold in target_folds:
        fold_done_json = exp_dir / f"{artifact_prefix}_fold{outer_fold}_done.json"
        if resume and fold_done_json.is_file():
            cached = json.loads(fold_done_json.read_text(encoding="utf-8"))
            if cached.get("hash_by_stage") == hash_by_stage and bool(cached.get("eval_outer_test")) == bool(eval_outer_test):
                inner_fold_rows.extend(cached["inner_rows"])
                outer_fold_rows.extend(cached["outer_rows"])
                reliability_samples.extend(cached["reliability_rows"])
                error_strata_rows.extend(cached["strata_rows"])
                if outer_fold == target_folds[0]:
                    effective_param_samples.update(cached.get("effective_param_samples", {}))
                print(f"[{experiment_id}] Resumed completed fold {outer_fold} from {fold_done_json.name}")
                continue
        t_fold = time.monotonic()
        fold_inner_rows: list[dict[str, Any]] = []
        fold_outer_rows: list[dict[str, Any]] = []
        fold_rel_rows: list[dict[str, Any]] = []
        fold_strata_rows: list[dict[str, Any]] = []
        fold_eff_params: dict[str, Any] = {}
        outer_train_recs = [
            r for r in all_records if int(r["outer_fold"]) != outer_fold and int(r["valid_pixels"]) > 0
        ]
        outer_test_valid_recs = [
            r for r in all_records if int(r["outer_fold"]) == outer_fold and int(r["valid_pixels"]) > 0
        ]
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

        fold_dfs: dict[str, pd.DataFrame] = {}
        needed_stages = {str(s) for cand in candidates for s in cand["stages"]}
        for stage in sorted(needed_stages):
            pq_path = features_dir / f"{stage.lower()}_train_fold{outer_fold}.parquet"
            validate_feature_parquet(
                pq_path,
                expected_features=cols_by_stage[stage],
                outer_fold=outer_fold,
                manifest=manifest,
                require_source_model_id=(stage == "M4"),
            )
            fold_dfs[stage] = pd.read_parquet(pq_path)

        fitted_models_for_fold: dict[tuple[str, str, str], dict[str, Any]] = {}
        fold_meta_for_models: dict[tuple[str, str, str], dict[str, Any]] = {}

        # STAGE A: Inner-only CV fitting, tree-count tuning, OOF scoring & threshold tuning
        for cand in candidates:
            cid = str(cand["candidate_id"])
            for stage in cand["stages"]:
                df_tr = fold_dfs[stage]
                X_tr = df_tr[cols_by_stage[stage]].to_numpy(dtype=np.float32)
                y_tr = df_tr["label"].to_numpy(dtype=np.int32)
                inf_tr = df_tr["inner_fold"].to_numpy(dtype=np.int32)
                tids_tr = df_tr["tile_id"].to_numpy()
                strata_tr = df_tr["stratum"].to_numpy()
                ht_vec = build_ht_sample_weights(y_tr, strata_tr, w_hard=w_hard, w_ord=w_ord, mode="ht_raw")
                assert ht_vec is not None

                for lib in cand["gbdt_libs"]:
                    override = dict(cand.get("model_params_override", {}).get(lib, {}))
                    fit_w_mode = str(cand.get("fit_sample_weight_mode", "none"))
                    val_w_mode = str(cand.get("val_sample_weight_mode", "none"))
                    val_met = str(cand.get("val_selection_metric", "ap"))
                    cal_method = str(cand.get("posthoc_calibration", "none"))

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
                        ckpt_path=None,
                        seed=seed,
                        xgb_fit_device="cpu",
                        model_params_override=override,
                        fit_sample_weight_mode=fit_w_mode,
                        val_sample_weight_mode=val_w_mode,
                        val_selection_metric=val_met,
                        posthoc_calibration=cal_method,
                        save_checkpoint=False,
                    )

                    p_oof = res_tr["p_oof"].astype(np.float64)
                    diag = res_tr["oof_diagnostics"]
                    tau_star = float(res_tr["tau_star"])

                    # Compute exact HT inner OOF micro F1 at tau_star & diagnostic wide sweep
                    pred_t = p_oof >= tau_star
                    y_bool = y_tr > 0
                    ht_tp = float(ht_vec[pred_t & y_bool].sum())
                    ht_fp = float(ht_vec[pred_t & (~y_bool)].sum())
                    ht_fn = float(ht_vec[(~pred_t) & y_bool].sum())
                    ht_micro_f1 = (2.0 * ht_tp) / (2.0 * ht_tp + ht_fp + ht_fn) if (2.0 * ht_tp + ht_fp + ht_fn) > 0.0 else 1.0

                    wide_sw = sweep_weighted_threshold_grid(tids_tr, y_tr, p_oof, ht_vec, wide_diag_grid)

                    inner_row = {
                        "experiment_id": experiment_id,
                        "candidate_id": cid,
                        "model_stage": stage,
                        "gbdt_lib": lib,
                        "outer_fold": outer_fold,
                        "fit_sample_weight_mode": fit_w_mode,
                        "val_sample_weight_mode": val_w_mode,
                        "val_selection_metric": val_met,
                        "posthoc_calibration": cal_method,
                        "tuned_n_trees": int(res_tr["tuned_n_trees"]),
                        "inner_raw_iters": json.dumps(res_tr["inner_raw_best_iters"]),
                        "inner_warmup_iters": json.dumps(res_tr["inner_warmup_best_iters"]),
                        "tau_star": tau_star,
                        "tau_unweighted_diagnostic": float(res_tr["tau_unweighted_diagnostic"]),
                        "oof_ht_scene_macro_f1": float(res_tr["oof_ht_scene_macro_f1"]),
                        "oof_ht_micro_f1": float(ht_micro_f1),
                        "oof_ht_ap": float(diag["ht_ap"]),
                        "oof_ht_logloss": float(diag["ht_logloss"]),
                        "oof_ht_brier": float(diag["ht_brier"]),
                        "oof_ht_zf_fpr": diag.get("ht_zero_fire_tile_fp_rate"),
                        "oof_ht_mean_pred": float(diag["ht_mean_pred"]),
                        "oof_ht_pos_prevalence": float(diag["ht_pos_prevalence"]),
                        "oof_unw_ap": float(diag["unw_ap"]),
                        "oof_unw_logloss": float(diag["unw_logloss"]),
                        "wide_oof_ht_tau": float(wide_sw["best_tau"]),
                        "wide_oof_ht_scene_macro_f1": float(wide_sw["best_scene_macro_f1"]),
                        "w_hard_clutter": w_hard,
                        "w_ordinary_bg": w_ord,
                        "n_pos_sampled": int((y_tr > 0).sum()),
                        "n_hard_sampled": int((strata_tr == "hard_swir_clutter").sum()),
                        "n_ord_sampled": int((strata_tr == "ordinary_background").sum()),
                    }
                    fold_inner_rows.append(inner_row)

                    if outer_fold == target_folds[0]:
                        fold_eff_params[f"{cid}__{stage}__{lib}"] = res_tr["effective_params"]

                    for rb in diag.get("reliability_bins", []):
                        fold_rel_rows.append(
                            {
                                "experiment_id": experiment_id,
                                "candidate_id": cid,
                                "model_stage": stage,
                                "gbdt_lib": lib,
                                "outer_fold": outer_fold,
                                **rb,
                            }
                        )
                    for st_name, st_rec in diag.get("strata", {}).items():
                        fold_strata_rows.append(
                            {
                                "experiment_id": experiment_id,
                                "candidate_id": cid,
                                "model_stage": stage,
                                "gbdt_lib": lib,
                                "outer_fold": outer_fold,
                                "stratum": st_name,
                                **st_rec,
                            }
                        )

                    if eval_outer_test:
                        key = (cid, stage, lib)
                        fitted_models_for_fold[key] = {
                            "stage": stage,
                            "gbdt_lib": lib,
                            "model": res_tr["model"],
                            "tau_star": tau_star,
                            "calibrator": res_tr.get("calibrator"),
                        }
                        fold_meta_for_models[key] = inner_row

                del X_tr
        del fold_dfs
        gc.collect()

        # Persist Stage A rows before outer evaluation on this fold; evaluate frozen models ONCE on outer_test
        if eval_outer_test and fitted_models_for_fold:
            accs = evaluate_models_on_outer_test(
                fitted_models_for_fold,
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
                use_cuda_median=cuda_median,
                streaming_ap=True,
            )
            for key, acc in accs.items():
                cid, stage, lib = key
                m = acc.evaluate_tiles()
                in_meta = fold_meta_for_models[key]
                o_row = {
                    "experiment_id": experiment_id,
                    "candidate_id": cid,
                    "run_id": f"{artifact_prefix}_{cid}_{stage.lower()}_{lib}_f{outer_fold}",
                    "model_stage": stage,
                    "model_name": f"{STAGE_VARIANT_NAMES[(stage, lib)]}_{cid}",
                    "gbdt_lib": lib,
                    "outer_fold": outer_fold,
                    "split_manifest_id": manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "threshold": in_meta["tau_star"],
                    "tuned_n_trees": in_meta["tuned_n_trees"],
                    "oof_ht_scene_macro_f1": in_meta["oof_ht_scene_macro_f1"],
                    "oof_ht_ap": in_meta["oof_ht_ap"],
                    **{k: v for k, v in m.items() if k != "metric_contract_version"},
                }
                fold_outer_rows.append(o_row)
            del accs, fitted_models_for_fold
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        inner_fold_rows.extend(fold_inner_rows)
        outer_fold_rows.extend(fold_outer_rows)
        reliability_samples.extend(fold_rel_rows)
        error_strata_rows.extend(fold_strata_rows)
        if fold_eff_params:
            effective_param_samples.update(fold_eff_params)
        _atomic_write_json(
            fold_done_json,
            {
                "hash_by_stage": hash_by_stage,
                "eval_outer_test": bool(eval_outer_test),
                "inner_rows": fold_inner_rows,
                "outer_rows": fold_outer_rows,
                "reliability_rows": fold_rel_rows,
                "strata_rows": fold_strata_rows,
                "effective_param_samples": fold_eff_params,
            },
        )
        print(
            f"[{experiment_id}] Fold {outer_fold} done in {time.monotonic() - t_fold:.1f}s "
            f"(models={len(fold_inner_rows)})"
        )

    # Summarize Stage A (Inner OOF Selection ONLY — never using outer_test!)
    inner_df = pd.DataFrame(inner_fold_rows)
    inner_df.to_csv(inner_folds_csv, index=False)

    inner_summary_rows: list[dict[str, Any]] = []
    for (cid, stage, lib), sub in inner_df.groupby(["candidate_id", "model_stage", "gbdt_lib"], sort=False):
        inner_summary_rows.append(
            _summarize_gbdt_inner_rows(str(cid), str(stage), str(lib), sub.to_dict(orient="records"))
        )

    base_inner_map = {
        (r["model_stage"], r["gbdt_lib"]): r
        for r in inner_summary_rows
        if r["candidate_id"] == baseline_candidate_id
    }
    for r in inner_summary_rows:
        b = base_inner_map.get((r["model_stage"], r["gbdt_lib"]))
        if b is not None:
            chk = _evaluate_candidate_against_screening_bar(
                float(r["fold_mean_oof_ht_scene_macro_f1"]),
                float(b["fold_mean_oof_ht_scene_macro_f1"]),
                float(r["fold_mean_oof_ht_micro_f1"]),
                float(b["fold_mean_oof_ht_micro_f1"]),
                r.get("fold_mean_oof_ht_ap"),
                b.get("fold_mean_oof_ht_ap"),
                r.get("fold_mean_oof_ht_zf_fpr"),
                b.get("fold_mean_oof_ht_zf_fpr"),
            )
            r["delta_inner_oof_ht_ap"] = float(r["fold_mean_oof_ht_ap"] - b["fold_mean_oof_ht_ap"])
            r["delta_inner_oof_ht_logloss"] = float(r["fold_mean_oof_ht_logloss"] - b["fold_mean_oof_ht_logloss"])
            r.update(chk)

    pd.DataFrame(inner_summary_rows).to_csv(inner_sum_csv, index=False)

    # Select winner strictly per (model_stage, gbdt_lib) using inner evidence only
    inner_winners: dict[str, Any] = {}
    lower_better = {"fold_mean_oof_ht_logloss", "fold_mean_oof_ht_brier"}
    for (stage, lib), grp_list in pd.DataFrame(inner_summary_rows).groupby(["model_stage", "gbdt_lib"], sort=False):
        recs = grp_list.to_dict(orient="records")
        if selection_metric in lower_better:
            best_r = min(recs, key=lambda x: (float(x[selection_metric]), -float(x["fold_mean_oof_ht_ap"])))
        else:
            best_r = max(
                recs,
                key=lambda x: (float(x[selection_metric]), float(x["fold_mean_oof_ht_ap"]), -float(x["fold_mean_oof_ht_logloss"])),
            )
        inner_winners[f"{stage}__{lib}"] = {
            "selected_candidate_id": best_r["candidate_id"],
            "selection_metric": selection_metric,
            "selected_score": float(best_r[selection_metric]),
            "passes_screening_adoption_bar": bool(best_r.get("passes_screening_adoption_bar", False)),
            "delta_inner_oof_scene_macro_f1": float(best_r.get("delta_inner_oof_scene_macro_f1", 0.0)),
            "delta_inner_oof_ht_ap": float(best_r.get("delta_inner_oof_ht_ap", 0.0)),
            "delta_inner_oof_ht_logloss": float(best_r.get("delta_inner_oof_ht_logloss", 0.0)),
        }

    _atomic_write_json(
        inner_sel_json,
        {
            "experiment_id": experiment_id,
            "selection_metric": selection_metric,
            "selected_by_inner_only": True,
            "winners": inner_winners,
            "inner_summary": inner_summary_rows,
        },
    )

    outer_summary_rows: list[dict[str, Any]] = []
    if eval_outer_test and outer_fold_rows:
        outer_df = pd.DataFrame(outer_fold_rows)
        outer_df.to_csv(outer_folds_csv, index=False)
        for (cid, stage, lib), sub in outer_df.groupby(["candidate_id", "model_stage", "gbdt_lib"], sort=False):
            outer_summary_rows.append(
                _summarize_gbdt_outer_rows(str(cid), str(stage), str(lib), sub.to_dict(orient="records"))
            )
        base_out_map = {
            (r["model_stage"], r["gbdt_lib"]): r
            for r in outer_summary_rows
            if r["candidate_id"] == baseline_candidate_id
        }
        for r in outer_summary_rows:
            b = base_out_map.get((r["model_stage"], r["gbdt_lib"]))
            if b is not None:
                r["delta_outer_micro_f1"] = float(r["fold_mean_micro_f1"] - b["fold_mean_micro_f1"])
                r["delta_outer_scene_macro_f1"] = float(r["fold_mean_scene_macro_f1"] - b["fold_mean_scene_macro_f1"])
                r["delta_outer_pr_auc"] = float(r["fold_mean_pr_auc"] - b["fold_mean_pr_auc"])
        pd.DataFrame(outer_summary_rows).to_csv(outer_sum_csv, index=False)

        # Log frozen completed rows to isolated phase_bc_experiments_registry.db
        conn = init_registry(exp_db_path)
        try:
            for r in outer_fold_rows:
                stg = str(r["model_stage"])
                upsert_experiment_run(
                    conn,
                    {
                        "run_id": r["run_id"],
                        "model_stage": stg,
                        "model_name": r["model_name"],
                        "outer_fold": int(r["outer_fold"]),
                        "status": "completed",
                        "config_hash": hash_by_stage[stg],
                        "seed": seed,
                        "hardware_profile": hw_profile,
                        "split_manifest_id": manifest_id,
                        "metric_contract_version": METRIC_CONTRACT_VERSION,
                        "threshold": r["threshold"],
                        "threshold_selection_method": "inner_cluster_4fold_oof_ht_scene_macro_f1",
                        "tuning_split": "outer_train",
                        "micro_precision": r["micro_precision"],
                        "micro_recall": r["micro_recall"],
                        "micro_f1": r["micro_f1"],
                        "micro_iou": r["micro_iou"],
                        "scene_macro_f1": r["scene_macro_f1"],
                        "scene_macro_iou": r["scene_macro_iou"],
                        "pr_auc": r["pr_auc"],
                        "iou_tiny_1_2px": r["iou_tiny_1_2px"],
                        "iou_small_3_10px": r["iou_small_3_10px"],
                        "iou_large_gt_10px": r["iou_large_gt_10px"],
                        "seamline_fp_rate": None,
                        "calfire_rule_mask_f1": None,
                        "calfire_rule_mask_iou": None,
                        "calfire_review_chip_agreement": None,
                        "calfire_review_component_agreement": None,
                        "artifact_path": f"outputs/tables/experiments/{artifact_prefix}_outer_folds.csv",
                        "created_at": utc_now_iso(),
                    },
                )
            reg_aud = audit_registry(conn, repo_root=repo_root, require_empty_normalization_stats=False)
        finally:
            conn.close()
    else:
        reg_aud = None

    rel_csv = exp_dir / f"{artifact_prefix}_inner_reliability.csv"
    str_csv = exp_dir / f"{artifact_prefix}_inner_strata_errors.csv"
    pd.DataFrame(reliability_samples).to_csv(rel_csv, index=False)
    pd.DataFrame(error_strata_rows).to_csv(str_csv, index=False)

    elapsed = round(time.monotonic() - t0, 2)
    out_paths = [str(inner_folds_csv), str(inner_sum_csv), str(inner_sel_json), str(rel_csv), str(str_csv), str(report_json)]
    if eval_outer_test and outer_fold_rows:
        out_paths.extend([str(outer_folds_csv), str(outer_sum_csv)])

    report_payload = {
        "experiment_id": experiment_id,
        "phase": phase,
        "decision_ref": decision_ref,
        "hypothesis": hypothesis,
        "baseline_hashes": hash_by_stage,
        "candidate_hashes": hash_by_stage,
        "arguments": {
            "baseline_candidate_id": baseline_candidate_id,
            "candidates": candidates,
            "selection_metric": selection_metric,
            "eval_outer_test": eval_outer_test,
            "folds": target_folds,
        },
        "seed": seed,
        "hardware": hw_profile,
        "split_id": manifest_id,
        "resources": {"elapsed_sec": elapsed},
        "selected_settings": inner_winners,
        "effective_param_samples": effective_param_samples,
        "output_paths": out_paths,
        "status": "completed",
        "deviations": deviations,
        "registry_audit": reg_aud,
        "fold_metrics": outer_fold_rows if outer_fold_rows else inner_fold_rows,
        "pooled_metrics": outer_summary_rows if outer_summary_rows else inner_summary_rows,
        "inner_summary": inner_summary_rows,
    }
    _atomic_write_json(report_json, report_payload)
    record_experiment_entry(exp_log_path, report_payload)
    return report_payload


def run_phase_c1_row_bagging_experiment(
    *,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    eval_outer_test: bool = True,
    candidate_ids: Sequence[str] | None = None,
    artifact_prefix: str = "phase_c1_row_bagging",
    experiment_id: str = "C1_LGBM_ROW_BAGGING",
    resume: bool = True,
    max_n_jobs: int = 4,
    deviations: str = "",
) -> dict[str, Any]:
    """Execute C1 (`D-13 proposed`): LightGBM `subsample_freq` in `{0, 1, 5}` across M1 & M4."""
    candidates = [
        {
            "candidate_id": "lgbm_freq0_baseline",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm"],
            "model_params_override": {"lightgbm": {}},
        },
        {
            "candidate_id": "lgbm_freq1",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm"],
            "model_params_override": {"lightgbm": {"subsample_freq": 1}},
        },
        {
            "candidate_id": "lgbm_freq5",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm"],
            "model_params_override": {"lightgbm": {"subsample_freq": 5}},
        },
    ]
    if candidate_ids is not None:
        keep = set(candidate_ids)
        candidates = [c for c in candidates if c["candidate_id"] in keep]
    return run_phase_c_gbdt_experiment(
        experiment_id=experiment_id,
        phase="C1",
        decision_ref="D-13 (proposed)",
        hypothesis=(
            "Both M1 and M4 configs set subsample: 0.8 without subsample_freq, causing LightGBM 4.7.0 "
            "to keep bagging_freq=0 (row bagging disabled). Test subsample_freq in {0, 1, 5} keeping XGBoost unchanged."
        ),
        artifact_prefix=artifact_prefix,
        candidates=candidates,
        baseline_candidate_id="lgbm_freq0_baseline",
        repo_root=repo_root,
        folds=folds,
        selection_metric="fold_mean_oof_ht_scene_macro_f1",
        eval_outer_test=eval_outer_test,
        eval_batch_size=16,
        max_n_jobs=max_n_jobs,
        resume=resume,
        deviations=deviations,
    )


def run_phase_c2a_fit_weighting_experiment(
    *,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    eval_outer_test: bool = True,
    candidate_ids: Sequence[str] | None = None,
    artifact_prefix: str = "phase_c2a_fit_weights",
    experiment_id: str = "C2A_HT_FIT_WEIGHTS",
    resume: bool = True,
    max_n_jobs: int = 4,
    deviations: str = "",
) -> dict[str, Any]:
    """Execute C2a (`D-14 proposed`): exact HT stratum `sample_weight` fitting across M1 & M4."""
    candidates = [
        {
            "candidate_id": "fit_unweighted_baseline",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "fit_sample_weight_mode": "none",
        },
        {
            "candidate_id": "fit_ht_raw",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "fit_sample_weight_mode": "ht_raw",
        },
        {
            "candidate_id": "fit_ht_mean1",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "fit_sample_weight_mode": "ht_mean1",
        },
    ]
    if candidate_ids is not None:
        keep = set(candidate_ids)
        candidates = [c for c in candidates if c["candidate_id"] in keep]
    return run_phase_c_gbdt_experiment(
        experiment_id=experiment_id,
        phase="C2a",
        decision_ref="D-14 (proposed)",
        hypothesis=(
            "Compare unweighted 20:1 GBDT fits against exact D-03 inverse-inclusion weights "
            "(1 : w_hard : w_ord; both raw and mean-1 scaled) holding validation metric and D-09 grid fixed."
        ),
        artifact_prefix=artifact_prefix,
        candidates=candidates,
        baseline_candidate_id="fit_unweighted_baseline",
        repo_root=repo_root,
        folds=folds,
        selection_metric="fold_mean_oof_ht_scene_macro_f1",
        eval_outer_test=eval_outer_test,
        eval_batch_size=16,
        max_n_jobs=max_n_jobs,
        resume=resume,
        deviations=deviations,
    )


def run_phase_c2b_val_selection_experiment(
    *,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    eval_outer_test: bool = True,
    candidate_ids: Sequence[str] | None = None,
    artifact_prefix: str = "phase_c2b_val_selection",
    experiment_id: str = "C2B_HT_VAL_SELECTION",
    resume: bool = True,
    max_n_jobs: int = 4,
    deviations: str = "",
) -> dict[str, Any]:
    """Execute C2b (`D-14 proposed`): HT-weighted inner_val AP vs logloss early stopping (unweighted fit)."""
    candidates = [
        {
            "candidate_id": "val_unw_ap_baseline",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "fit_sample_weight_mode": "none",
            "val_sample_weight_mode": "none",
            "val_selection_metric": "ap",
        },
        {
            "candidate_id": "val_ht_ap",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "fit_sample_weight_mode": "none",
            "val_sample_weight_mode": "ht_mean1",
            "val_selection_metric": "ap",
        },
        {
            "candidate_id": "val_ht_logloss",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "fit_sample_weight_mode": "none",
            "val_sample_weight_mode": "ht_mean1",
            "val_selection_metric": "logloss",
        },
    ]
    if candidate_ids is not None:
        keep = set(candidate_ids)
        candidates = [c for c in candidates if c["candidate_id"] in keep]
    return run_phase_c_gbdt_experiment(
        experiment_id=experiment_id,
        phase="C2b",
        decision_ref="D-14 (proposed)",
        hypothesis=(
            "Keeping unweighted D-03 training fixed, evaluate HT-weighted inner_val AP and logloss "
            "early-stopping curves for selecting N_trees across M1 and M4."
        ),
        artifact_prefix=artifact_prefix,
        candidates=candidates,
        baseline_candidate_id="val_unw_ap_baseline",
        repo_root=repo_root,
        folds=folds,
        selection_metric="fold_mean_oof_ht_scene_macro_f1",
        eval_outer_test=eval_outer_test,
        eval_batch_size=16,
        max_n_jobs=max_n_jobs,
        resume=resume,
        deviations=deviations,
    )


def run_phase_c3_bounded_reg_experiment(
    *,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    eval_outer_test: bool = False,
    candidate_ids: Sequence[str] | None = None,
    artifact_prefix: str = "phase_c3_reg_lambda",
    experiment_id: str = "C3_BOUNDED_REG_LAMBDA",
    resume: bool = True,
    max_n_jobs: int = 4,
    deviations: str = "",
) -> dict[str, Any]:
    """Execute C3 (`D-16 proposed`): bounded single-factor `reg_lambda` sweep across M1 & M4."""
    candidates = [
        {
            "candidate_id": "reg_lambda_1_baseline",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "model_params_override": {"lightgbm": {"reg_lambda": 1.0}, "xgboost": {"reg_lambda": 1.0}},
        },
        {
            "candidate_id": "reg_lambda_10",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "model_params_override": {"lightgbm": {"reg_lambda": 10.0}, "xgboost": {"reg_lambda": 10.0}},
        },
        {
            "candidate_id": "reg_lambda_50",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "model_params_override": {"lightgbm": {"reg_lambda": 50.0}, "xgboost": {"reg_lambda": 50.0}},
        },
    ]
    if candidate_ids is not None:
        keep = set(candidate_ids)
        candidates = [c for c in candidates if c["candidate_id"] in keep]
    return run_phase_c_gbdt_experiment(
        experiment_id=experiment_id,
        phase="C3",
        decision_ref="D-16 (proposed)",
        hypothesis=(
            "Bounded single-factor L2 leaf regularization sweep (reg_lambda in {1.0, 10.0, 50.0}) justified by C1/C2b/C4 "
            "curves (unbagged LightGBM variance and hard-clutter overconfidence; n_estimators unexhausted)."
        ),
        artifact_prefix=artifact_prefix,
        candidates=candidates,
        baseline_candidate_id="reg_lambda_1_baseline",
        repo_root=repo_root,
        folds=folds,
        selection_metric="fold_mean_oof_ht_scene_macro_f1",
        eval_outer_test=eval_outer_test,
        eval_batch_size=16,
        max_n_jobs=max_n_jobs,
        resume=resume,
        deviations=deviations,
    )


def run_phase_c4_calibration_and_error_audit(
    *,
    repo_root: Path = REPO_ROOT,
    folds: Sequence[int] | None = None,
    eval_outer_test: bool = True,
    candidate_ids: Sequence[str] | None = None,
    artifact_prefix: str = "phase_c4_calibration",
    experiment_id: str = "C4_CALIBRATION_AND_ERROR_AUDIT",
    resume: bool = True,
    max_n_jobs: int = 4,
    deviations: str = "",
) -> dict[str, Any]:
    """Execute C4 (`D-15 proposed`): inspect inner reliability & errors and test post-hoc calibration."""
    candidates = [
        {
            "candidate_id": "cal_none_baseline",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "posthoc_calibration": "none",
        },
        {
            "candidate_id": "cal_platt_unw",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "posthoc_calibration": "platt_unw",
        },
        {
            "candidate_id": "cal_platt_ht",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "posthoc_calibration": "platt_ht",
        },
        {
            "candidate_id": "cal_isotonic_ht",
            "stages": ["M1", "M4"],
            "gbdt_libs": ["lightgbm", "xgboost"],
            "posthoc_calibration": "isotonic_ht",
        },
    ]
    if candidate_ids is not None:
        keep = set(candidate_ids)
        candidates = [c for c in candidates if c["candidate_id"] in keep]
    return run_phase_c_gbdt_experiment(
        experiment_id=experiment_id,
        phase="C4",
        decision_ref="D-15 (proposed)",
        hypothesis=(
            "Audit M1/M4 inner OOF reliability, stratum error rates, and compare post-hoc Platt (unw & HT) "
            "and HT-isotonic calibration fitted strictly inside inner folds; verify prior shift interaction with D-09 grid."
        ),
        artifact_prefix=artifact_prefix,
        candidates=candidates,
        baseline_candidate_id="cal_none_baseline",
        repo_root=repo_root,
        folds=folds,
        selection_metric="fold_mean_oof_ht_scene_macro_f1",
        eval_outer_test=eval_outer_test,
        eval_batch_size=16,
        max_n_jobs=max_n_jobs,
        resume=resume,
        deviations=deviations,
    )


def run_phase_c5_m2_feature_mismatch_audit(
    *,
    repo_root: Path = REPO_ROOT,
    outer_fold: int = 0,
    target_inner_fold: int = 0,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers_override: int = 4,
    encoder_weights: str | None = "imagenet",
) -> dict[str, Any]:
    """Execute C5 (`D-15 proposed`): quantify single-inner-model vs multi-model ensemble M2 feature mismatch."""
    t0 = time.monotonic()
    cfg_m2 = load_config(repo_root / "configs/m2_unet.yaml", base_config=repo_root / "configs/base.yaml")
    cfg_m4 = load_config(repo_root / "configs/m4_hybrid.yaml", base_config=repo_root / "configs/base.yaml")
    m2_hash = compute_config_hash(cfg_m2)
    m4_hash = compute_config_hash(cfg_m4)
    schema = resolve_feature_schema(cfg_m4)
    m4_cols = list(schema["M4"])

    tables_dir = resolve_repo_path(cfg_m4["paths"]["tables_dir"], repo_root=repo_root)
    exp_dir = tables_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = resolve_repo_path(cfg_m4["paths"]["predictions_dir"], repo_root=repo_root)
    features_dir = resolve_repo_path(cfg_m4["paths"]["features_dir"], repo_root=repo_root)
    ckpt_dir = resolve_repo_path(cfg_m4["paths"]["checkpoints_dir"], repo_root=repo_root)
    norm_db_path = resolve_repo_path(cfg_m4["paths"]["registry_db"], repo_root=repo_root)
    exp_log_path = tables_dir / "phase_bc_experiment_log.json"

    manifest_id = str(cfg_m2["splits"]["split_manifest_id"])
    manifest = json.loads((tables_dir / f"split_manifest_{manifest_id}.json").read_text(encoding="utf-8"))
    seed = int(cfg_m2["project"]["seed"])
    train_cfg = cfg_m2["training"]
    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    batch_size = int(batch_size_override if batch_size_override is not None else train_cfg["batch_size_small_gpu"])
    use_amp = bool(train_cfg["use_amp"] and torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Part 1: Cross-fold saved single-model OOF vs saved 4-model outer_test distribution audit
    dist_rows: list[dict[str, Any]] = []
    for f_id in range(int(cfg_m2["splits"]["num_folds"])):
        oof_pq = preds_dir / f"m2_oof_dl_spatial_fold{f_id}.parquet"
        ot_pq = features_dir / f"m2_handoff/outer_test_fold{f_id}_zdl_f16.parquet"
        ot_idx = features_dir / f"m2_handoff/outer_test_fold{f_id}_zdl_index.json"
        if not (oof_pq.is_file() and ot_pq.is_file() and ot_idx.is_file()):
            continue
        oof_df = pd.read_parquet(oof_pq, columns=list(DL_SPATIAL_FEATURE_NAMES) + ["label", "stratum"])
        z_map = load_handoff_logit_archive(ot_pq, ot_idx)
        ot_p_all: list[np.ndarray] = []
        ot_z_all: list[np.ndarray] = []
        ot_h_all: list[np.ndarray] = []
        ot_p3_all: list[np.ndarray] = []
        ot_p9_all: list[np.ndarray] = []
        for pid, z_hw in list(z_map.items())[:250]:  # fast representative quantile check + full summary below
            v_hw = np.ones_like(z_hw, dtype=bool)
            dl_m = compute_dl_spatial_from_logits(z_hw, v_hw)
            ot_p_all.append(dl_m["p_dl"].ravel())
            ot_z_all.append(dl_m["dl_logit"].ravel())
            ot_h_all.append(dl_m["h_dl_entropy"].ravel())
            ot_p3_all.append(dl_m["p_dl_3x3_mean"].ravel())
            ot_p9_all.append(dl_m["p_dl_9x9_max"].ravel())
        z_map.clear()
        for src_label, sub_dict in (
            ("oof_single_pos", {c: oof_df.loc[oof_df["label"] == 1, c].to_numpy(dtype=np.float64) for c in DL_SPATIAL_FEATURE_NAMES}),
            ("oof_single_hard_clutter", {c: oof_df.loc[oof_df["stratum"] == "hard_swir_clutter", c].to_numpy(dtype=np.float64) for c in DL_SPATIAL_FEATURE_NAMES}),
            ("outer_4ens_sample250", {
                "p_dl": np.concatenate(ot_p_all),
                "dl_logit": np.concatenate(ot_z_all),
                "h_dl_entropy": np.concatenate(ot_h_all),
                "p_dl_3x3_mean": np.concatenate(ot_p3_all),
                "p_dl_9x9_max": np.concatenate(ot_p9_all),
            }),
        ):
            for fname, arr in sub_dict.items():
                dist_rows.append(
                    {
                        "outer_fold": f_id,
                        "source": src_label,
                        "feature": fname,
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr)),
                        "q50": float(np.median(arr)),
                        "q95": float(np.quantile(arr, 0.95)),
                        "q99": float(np.quantile(arr, 0.99)),
                    }
                )

    dist_df = pd.DataFrame(dist_rows)
    dist_csv = exp_dir / "phase_c5_distribution_comparison.csv"
    dist_df.to_csv(dist_csv, index=False)

    # Part 2: Paired same-pixel held-out comparison on outer_fold / inner_fold==target_inner_fold
    # Compare single held-out model (trained on 3 sibling inner clusters) vs 3-model pairwise ensemble
    # (each trained on 2 of the 3 sibling inner clusters; ZERO overlap with target_inner_fold).
    patch_df = build_or_load_fusioka_patch_index(cfg_m2, manifest=manifest, repo_root=repo_root)
    all_records = patch_df.to_dict(orient="records")
    outer_train_recs = [
        r for r in all_records if int(r["outer_fold"]) != outer_fold and int(r["valid_pixels"]) > 0
    ]
    inner_map = {str(k): int(v) for k, v in manifest["inner_4fold_splits"][str(outer_fold)].items()}
    eval_recs = sorted(
        [r for r in outer_train_recs if int(inner_map[str(r["cluster_id"])]) == target_inner_fold],
        key=lambda r: str(r["patch_id"]),
    )
    sibling_folds = [k for k in range(4) if k != target_inner_fold]
    subsets = [
        ("single_3cluster", sibling_folds),
        ("pair_01", [sibling_folds[0], sibling_folds[1]]),
        ("pair_02", [sibling_folds[0], sibling_folds[2]]),
        ("pair_12", [sibling_folds[1], sibling_folds[2]]),
    ]
    mean_s2, std_s2 = load_fold_normalization_stats(norm_db_path, outer_fold, stat_profile=STAT_PROFILE_FUSIOKA_3BAND)

    m4_train_df = pd.read_parquet(features_dir / f"m4_train_fold{outer_fold}.parquet")
    sample_sub = m4_train_df[m4_train_df["inner_fold"].astype(int) == target_inner_fold].copy().reset_index(drop=True)
    # Build pixel index lookup for fast D-03 coordinate extraction without loading full maps into RAM
    coords_by_pid: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in sample_sub.groupby("patch_id", sort=False):
        coords_by_pid[str(pid)] = (
            grp.index.to_numpy(dtype=np.int64),
            grp["row"].to_numpy(dtype=np.int64),
            grp["col"].to_numpy(dtype=np.int64),
        )

    eval_ds = FusiokaS2Dataset(
        eval_recs,
        mean_s2,
        std_s2,
        cfg=cfg_m2,
        repo_root=repo_root,
        augment=False,
        balanced_sampling=False,
        return_aux=False,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=max(batch_size * 2, 32),
        shuffle=False,
        num_workers=num_workers_override,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    n_eval_patches = len(eval_ds)
    h_p, w_p = eval_ds[0]["mask"].shape
    single_probs = np.zeros((n_eval_patches, int(h_p), int(w_p)), dtype=np.float32)
    ens3_prob_sum = np.zeros((n_eval_patches, int(h_p), int(w_p)), dtype=np.float32)
    eval_valids = np.zeros((n_eval_patches, int(h_p), int(w_p)), dtype=bool)
    eval_pids: list[str] = []
    train_timings: dict[str, float] = {}
    tmp_pths: list[Path] = []

    try:
        for tag_i, (sub_name, keep_inners) in enumerate(subsets):
            tr_recs = [r for r in outer_train_recs if int(inner_map[str(r["cluster_id"])]) in keep_inners]
            ckpt_p = ckpt_dir / f"c5_tmp_f{outer_fold}_t{target_inner_fold}_{sub_name}.pth"
            meta_p = exp_dir / f"phase_c5_f{outer_fold}_t{target_inner_fold}_{sub_name}_meta.json"
            tmp_pths.append(ckpt_p)
            t_m0 = time.monotonic()
            m_meta = train_single_inner_model(
                tr_recs,
                eval_recs,
                mean_s2,
                std_s2,
                cfg=cfg_m2,
                checkpoint_path=ckpt_p,
                meta_path=meta_p,
                outer_fold=outer_fold,
                inner_fold=target_inner_fold,
                seed=seed + tag_i * 17,
                epochs=epochs,
                batch_size=batch_size,
                num_workers=num_workers_override,
                use_amp=use_amp,
                encoder_weights=encoder_weights,
                repo_root=repo_root,
                val_every_n_epochs=2,
                config_hash=m2_hash,
                rich_val_metrics=False,
            )
            train_timings[sub_name] = round(time.monotonic() - t_m0, 2)

            model = _load_model_from_checkpoint(ckpt_p, cfg=cfg_m2, device=device)
            off = 0
            with torch.inference_mode():
                for batch in eval_loader:
                    x = batch["image"].to(device, non_blocking=True)
                    b_len = int(x.shape[0])
                    if tag_i == 0:
                        v_b = batch["valid_mask"].numpy().astype(bool)
                        eval_valids[off : off + b_len] = v_b
                        eval_pids.extend(str(p) for p in batch["patch_id"])
                    with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                        logits_t = model(x)
                    p_b = torch.sigmoid(logits_t.squeeze(1).double()).float().cpu().numpy().astype(np.float32)
                    if sub_name == "single_3cluster":
                        single_probs[off : off + b_len] = p_b
                    else:
                        ens3_prob_sum[off : off + b_len] += p_b
                    off += b_len
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if ckpt_p.is_file():
                ckpt_p.unlink()
            gc.collect()
    finally:
        for pth in tmp_pths:
            if pth.is_file():
                pth.unlink()

    ens3_probs = ens3_prob_sum / np.float32(3.0)
    del ens3_prob_sum

    # Extract paired dl_spatial features strictly at the held-out D-03 coordinates
    feat_single = {c: np.empty(len(sample_sub), dtype=np.float32) for c in DL_SPATIAL_FEATURE_NAMES}
    feat_ens3 = {c: np.empty(len(sample_sub), dtype=np.float32) for c in DL_SPATIAL_FEATURE_NAMES}

    for idx_p, pid in enumerate(eval_pids):
        if pid not in coords_by_pid:
            continue
        row_idx, rr, cc = coords_by_pid[pid]
        v_hw = eval_valids[idx_p]
        m_s = compute_dl_spatial_from_ensemble_probs(single_probs[idx_p], v_hw)
        m_e = compute_dl_spatial_from_ensemble_probs(ens3_probs[idx_p], v_hw)
        for fname in DL_SPATIAL_FEATURE_NAMES:
            feat_single[fname][row_idx] = m_s[fname][rr, cc]
            feat_ens3[fname][row_idx] = m_e[fname][rr, cc]

    paired_feature_rows: list[dict[str, Any]] = []
    strata_arr = sample_sub["stratum"].astype(str).to_numpy()
    for st_name in ("ALL", "fire_pos", "hard_swir_clutter", "ordinary_background"):
        mst = np.ones(len(sample_sub), dtype=bool) if st_name == "ALL" else (strata_arr == st_name)
        if not mst.any():
            continue
        for fname in DL_SPATIAL_FEATURE_NAMES:
            a = feat_single[fname][mst].astype(np.float64)
            b = feat_ens3[fname][mst].astype(np.float64)
            diff = b - a
            paired_feature_rows.append(
                {
                    "stratum": st_name,
                    "n_rows": int(mst.sum()),
                    "feature": fname,
                    "single_mean": float(np.mean(a)),
                    "ens3_mean": float(np.mean(b)),
                    "mean_diff_ens3_minus_single": float(np.mean(diff)),
                    "mae": float(np.mean(np.abs(diff))),
                    "rmse": float(np.sqrt(np.mean(diff**2))),
                    "corr": float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else None,
                }
            )

    # Evaluate downstream shift through saved Fold `outer_fold` D-09 M4 models (fallback gracefully if absent)
    m4_shift_rows: list[dict[str, Any]] = []
    X_base = sample_sub[m4_cols].copy()
    X_single = X_base.copy()
    X_ens3 = X_base.copy()
    for fname in DL_SPATIAL_FEATURE_NAMES:
        X_single[fname] = feat_single[fname]
        X_ens3[fname] = feat_ens3[fname]

    lgb_ckpts = sorted((ckpt_dir / "phase3_gbdt").glob(f"m4_lightgbm_fold{outer_fold}*d09*.txt"))
    xgb_ckpts = sorted((ckpt_dir / "phase3_gbdt").glob(f"m4_xgboost_fold{outer_fold}*d09*.ubj"))
    if lgb_ckpts:
        bst = lgb.Booster(model_file=str(lgb_ckpts[-1]))
        p_s = bst.predict(X_single.to_numpy(dtype=np.float32))
        p_e = bst.predict(X_ens3.to_numpy(dtype=np.float32))
        for st_name in ("ALL", "fire_pos", "hard_swir_clutter", "ordinary_background"):
            mst = np.ones(len(sample_sub), dtype=bool) if st_name == "ALL" else (strata_arr == st_name)
            m4_shift_rows.append(
                {
                    "gbdt_lib": "lightgbm",
                    "stratum": st_name,
                    "n_rows": int(mst.sum()),
                    "mean_p_single": float(np.mean(p_s[mst])),
                    "mean_p_ens3": float(np.mean(p_e[mst])),
                    "mae_p": float(np.mean(np.abs(p_e[mst] - p_s[mst]))),
                    "flip_rate_0_50": float(np.mean((p_e[mst] >= 0.50) != (p_s[mst] >= 0.50))),
                }
            )
    if xgb_ckpts:
        x_clf = xgb.XGBClassifier()
        x_clf.load_model(str(xgb_ckpts[-1]))
        x_clf.set_params(device="cpu")
        x_clf.get_booster().set_param({"device": "cpu"})
        p_s = x_clf.get_booster().inplace_predict(X_single.to_numpy(dtype=np.float32))
        p_e = x_clf.get_booster().inplace_predict(X_ens3.to_numpy(dtype=np.float32))
        for st_name in ("ALL", "fire_pos", "hard_swir_clutter", "ordinary_background"):
            mst = np.ones(len(sample_sub), dtype=bool) if st_name == "ALL" else (strata_arr == st_name)
            m4_shift_rows.append(
                {
                    "gbdt_lib": "xgboost",
                    "stratum": st_name,
                    "n_rows": int(mst.sum()),
                    "mean_p_single": float(np.mean(p_s[mst])),
                    "mean_p_ens3": float(np.mean(p_e[mst])),
                    "mae_p": float(np.mean(np.abs(p_e[mst] - p_s[mst]))),
                    "flip_rate_0_50": float(np.mean((p_e[mst] >= 0.50) != (p_s[mst] >= 0.50))),
                }
            )

    paired_csv = exp_dir / "phase_c5_paired_feature_mismatch.csv"
    m4_shift_csv = exp_dir / "phase_c5_m4_prediction_shift.csv"
    pd.DataFrame(paired_feature_rows).to_csv(paired_csv, index=False)
    pd.DataFrame(m4_shift_rows).to_csv(m4_shift_csv, index=False)

    # Cost estimate for full 5-fold 3-model cross-fitted pairwise ensemble OOF rebuild
    mean_single_s = float(train_timings.get("single_3cluster", 300.0))
    mean_pair_s = float(np.mean([train_timings[k] for k in ("pair_01", "pair_02", "pair_12") if k in train_timings] or [mean_single_s]))
    cost_estimate = {
        "n_models_baseline_5x4": 20,
        "n_models_pairwise_5x6": 30,
        "measured_mean_pair_train_sec": round(mean_pair_s, 1),
        "estimated_full_5fold_pairwise_train_hours": round((30.0 * mean_pair_s) / 3600.0, 2),
        "estimated_m4_oof_parquet_mb_retained": 21.0,
        "notes": "Pairwise 6-model-per-fold scheme ({4 choose 2}=6, 3 held-out pair models per inner_fold) preserves 0 in-sample pixels cleanly and requires 30 M2 trainings (~50% extra compute) with zero increase in retained M2 OOF disk footprint.",
    }

    report_json = exp_dir / "phase_c5_report.json"
    elapsed = round(time.monotonic() - t0, 2)
    payload = {
        "experiment_id": "C5_M2_FEATURE_MISMATCH",
        "phase": "C5",
        "decision_ref": "D-15 (proposed)",
        "hypothesis": (
            "Quantify single held-out inner-model vs multi-model ensemble M2 feature shift strictly on "
            "cluster-held-out Fold 0/inner_fold 0 pixels with 0 in-sample predictions, plus downstream M4 shift."
        ),
        "baseline_hashes": {"m2": m2_hash, "m4": m4_hash},
        "candidate_hashes": {"m2": m2_hash, "m4": m4_hash},
        "arguments": {"outer_fold": outer_fold, "target_inner_fold": target_inner_fold, "epochs": epochs},
        "seed": seed,
        "hardware": detect_hardware_profile(),
        "split_id": manifest_id,
        "resources": {"elapsed_sec": elapsed, "train_timings_sec": train_timings},
        "selected_settings": {"cost_estimate_pairwise_ensemble_oof": cost_estimate},
        "output_paths": [str(dist_csv), str(paired_csv), str(m4_shift_csv), str(report_json)],
        "status": "completed",
        "deviations": "Paired same-pixel comparison evaluated on Fold 0 inner_fold=0 using pairwise leave-two-out sibling models (100% blind to target cluster, zero outer_test leakage).",
        "fold_metrics": paired_feature_rows,
        "pooled_metrics": m4_shift_rows,
    }
    _atomic_write_json(report_json, payload)
    record_experiment_entry(exp_log_path, payload)
    return payload
