"""Phase 3 same-fold comparison tables and figures across B_RULES, M1, M2, and M4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eval.metrics import METRIC_CONTRACT_VERSION, SIZE_BINS, compute_binary_metrics_from_counts
from src.utils.config import REPO_ROOT, compute_config_hash, load_config, resolve_repo_path

COMPARISON_FOLD_COLS: tuple[str, ...] = (
    "model_stage",
    "model_name",
    "outer_fold",
    "split_manifest_id",
    "metric_contract_version",
    "config_hash",
    "threshold_policy",
    "threshold",
    "threshold_selection_method",
    "tuning_split",
    "micro_tp",
    "micro_fp",
    "micro_fn",
    "micro_tn",
    "valid_pixels",
    "gt_fire_pixels",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "micro_iou",
    "scene_macro_f1",
    "scene_macro_iou",
    "pr_auc",
    "iou_tiny_1_2px",
    "recall_tiny_1_2px",
    "tp_tiny_1_2px",
    "fp_tiny_1_2px",
    "fn_tiny_1_2px",
    "iou_small_3_10px",
    "recall_small_3_10px",
    "tp_small_3_10px",
    "fp_small_3_10px",
    "fn_small_3_10px",
    "iou_large_gt_10px",
    "recall_large_gt_10px",
    "tp_large_gt_10px",
    "fp_large_gt_10px",
    "fn_large_gt_10px",
    "zero_fire_tile_fp_pixels",
    "zero_fire_tile_valid_pixels",
    "zero_fire_tile_fp_rate",
)


def _format_grid_policy(prefix: str, grid_min: float, grid_max: float, grid_steps: int) -> str:
    return f"{prefix}:grid_{grid_min:g}_{grid_max:g}_{int(grid_steps)}"


def _annotate_stage_provenance(
    stage: str,
    df: pd.DataFrame,
    *,
    cfg: dict[str, Any],
    tables_dir: Path,
    repo_root: Path,
) -> pd.DataFrame:
    """Attach and validate per-stage `config_hash` and `threshold_policy` without mixing hashes."""
    out = df.copy()
    base_yaml = repo_root / "configs" / "base.yaml"

    if stage == "B_RULES":
        if "config_hash" not in out.columns or out["config_hash"].isna().all():
            out["config_hash"] = compute_config_hash(cfg)
        out["threshold_policy"] = "D-04:deterministic_rule"
    elif stage == "M2":
        m2_prov_path = tables_dir / "m2_oof_provenance.json"
        m2_prov = (
            json.loads(m2_prov_path.read_text(encoding="utf-8"))
            if m2_prov_path.is_file()
            else {}
        )
        m2_yaml = repo_root / "configs" / "m2_unet.yaml"
        if "config_hash" not in out.columns or out["config_hash"].isna().all():
            if m2_prov.get("config_hash"):
                out["config_hash"] = str(m2_prov["config_hash"])
            elif m2_yaml.is_file() and base_yaml.is_file():
                out["config_hash"] = compute_config_hash(
                    load_config(m2_yaml, base_config=base_yaml)
                )
            else:
                out["config_hash"] = "unrecorded"
        if m2_yaml.is_file() and base_yaml.is_file():
            m2_cfg = load_config(m2_yaml, base_config=base_yaml)
            exp_m2_hash = compute_config_hash(m2_cfg)
            obs_m2_hashes = set(out["config_hash"].astype(str))
            if obs_m2_hashes != {exp_m2_hash}:
                raise ValueError(
                    f"M2 config_hash {sorted(obs_m2_hashes)} does not match current config {exp_m2_hash!r}"
                )
            tcfg = m2_cfg["inference"]["oof_threshold_tuning"]
            out["threshold_policy"] = _format_grid_policy(
                "D-04",
                float(tcfg["grid_min"]),
                float(tcfg["grid_max"]),
                int(tcfg["grid_steps"]),
            )
        else:
            out["threshold_policy"] = "D-04:grid_0.05_0.95_181"
    elif stage in {"M1", "M4"}:
        if "config_hash" not in out.columns or out["config_hash"].isna().any():
            raise ValueError(f"{stage} fold metrics CSV is missing required non-null config_hash values")
        for mname, grp in out.groupby("model_name", sort=False):
            hashes = set(grp["config_hash"].astype(str))
            if len(hashes) != 1:
                raise ValueError(
                    f"{stage}/{mname} mixes multiple config_hashes in one table: {sorted(hashes)}"
                )
        stage_yaml = repo_root / "configs" / ("m1_tabular.yaml" if stage == "M1" else "m4_hybrid.yaml")
        if stage_yaml.is_file() and base_yaml.is_file():
            stage_cfg = load_config(stage_yaml, base_config=base_yaml)
            exp_hash = compute_config_hash(stage_cfg)
            obs_hashes = set(out["config_hash"].astype(str))
            if obs_hashes != {exp_hash}:
                raise ValueError(
                    f"{stage} fold metrics config_hash {sorted(obs_hashes)} does not match current config {exp_hash!r}"
                )
            cv_cfg = stage_cfg["cv_for_trees_and_threshold"]
            gmin = float(cv_cfg["grid_min"])
            gmax = float(cv_cfg["grid_max"])
            gsteps = int(cv_cfg["grid_steps"])
            prefix = "D-09" if (abs(gmax - 0.9999) < 1e-9 and gsteps == 1900) else "D-07"
            out["threshold_policy"] = _format_grid_policy(prefix, gmin, gmax, gsteps)
        else:
            out["threshold_policy"] = "configured_inner_oof_grid"
    else:
        raise ValueError(f"Unsupported stage {stage!r}")

    for mname, grp in out.groupby("model_name", sort=False):
        if grp["config_hash"].astype(str).nunique() != 1:
            raise ValueError(f"{stage}/{mname} has non-unique config_hash across folds")
        if grp["threshold_policy"].astype(str).nunique() != 1:
            raise ValueError(f"{stage}/{mname} has non-unique threshold_policy across folds")
    return out


def _normalize_fold_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "threshold" not in out.columns:
        out["threshold"] = np.nan
    if "tuning_split" not in out.columns:
        out["tuning_split"] = None
    for col in COMPARISON_FOLD_COLS:
        if col not in out.columns:
            out[col] = np.nan
    return out[list(COMPARISON_FOLD_COLS)]


def build_phase3_comparison_tables(
    *,
    cfg: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Assemble same-fold and aggregate comparison CSVs for B_RULES, M1, M2, and M4."""
    if cfg is None:
        cfg = load_config()
    tables_dir = resolve_repo_path(cfg["paths"]["tables_dir"], repo_root=repo_root)
    manifest_id = str(cfg["splits"]["split_manifest_id"])

    required_files = {
        "B_RULES": tables_dir / "b_rules_fold_metrics.csv",
        "M2": tables_dir / "m2_fold_metrics.csv",
        "M1": tables_dir / "m1_fold_metrics.csv",
        "M4": tables_dir / "m4_fold_metrics.csv",
    }
    frames: list[pd.DataFrame] = []
    for stage, p in required_files.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing {stage} fold metrics CSV required for comparison: {p}")
        df = pd.read_csv(p)
        if not (df["split_manifest_id"].astype(str) == manifest_id).all():
            raise ValueError(f"{p.name} split_manifest_id does not match {manifest_id!r}")
        if not (df["metric_contract_version"].astype(str) == METRIC_CONTRACT_VERSION).all():
            raise ValueError(
                f"{p.name} metric_contract_version does not match {METRIC_CONTRACT_VERSION!r}"
            )
        annotated = _annotate_stage_provenance(
            stage, df, cfg=cfg, tables_dir=tables_dir, repo_root=repo_root
        )
        frames.append(_normalize_fold_df(annotated))

    combined = pd.concat(frames, ignore_index=True)

    # Order cleanly: B_RULES -> M1 -> M2 -> M4
    stage_rank = {"B_RULES": 0, "M1": 1, "M2": 2, "M4": 3}
    model_order = {
        "Kato": 0,
        "Liu": 1,
        "Murphy": 2,
        "Voting": 3,
        "Intersection": 4,
        "pure_physics_20m_lightgbm": 10,
        "pure_physics_20m_xgboost": 11,
        "resnet18_unet_3band": 20,
        "hybrid_unet_20m_lightgbm": 30,
        "hybrid_unet_20m_xgboost": 31,
    }
    combined["_sr"] = combined["model_stage"].map(lambda s: stage_rank.get(str(s), 99))
    combined["_mo"] = combined["model_name"].map(lambda m: model_order.get(str(m), 99))
    combined = (
        combined.sort_values(["_sr", "_mo", "outer_fold"])
        .drop(columns=["_sr", "_mo"])
        .reset_index(drop=True)
    )

    fold_cmp_path = tables_dir / "phase3_model_comparison_fold.csv"
    combined.to_csv(fold_cmp_path, index=False)

    # Verify conservation & identical 5-fold GT totals across all models
    for (stage, mname), grp in combined.groupby(["model_stage", "model_name"], sort=False):
        if set(grp["outer_fold"].astype(int)) != {0, 1, 2, 3, 4}:
            raise ValueError(f"{stage}/{mname} does not cover all 5 outer folds 0..4")
        for row in grp.itertuples(index=False):
            tp_s = int(row.tp_tiny_1_2px + row.tp_small_3_10px + row.tp_large_gt_10px)
            fp_s = int(row.fp_tiny_1_2px + row.fp_small_3_10px + row.fp_large_gt_10px)
            fn_s = int(row.fn_tiny_1_2px + row.fn_small_3_10px + row.fn_large_gt_10px)
            if tp_s != int(row.micro_tp) or fp_s != int(row.micro_fp) or fn_s != int(row.micro_fn):
                raise AssertionError(f"Size-bin conservation failed on {stage}/{mname} fold {row.outer_fold}")

    summary_rows: list[dict[str, Any]] = []
    for (stage, mname), grp in combined.groupby(["model_stage", "model_name"], sort=False):
        tot_tp = int(grp["micro_tp"].sum())
        tot_fp = int(grp["micro_fp"].sum())
        tot_fn = int(grp["micro_fn"].sum())
        tot_val = int(grp["valid_pixels"].sum())
        tot_gt = int(grp["gt_fire_pixels"].sum())
        pooled = compute_binary_metrics_from_counts(tot_tp, tot_fp, tot_fn)
        zf_fp = int(grp["zero_fire_tile_fp_pixels"].sum())
        zf_val = int(grp["zero_fire_tile_valid_pixels"].sum())
        pr_vals = grp["pr_auc"].dropna()
        th_vals = grp["threshold"].dropna()
        zf_rates = grp["zero_fire_tile_fp_rate"].dropna()

        srow: dict[str, Any] = {
            "model_stage": stage,
            "model_name": mname,
            "split_manifest_id": manifest_id,
            "metric_contract_version": METRIC_CONTRACT_VERSION,
            "config_hash": str(grp["config_hash"].iloc[0]),
            "threshold_policy": str(grp["threshold_policy"].iloc[0]),
            "n_folds": len(grp),
            "fold_mean_threshold": float(th_vals.mean()) if len(th_vals) else None,
            "fold_mean_micro_precision": float(grp["micro_precision"].mean()),
            "fold_std_micro_precision": float(grp["micro_precision"].std(ddof=1)),
            "fold_mean_micro_recall": float(grp["micro_recall"].mean()),
            "fold_std_micro_recall": float(grp["micro_recall"].std(ddof=1)),
            "fold_mean_micro_f1": float(grp["micro_f1"].mean()),
            "fold_std_micro_f1": float(grp["micro_f1"].std(ddof=1)),
            "fold_mean_micro_iou": float(grp["micro_iou"].mean()),
            "fold_std_micro_iou": float(grp["micro_iou"].std(ddof=1)),
            "fold_mean_scene_macro_f1": float(grp["scene_macro_f1"].mean()),
            "fold_std_scene_macro_f1": float(grp["scene_macro_f1"].std(ddof=1)),
            "fold_mean_scene_macro_iou": float(grp["scene_macro_iou"].mean()),
            "fold_std_scene_macro_iou": float(grp["scene_macro_iou"].std(ddof=1)),
            "fold_mean_pr_auc": float(pr_vals.mean()) if len(pr_vals) else None,
            "fold_std_pr_auc": float(pr_vals.std(ddof=1)) if len(pr_vals) > 1 else None,
            "fold_mean_iou_tiny_1_2px": float(grp["iou_tiny_1_2px"].dropna().mean()),
            "fold_std_iou_tiny_1_2px": float(grp["iou_tiny_1_2px"].dropna().std(ddof=1)),
            "fold_mean_iou_small_3_10px": float(grp["iou_small_3_10px"].dropna().mean()),
            "fold_std_iou_small_3_10px": float(grp["iou_small_3_10px"].dropna().std(ddof=1)),
            "fold_mean_iou_large_gt_10px": float(grp["iou_large_gt_10px"].dropna().mean()),
            "fold_std_iou_large_gt_10px": float(grp["iou_large_gt_10px"].dropna().std(ddof=1)),
            "fold_mean_zero_fire_tile_fp_rate": float(zf_rates.mean()) if len(zf_rates) else None,
            "pooled_valid_pixels": tot_val,
            "pooled_gt_fire_pixels": tot_gt,
            "pooled_tp": tot_tp,
            "pooled_fp": tot_fp,
            "pooled_fn": tot_fn,
            "pooled_micro_precision": pooled["precision"],
            "pooled_micro_recall": pooled["recall"],
            "pooled_micro_f1": pooled["f1"],
            "pooled_micro_iou": pooled["iou"],
            "pooled_zero_fire_tile_fp_pixels": zf_fp,
            "pooled_zero_fire_tile_fp_rate": float(zf_fp / zf_val) if zf_val > 0 else None,
        }
        for b in SIZE_BINS:
            btp = int(grp[f"tp_{b}"].sum())
            bfp = int(grp[f"fp_{b}"].sum())
            bfn = int(grp[f"fn_{b}"].sum())
            srow[f"pooled_iou_{b}"] = float(btp / (btp + bfp + bfn)) if (btp + bfp + bfn) > 0 else None
            srow[f"pooled_recall_{b}"] = float(btp / (btp + bfn)) if (btp + bfn) > 0 else None
        summary_rows.append(srow)

    summary_df = pd.DataFrame(summary_rows)
    sum_cmp_path = tables_dir / "phase3_model_comparison_summary.csv"
    summary_df.to_csv(sum_cmp_path, index=False)

    # Build paired M4 vs M1 / M2 delta table across outer folds
    delta_rows: list[dict[str, Any]] = []
    m2_sub = combined.loc[combined["model_name"] == "resnet18_unet_3band"].set_index("outer_fold")
    for lib in ("lightgbm", "xgboost"):
        m1_name = f"pure_physics_20m_{lib}"
        m4_name = f"hybrid_unet_20m_{lib}"
        m1_sub = combined.loc[combined["model_name"] == m1_name].set_index("outer_fold")
        m4_sub = combined.loc[combined["model_name"] == m4_name].set_index("outer_fold")
        if m1_sub.empty or m4_sub.empty:
            continue
        for f in range(5):
            r1 = m1_sub.loc[f]
            r4 = m4_sub.loc[f]
            r2 = m2_sub.loc[f]
            delta_rows.append(
                {
                    "gbdt_lib": lib,
                    "outer_fold": f,
                    "m1_config_hash": str(r1["config_hash"]),
                    "m2_config_hash": str(r2["config_hash"]),
                    "m4_config_hash": str(r4["config_hash"]),
                    "d_m4_minus_m1_micro_f1": float(r4["micro_f1"] - r1["micro_f1"]),
                    "d_m4_minus_m1_scene_macro_f1": float(r4["scene_macro_f1"] - r1["scene_macro_f1"]),
                    "d_m4_minus_m1_pr_auc": float(r4["pr_auc"] - r1["pr_auc"]),
                    "d_m4_minus_m1_tiny_iou": float(r4["iou_tiny_1_2px"] - r1["iou_tiny_1_2px"]),
                    "d_m4_minus_m1_small_iou": float(r4["iou_small_3_10px"] - r1["iou_small_3_10px"]),
                    "d_m4_minus_m1_large_iou": float(r4["iou_large_gt_10px"] - r1["iou_large_gt_10px"]),
                    "d_m4_minus_m2_micro_f1": float(r4["micro_f1"] - r2["micro_f1"]),
                    "d_m4_minus_m2_scene_macro_f1": float(r4["scene_macro_f1"] - r2["scene_macro_f1"]),
                    "d_m4_minus_m2_pr_auc": float(r4["pr_auc"] - r2["pr_auc"]),
                    "d_m4_minus_m2_tiny_iou": float(r4["iou_tiny_1_2px"] - r2["iou_tiny_1_2px"]),
                    "d_m4_minus_m2_small_iou": float(r4["iou_small_3_10px"] - r2["iou_small_3_10px"]),
                    "d_m4_minus_m2_large_iou": float(r4["iou_large_gt_10px"] - r2["iou_large_gt_10px"]),
                }
            )
    delta_path = tables_dir / "phase3_m4_paired_deltas.csv"
    pd.DataFrame(delta_rows).to_csv(delta_path, index=False)

    return {
        "fold_comparison_csv": str(fold_cmp_path),
        "summary_comparison_csv": str(sum_cmp_path),
        "paired_deltas_csv": str(delta_path),
        "summary_rows": summary_rows,
        "delta_rows": delta_rows,
    }


def generate_phase3_figures(
    *,
    cfg: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, str]:
    """Generate compact Phase 3 comparison figures under `outputs/figures/`."""
    if cfg is None:
        cfg = load_config()
    tables_dir = resolve_repo_path(cfg["paths"]["tables_dir"], repo_root=repo_root)
    figures_dir = resolve_repo_path(cfg["paths"]["figures_dir"], repo_root=repo_root)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fold_df = pd.read_csv(tables_dir / "phase3_model_comparison_fold.csv")
    sum_df = pd.read_csv(tables_dir / "phase3_model_comparison_summary.csv")

    label_map = {
        "Kato": "Rule: Kato",
        "Liu": "Rule: Liu",
        "Murphy": "Rule: Murphy",
        "Voting": "Rule: Voting",
        "Intersection": "Rule: Intersect",
        "pure_physics_20m_lightgbm": "M1 LightGBM",
        "pure_physics_20m_xgboost": "M1 XGBoost",
        "resnet18_unet_3band": "M2 ResNet18-UNet",
        "hybrid_unet_20m_lightgbm": "M4 LightGBM",
        "hybrid_unet_20m_xgboost": "M4 XGBoost",
    }
    color_map = {
        "B_RULES": "#7f8c8d",
        "M1": "#2980b9",
        "M2": "#e67e22",
        "M4": "#138a8a",
    }

    # Figure 1: Primary CV Summary (Micro F1, Scene-Macro F1, PR-AUC, Tiny 1-2 px IoU)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    panels = [
        ("fold_mean_micro_f1", "fold_std_micro_f1", "Micro F1 (5-Fold Mean ± SD)"),
        ("fold_mean_scene_macro_f1", "fold_std_scene_macro_f1", "Scene-Macro Fire F1 (5-Fold Mean ± SD)"),
        ("fold_mean_pr_auc", "fold_std_pr_auc", "Micro PR-AUC (5-Fold Mean ± SD)"),
        ("fold_mean_iou_tiny_1_2px", "fold_std_iou_tiny_1_2px", "Tiny Fire (1–2 px) IoU (5-Fold Mean ± SD)"),
    ]
    labels = [label_map.get(m, m) for m in sum_df["model_name"]]
    colors = [color_map.get(s, "#34495e") for s in sum_df["model_stage"]]
    x = np.arange(len(sum_df))

    for ax, (mean_col, std_col, title) in zip(axes.ravel(), panels):
        vals = sum_df[mean_col].fillna(0.0).to_numpy()
        errs = sum_df[std_col].fillna(0.0).to_numpy()
        bars = ax.bar(x, vals, yerr=errs, capsize=3, color=colors, alpha=0.9, edgecolor="#1c2833", linewidth=0.6)
        for xi, v, bar in zip(x, vals, bars):
            if np.isnan(sum_df.loc[xi, mean_col]):
                bar.set_alpha(0.15)
                ax.text(xi, 0.03, "N/A", ha="center", va="bottom", fontsize=7, color="#555555")
            else:
                ax.text(xi, v + errs[xi] + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.08)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "ConformalFire-MLDL Phase 3: Fusioka 24-Cluster 5-Fold Primary CV Comparison\n"
        "(metric_contract=v1.0; M1/M4 D-09 [0.05, 0.9999]; M2 D-04 [0.05, 0.95])",
        fontsize=12.0,
        fontweight="bold",
    )
    fig1_path = figures_dir / "phase3_primary_cv_comparison.png"
    fig.savefig(fig1_path, dpi=180)
    plt.close(fig)

    # Figure 2: Size-stratified IoU & per-fold variability across main models (Murphy, Voting, M1, M2, M4)
    focus_models = [
        "Murphy",
        "Voting",
        "pure_physics_20m_lightgbm",
        "pure_physics_20m_xgboost",
        "resnet18_unet_3band",
        "hybrid_unet_20m_lightgbm",
        "hybrid_unet_20m_xgboost",
    ]
    focus_sum = sum_df[sum_df["model_name"].isin(focus_models)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)

    # Left: Size-stratified pooled IoU
    ax0 = axes[0]
    fx = np.arange(len(focus_sum))
    w = 0.25
    for idx_b, (b_col, b_lbl, col) in enumerate(
        [
            ("pooled_iou_tiny_1_2px", "Tiny (1–2 px)", "#c0392b"),
            ("pooled_iou_small_3_10px", "Small (3–10 px)", "#f39c12"),
            ("pooled_iou_large_gt_10px", "Large (>10 px)", "#138a8a"),
        ]
    ):
        bv = focus_sum[b_col].fillna(0.0).to_numpy()
        ax0.bar(fx + (idx_b - 1) * w, bv, width=w, label=b_lbl, color=col, alpha=0.9, edgecolor="#1c2833", linewidth=0.5)
    ax0.set_xticks(fx)
    ax0.set_xticklabels([label_map.get(m, m) for m in focus_sum["model_name"]], rotation=28, ha="right", fontsize=8.5)
    ax0.set_ylim(0.0, 1.0)
    ax0.set_ylabel("Pooled Size-Stratified IoU")
    ax0.set_title("Active-Fire Size-Stratified IoU (1–2 px vs >10 px)", fontsize=10.5, fontweight="bold")
    ax0.legend(frameon=False, fontsize=8.5)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Per-fold Scene-Macro F1 variability
    ax1 = axes[1]
    line_specs = [
        ("Voting", "Rule: Voting", "#7f8c8d", ":"),
        ("pure_physics_20m_lightgbm", "M1 LightGBM", "#2980b9", "--"),
        ("pure_physics_20m_xgboost", "M1 XGBoost", "#5dade2", "--"),
        ("resnet18_unet_3band", "M2 ResNet18-UNet", "#e67e22", "-."),
        ("hybrid_unet_20m_lightgbm", "M4 LightGBM", "#138a8a", "-"),
        ("hybrid_unet_20m_xgboost", "M4 XGBoost", "#0b5345", "-"),
    ]
    y_vals = []
    for mname, lbl, col, ls in line_specs:
        sub = fold_df[fold_df["model_name"] == mname].sort_values("outer_fold")
        if not sub.empty:
            y_vals.extend(sub["scene_macro_f1"].dropna().tolist())
        ax1.plot(sub["outer_fold"], sub["scene_macro_f1"], marker="o", linestyle=ls, color=col, label=lbl, linewidth=1.8)
    ax1.set_xticks([0, 1, 2, 3, 4])
    ax1.set_xticklabels([f"Fold {f}" for f in range(5)], fontsize=9)
    if y_vals:
        ax1.set_ylim(max(0.0, min(y_vals) - 0.05), min(1.0, max(y_vals) + 0.08))
    else:
        ax1.set_ylim(0.0, 1.0)
    ax1.set_ylabel("Scene-Macro Fire F1")
    ax1.set_title("Outer-Fold Variability (Scene-Macro Fire F1)", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8, ncol=2)
    ax1.grid(True, linestyle="--", alpha=0.35)

    fig2_path = figures_dir / "phase3_size_stratified_and_fold_variability.png"
    fig.savefig(fig2_path, dpi=180)
    plt.close(fig)

    return {
        "primary_cv_png": str(fig1_path),
        "size_and_variability_png": str(fig2_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 3 comparison tables and figures.")
    parser.add_argument("--no-figures", action="store_true", default=False)
    args = parser.parse_args()
    cfg = load_config()
    tbls = build_phase3_comparison_tables(cfg=cfg)
    figs = {} if args.no_figures else generate_phase3_figures(cfg=cfg)
    print(json.dumps({"tables": tbls, "figures": figs}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
