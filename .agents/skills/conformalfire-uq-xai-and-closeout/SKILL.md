---
name: conformalfire-uq-xai-and-closeout
description: >-
  Run Phase 5 non-empty 3-way Conformal Fire Triage (M5a) and Phase 6 disentangled 3-group
  TreeSHAP + Leave-One-Group-Out delta PR-AUC (M5b), generate final tables/figures, audit
  active_fire_registry.db, and verify the <200 MB cleanup gate. Use when working on
  src/uq_xai/, src/eval/reporting.py, conformal calibration, SHAP auditing, or milestone
  closeout.
---

# ConformalFire UQ, Grouped TreeSHAP & Milestone Closeout (Phases 5–6)

Follow [exact_implementation.md](../../../docs/exact_implementation.md), [PIPELINE_AND_EXPERIMENTS.md](../../../docs/PIPELINE_AND_EXPERIMENTS.md), [CLEANUP_AND_MAINTENANCE.md](../../../docs/CLEANUP_AND_MAINTENANCE.md), and `configs/m5_uq_xai.yaml`.

## Phase 5: Non-Empty 3-Way Conformal Fire Triage (`M5a`)

1. **Leak-Free Calibration Inside `outer_train`**:
   - Calibrate strictly via `inner_cluster_cross_conformal` inside `outer_train` at `alpha ∈ {0.05, 0.10}` using vectorized NumPy (`use_mapie: false`, `quantile_method = "higher"`).
   - **Never** touch `outer_test`, `Seamlines`, or `CalFire` during quantile calibration.
2. **Both Required Calibration Modes**:
   - **Marginal (`marginal_nonempty_triage`):** Pool calibration nonconformity scores `s_i = 1 - p_hat(y_i | x_i)` across all inner-held-out pixels; compute `k = min(ceil((n + 1) * (1 - alpha)), n)` order statistic `q` and set `q_0 = q_1 = q`.
   - **Class-Mondrian (`mondrian_class_conditional_nonempty`):** Compute `q_0` from `y = 0` scores `1 - p_hat(0|x)` and `q_1` from `y = 1` scores `1 - p_hat(1|x)` separately using the same `k` rule.
3. **Non-Empty Output Routing & Bounded Claims**:
   - Raw membership: `raw_0 = (p_hat <= q_0)`, `raw_1 = (p_hat >= 1.0 - q_1)`.
   - Route empty boundary pixels `neither = (~raw_0) & (~raw_1)` to `{0, 1}` (`Review`): `in_0 = raw_0 | neither`, `in_1 = raw_1 | neither`.
   - Verify **`empty_fraction == 0.0` ALWAYS** and log `raw_empty_rate`.
   - **Reporting discipline:** Report `pixel_20m`, `patch_256`, and `scene_or_cluster_macro` summaries, plus `Seamlines` & `CalFire` abstention/commission diagnostics. **Never** claim standard finite-sample or OOD coverage guarantees (spatial dependence + OOF-vs-4-model-mean shift make all figures empirical diagnostics only).

## Phase 6: Stage-Disentangled 3-Group `TreeSHAP` (`M5b`) & Closeout

1. **`M1 vs. M4` Grouped `TreeSHAP`**:
   - Run `shap.TreeExplainer(..., feature_perturbation="tree_path_dependent")` in log-odds space on **both `LightGBM` and `XGBoost`** for `M1` (`13` feats; `dl_spatial` marked N/A, never `0`) and `M4` (`18` feats; all `3` groups).
   - Use `N >= 10,000` stratified pixels across `TP/FP/FN/TN`, fire sizes (`1–2 px`, `3–10 px`, `>10 px`), saturated cores (`sat_swir == 1`), and `Seamline` FPs.
   - Assert exact log-odds additivity: `max(abs(base + shap.sum(axis=1) - raw_margin)) <= 1e-4`.
2. **Leave-One-Group-Out Ablation & Collinearity**:
   - Compute Drop-Group `ΔPR-AUC` for every group present (`2` groups for `M1`, `3` groups for `M4`) and disclose cross-group collinearity (`dl_spatial` vs. SWIR features).
3. **Final Audit & Storage Cleanup Gate**:
   - Export compact CSV tables (`outputs/tables/`) and figures (`outputs/figures/`).
   - Audit `data/active_fire_registry.db`: zero stale `status = 'running'` rows; all `completed` rows link to valid metrics, `conformal_audit` rows, and existing artifacts.
   - Confirm `data/downloads/*.zip`, `last.pth`, and `*.tmp` are deleted; combined active checkpoints + all `outputs/` `< 200 MB`; `data/features/*.parquet` `< 2 GB`; `.gitignore` clean; full `pytest -v` passes with zero skipped/relaxed assertions.
