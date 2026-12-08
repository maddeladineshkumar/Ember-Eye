---
name: conformalfire-stage2-gbdt-and-transfer
description: >-
  Build the native 20 m 18-feature Parquet store, train and tune Stage-2 tabular LightGBM and
  XGBoost models (M1 pure physics and M4 DL+ML hybrid), run full-pixel CV evaluation, and
  execute zero-shot Seamlines OOD and CalFire S2-25Fires external evaluation. Use when
  implementing or running Phases 3–4, src/features/, src/models/tabular_gbdt.py, or
  src/eval/metrics.py.
---

# ConformalFire Stage-2 GBDT & External Transfer (Phases 3–4)

Follow [exact_implementation.md](../../../docs/exact_implementation.md), [PIPELINE_AND_EXPERIMENTS.md](../../../docs/PIPELINE_AND_EXPERIMENTS.md), `configs/m1_tabular.yaml`, and `configs/m4_hybrid.yaml`.

## Phase 3: Native `20 m` Feature Store, `M1` & `M4`

1. **Exact Feature Contract (`grid_mode = native_20m_pixel`, zero `160 m` coarsening)**:
   - Guard all denominators with `eps = 1e-8`; clip spectral ratios to `[0.0, 100.0]`; assert zero `NaN`/`Inf`.
   - **`swir_physics` (`8`, in `M1` & `M4`):** `b12_swir2`, `b11_swir1`, `b8a_nir`, `swir_ratio_12_11`, `swir_nir_ratio_12_8a`, `swir_diff_12_11`, `swir_nir_diff_12_8a`, `sat_swir`.
   - **`local_contrast_texture` (`5`, in `M1` & `M4`):** `b12_local_contrast_15x15`, `ratio_12_8a_local_contrast_15x15`, `b12_3x3_max`, `b12_grad_energy` (reflect-padded `3×3` central-diff gradient magnitude), `b12_laplacian_energy` (4-neighbor Laplacian magnitude).
   - **`dl_spatial` (`5`, in `M4` only):** `p_dl`, `dl_logit`, `h_dl_entropy`, `p_dl_3x3_mean`, `p_dl_9x9_max`.
   - Keep `data/features/*.parquet` strictly fold-isolated and `< 2 GB`.
2. **Training Sampling vs. Full-Pixel Evaluation**:
   - **Train sampling:** Keep 100% of valid `mask1` positives inside `outer_train` plus `20×` stratified negatives (ordinary background + high-SWIR hard clutter `B12 >= 0.25 & B12/B8A < 2.0` per locked `D-03` ratio/seed).
   - **Inference:** Predict on **every valid native `20 m` pixel** (`256×256` / `512×512`)—never evaluate only on sampled subsets.
3. **Inner-Train Tuning & Same-Fold Comparison**:
   - Tune `n_estimators` (early stopping `50` rounds on `average_precision` / `aucpr`) and binary threshold `τ*` (`0.05..0.95`, `181` steps, `scene_macro_fire_f1`) strictly via `inner_cluster_4fold_oof` inside `outer_train`.
   - Report the locked metric suite across `B_RULES`, `M1`, `M2`, and `M4` on identical outer folds: Micro `P/R/F1/IoU`, Scene-Macro `F1/IoU`, `PR-AUC`, connected-component Size-Stratified `IoU` (`1–2 px`, `3–10 px`, `>10 px`), and zero-fire tile FPR.

## Phase 4: Zero-Shot External & Sensitivity Evaluation

1. **Fusioka Seamlines (`1,278` patches in `gdal_patches_441/`)**:
   - Freeze `M1`/`M2`/`M4` weights, normalizers, and `τ*`; evaluate with **zero fine-tuning** and log commission FPR (`seamline_fp_rate`).
2. **CalFire `S2-25Fires` (Pinned Test Incidents Only)**:
   - Evaluate strictly zero-shot on the pinned test incidents (`Slater`, `Hopkins`, `Windy`, `CALDWELL`; `432` chips). **Never** fit normalizers, tune thresholds, or select models on any CalFire partition.
   - Convert `uint8` via `[0.60, 0.50, 0.45]`, flag `sat_swir = (u8_B11 == 255) | (u8_B12 == 255)`, apply only the fold's Fusioka `outer_train` normalization, and mask `ignore == 255`.
   - **Honest Annotation Separation:** Report pixel metrics against distributed masks explicitly as **SWIR rule-mask agreement** (`calfire_rule_mask_f1`/`iou`); report the separate `233`-chip analyst review strictly at supported chip/component units (`calfire_review_chip_agreement`/`component_agreement`) with denominators stated.
3. **Macro-Regional Holdout (`>= 1,000 km`)**: Run the locked sensitivity check when geography supports it.

## Exit Verification Gate

- Exact feature names, group membership, and order match `configs/m1_tabular.yaml` and `configs/m4_hybrid.yaml`.
- Every run row in `active_fire_registry.db` has `config_hash`, `seed`, `split_manifest_id`, `metric_contract_version`, `tuning_split = 'outer_train'`, and zero external contamination.
