# Exploratory Pre-Fix Stage B Artifacts Notice

The Stage B and pre-fix Phase C artifacts listed below remain **preserved unmodified** for provenance auditability and **must NOT be used to select, promote, or rank candidates**, because they were generated prior to fixing the zero-fire-tile F1 defect in `src/eval/phase_bc_experiments.py::sweep_weighted_threshold_grid`:

- **Pre-fix bug diagnosed:** `sweep_weighted_threshold_grid` previously assigned `F1 = 1.0` (`fp == 0`) or `0.0` (`fp > 0`) to zero-fire tiles and averaged them together with fire-bearing tiles inside `weighted_scene_macro_f1`, violating accepted **D-04 / D-07** (`scene_macro_fire_f1` averages fire-bearing tiles only; zero-fire false alarms are reported separately via `zero_fire_tile_fp_rate` / `weighted_zf_fp_rate`).
- **Preserved exploratory Stage B / pre-fix Phase C files:**
  - `phase_c1_row_bagging_outer_folds.csv`, `phase_c1_row_bagging_outer_summary.csv`, `phase_c1_row_bagging_report.json`
  - `phase_c2a_fit_weights_*` and `phase_c2a_stage_b_outer_folds.csv`, `phase_c2a_stage_b_outer_summary.csv`, `phase_c2a_stage_b_report.json`
  - `phase_c2b_val_selection_*` and `phase_c2b_stage_b_outer_folds.csv`, `phase_c2b_stage_b_outer_summary.csv`, `phase_c2b_stage_b_report.json`
  - `phase_c3_reg_lambda_*` and `phase_c3_stage_b_outer_folds.csv`, `phase_c3_stage_b_outer_summary.csv`, `phase_c3_stage_b_report.json`
  - `phase_c4_calibration_*`
- **Authoritative repaired inner-fold Phase C artifacts (computed strictly post-fix with `eval_outer_test=False`):**
  - `phase_c1_corrected_inner_*` (`C1_LGBM_ROW_BAGGING_CORRECTED_INNER`)
  - `phase_c2a_corrected_inner_*` (`C2A_HT_FIT_WEIGHTS_CORRECTED_INNER`)
  - `phase_c2b_corrected_inner_*` (`C2B_HT_VAL_SELECTION_CORRECTED_INNER`)
  - `phase_c3_corrected_inner_*` (`C3_BOUNDED_REG_LAMBDA_CORRECTED_INNER`)
  - `phase_c4_corrected_inner_*` (`C4_CALIBRATION_AND_ERROR_AUDIT_CORRECTED_INNER`)
- **C5 Pilot Scope:** `phase_c5_*` (`C5_M2_FEATURE_MISMATCH`) is strictly a **Fold 0 / inner-fold 0 pilot** only, not a five-fold general result.
