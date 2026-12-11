# Curated result tables

These are copies of the experiment tables used in [the final report](../FINAL_PROJECT_REPORT.md). The source copies remain under `outputs/tables/`.

## Dataset and split

- `dataset_manifest.csv` — observed datasets and their recorded counts.
- `fusioka_24c_5f_seed42_v1_fold_summary.csv` and `fusioka_24c_5f_seed42_v1_tile_folds.csv` — fold allocation summaries.
- `split_audit_fusioka_24c_5f_seed42_v1.json` — split/leakage audit evidence.

## Primary CV and model selection

- `phase3_model_comparison_summary.csv` — main five-fold summary across rules, M1, M2, and M4.
- `phase3_model_comparison_fold.csv` — corresponding fold-by-fold metrics.
- `phase3_m4_paired_deltas.csv` — paired per-fold M4 comparisons against M1 and M2.
- `phase3_tile_metrics.csv` — metrics at tile level for variability inspection.
- `b_rules_summary.csv` — summary of the five classical rules.
- `m1_*`, `m2_*`, and `m4_*` — model-specific summaries and fold metrics.
- `phase3_provenance.json` — model, split, and feature-generation provenance.

## External evaluation

- `phase4_seamlines_*` — Seamlines false-alarm and OOD diagnostics.
- `phase4_calfire_rule_mask_*` — agreement with CalFire distributed rule masks; these are not human pixel-ground-truth scores.
- `phase4_calfire_analyst_review_*` — analyst-reviewed chip/component agreement on the 233-chip subset.
- `phase4_provenance.json` — external evaluation provenance and scope.

## Uncertainty and explainability

- `phase5_m5a_*` — M5a calibration/triage summaries across units and external tracks. Read with the Phase 5 provenance caveat in the report.
- `phase6_m5b_treeshap_*` — grouped SHAP group and feature summaries.
- `phase6_m5b_logo_ablation_*` — retrained Leave-One-Group-Out effects and fold-level values.
- `phase6_m5b_collinearity_*` — feature-correlation and collinearity disclosures.
- `phase6_m5b_additivity_residuals.csv` — TreeSHAP additivity audit values.
- `phase6_m5b_provenance.json` — Phase 6 sample and run provenance.
