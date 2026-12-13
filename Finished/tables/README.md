# Curated result tables

These files are exact synced copies of the verified experiment tables and provenance records summarized in [FINAL_PROJECT_REPORT.md](../FINAL_PROJECT_REPORT.md). Source artifacts remain under `../../outputs/tables/`. Historical pre-`D-09` snapshots are preserved separately under `../../outputs/tables/historical_pre_d09/`.

## Dataset and split provenance

- `dataset_manifest.csv` — verified datasets, observed counts (`12,584` / `11,983` / `11,978`, `1,278`, `2,148`), and SHA-256 status.
- `fusioka_24c_5f_seed42_v1_fold_summary.csv` and `fusioka_24c_5f_seed42_v1_tile_folds.csv` — 24-cluster 5-fold split allocation and macro-regional assignment.
- `split_audit_fusioka_24c_5f_seed42_v1.json` — zero-leakage and geographic separation audit (`min_haversine_km = 5,873.47`).

## Primary CV (`D-09` frozen package)

- `phase3_model_comparison_summary.csv` and `phase3_model_comparison_fold.csv` — same-fold summary and fold metrics across `B_RULES`, `M1`, `M2`, and `M4`.
- `phase3_m4_paired_deltas.csv` — paired fold deltas comparing `M4` against `M1` and `M2`.
- `phase3_tile_metrics.csv` — per-tile metrics across all 26 Fusioka tiles.
- `b_rules_summary.csv` — summary of Kato, Liu, Murphy, Voting, and Intersection.
- `m1_*`, `m2_*`, and `m4_*` — model-stage summaries and fold metrics.
- `phase3_provenance.json` — model, split, `D-07`, `D-09`, and Parquet provenance.

## Macro-regional holdout & zero-shot external checks

- `macro_regional_summary.csv`, `macro_regional_tile_metrics.csv`, and `macro_regional_provenance.json` — locked `22-vs-4` South America sensitivity check (`min_haversine_km = 5,873.47`).
- `phase4_seamlines_fold_metrics.csv` and `phase4_seamlines_summary.csv` — `1,278`-patch Seamlines OOD commission audit.
- `phase4_calfire_rule_mask_*` — agreement with CalFire distributed SWIR rule masks (`432` test chips; not human pixel ground truth).
- `phase4_calfire_analyst_review_*` — analyst-reviewed chip/component agreement (`233`-chip subset; separated from rule-mask metrics).
- `phase4_external_vs_phase3_comparison.csv` and `phase4_provenance.json` — verified `D-09` external alignment and provenance.

## Refreshed M5a triage & M5b explainability

- `phase5_m5a_*` — refreshed `D-08` full-population `nested_v2` conformal triage summaries and provenance (`cfg_m4_hash = 868103e4df50e0e0`, `cfg_m5_hash = 6ff30bfae6e2380c`).
- `nested_v2_vs_baseline_comparison.csv` — comparison between `nested_v2` M4 rebuild and primary `D-09` Phase 3 M4 checkpoints.
- `phase6_m5b_treeshap_*` — grouped and per-feature `TreeSHAP` summaries for matched `D-09` Phase 3 `M1` and `M4`.
- `phase6_m5b_logo_ablation_*` — retrained Leave-One-Group-Out group effects across all 5 outer folds.
- `phase6_m5b_collinearity_*` and `phase6_m5b_additivity_residuals.csv` — `R²`/`VIF` collinearity disclosure and `80` `<= 1e-4` additivity checks.
- `phase6_m5b_provenance.json` — refreshed `M5b` run provenance.
