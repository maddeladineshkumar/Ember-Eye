# Project Roadmap (Phases 0–6)

This is the one-page phase index. The authoritative task sequence, deliverables, stop conditions, and exit evidence are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md); product scope and acceptance requirements are in [PRD.md](PRD.md).

| Phase | Outcome | Primary execution | Status in this checkout |
|---|---|---|---|
| 0 | Readiness, decisions, and protocol lock | Local `.venv/` (`3.11.18`, `gpu_small_crop_fp16`) | **Passed & closed.** `preflight` clean (`outputs/logs/phase0_preflight.json`), `8/8` `pytest` passed, YAML contracts reconciled, and `D-01`–`D-06` accepted in [DECISIONS.md](DECISIONS.md). |
| 1 | Verified datasets and cluster-disjoint split manifest | Local CPU | **Passed.** Raw data inventory and expected counts reconciled; split audit reports zero tile/cluster overlap, locked pairs intact, and the macro holdout at 5,873.47 km; all five `B_RULES` baselines logged. See the Phase 1 evidence package below. |
| 2 | M2 inner-fold OOF features | Local GPU (`gpu_small_crop_fp16`) | **Passed.** Five outer folds completed (`m2_fold_metrics.csv`, `m2_summary.csv`, 5 `completed` SQLite runs, fold-isolated OOF and handoff Parquet exports). Pooled micro F1 `0.8144`, scene-macro F1 `0.6691 ± 0.0302`, PR-AUC `0.8364 ± 0.1353`. |
| 3 | Native-20 m features, M1/M4 training, primary CV | Local CPU/GPU (`CUDA` median + CPU `hist` / `XGBoost`) | **Reconciled under `D-09` (historical `D-07` preserved).** Current `D-09` (`[0.05, 0.9999]` / `1,900` pts) completes all 10 `M1` (`359f46fe4ef5c9cd`) + 10 `M4` (`868103e4df50e0e0`) runs across Folds 0–4 and rebuilds same-fold Phase 3 comparison (`M2` leads F1 `0.7868`, `M4` XGBoost leads AP `0.8571`; `M1` LightGBM reaches `0.6898` F1 / `0.6361` macro F1). Historical pre-`D-09` (`254305e72e6453fe` / `3d5cb5acb8cd3517`) tables are preserved under `outputs/tables/historical_pre_d09/`. |
| 4 | Seamlines and CalFire zero-shot evaluation | Local CPU/GPU (`phase4_external.py`) | **Refreshed for `D-09` zero-shot tracks; macro-regional holdout deferred to Phase D.** Verified against `M1` `359f46fe4ef5c9cd`, `M2` `834683611a2a081d`, and `M4` `868103e4df50e0e0` (`outputs/tables/phase4_provenance.json`). `Seamlines`: `M2` `1.06e-6`, `M4` XGB `1.28e-5`, `M4` LGBM `1.68e-5`, `M1` XGB `2.73e-5`, `M1` LGBM `3.27e-5`. `CalFire` (`432` rule-mask vs. `233` analyst chips): `M2` leads (`0.6773` rule F1; `0.8567`/`0.8437` chip/component); pre-`D-09` outputs preserved in `outputs/tables/historical_pre_d09/`. |
| 5 | M5a empirical non-empty triage | Local CPU/GPU (`conformal.py`, `nested_v2` M4 rebuild) | **Stale (historical `nested_v2` pre-`D-08` package; regeneration deferred to Phase D).** Saved `10` M5a runs (`120` `conformal_audit` rows, `empty_fraction == 0.0`) predated `D-08` (`2026-12-11` rank fix) and used the pre-`D-09` `nested_v2` M4 rebuild (`3d5cb5acb8cd3517`). Marked stale in `outputs/tables/phase5_m5a_provenance.json` and `outputs/tables/m5_clean_v2/README.md`. |
| 6 | M5b explanation audit, reporting, cleanup | Local CPU/CUDA (`grouped_shap.py`, historical Phase 3 M1 & M4) | **Historical package-specific (`254305e72e6453fe` / `3d5cb5acb8cd3517`; refresh deferred to Phase D).** Saved TreeSHAP (`max residual 1.50e-5 <= 1e-4`), `70` M5b DB rows, and LOGO ablations match the pre-`D-09` Phase 3 checkpoints only (`outputs/tables/phase6_m5b_provenance.json`). They are labeled historical/package-specific until Phase D refreshes M5b on the final selected package. |

## Dependency flow

`Phase 0 → Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6`

Phase 4 can begin after a clean Phase 3 model and threshold package exists. Phase 5 calibration is performed separately within each outer-training fold and its evaluation remains on that fold's untouched test set. Phase 6 may prepare reporting templates earlier, but final claims require completed upstream results.

## Model flow

`(B12, B11, B8A) at native 20 m → M2 ResNet18-UNet inner-fold OOF spatial features + SWIR/texture features → M4 LightGBM/XGBoost`

Compare `B_RULES`, `M1`, and `M2` on the same outer folds. `B_DAFDM` is optional and must be labeled as an adaptation unless source architecture and protocol are matched. `M5a` adds empirical triage to M4; `M5b` compares grouped explanations and ablations for M1 and M4.

## Shared acceptance gates

- Verified source inventory and observed counts; zero tile/cluster leakage.
- Zero NaN/Inf in normalized tensors and feature tables; preserve unclipped L1C reflectance and valid/saturation/ignore masks.
- No external-set fitting or tuning; M4 training uses only inner-fold OOF M2 features.
- M5a `empty_fraction == 0.0`, with raw empty rate logged and no finite-sample or OOD coverage guarantee claimed.
- M5b TreeSHAP log-odds additivity residual `<= 1e-4` and Leave-One-Group-Out `ΔPR-AUC`.
- Completed run records, required metrics and artifacts; full verification and storage/cleanup gates pass.

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for phase-specific required outputs and stop/recovery conditions. A phase is not complete merely because its config or test exists.

## Phase 1 evidence

- `outputs/tables/dataset_manifest.csv`, `data/file_inventory_sha256.csv`, and `outputs/tables/ingestion_audit.csv` record the observed datasets, per-file SHA-256 inventory, and reconciled counts. No original archives were present in `data/downloads/` (`preextracted_original_zips_absent`).
- `outputs/tables/split_manifest_fusioka_24c_5f_seed42_v1.json` and `outputs/tables/split_audit_fusioka_24c_5f_seed42_v1.json` record the deterministic outer/inner splits and passed leakage audit.
- `data/active_fire_registry.db` contains 16,010 patch rows, zero NaN/Inf rows, and 25 completed `B_RULES` fold runs.
- `outputs/tables/b_rules_fold_metrics.csv` and `outputs/tables/b_rules_summary.csv` contain the recomputed fold and pooled metrics for Kato, Liu, Murphy, Voting, and Intersection.
- Verification on 2026-12-08: `.venv/bin/python -m src.data.ingest`, `.venv/bin/python -m src.eval.b_rules`, and `.venv/bin/pytest -q` completed successfully (31 passed).

## Phase 2 & Phase 3 evidence

- **Phase 2 (`M2`, `834683611a2a081d`) & Phase 3 (Historical `D-07` vs. Current `D-09`):**
  - Fold-isolated native-20 m feature store (`1,132.23 MB < 2,048 MB`): `data/features/m1_train_fold{0..4}.parquet` (13 features), `data/features/m4_train_fold{0..4}.parquet` (18 features), and `data/features/feature_store_manifest.json` with zero `outer_test` leakage and zero `NaN`/`Inf` values.
  - Historical pre-`D-09` (`2026-12-09`, `M1` `254305e72e6453fe`, `M4` `3d5cb5acb8cd3517`, `181`-point grid `[0.05, 0.95]`) CSV/JSON summaries are preserved in `outputs/tables/historical_pre_d09/`.
  - Current `D-09` (`2026-12-11`, `1,900`-point grid `[0.05, 0.9999]`) completes all 10 `M1` (`359f46fe4ef5c9cd`) + 10 `M4` (`868103e4df50e0e0`) outer-fold runs in `data/active_fire_registry.db` (`200` completed runs total across the registry, `20` historical failed runs, `0` running) and rebuilds `outputs/tables/m1_fold_metrics.csv`, `outputs/tables/m1_summary.csv`, `outputs/tables/m4_fold_metrics.csv`, `outputs/tables/m4_summary.csv`, `outputs/tables/phase3_model_comparison_fold.csv`, `outputs/tables/phase3_model_comparison_summary.csv`, `outputs/tables/phase3_m4_paired_deltas.csv`, `outputs/tables/phase3_tile_metrics.csv`, `outputs/tables/phase3_provenance.json`, `outputs/tables/phase3_fold{0..4}_provenance.json`, `outputs/predictions/stage2_oof_probs_fold{0..4}.parquet`, and the Phase 3 figures (each explicitly recording `config_hash`, `threshold_policy`, and `metric_contract_version = "v1.0"`).

---

**Docs Navigation (04/13 · Track 1: Plan & Scope):** ← [DECISIONS.md](DECISIONS.md) · [Docs Hub](README.md) · **Next:** [novelty.md](novelty.md) →


---

## Phase 4–6 Evidence & Remaining Caveats

- **Phase 4 (`src/eval/phase4_external.py`, refreshed `2026-12-11` for `D-09` in `outputs/tables/phase4_provenance.json`):**
  - `Fusioka Seamlines` (`1,278` patches, `83,623,905` valid pixels): `M2` 5-fold mean OOD FP rate `1.06e-6` vs. `M4` XGBoost `1.28e-5`, `M4` LightGBM `1.68e-5`, `M1` XGBoost `2.73e-5`, and `M1` LightGBM `3.27e-5`.
  - `CalFire S2-25Fires`: distributed SWIR rule-mask pixel agreement on `432` test chips (`113,245,630` valid px; `M2` F1 `0.6773`, `M4` LightGBM `0.6274`, `M4` XGBoost `0.5850`, `M1` LightGBM `0.5073`, `M1` XGBoost `0.4501`) is reported strictly separately from `233`-chip analyst review (`55` hand-positive, `178` hand-negative, `1,008` components; `M2` chip agreement `0.8567` / component agreement `0.8437` vs. `M4` LightGBM `0.6601` / `0.6759`, `M4` XGBoost `0.6137` / `0.5650`, `M1` LightGBM `0.6455` / `0.5815`, and `M1` XGBoost `0.6936` / `0.5786`).
  - Historical pre-`D-09` Phase 4 CSVs/provenance (`254305e72e6453fe` / `3d5cb5acb8cd3517`) are preserved in `outputs/tables/historical_pre_d09/`.
  - Caveat: `macro_regional_holdout` (separate 22-vs-4 South America re-train) was not executed (`not_executed_in_phase4_existing_models_only`) and waits for Phase D.
- **Phase 5 (`src/uq_xai/conformal.py`, `src/uq_xai/clean_rebuild.py` — STALE AS OF `D-08`/`D-09`):**
  - Completed `10` M5a runs and `120` `conformal_audit` rows on `2026-12-10` with `empty_fraction == 0.0` across all `eval_unit`, `cal_mode`, and `alpha in {0.05, 0.10}` combinations (`claim_finite_sample_coverage = False`, `empirical_only_spatial_dependence`).
  - **Stale status:** Uses the separate `nested_v2` fixed 40-epoch M4 rebuild (`3d5cb5acb8cd3517`) and predates `D-08`'s finite-sample conformal rank fix (`2026-12-11`). Marked stale in `outputs/tables/phase5_m5a_provenance.json` and `outputs/tables/m5_clean_v2/README.md`; do not regenerate until Phase D final selection.
- **Phase 6 (`src/uq_xai/grouped_shap.py` — HISTORICAL PACKAGE-SPECIFIC):**
  - Evaluated on `2026-12-10` using the **historical pre-`D-09` Phase 3 `M1` (`254305e72e6453fe`) and `M4` (`3d5cb5acb8cd3517`) checkpoints** (`outputs/checkpoints/phase3_gbdt/`).
  - Stratified raw log-odds `tree_path_dependent` TreeSHAP (`17,022` M1 LGBM, `17,029` M1 XGB, `16,744` M4 LGBM, `16,781` M4 XGB pixels) passed `<= 1e-4` additivity everywhere (max residual `1.5017e-5`); `dl_spatial` is marked `N/A` in M1; `70` M5b rows (`20` TreeSHAP + `50` LOGO) and collinearity disclosure (`VIF` up to `8.70` / `7.18`) apply only to those historical pre-`D-09` hashes (`outputs/tables/phase6_m5b_provenance.json`) and must be refreshed in Phase D after final model selection.
