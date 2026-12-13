# Project Roadmap (Phases 0–6)

This is the one-page phase index. The authoritative task sequence, deliverables, stop conditions, and exit evidence are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md); product scope and acceptance requirements are in [PRD.md](PRD.md).

| Phase | Outcome | Primary execution | Status in this checkout |
|---|---|---|---|
| 0 | Readiness, decisions, and protocol lock | Local `.venv/` (`3.11.18`, `gpu_small_crop_fp16`) | **Passed & closed.** `preflight` clean (`outputs/logs/phase0_preflight.json`), `8/8` `pytest` passed, YAML contracts reconciled, and `D-01`–`D-06` accepted in [DECISIONS.md](DECISIONS.md). |
| 1 | Verified datasets and cluster-disjoint split manifest | Local CPU | **Passed.** Raw data inventory and expected counts reconciled; split audit reports zero tile/cluster overlap, locked pairs intact, and the macro holdout at 5,873.47 km; all five `B_RULES` baselines logged. See the Phase 1 evidence package below. |
| 2 | M2 inner-fold OOF features | Local GPU (`gpu_small_crop_fp16`) | **Passed.** Five outer folds completed (`m2_fold_metrics.csv`, `m2_summary.csv`, 5 `completed` SQLite runs, fold-isolated OOF and handoff Parquet exports). Pooled micro F1 `0.8144`, scene-macro F1 `0.6691 ± 0.0302`, PR-AUC `0.8364 ± 0.1353`. |
| 3 | Native-20 m features, M1/M4 training, primary CV | Local CPU/GPU (`CUDA` median + CPU `hist` / `XGBoost`) | **Reconciled under `D-09` (historical `D-07` preserved).** Current `D-09` (`[0.05, 0.9999]` / `1,900` pts) completes all 10 `M1` (`359f46fe4ef5c9cd`) + 10 `M4` (`868103e4df50e0e0`) runs across Folds 0–4 and rebuilds same-fold Phase 3 comparison (`M2` leads F1 `0.7868`, `M4` XGBoost leads AP `0.8571`; `M1` LightGBM reaches `0.6898` F1 / `0.6361` macro F1). Historical pre-`D-09` (`254305e72e6453fe` / `3d5cb5acb8cd3517`) tables are preserved under `outputs/tables/historical_pre_d09/`. |
| 4 | Seamlines, CalFire, and macro-regional check | Local CPU/GPU (`phase4_external.py`, `macro_regional.py`) | **Verified (`D-09` frozen package).** External tracks verified against `M1` `359f46fe4ef5c9cd`, `M2` `834683611a2a081d`, and `M4` `868103e4df50e0e0` (`phase4_provenance.json`): `Seamlines` (`M2` `1.06e-6`, `M4` `1.28e-5`/`1.68e-5`), `CalFire` (`432` rule-mask `0.6773` vs `233`-chip analyst `0.8567`/`0.8437`). South America `22-vs-4` macro holdout (`5,873.47 km`) executed once (`M2` `0.9009` F1 / `0.9507` AP, `M4` LGBM `0.8514` F1 / `0.2842` tiny IoU; `macro_regional_*`); pre-`D-09` outputs preserved in `outputs/tables/historical_pre_d09/`. |
| 5 | M5a empirical non-empty triage | Local CPU/GPU (`clean_rebuild.py`, `conformal.py`) | **Refreshed & verified (`D-08` on `nested_v2` `D-09`).** All 5 folds audited (`can_proceed=true`) and evaluated across `10` M5a runs (`120` `conformal_audit` rows, `empty_fraction == 0.0`, `D-08` `higher` rank, `cfg_m4_hash = 868103e4df50e0e0`, `cfg_m5_hash = 6ff30bfae6e2380c`). `raw_empty_rate` and `nested_v2` model distinction disclosed; zero finite-sample/OOD guarantees claimed. |
| 6 | M5b explanation audit, reporting, cleanup | Local CPU/CUDA (`grouped_shap.py`, `Finished/`) | **Refreshed & closed (`D-09` matched M1/M4 + Phase D).** Matched Phase 3 `M1`/`M4` TreeSHAP (`max residual 9.80e-6 <= 1e-4` across 80 checks), `70` M5b DB rows, LOGO ΔAP, and collinearity verified; [../Finished/FINAL_PROJECT_REPORT.md](../Finished/FINAL_PROJECT_REPORT.md), `Finished/tables/`, and `Finished/figures/` rebuilt; all verification, storage (`< 200 MB`), registry (`0` running), `94/94` `pytest`, and `git diff --check` gates pass. |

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

## Phase 4–6 & Phase D Evidence

- **Phase 4 (`src/eval/phase4_external.py`, refreshed `2026-12-11` for `D-09` in `outputs/tables/phase4_provenance.json`):**
  - `Fusioka Seamlines` (`1,278` patches, `83,623,905` valid pixels): `M2` 5-fold mean OOD FP rate `1.06e-6` vs. `M4` XGBoost `1.28e-5`, `M4` LightGBM `1.68e-5`, `M1` XGBoost `2.73e-5`, and `M1` LightGBM `3.27e-5`.
  - `CalFire S2-25Fires`: distributed SWIR rule-mask pixel agreement on `432` test chips (`113,245,630` valid px; `M2` F1 `0.6773`, `M4` LightGBM `0.6274`, `M4` XGBoost `0.5850`, `M1` LightGBM `0.5073`, `M1` XGBoost `0.4501`) is reported strictly separately from `233`-chip analyst review (`55` hand-positive, `178` hand-negative, `1,008` components; `M2` chip agreement `0.8567` / component agreement `0.8437` vs. `M4` LightGBM `0.6601` / `0.6759`, `M4` XGBoost `0.6137` / `0.5650`, `M1` LightGBM `0.6455` / `0.5815`, and `M1` XGBoost `0.6936` / `0.5786`).
  - Historical pre-`D-09` Phase 4 CSVs/provenance (`254305e72e6453fe` / `3d5cb5acb8cd3517`) are preserved in `outputs/tables/historical_pre_d09/`.
  - *Phase D Macro-Regional Holdout (`src/eval/macro_regional.py`, run once `2026-12-13`):* Locked `22`-vs-`4` South America holdout (`{T19FDA, T20JQR, T21LVK, T22MEA}`, `min_haversine_km = 5,873.47 km >= 1,000 km`, `104,912,780` valid px, `4,354` fire px) ran once with all fitting strictly inside 22 training tiles (`M2` `0.9009` F1 / `0.9507` AP / `0` T19FDA FPs; `M4` LightGBM `0.8514` F1 / `0.2842` tiny IoU / `0` FPs; `M4` XGBoost `0.8363` F1 / `0.8986` AP; `M1` XGBoost `0.8317` F1 / `0.9057` AP; `M1` LightGBM `0.8149` F1 / `0.2825` tiny IoU); single-region/shared-swath limits in `outputs/tables/macro_regional_provenance.json` and `outputs/figures/phase_d_macro_regional_comparison.png`.
- **Phase 5 (`src/uq_xai/clean_rebuild.py` & `src/uq_xai/conformal.py`, refreshed `2026-12-13` under `D-08` & `D-09`):**
  - Rebuilt Folds `0–4` cleanly (`conformal --audit-only --source clean_nested_v2` `can_proceed = true`) with frozen `D-09` hashes (`cfg_m2_hash = 834683611a2a081d`, `cfg_m4_hash = 868103e4df50e0e0`, `cfg_m5_hash = 6ff30bfae6e2380c`) and calibrated `10` M5a runs (`120` `conformal_audit` rows) using `D-08` `higher` rank (`empty_fraction == 0.0` via Review routing; `raw_empty_rate` `0.214–0.406` Fusioka / `0.292–0.466` CalFire; `claim_finite_sample_coverage = False` & `claim_out_of_region_guarantee = False`). Uses the separate `nested_v2` M4 rebuild (`outputs/tables/m5_clean_v2/nested_v2_vs_baseline_comparison.csv`).
- **Phase 6 (`src/uq_xai/grouped_shap.py`, refreshed `2026-12-13` on matched `D-09` `M1`/`M4`):**
  - Evaluated strictly on matched frozen `D-09` Phase 3 `M1` (`359f46fe4ef5c9cd`) and `M4` (`868103e4df50e0e0`) checkpoints (`16,853` M1 LGBM, `17,131` M1 XGB, `16,725` M4 LGBM, `16,616` M4 XGB pixels; `dl_spatial = N/A` for M1). All `80` raw log-odds additivity checks passed `<= 1e-4` (global max residual `9.800e-6`); `70` M5b DB rows (`20` TreeSHAP + `50` LOGO) and collinearity disclosure (`VIF` up to `8.70` / `7.51`) verify unique DL (`−0.0617` AP drop on `M4` XGB) and SWIR/contrast contributions.

## Phases B–D Improvement Audit & Closeout (`D-10`–`D-18` Complete)

- **Metric-contract fix & regression test (`D-17`):** `src/eval/phase_bc_experiments.py::sweep_weighted_threshold_grid` was fixed so zero-fire tiles are excluded from `weighted_scene_macro_f1` and reported separately (`weighted_zf_fp_rate`, `zero_fire_tile_fp_pixels`, `zero_fire_tile_fp_rate`), matching accepted `D-04`/`D-07` and sibling utilities (`src/eval/metrics.py::StreamingThresholdSweep`, `src/models/tabular_gbdt.py::select_threshold_oof_weighted`). Verified with `test_sweep_weighted_threshold_grid_excludes_zero_fire_tiles_and_matches_d09` in `tests/test_metrics_and_b_rules.py`.
- **Phase B (`B1`–`B5`, positive-tile `scene_macro_f1`):** `B1` (`phase_b1_m2_threshold_*`, rerun under the fixed sweep; saved full-pop D-04 `tau*` `[0.74, 0.95, 0.945, 0.905, 0.82]` unchanged), `B2` (`val_scene_macro_f1_best` inner `+0.0032` vs `val_f1_05` `0.6792`), `B3` (`bce_plus_dice` hash `8abde764c98def20`, inner `+0.0027`), `B4` (40-epoch saturation check), and `B5` (`2x` tiny oversampling, inner `+0.0103` to `0.6896`, outer micro F1 `0.8011` / `smF1` `0.6814` / `AP` `0.8598` / `iou_tiny` `0.2136`) yielded no candidate passing the `>= +0.020` inner screening bar.
- **Phase C (`C1`, `C2a`, `C2b`, `C3`, `C4` corrected inner-only recomputation; `C5` Fold 0 / inner-fold 0 pilot):**
  - Corrected inner-only evidence (`phase_c{1,2a,2b,3,4}_corrected_inner_*` and `*_CORRECTED_INNER` in `outputs/tables/phase_bc_experiment_log.json`, `eval_outer_test=False`) confirmed **zero** Phase C candidates passed the pre-registered `>= +0.020` inner `oof_ht_scene_macro_f1` bar and AP guardrails (`C1` `M4 LGBM` `freq=1` `+0.0056`; `C2a` `M4 LGBM` `fit_ht_mean1` `+0.0088` failed AP guardrail; `C2b` `M4 XGB` `val_ht_logloss` `+0.0113` failed AP guardrail; `C3` `reg_lambda` max `+0.0033` failed AP guardrail; `C4` `cal_none` won all 4 families).
  - Pre-fix Stage B outer outputs remain preserved untouched and labeled exploratory-only under the pre-fix metric in `outputs/tables/experiments/EXPLORATORY_STAGE_B_NOTICE.md` and `outputs/tables/phase_bc_experiment_log.json`; they were not used to rank candidates.
  - `C5` (`C5_M2_FEATURE_MISMATCH`) remains explicitly bounded as a Fold 0 / inner-fold 0 pilot only (`69,828` held-out pixels, `4,307` `fire_pos` px; `dl_logit` shift `+5.851` on `fire_pos`, downstream M4 `mae_p <= 9.84e-5`).
- **Baseline retention & Phase D closeout (`D-18`):** Under the pre-registered inner-only adoption rule, the **locked `D-09` baseline is retained** (`base` `d213602c8df6458c`, `M1` `359f46fe4ef5c9cd`, `M2` `834683611a2a081d`, `M4` `868103e4df50e0e0`, `M5` `6ff30bfae6e2380c`). **Phase D is complete and verified**: macro-regional `>= 1,000 km` holdout executed once, Phase 4 external provenance verified, `M5a` (`D-08`) and `M5b` (`D-09`) refreshed, [../Finished/FINAL_PROJECT_REPORT.md](../Finished/FINAL_PROJECT_REPORT.md) + curated tables/figures rebuilt cleanly, SQLite audited (`210` completed, `0` stale `running`), storage caps verified (`< 200 MB` outputs, `< 5 MB` logs, `< 2048 MB` features), `94/94` `pytest` passed, and `git diff --check` clean.
