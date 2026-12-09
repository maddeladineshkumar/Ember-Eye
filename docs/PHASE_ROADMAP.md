# Project Roadmap (Phases 0–6)

This is the one-page phase index. The authoritative task sequence, deliverables, stop conditions, and exit evidence are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md); product scope and acceptance requirements are in [PRD.md](PRD.md).

| Phase | Outcome | Primary execution | Status in this checkout |
|---|---|---|---|
| 0 | Readiness, decisions, and protocol lock | Local `.venv/` (`3.11.18`, `gpu_small_crop_fp16`) | **Passed & closed.** `preflight` clean (`outputs/logs/phase0_preflight.json`), `8/8` `pytest` passed, YAML contracts reconciled, and `D-01`–`D-06` accepted in [DECISIONS.md](DECISIONS.md). |
| 1 | Verified datasets and cluster-disjoint split manifest | Local CPU | **Passed.** Raw data inventory and expected counts reconciled; split audit reports zero tile/cluster overlap, locked pairs intact, and the macro holdout at 5,873.47 km; all five `B_RULES` baselines logged. See the Phase 1 evidence package below. |
| 2 | M2 inner-fold OOF features | Local GPU (`gpu_small_crop_fp16`) | **Passed.** Five outer folds completed (`m2_fold_metrics.csv`, `m2_summary.csv`, 5 `completed` SQLite runs, fold-isolated OOF and handoff Parquet exports). Pooled micro F1 `0.8144`, scene-macro F1 `0.6691 ± 0.0302`, PR-AUC `0.8364 ± 0.1353`. |
| 3 | Native-20 m features, M1/M4 training, primary CV | Local CPU/GPU (`CUDA` median + `XGBoost` CUDA fit, CPU LightGBM/eval) | **Passed (honest mixed result; D-07 documented).** Fold-isolated native-20 m Parquets (`1132.23 MB`), 20 active M1/M4 runs completed across Folds 0–4 (`8` interrupted Fold 4 and Fold 2 rows marked `failed`), and same-fold comparison tables/figures generated. PR-AUC is strong (`0.8628` M4 XGBoost vs `0.8364` M2), while binary thresholds under D-03 `20:1` training priors cap at `0.95`, giving higher recall (`0.982`–`0.983`) at lower precision (`0.336`–`0.402`) than M2 (`0.840`). See Phase 3 evidence below. |
| 4 | Seamlines and CalFire zero-shot evaluation | Local CPU/tabular | Not started / implementation pending |
| 5 | M5a empirical non-empty triage | Local CPU/tabular | Not started / implementation pending |
| 6 | M5b explanation audit, reporting, cleanup | Local CPU/tabular | Not started / implementation pending |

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

- **Phase 2 (prior session verified on disk):** `outputs/tables/m2_fold_metrics.csv`, `outputs/tables/m2_summary.csv`, five inner-fold OOF feature files (`outputs/predictions/m2_oof_dl_spatial_fold0.parquet` through `fold4.parquet`), and five 4-model ensemble outer-test handoff archives (`data/features/m2_handoff/outer_test_fold*_zdl_f16.parquet`) exist with zero active M2 `.pth` checkpoints retained beyond the handoff budget.
- **Phase 3 (verified on 2026-12-09 under `D-07`):**
  - Fold-isolated feature store (`1132.23 MB < 2048 MB`): `data/features/m1_train_fold{0..4}.parquet` (13 features), `data/features/m4_train_fold{0..4}.parquet` (18 features), and `data/features/feature_store_manifest.json` with zero `outer_test` leakage and zero `NaN`/`Inf` values.
  - All 20 active Stage-2 GBDT runs (M1 LightGBM, M1 XGBoost, M4 LightGBM, M4 XGBoost across Folds 0–4) completed and logged to `data/active_fire_registry.db` (`70` completed total: `25` `B_RULES` + `5` `M2` + `20` prior `M1`/`M4` from `20261209T080510Z`/`20261209T084256Z` + `20` active `M1`/`M4` across `20261209T091822Z`/`20261209T102109Z`/`20261209T103638Z`; `8` interrupted Fold 4 and Fold 2 rows marked `failed`; `0` running).
  - Reproducible metrics, per-fold inner validation provenance, checkpoints, and figures: `outputs/tables/m1_fold_metrics.csv`, `outputs/tables/m1_summary.csv`, `outputs/tables/m4_fold_metrics.csv`, `outputs/tables/m4_summary.csv`, `outputs/tables/phase3_model_comparison_fold.csv`, `outputs/tables/phase3_model_comparison_summary.csv`, `outputs/tables/phase3_m4_paired_deltas.csv`, `outputs/tables/phase3_tile_metrics.csv`, `outputs/tables/phase3_provenance.json`, `outputs/tables/phase3_fold0_provenance.json` through `phase3_fold4_provenance.json`, `outputs/predictions/stage2_oof_probs_fold0.parquet` through `fold4.parquet`, `outputs/checkpoints/phase3_gbdt/` (20 active checkpoints, `11.88 MB`), `outputs/figures/phase3_primary_cv_comparison.png`, and `outputs/figures/phase3_size_stratified_and_fold_variability.png`.
  - Retained `outputs/` budget: `43.37 MB < 200 MB`; `outputs/logs/`: `0.022 MB < 5 MB`.
  - Verification on 2026-12-09: `.venv/bin/pytest -v` passed all `62` tests cleanly (`tests/test_features.py`, `tests/test_tabular_gbdt.py`, and all Phase 0–2 suites).

---

**Docs Navigation (04/13 · Track 1: Plan & Scope):** ← [DECISIONS.md](DECISIONS.md) · [Docs Hub](README.md) · **Next:** [novelty.md](novelty.md) →
