# Project Roadmap (Phases 0–6)

This is the one-page phase index. The authoritative task sequence, deliverables, stop conditions, and exit evidence are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md); product scope and acceptance requirements are in [PRD.md](PRD.md).

| Phase | Outcome | Primary execution | Status in this checkout |
|---|---|---|---|
| 0 | Readiness, decisions, and protocol lock | Local `.venv/` (`3.11.18`, `gpu_small_crop_fp16`) | **Passed & closed.** `preflight` clean (`outputs/logs/phase0_preflight.json`), `8/8` `pytest` passed, YAML contracts reconciled, and `D-01`–`D-06` accepted in [DECISIONS.md](DECISIONS.md). |
| 1 | Verified datasets and cluster-disjoint split manifest | Local CPU | **Passed.** Raw data inventory and expected counts reconciled; split audit reports zero tile/cluster overlap, locked pairs intact, and the macro holdout at 5,873.47 km; all five `B_RULES` baselines logged. See the Phase 1 evidence package below. |
| 2 | M2 inner-fold OOF features | Colab T4 or qualified local GPU | Not started / implementation pending |
| 3 | Native-20 m features, M1/M4 training, primary CV | Local CPU/tabular | Not started / implementation pending |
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

---

**Docs Navigation (04/13 · Track 1: Plan & Scope):** ← [DECISIONS.md](DECISIONS.md) · [Docs Hub](README.md) · **Next:** [novelty.md](novelty.md) →
