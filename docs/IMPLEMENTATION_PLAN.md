# Implementation Plan

**Project:** ConformalFire-MLDL  
**Plan status:** Phases 0, 1, 2, and 3 are **passed**. Phase 0 readiness and protocol lock (`D-01`–`D-06`), Phase 1 dataset/split/B_RULES ingestion, Phase 2 M2 inner-fold OOF and handoff generation, and Phase 3 (`D-07`) native-20 m Parquet construction plus 5-fold M1/M4 training and primary CV comparison are verified on disk. Phase 4 (held-out Seamlines and CalFire zero-shot evaluation) is next.  
**Execution rule:** Complete each phase's evidence package and exit gate before advancing. Do not treat expected dataset counts, configured paths, or smoke-test definitions as proof that data, packages, or full implementations are ready.

## 1. Delivery objective

Deliver a reproducible research evaluation of Sentinel-2 active-fire segmentation using native-20 m `(B12, B11, B8A)` inputs, five cluster-disjoint outer folds, an M2-to-M4 cross-fitted stack, held-out external evaluation, empirical non-empty triage, and grouped TreeSHAP. The deliverable is a defensible result package, including negative or inconclusive results, rather than a target score.

## 2. Execution controls

### 2.1 Source of truth

- [PRD.md](PRD.md): product scope, requirements, assumptions, and acceptance criteria.
- [DATABASE_AND_DATA_SPEC.md](DATABASE_AND_DATA_SPEC.md): data, masks, folds, schema, and registry.
- [PIPELINE_AND_EXPERIMENTS.md](PIPELINE_AND_EXPERIMENTS.md): models, OOF protocol, tuning, metrics, and uncertainty/XAI evaluation.
- [exact_implementation.md](exact_implementation.md): detailed formulas and model contracts.
- [ENVIRONMENT_AND_EXECUTION_GUIDE.md](ENVIRONMENT_AND_EXECUTION_GUIDE.md): environment and repository contract.
- [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md): artifact limits and cleanup.

Resolve any conflict in the owning specification before executing the affected step. Record protocol changes with a version and rerun every affected comparison.

### 2.2 Rules that apply to every phase

1. Use only `B12, B11, B8A` at native 20 m for the primary track; no block coarsening or interpolated rotations.
2. Keep tiles/clusters disjoint across outer folds. Never use the prohibited upstream mixed-fold files.
3. Keep CalFire and Seamlines out of fitting, normalization, threshold selection, and model selection. They are evaluation-only.
4. Keep M2 predictions used as M4 training features inner-cluster OOF within that outer fold's training data. Outer-test/OOD features use the documented four-model mean.
5. Compute L1C valid/saturation masks before scaling. Preserve reflectance above 1.0; guard ratios; exclude no-data/ignore cells from applicable metrics; reject non-finite tensors/features.
6. Separate observed evidence from expected values. Record source, version/checksum, seed, config hash, split manifest, hardware profile, metric-contract version, and artifact provenance.
7. Keep the protected literature files and paper metadata untouched. Keep operational `docs/` free of code.

## 3. Phase gates

| Phase | Work and order | Required outputs | Exit gate |
|---|---|---|---|
| **0 — Readiness and protocol lock** | Inspect repository/environment; select pinned dataset releases and freeze the split, sampling, metric, and runtime protocols; verify paths, dependency compatibility, and available disk/RAM/GPU. Define the manifest fields that Phase 1 will populate. | Readiness record; versioned protocol contracts and manifest templates; phase decision log. | A clean preflight report; actual disk meets the configured ingestion requirement; all required packages import; expected directory/config contract is present; choices needed to acquire data and define scoring are locked. Phase 1 then verifies actual files/checksums/counts before ingestion passes. No claim that Phase 0 is complete until evidence is recorded. |
| **1 — Data intake and split construction** | Acquire only authorized source archives; inventory/checksum; extract; verify radiometry, labels, counts, nodata, and saturation; construct the 24-cluster/5-fold manifest and macro-regional sensitivity assignment; evaluate the supplied B_RULES masks against `mask1` using the locked metric contract. Delete archives after verification. | Dataset manifest; split manifest; registry schema and patch rows; ingestion audit; zero-overlap report; fold-level B_RULES results. | Observed counts reconciled to source/config; all 26 tiles accounted for; each outer fold has zero tile/cluster overlap; locked pairs stay together; no prohibited split source used; B_RULES results use the same valid-pixel mask and metric contract as later models; integrity issues documented and resolved. |
| **2 — Stage-1 M2 and OOF features** | For each outer fold, partition only its outer-train clusters into four inner folds; train one M2 per inner fold; generate held-out predictions for M2 training features; generate outer-test/OOD predictions as the four-model mean; stream maps into feature generation. Run optional B_DAFDM only if time/resources permit and label as adaptation unless matched. | Fold-specific M2 configs/checkpoints during training; OOF provenance manifest; sampled feature bundle; training/evaluation logs and fold-level M2 metrics. | Every M4 training row has a held-out inner-fold prediction; no outer-test or external pixels entered fitting; feature provenance is complete; M2 results use the locked metric contract; retained active checkpoints plus all retained `outputs/` artifacts fit the 200 MB cap. Keep checkpoint files temporary and remove them after verification. |
| **3 — Features, M1, M4 and primary CV** | Build fold-isolated 13-feature M1 and 18-feature M4 tables; train LightGBM and XGBoost variants; tune tree count and threshold only inside outer-train using the frozen objective; predict every valid native-20-m pixel for evaluation; assemble the same-fold B_RULES/M1/M2/M4 comparison. | Schema-validated Parquet cache; fold-level predictions/metrics; registry rows; complete primary comparison tables. | Exact feature names/order and group membership match configs; no leakage or NaN/Inf; every required model and fold has the locked metric suite; thresholds/tree counts have inner-train provenance; outputs remain within their budgets. |
| **4 — External and sensitivity evaluation** | Freeze trained fold models and thresholds; evaluate Seamlines with no fine-tuning; evaluate only designated CalFire test incidents zero-shot using the documented input mapping; run the macro-regional sensitivity check when geography supports it. | External evaluation manifest and results; rule-mask and analyst-review tables kept separate; shift/commission diagnostics. | No external data influenced any model choice; every score names its reference labels, unit, denominator, and evaluation subset; CalFire human review is limited to supported chip/component units; no unsupported human pixel-ground-truth claim. |
| **5 — M5a empirical triage** | Produce calibration predictions via inner-cluster cross-fitting inside each outer-train fold; calculate specified quantiles/modes at each alpha; route raw empty sets to Review; evaluate only against that fold's untouched test and external sets. | Calibration audit rows; per-unit empirical coverage/set-size/uncertainty tables; raw-empty diagnostics. | `empty_fraction == 0.0`; `raw_empty_rate` retained; pixel/patch/cluster-scene summaries reported; calibration never uses outer-test/Seamlines/CalFire; language makes no finite-sample or OOD guarantee. |
| **6 — M5b, reporting and closeout** | Audit M1 and M4 with TreeSHAP; verify additivity; run group ablations; assemble result tables/figures and limitations; verify registry completeness and cleanup. | Reproducibility bundle; final tables/figures/report; run and conformal audit records; cleanup record. | Additivity maximum absolute residual `<=1e-4`; Leave-One-Group-Out ΔPR-AUC complete; all completed runs have required provenance and supported metrics; full required verification suite passes; retained active checkpoints plus all retained `outputs/` artifacts under 200 MB; Parquet cache under 2 GB; no temporary archives/stale run state. |

## 4. Cross-phase metric and logging contract

Before Phase 3 scoring, publish a versioned metric contract that fixes: valid-pixel mask; probability and threshold source; micro aggregation; per-scene macro averaging and zero-positive handling; PR-AUC averaging; connected-component connectivity and size bins; how object-stratified IoU handles false positives; and the exact analyst-review agreement unit. Every result must link to this version. Do not change the contract after seeing outer-test/external scores without versioning and rerunning affected comparisons.

For every model/fold, record `model_stage`, `model_name`, outer fold, seed, config hash, hardware profile, split-manifest ID, metric-contract version, threshold and tuning provenance, status, required metrics, and artifact path. For M5a also record calibration mode, alpha, quantiles, evaluation unit, empirical coverage values, uncertain fraction, empty fraction, and raw empty rate. A run is `completed` only after its artifacts and required metrics are verified.

## 5. Stop, investigate, and recover

- **Count/checksum mismatch:** stop ingestion sign-off; compare archive version, extraction layout, labels, and duplicate/missing files. Do not weaken expected-count checks to force a pass.
- **Any split overlap or missing cluster:** invalidate the split and all dependent runs; repair and regenerate the manifest before training.
- **NaN/Inf, saturation, mask, or feature-order failure:** stop the affected phase; preserve the failing sample IDs and diagnostics; fix preprocessing and regenerate dependent caches/predictions.
- **Disk/RAM/VRAM shortfall:** stop before the costly step. Reprofile hardware and adjust only a documented operational batch/streaming setting; do not silently alter the scientific protocol or storage caps.
- **External-set contamination or OOF provenance gap:** invalidate affected results and rerun from the last clean checkpoint with new run IDs.
- **Metric or label-unit ambiguity:** do not score until the metric/data owner specification is versioned and unambiguous.
- **Optional B_DAFDM infeasible:** document omission and reason; continue the primary B_RULES/M1/M2/M4/M5 work.

## 6. Current readiness statement

The checkout has completed and closed **Phase 0**: isolated `.venv/` (Python `3.11.18` synced via `uv.lock` with `tifffile==2026.3.3` and CUDA `torch==2.15.0+cu132`), clean preflight telemetry (`outputs/logs/phase0_preflight.json`, `gpu_small_crop_fp16` on `NVIDIA GeForce RTX 4060 Laptop GPU`, `7.57 GB` free VRAM, `87.0 GB` free disk), and accepted `D-01`–`D-06` entries in [DECISIONS.md](DECISIONS.md).

**Phase 1 passed and closed on 2026-12-08.** A fresh `.venv/bin/python -m src.data.ingest` run verified 12,584 Fusioka S2 patches (11,983 with any nonzero core value; 11,978 with at least one jointly valid core pixel), 1,278 Seamlines patches, and 2,148 CalFire chips. The audit inventoried 72,593 raw files, reconciled all expected counts, and found zero NaN/Inf flags. The five outer folds cover 24 clusters and 26 tiles with zero tile/cluster overlap; both locked pairs stay intact; the South America holdout is 5,873.47 km from training tiles. The SQLite registry contains 16,010 patch rows and 25 completed `B_RULES` runs. A fresh `.venv/bin/python -m src.eval.b_rules` run recomputed all five rule baselines, and the full test suite passed (31 tests). Evidence is in `data/file_inventory_sha256.csv`, `outputs/tables/`, and `data/active_fire_registry.db`.

**Phase 2 and Phase 3 passed on 2026-12-09.** Phase 2 completed all 5 outer folds of `M2` (`resnet18_unet_3band`), exporting inner-fold OOF Parquet files and outer-test 4-model handoff logits (`5` completed SQLite runs; pooled micro F1 `0.8144`, scene-macro F1 `0.6691 ± 0.0302`, PR-AUC `0.8364 ± 0.1353`). Under `D-07` in [DECISIONS.md](DECISIONS.md), Phase 3 built fold-isolated `M1` (13-feature) and `M4` (18-feature) Parquets (`1132.23 MB`), completed all 20 active `(stage, lib, fold)` LightGBM and XGBoost runs across Folds 0–4 on all `741,372,707` valid native-20 m pixels with full per-fold inner validation provenance (`outputs/tables/phase3_fold{0..4}_provenance.json`), and generated the unified same-fold `B_RULES`/`M1`/`M2`/`M4` comparison tables and figures (`outputs/` = `43.37 MB`, including `11.88 MB` across the 20 active Stage-2 checkpoints). Honest primary CV outcome: `M4` improves over `M1` on PR-AUC and tiny-fire `1–2 px` IoU (with `M4 XGBoost` reaching the top PR-AUC at `0.8628 ± 0.0747` vs `M2` `0.8364 ± 0.1353`), while `M2` leads binary F1/IoU (`0.7868 ± 0.1250` fold-mean micro F1 vs `0.5816 ± 0.0819` M4 LightGBM) because unweighted `20:1` D-03 training priors push optimal Stage-2 full-scene binary thresholds above the locked `0.95` ceiling. Phases 4–6 remain unstarted.

## 7. Change control and completion

Maintain a short decision record with date, protocol version, decision, reason, affected documents/configs, and reruns required. A phase can be marked complete only when its exit evidence is stored and reviewable. Project completion requires all mandatory gates in [PRD.md](PRD.md) and the repository's [AGENTS.md](../AGENTS.md); optional B_DAFDM completion is not required for the primary result.

---

**Docs Navigation (02/13 · Track 1: Plan & Scope):** ← [PRD.md](PRD.md) · [Docs Hub](README.md) · **Next:** [DECISIONS.md](DECISIONS.md) →
