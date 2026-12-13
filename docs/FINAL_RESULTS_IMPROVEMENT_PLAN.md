# Evidence-Checked Plan to Improve Fire Segmentation

**Prepared:** 11 December 2026 *(reconciled & closed 13 December 2026 under `D-09`, `D-17`, and `D-18`)*
**Status:** **Phases A, B, C, and D complete and verified (`D-09` frozen baseline retained; `D-17` & `D-18` gates passed).** `Finished/FINAL_PROJECT_REPORT.md`, `Finished/tables/`, and `Finished/figures/` are rebuilt from verified Phase D artifacts while historical pre-`D-09` snapshots remain preserved under `outputs/tables/historical_pre_d09/`. Landsat transfer and replacement architectures remain deferred.
**Goal:** Improve useful fire detection while preserving small fires, controlling false alarms, and keeping every comparison leakage-free and reproducible.

Originally drafted as an execution brief on 11 December 2026 prior to Phase A completion. Historical plan text and pre-Phase-A snapshots below are preserved for provenance, while completed Phases A–C outcomes (`D-09`, `D-17`) and remaining Phase D gates are explicitly separated.

## Recommendation

Keep the current three-band ResNet18 U-Net (`M2`, `834683611a2a081d`) as the reference spatial model and retain the **locked `D-09` package** (`base` `d213602c8df6458c`, `M1` `359f46fe4ef5c9cd`, `M2` `834683611a2a081d`, `M4` `868103e4df50e0e0`). On five-fold CV, `M2` leads `M4` on thresholded F1 and scene-macro F1, while `M4 XGBoost` leads on average precision (AP) and fold-mean tiny-fire IoU (`0.1827` vs `0.1556`). Following Phase A reconciliation and systematic inner-fold candidate testing in Phases B (`B1`–`B5`) and C (`C1`–`C4` under repaired `D-17` inner evaluation plus `C5` Fold-0 pilot), **no candidate met the predeclared `+0.020` inner scene-macro F1 adoption bar**.

*(Historical 11 December 2026 pre-Phase-A recommendation superseded after `D-17`: finish the M1 rerun and regenerate comparisons; inspect M2 threshold/epoch selection, loss, and sampling; audit LightGBM subsampling, HT weights, regularization, calibration, and feature shift without changing ResNet18-UNet or GBDT model families.)* **Phase D outcome (`D-18`):** Locked `D-09` configs remained unchanged; the `>= 1,000 km` South America holdout ran once, Phase 4 Seamlines & CalFire provenance matched `D-09`, `M5a` (`D-08` rank on `nested_v2`) and `M5b` (matched `D-09` `M1`/`M4`) were refreshed cleanly, final tables/figures/[Finished/FINAL_PROJECT_REPORT.md](../Finished/FINAL_PROJECT_REPORT.md) were rebuilt strictly from verified outputs, and all verification/storage/test gates passed.

This plan aims for defensible improvement, not a promised score. Raw pixel accuracy is not a useful primary target here because fire pixels are extremely rare. Use the locked scene-macro fire F1 selection objective and report micro F1/IoU, AP, size-stratified IoU, and false alarms alongside it.

## Scope for this plan

**In scope:** improve the existing ResNet18 U-Net and current M1/M4 LightGBM/XGBoost pipeline through threshold analysis, checkpoint selection, loss, current patch sampling, training weights, stopping metrics, calibration diagnostics, and leakage-free M2 feature generation. Regenerate the evidence for the selected versions.

**Deferred:** Landsat-8 pretraining, new sensor/data sources, and replacement or structural redesign of the neural architecture. They are not active experiments or gates here. Revisit them only after this current-model plan is complete and its results have been reviewed.

## Instructions for the executing agent

### Start here

1. Read the repository `AGENTS.md`, this plan, `docs/DECISIONS.md` (`D-01`–`D-17`), `docs/IMPLEMENTATION_PLAN.md`, `docs/PIPELINE_AND_EXPERIMENTS.md`, `docs/exact_implementation.md`, `docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md`, and `docs/CLEANUP_AND_MAINTENANCE.md` before changing code or starting a run.
2. Record the initial `git status --short`, the current config hashes, result-table row counts, split-manifest ID, and provenance hashes. The checkout already contains uncommitted changes. Preserve them: do not reset, clean, checkout over, or discard files you did not create for this task.
3. Run the existing preflight and inspect actual free disk, RAM, and GPU memory before expensive work. Use the provisioned project environment and pinned dependencies. Choose CPU/GPU, worker count, and batch size from measured capacity; do not alter scientific settings to work around a resource problem.
4. Reconcile project status from row-level provenance and exit evidence before Phase D closeout, separating **historical completion under earlier protocols** (`254305e72e6453fe` / `3d5cb5acb8cd3517`, `nested_v2`), **exploratory-only pre-fix artifacts**, and **current frozen `D-09` package readiness**:
   - **Completed (Phases A–D, frozen `D-09` package):** `M1` `D-09` all 5 folds (`359f46fe4ef5c9cd`), `Phase 3` comparison tables (`phase3_provenance.json`), zero-shot `Phase 4` Seamlines/CalFire provenance (`phase4_provenance.json`), prevalence docs (`0.00260%`), corrected Phase B/C screening (`D-17`), locked `>= 1,000 km` South America macro-regional holdout (`5,873.47 km`), refreshed `M5a` (`D-08` on `nested_v2`), refreshed `M5b` (`TreeSHAP` `atol <= 1e-4` + LOGO ΔAP), rebuilt `Finished/FINAL_PROJECT_REPORT.md`, and all storage/registry/`pytest`/`git diff --check` closeout gates (`D-18`).

### Fixed rules and permitted freedom

Keep fixed: Sentinel-2 `(B12, B11, B8A)` at native 20 m; `mask1`; the locked 24-cluster/5-fold split and macro-region assignment; D4-only geometric transforms; radiometric/saturation/no-data handling; normalization fitted on each outer fold’s `outer_train` as specified; D-03 sampling strata and total 20:1 negative budget; D-04 metric/tie rules; D-07 inner-cluster tree-count and threshold selection rules except the accepted D-09 M1/M4 threshold range; D-08 conformal rank; and the prohibition on fitting or tuning with Seamlines/CalFire. Keep the ResNet18 U-Net and existing LightGBM/XGBoost model families throughout this plan. Do not bring Landsat pretraining or replacement neural architectures into active work.

The agent may choose safe operational settings, organize runs around verified prerequisites, and propose a small candidate set for a current model’s optimizer or GBDT hyperparameters. It may fix a confirmed implementation defect and add focused tests. For every scientific choice, record the hypothesis, candidates, inner-fold selection rule, and affected config hash before looking at the corresponding outer-test result. If an implementation detail is open, choose the simplest option consistent with the locked protocol and record it. If the decision would change a locked rule, stop and present the exact conflict and affected reruns instead of silently changing it.

The agent has latitude to choose safe batch/worker settings from preflight measurements, propose a small parameter candidate set justified by training curves, and perform one follow-up diagnostic if the first result exposes a specific unresolved cause. It may reorder setup steps for efficiency but may not skip an exit gate. It should make routine implementation choices and record them instead of asking the user to choose. A locked protocol change, missing data, or unresolved artifact conflict is not a routine choice.

Do not overwrite a canonical table with mixed config hashes or partial folds. Before replacing a result, preserve its small CSV/JSON provenance as a run-tagged historical artifact, verify the new run is complete, then update the canonical table. Do not copy large checkpoint/prediction bundles just for backup. Keep generated artifacts under the storage caps and do not delete raw source data or protected literature files.

### Existing entry points to use

Use the repository’s existing CLIs where possible. Check each entry point’s current help/options before a long run; do not invent flags or write a parallel runner when an existing one supports the task.

| Task | Entry point | Relevant supported controls |
|---|---|---|
| Environment check | `src.utils.preflight` | Existing readiness report; inspect disk/RAM/GPU before training. |
| Resume M1 D-09 *(Completed in Phase A)* | `src.models.tabular_gbdt` | `--stages M1`, both `--libs`, `--resume`, `--run-tag`, and `--folds`; verified all 5 folds complete (`359f46fe4ef5c9cd`). |
| Rebuild Phase 3 tables/figures | `src.eval.reporting` | Reads canonical B_RULES/M1/M2/M4 fold tables; `--no-figures` is available when only tables need refreshing. |
| External provenance check/evaluation | `src.eval.phase4_external` | Run `--dry-run-provenance` first; audit Seamlines/CalFire provenance against frozen `D-09` hashes and thresholds before reusing or rerunning. Do not use `--finalize-from-tables` to relabel stale scores. |
| M2 training/loss ablation *(Completed in Phase B)* | `src.models.m2_unet` | `--config`, `--folds`, `--resume`, `--epochs`, `--batch-size`, `--val-every`, and `--ablation bce_plus_dice`. |
| Macro-regional holdout *(Phase D)* | `src.eval.macro_regional` | Run once on frozen `D-09` protocol (`22` train vs `4` South America tiles, `>= 1,000 km`); `--figure-only` rebuilds plot from CSVs. |
| M5a audit/final run | `src.uq_xai.conformal` | Run `--audit-only` on `--source baseline_oof` and `--source clean_nested_v2` first; do not launch `--rebuild-clean` until the audit confirms valid inputs. |
| M5b refresh | `src.uq_xai.grouped_shap` | Fold, evaluation batch/device, and sample-count controls; run only after final M1/M4 hashes are frozen. |

If an entry point cannot preserve or validate current artifacts, stop and inspect its resume/finalization behavior before using it. A successful process exit alone does not pass an experiment.

### Stop conditions

Stop the affected work and report the evidence if a split overlap, missing cluster, config-hash mismatch, unexplained count discrepancy, missing OOF lineage, NaN/Inf, changed feature ordering, incomplete fold set, stale `running` registry row, external-data contamination, or storage-cap breach appears. Do not weaken checks or reinterpret failed/incomplete rows as passed. If documentation and saved provenance disagree, investigate and document the disagreement before editing the status claim.

## Evidence checked in the workspace

The tables below distinguish **current `D-09` five-fold evidence (post-Phase A / `D-17`)** from the **historical 11 December 2026 pre-Phase-A snapshot** preserved for provenance. Fold means and pooled metrics answer different questions and must not be substituted for one another. Because prior five-fold CV metrics were already inspected during model development, five-fold CV numbers represent development CV estimates rather than a fresh blinded test.

### Current retained `D-09` five-fold CV comparison (`Phase 3` reconciled)

| Package (`config_hash`) | Folds | Fold-mean micro F1 | Fold-mean scene-macro F1 | Fold-mean AP | Pooled micro F1 | Mean tiny-fire IoU | Pooled tiny-fire IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B_RULES Murphy` (`d213602c8df6458c`) | 5 | 0.7220 | 0.6309 | — | 0.7371 | 0.1757 | 0.1703 |
| `M2 ResNet18 U-Net` (`834683611a2a081d`) | 5 | **0.7868** | **0.6691** | 0.8364 | **0.8144** | 0.1556 | 0.1543 |
| `M1 LightGBM`, `D-09` (`359f46fe4ef5c9cd`) | 5 | 0.6898 | 0.6361 | 0.8117 | 0.6737 | 0.1726 | 0.1139 |
| `M1 XGBoost`, `D-09` (`359f46fe4ef5c9cd`) | 5 | 0.6555 | 0.6197 | 0.8104 | 0.6276 | 0.1355 | 0.0903 |
| `M4 LightGBM`, `D-09` (`868103e4df50e0e0`) | 5 | 0.6788 | 0.6119 | 0.8149 | 0.6631 | 0.1814 | 0.1397 |
| `M4 XGBoost`, `D-09` (`868103e4df50e0`) | 5 | 0.6986 | 0.6249 | **0.8571** | 0.7037 | **0.1827** | **0.1556** |

Sources: [Phase 3 comparison summary](../outputs/tables/phase3_model_comparison_summary.csv), [Phase 3 provenance](../outputs/tables/phase3_provenance.json), [M1 summary](../outputs/tables/m1_summary.csv), [M2 summary](../outputs/tables/m2_summary.csv), [M4 summary](../outputs/tables/m4_summary.csv). All rows use split manifest `fusioka_24c_5f_seed42_v1` and `metric_contract_version = "v1.0"`.

### Historical pre-Phase-A snapshot (11 December 2026, preserved for provenance)

| Package | Folds represented | Fold-mean micro F1 | Fold-mean scene-macro F1 | Fold-mean AP | Pooled micro F1 | Mean tiny-fire IoU | Pooled tiny-fire IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 ResNet18 U-Net | 5 | **0.7868** | **0.6691** | 0.8364 | **0.8144** | 0.1556 | 0.1543 |
| M4 LightGBM, D-09 | 5 | 0.6788 | 0.6119 | 0.8149 | 0.6631 | 0.1814 | 0.1397 |
| M4 XGBoost, D-09 | 5 | 0.6986 | 0.6249 | **0.8571** | 0.7037 | 0.1827 | 0.1556 |
| M1, D-09 *(11 Dec snapshot)* | **1 of 5** *(later finished 5/5 in Phase A)* | Not a five-fold result | Not a five-fold result | Not a five-fold result | Not comparable | Not comparable | Not comparable |

The paired outer-fold differences between `D-09` `M4` and `M2` remain:

| Current M4 minus M2 | Mean micro-F1 difference | Mean scene-macro-F1 difference | Mean AP difference | Mean tiny-IoU difference | Folds better on micro F1 |
|---|---:|---:|---:|---:|---:|
| LightGBM | -0.1080 | -0.0572 | -0.0215 | +0.0258 | 1/5 |
| XGBoost | -0.0882 | -0.0442 | +0.0207 | +0.0270 | 1/5 |

The tiny-fire result needs care: M4 has higher **fold-mean** tiny IoU, while its pooled tiny IoU is lower for LightGBM and effectively tied with M2 for XGBoost. Do not summarize that as an across-the-board tiny-fire improvement. Five folds are also too few to support strong claims from small mean differences; report every fold and its variability.

### What changed across Phase A–C, and what remains stale for Phase D

- **Completed in Phase A (`D-09` & `D-14`):** `M1` `D-09` (`359f46fe4ef5c9cd`, `10` rows across `5` folds × `2` libraries in `m1_fold_metrics.csv`), `Phase 3` comparison tables/figures (`phase3_model_comparison_summary.csv`, `phase3_provenance.json`), and zero-shot `Phase 4` external Seamlines/CalFire summaries (`phase4_provenance.json`, `phase4_seamlines_summary.csv`, `phase4_calfire_rule_mask_summary.csv`, `phase4_calfire_analyst_review_summary.csv`) now match the exact `D-09` hashes (`359f46fe4ef5c9cd`, `834683611a2a081d`, `868103e4df50e0e0`, `d213602c8df6458c`). Historical pre-`D-09` (`254305e72e6453fe` / `3d5cb5acb8cd3517`) Phase 3/4 outputs remain preserved under `outputs/tables/historical_pre_d09/`.
- **Completed in Phases B–C (`D-17`, inner-only screening):** Under the corrected inner-only selection gates (`B1`–`B5`, `C1`–`C4` `phase_c*_corrected_inner_*` with `eval_outer_test=False`, plus Fold-0 `C5` pilot), **no candidate passed the predeclared `+0.020` inner scene-macro F1 bar**, so the `D-09` baseline is retained without changing `configs/*.yaml`. Earlier pre-fix Stage B outputs (`outputs/tables/experiments/EXPLORATORY_STAGE_B_NOTICE.md`) are preserved strictly as exploratory-only and excluded from selection.
- **Still pending / stale entering Phase D:**
  1. **Macro-regional `>= 1,000 km` holdout (`22` train vs `4` South America tiles):** Explicitly marked not executed in `outputs/tables/phase4_provenance.json`; must be run once on the frozen `D-09` protocol in Phase D.
  2. **Phase 4 provenance & reuse audit:** Verify saved zero-shot Seamlines and CalFire outputs match the frozen `D-09` hashes and thresholds cleanly before reuse.
  3. **Phase 5 (`M5a`):** Saved `nested_v2` outputs (`phase5_m5a_provenance.json`) predate `D-08` (`2026-12-11` conformal rank fix) and use a pre-`D-09` M4 rebuild (`3d5cb5acb8cd3517`); must be audited (`--audit-only`) and refreshed in Phase D under `D-08`.
  4. **Phase 6 (`M5b`) & Report:** Saved `phase6_m5b_provenance.json` matches pre-`D-09` M1/M4 hashes (`254305e72e6453fe` / `3d5cb5acb8cd3517`) and `Finished/FINAL_PROJECT_REPORT.md` carries a historical pre-`D-09` notice; both must be refreshed in Phase D for the frozen `D-09` package.
- **`metric_contract_version = "v1.0"` clarification (resolved in `D-14`):** `v1.0` versions metric formulas, valid/ignore masks, AP/PR-AUC computation, connected-component size bins, and aggregation; threshold search policy (`D-04` vs `D-07` vs `D-09`) is tracked separately via `threshold_policy`, `threshold_selection_method`, and `config_hash`.

## Confirmed discrepancies and modeling questions

These were identified at plan inception (11 December 2026) and investigated across Phases A–C (`D-09`–`D-17`):

1. **Wrong prevalence in active documentation *(Resolved in Phase A)*.** The manifest-backed aggregate is `19,274` positive pixels out of `741,372,707` valid pixels, about **0.00260% (`1 in 38,465`)**. `docs/DATABASE_AND_DATA_SPEC.md`, `docs/exact_implementation.md`, and `docs/RESEARCH_MODEL_MAP_2021_2026.md` previously stated ~`0.024%` and have already been corrected; ensure `Finished/FINAL_PROJECT_REPORT.md` also reflects `0.00260%` in Phase D.
2. **Current versus stale result files *(Partially resolved in Phase A; remaining items scoped to Phase D)*.** Phase A reconciled `M1 D-09`, `Phase 3`, and zero-shot `Phase 4` (`phase3_provenance.json`, `phase4_provenance.json`) and archived historical pre-`D-09` outputs in `outputs/tables/historical_pre_d09/`. In Phases B–C, pre-fix Stage B files were explicitly quarantined as exploratory (`EXPLORATORY_STAGE_B_NOTICE.md`), and `C5` is scoped strictly to a Fold-0 / inner-fold-0 pilot. Macro-regional holdout, `M5a` (`nested_v2`, pre-`D-08`), `M5b` (pre-`D-09` hashes), and `Finished/FINAL_PROJECT_REPORT.md` remain Phase D deliverables. Always quote artifacts with their config hash, fold count, and protocol status.
3. **M2 checkpoint selection and final threshold use different targets *(Tested in `B2`, `D-17` rejected)*.** `train_single_inner_model` selects checkpoints by validation micro F1 at 0.50, while outer-fold cutoffs use inner-cluster OOF scene-macro F1. Testing `val_ap` and `val_scene_macro_f1_best` in `B2` gave inner delta `+0.0032 < +0.020`.
4. **One M2 cutoff reaches the old grid ceiling *(Tested in `B1`, `D-17`)*.** Fold 1 selects `0.95` on the `[0.05, 0.95]` 181-point grid. `B1` audited saved OOF probabilities with a wide grid without retraining; retained baseline `M2` grid under `D-04`.
5. **M4 fitting and M4 cutoff selection handle sampling differently *(Tested in `C2a` & `C2b`, `D-17` rejected)*.** Neither inverse-inclusion HT `sample_weight` (`C2a`) nor HT validation tree selection (`C2b`) passed the `+0.020` inner bar and AP guardrails.
6. **M4 sees different M2 feature-generation regimes *(Audited in Fold-0 `C5` pilot)*.** Single held-out inner-fold M2 features vs 3/4-model-mean ensemble M2 features shifted positive `p_dl` (`0.9134 -> 0.9481`), while downstream Fold-0 M4 prediction shift remained small (`mae_p <= 9.84e-5`).
7. **Small-fire quality is a clear M2 weakness *(Tested in `B5`, `D-17` rejected)*.** `2x` tiny oversampling raised inner `oof_scene_macro_f1` by `+0.0103 < +0.020` (`iou_tiny = 0.2136` on outer CV) without clearing the adoption bar.
8. **AP and F1 disagree for M4 XGBoost.** Its current mean AP (`0.8571`) exceeds M2 (`0.8364`), while thresholded F1 and scene-macro F1 remain lower; `C4` inner calibration (`platt_unw`, `platt_ht`, `isotonic_ht`) did not improve inner scene-macro F1 or pass guardrails.
9. **Loss & initialization status *(B3 run; B6 deferred)*.** `B3` (`bce_plus_dice`, hash `8abde764c98def20`) achieved `+0.0027 < +0.020` inner gain; `B6` (ImageNet vs random init) remains disabled/deferred per budget.
10. **Project status wording conflicts *(Reconciled in Phase A / pre-Phase-D doc pass)*.** Active docs (`README.md`, `docs/README.md`, `PRD.md`, `PHASE_ROADMAP.md`, `IMPLEMENTATION_PLAN.md`, `ENVIRONMENT_AND_EXECUTION_GUIDE.md`) distinguish historical completion, Phase A–C completion (`D-17`), and pending Phase D gates.
11. **Historical outer-fold results have already been inspected.** Model development CV numbers must be labeled honestly as development CV estimates rather than a fresh blinded test, with `pr_auc` called **AP** in prose.
12. **LightGBM row subsampling is configured but disabled (`bagging_freq = 0`) *(Tested in `C1`, `D-17` rejected)*.** Testing `subsample_freq in {1, 5}` in `C1` yielded `+0.0053` (M1) and `+0.0056` (M4) inner scene-macro F1, failing the `+0.020` bar. `reg_lambda in {10, 50}` (`C3`) likewise failed (`<= +0.0033` / guardrail fail).

## Rules for every experiment

- Freeze the existing five-fold cluster manifest and the three-band `(B12, B11, B8A)` native-20 m input for the primary comparison. Preserve the `valid_mask`, saturation handling, un-clipped reflectance, and discrete D4 augmentation rules.
- Keep normalization fitted only on the relevant outer fold’s `outer_train`, as the current project specification requires. Do not change its scope or regenerate split statistics without an explicit protocol decision.
- Fit normalization, choose checkpoints, tree counts, calibration, thresholds, and model variants using outer-training data only. Never tune against outer-test, Seamlines, or CalFire.
- Compare paired results on the same outer folds. Record fold-level deltas, mean and spread, pooled metrics, and all required size groups. Use the current primary objective, scene-macro fire F1, unless a protocol change is accepted before a run.
- For M1/M4, keep all positives and use actual per-stratum inclusion probabilities for any proposed training weights. Estimate those probabilities from the frozen sampling procedure and record them; a single global negative-sampling correction is not justified for the two-stratum design.
- Treat AP as a ranking metric and F1/IoU as operating-point metrics. In this repository `pr_auc` is computed as average precision; call it **AP** in prose unless its implementation is changed and documented.
- Keep CalFire rule-mask agreement separate from its analyst-reviewed chip/component agreement. Treat Seamlines and CalFire as zero-shot descriptive checks, not tuning data or a finite-sample conformal guarantee.
- Before each experiment, write down one change, its hypothesis, primary comparison, practical improvement threshold, and guardrails. Do not combine loss, sampler, weighting, and threshold changes in one run.

### Model-selection and outer-fold rule

The current five-fold results have already been inspected, so this is model development, not a fresh blinded benchmark. Select epochs, thresholds, tree counts, calibration, hyperparameters, and candidate recipes using only inner-cluster evidence inside each outer-training fold. Freeze a small experiment matrix before running it. For each frozen recipe, use its outer-fold predictions once for paired reporting; do not use those scores to tune, rank candidates, or trigger another experiment. Choosing among several recipes after seeing their outer scores creates post-selection bias even though it does not create pixel-level train/test leakage. Label the resulting CV numbers as development estimates and disclose that the experiments were chosen after prior outer-fold results were inspected. Seamlines and CalFire remain post-selection descriptive checks, not selection criteria.

For planning purposes, predeclare a practical screening rule using **inner-cluster validation only**. A possible starting rule is at least +0.02 absolute scene-macro F1 over baseline, inner-validation micro F1 no worse than -0.01, and inner-validation pooled tiny-fire IoU no worse than -0.02, with a separately declared zero-fire false-alarm guardrail. These values are proposed, not accepted requirements; check that each metric is computed on the appropriate inner held-out clusters, then record the chosen rule in `DECISIONS.md` before the candidate runs. Outer-fold metrics are reported as paired evaluation evidence and do not decide which recipe wins. If a hard integrity or predeclared operational stop condition fails, stop and report it rather than tuning against that evaluation set. Keep the locked macro-regional holdout untouched until the recipe is frozen, then run it once as a sensitivity check.

## Ordered experiment plan & execution record

### Phase A — Make the evidence package trustworthy first (`Completed — D-09 & D-14`)

1. **Snapshot and preflight:** Completed; initial hashes and split manifest `fusioka_24c_5f_seed42_v1` verified.
2. **Finish `M1 D-09`:** Completed across both libraries × `5` folds (`359f46fe4ef5c9cd`, `10` rows in `m1_fold_metrics.csv`, SQLite completed).
3. **Regenerate Phase 3 comparison outputs:** Completed (`phase3_model_comparison_summary.csv`, `phase3_provenance.json`, historical pre-`D-09` archived under `outputs/tables/historical_pre_d09/`).
4. **Recompute external checks after `D-09`:** Zero-shot `Phase 4` Seamlines (`1,278` patches) and CalFire (`432` rule-mask chips vs `233` analyst chips / `1,008` components) refreshed under `D-09` hashes (`phase4_provenance.json`); Phase D still audits exact provenance before closeout.
5. **Mark `M5a` as stale & `M5b` as historical-package-specific:** Done in `phase5_m5a_provenance.json`, `phase6_m5b_provenance.json`, and `m5_clean_v2/README.md`.
6. **Correct prevalence & status docs:** Active specs (`DATABASE_AND_DATA_SPEC.md`, `exact_implementation.md`, `RESEARCH_MODEL_MAP_2021_2026.md`) updated to `19,274 / 741,372,707` (`0.00260%`), and `metric_contract_version = "v1.0"` scope documented (`D-14`).

**Phase A exit gate:** Passed for Phase 3 and zero-shot Phase 4 under `D-09`; macro-regional holdout, `M5a`, `M5b`, and `Finished/FINAL_PROJECT_REPORT.md` carry forward to Phase D.

### Phase B — Improve M2 without changing the architecture (`Completed — D-17, D-09 baseline retained`)

Tested under isolated candidate artifacts against `M2` (`834683611a2a081d`, baseline inner `oof_scene_macro_f1 = 0.6792`):

1. **`B1` Threshold sensitivity (no retraining):** Audited saved OOF predictions under fixed `sweep_weighted_threshold_grid` (`outputs/tables/experiments/phase_b1_m2_threshold_*`). Saved D-04 thresholds `[0.74, 0.95, 0.945, 0.905, 0.82]` (`oof_scene_macro_f1` `[0.6862, 0.6904, 0.6988, 0.6660, 0.6597]`) retained.
2. **`B2` Checkpoint objective:** `val_ap` (`0.6754` inner) and `val_scene_macro_f1_best` (`0.6824` inner, `+0.0032 < +0.020`) vs `val_f1_05` (`0.6792`); none passed the `+0.020` bar.
3. **`B3` Loss (`bce_plus_dice`, hash `8abde764c98def20`):** Inner `0.6819` (`+0.0027 < +0.020`); rejected.
4. **`B4` 40-epoch schedule check:** Epochs 36–40 delta `-0.0004` (`B2`) and `-0.0001` (`B3`) scene-macro F1; saturation confirmed, no hyperparameter sweep needed.
5. **`B5` `2x` tiny oversampling:** Inner `0.6896` (`+0.0103 < +0.020`; outer CV `0.8011` micro F1 / `0.2136` `iou_tiny`); rejected under screening bar.
6. **`B6` Initialization check:** Deferred per compute budget.

**Phase B outcome:** No candidate passed the pre-registered `+0.020` inner screening bar; `M2` (`834683611a2a081d`) retained unchanged.

### Phase C — Test the M4 sample-design and feature-shift hypotheses (`Completed — D-17, D-09 baseline retained`)

All selection metrics were recomputed strictly post-`D-17` bugfix inside inner-cluster folds only (`eval_outer_test=False`, `outputs/tables/experiments/phase_c*_corrected_inner_*` and `outputs/tables/phase_bc_experiment_log.json`). Pre-fix Stage B artifacts (`phase_c1_row_bagging_outer_*`, `phase_c2a_stage_b_*`, `phase_c2b_stage_b_*`, `phase_c3_stage_b_*`, `phase_c4_calibration_*`) are preserved unmodified strictly as **exploratory-only** per `EXPLORATORY_STAGE_B_NOTICE.md`.

1. **`C1` Row bagging (`subsample_freq in {0, 1, 5}`):** `M1 LGBM` `0.8477 -> 0.8530` (`+0.0053`), `M4 LGBM` `0.8391 -> 0.8446` (`+0.0056`) at `freq=1`; rejected (`< +0.020`).
2. **`C2a` HT fit weights & `C2b` HT validation selection:** `M4 LGBM` `fit_ht_mean1` (`+0.0088`) and all weighted-validation candidates failed AP guardrails (`-0.0061` to `-0.0297`), and weighted XGBoost collapsed; rejected.
3. **`C3` Bounded L2 regularization (`reg_lambda in {1.0, 10.0, 50.0}`):** Gains `<= +0.0033` (`reg_lambda=10` `M4 XGB` and `reg_lambda=50` `M4 LGBM` also failed AP guardrails); rejected.
4. **`C4` Inner calibration & error audit:** `cal_none_baseline` beat `platt_unw`, `platt_ht`, and `isotonic_ht` across all 4 model families; rejected.
5. **`C5` M2 feature-generation shift (Fold-0 / inner-fold-0 pilot only):** `69,828` held-out pixels (`4,307` `fire_pos` px); positive `p_dl` shifted `0.9134 -> 0.9481` (`dl_logit` `+5.851`), while downstream M4 prediction shift was `mae_p <= 9.84e-5` (`flip@0.5 <= 8.59e-5`); estimated full 5-fold 30-model cost `~2.18` GPU hours. Strictly bounded to a Fold-0 pilot; `D-09` retained.

**Phase C outcome:** No candidate passed inner screening; locked `D-09` baseline (`M1` `359f46fe4ef5c9cd`, `M4` `868103e4df50e0e0`) retained and `configs/*.yaml` unchanged.

### Run record & verification discipline

Before fitting, record experiment ID, hypothesis, baseline hash, single change, fixed factors, inner-fold selection metric, output paths, and expected resource budget. After fitting, record CLI arguments, timestamps, seed, hardware profile, config hash, split ID, status, selected settings, metrics, artifact hashes, and deviations. Failed runs remain failed. Run focused unit tests plus the full test suite before closeout.

### Exact completion evidence

| Gate | Required artifacts/checks before calling it complete | Verified Phase D Closeout Status |
|---|---|---|
| M1 D-09 resume | `m1_fold_metrics.csv` has 10 current rows (2 libs × 5 folds); `m1_summary.csv` reports 5 folds/lib; matching config/split/SQLite rows. | **Verified (Phase A & Phase D)** |
| Same-fold comparison | `phase3_model_comparison_fold.csv` (5 rows/learned model), `phase3_model_comparison_summary.csv` (`B_RULES` + M1/M2/M4), paired deltas, tile table & figures rebuilt cleanly under `D-09`. | **Verified (Phase A & Phase D)** |
| Phase B & C screening | Inner-only candidate tables, `D-17` corrected evidence log, exploratory notice for pre-fix Stage B, `D-09` baseline retained. | **Verified (`D-17`)** |
| Macro-regional holdout | Separate `>= 1,000 km` `22`-vs-`4` South America sensitivity check run once on frozen `D-09` protocol with fitting confined to 22 train tiles; hashes, thresholds, region splits, metrics, and limits reported. | **Verified (`D-18`, `5,873.47 km`)** |
| External evaluation | Phase 4 provenance matches frozen `D-09` config hashes and thresholds; Seamlines `1,278` patches; CalFire rule-mask (`432`) and analyst-review (`233` chips / `1,008` components) separated; zero tuning on OOD data. | **Verified (`D-18`)** |
| Final M5a/M5b | `M5a` `--audit-only` check run first; uses `D-08` rank & frozen package, `empty_fraction == 0.0`, raw-empty/set-size/coverage diagnostics with no OOD coverage claim. `M5b` matches `D-09` M1/M4 hashes, `atol <= 1e-4`, includes M1 vs M4 & LOGO delta AP. | **Verified (`D-18`)** |
| Milestone closeout | Tables/figures/`Finished/FINAL_PROJECT_REPORT.md` rebuilt from verified artifacts; no stale `running` SQLite rows; full `pytest` & `git diff --check` pass; `outputs/` + retained ckpts `< 200 MB`; `outputs/logs/ < 5 MB`; `data/features/ < 2 GB`; zero temp archives. | **Verified (`D-18`)** |

### Phase D — Freeze and publish one coherent result package *(Completed & Verified — `D-18`)*

With the `D-09` package retained (`base = d213602c8df6458c`, `M1 = 359f46fe4ef5c9cd`, `M2 = 834683611a2a081d`, `M4 = 868103e4df50e0e0`, `M5 = 6ff30bfae6e2380c`), Phase D completed cleanly without altering configs, model architecture, or selection:

1. **Preflight & freeze:** Verified initial worktree, `fusioka_24c_5f_seed42_v1` 24-cluster/5-fold split & locked macro-regional holdout definition, exact `D-09` config/artifact hashes, registry completeness, disk/RAM/GPU, and storage caps before macro-regional evaluation.
2. **Macro-regional sensitivity analysis (run once):** Executed `src.eval.macro_regional` once (`22` train tiles / `20` clusters vs `{T19FDA, T20JQR, T21LVK, T22MEA}`, `min_haversine_km = 5,873.47 km >= 1,000 km`); generated `macro_regional_summary.csv`, `macro_regional_tile_metrics.csv`, `macro_regional_provenance.json`, and `outputs/figures/phase_d_macro_regional_comparison.png`, and reported hashes, thresholds, membership, metrics, and limitations without revising `D-09`.
3. **Audit & finalize external checks:** Verified `phase4_external --dry-run-provenance` (`status = provenance_verified`, `0.00` threshold diff across all 25 active runs) and reused exact frozen `D-09` Seamlines & separated CalFire rule-mask (`432`) / analyst-review (`233`) artifacts.
4. **Refresh `M5a` & `M5b` on the frozen package:** Verified `conformal --audit-only --source clean_nested_v2` (`can_proceed = true` across Folds `0–4`), finalized `M5a` under `D-08` rank (`empty_fraction == 0.0`, `120` conformal rows, no finite-sample/OOD coverage claim), and refreshed `M5b` (`grouped_shap.py`) on matched `D-09` `M1`/`M4` checkpoints (`max residual 9.800e-6 <= 1e-4`, M1 vs M4, LOGO delta AP).
5. **Closeout & report rebuild:** Rebuilt `src.eval.reporting` tables/figures, synced `44` table artifacts + `8` figures + rebuilt `Finished/FINAL_PROJECT_REPORT.md` (with development CV & AP disclosures), verified dataset counts, zero leakage, finite Parquets (`31` files, `0` NaN/Inf), SQLite completeness (`210` completed, `0` stale `running`), storage caps (`122.96 MB < 200 MB` outputs, `0.123 MB < 5 MB` logs, `1,269.96 MB < 2,048 MB` features), `94/94` `pytest`, and clean `git diff --check`.

## Deferred work after this plan

**Landsat pretraining, new sensor/data sources, replacement encoders/decoders, and structural architecture changes are not part of this plan.** First repair incomplete/stale comparisons and improve the existing M2/M1/M4 systems through the controlled experiments above. After the final package is reviewed, decide separately whether to start that work.

## Research sources and limits

- Mitra et al., [CalFire S2-25Fires dataset paper](https://doi.org/10.1016/j.dib.2026.113357). Supports keeping the distributed SWIR rule mask separate from the analyst-reviewed chip/component assessment.
- Installed LightGBM 4.7.0, [official parameter reference](https://lightgbm.readthedocs.io/en/latest/Parameters.html#parameters). Confirms `bagging_freq` defaults to zero and row bagging is disabled at zero; this supports the parameter audit above, not a claim of expected score improvement.

## Project evidence links

- [Decisions and accepted protocol changes](DECISIONS.md)
- [Pipeline and experiment protocol](PIPELINE_AND_EXPERIMENTS.md)
- [Database and data specification](DATABASE_AND_DATA_SPEC.md)
- [Exact implementation specification](exact_implementation.md)
- [Implementation plan and phase gates](IMPLEMENTATION_PLAN.md)
- Current outputs: [M2](../outputs/tables/m2_summary.csv), [M1](../outputs/tables/m1_summary.csv), [M4](../outputs/tables/m4_summary.csv), [combined comparison](../outputs/tables/phase3_model_comparison_summary.csv), [Phase 4 provenance](../outputs/tables/phase4_provenance.json), [M5a provenance](../outputs/tables/phase5_m5a_provenance.json), [M5b provenance](../outputs/tables/phase6_m5b_provenance.json).

---

**Docs Navigation:** [Docs Hub](README.md) · [Implementation Plan](IMPLEMENTATION_PLAN.md) · [Phase Roadmap](PHASE_ROADMAP.md)
