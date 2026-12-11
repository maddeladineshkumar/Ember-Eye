# Evidence-Checked Plan to Improve Fire Segmentation

**Prepared:** 11 December 2026
**Status:** Current-model optimization plan; the proposed experiments below are not yet results. Landsat transfer and replacement architectures are deferred.
**Goal:** Improve useful fire detection while preserving small fires, controlling false alarms, and keeping every comparison leakage-free and reproducible.

This revision makes the plan an execution brief. It changes this plan document only; it does not implement experiments or modify model code, configs, tests, or result artifacts.

## Recommendation

Keep the current three-band ResNet18 U-Net (M2) as the reference model. Do **not** replace the architecture yet. The current five-fold results show M2 ahead of the latest M4 run on thresholded F1 and scene-macro F1. M4 XGBoost has better average precision (AP), so it ranks pixels well, but that ranking advantage has not translated into a stronger binary map. The D-09 M4 rerun materially improved its selected operating point, but it did not close the gap to M2.

The next work should first make the result package internally consistent, then improve the models already in the project: finish the M1 rerun and regenerate comparisons; inspect M2 threshold/epoch selection; test M2 loss and sampling; then audit effective GBDT parameters (including a likely inactive LightGBM subsampling setting), population-aware fitting, stopping, and feature generation. Keep the ResNet18 U-Net and current GBDT model families fixed throughout this plan.

This plan aims for defensible improvement, not a promised score. Raw pixel accuracy is not a useful primary target here because fire pixels are extremely rare. Use the locked scene-macro fire F1 selection objective and report micro F1/IoU, AP, size-stratified IoU, and false alarms alongside it.

## Scope for this plan

**In scope:** improve the existing ResNet18 U-Net and current M1/M4 LightGBM/XGBoost pipeline through threshold analysis, checkpoint selection, loss, current patch sampling, training weights, stopping metrics, calibration diagnostics, and leakage-free M2 feature generation. Regenerate the evidence for the selected versions.

**Deferred:** Landsat-8 pretraining, new sensor/data sources, and replacement or structural redesign of the neural architecture. They are not active experiments or gates here. Revisit them only after this current-model plan is complete and its results have been reviewed.

## Instructions for the executing agent

### Start here

1. Read the repository `AGENTS.md`, this plan, `docs/DECISIONS.md` through D-09, `docs/IMPLEMENTATION_PLAN.md`, `docs/PIPELINE_AND_EXPERIMENTS.md`, `docs/exact_implementation.md`, `docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md`, and `docs/CLEANUP_AND_MAINTENANCE.md` before changing code or starting a run.
2. Record the initial `git status --short`, the current config hashes, result-table row counts, split-manifest ID, and provenance hashes. The checkout already contains uncommitted changes. Preserve them: do not reset, clean, checkout over, or discard files you did not create for this task.
3. Run the existing preflight and inspect actual free disk, RAM, and GPU memory before expensive work. Use the provisioned project environment and pinned dependencies. Choose CPU/GPU, worker count, and batch size from measured capacity; do not alter scientific settings to work around a resource problem.
4. Reconcile project status before describing milestones. Audit the status claims in `docs/README.md`, `docs/PRD.md`, `docs/PHASE_ROADMAP.md`, `docs/IMPLEMENTATION_PLAN.md`, and `docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md`: some say Phase 2 is next or later phases are pending, while others describe Phases 2–6 as completed. Separate **historical completion under the earlier protocol** from **current-package readiness**. Determine each phase's current readiness from row-level provenance and exit evidence: D-09 M1 is incomplete; the combined Phase 3 comparison and Phase 4 package use older M1/M4 results; the macro-regional holdout was not executed in the old Phase 4 package; M5a predates D-08; and M5b uses older M1/M4 hashes. Align the status wording without erasing historical runs or claiming stale outputs satisfy current gates.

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
| Resume M1 D-09 | `src.models.tabular_gbdt` | `--stages M1`, both `--libs`, `--resume`, `--run-tag`, and `--folds`; use all folds in resume mode so saved folds are verified and only compatible completed folds are skipped. |
| Rebuild Phase 3 tables/figures | `src.eval.reporting` | Reads canonical B_RULES/M1/M2/M4 fold tables; `--no-figures` is available when only tables need refreshing. |
| External provenance check/evaluation | `src.eval.phase4_external` | Run `--dry-run-provenance` first; only then run full evaluation. Do not use `--finalize-from-tables` to relabel stale scores. |
| M2 training/loss ablation | `src.models.m2_unet` | `--config`, `--folds`, `--resume`, `--epochs`, `--batch-size`, `--val-every`, and `--ablation bce_plus_dice`. The ablation writes separate artifacts. |
| M5a audit/final run | `src.uq_xai.conformal` | Run `--audit-only` before a full run; choose source explicitly. `--rebuild-clean` can launch a costly nested Stage-1/2 rebuild and must wait until model selection. |
| M5b refresh | `src.uq_xai.grouped_shap` | Fold, evaluation batch/device, and sample-count controls; run only after final M1/M4 hashes are frozen. |

If an entry point cannot preserve or validate current artifacts, stop and inspect its resume/finalization behavior before using it. A successful process exit alone does not pass an experiment.

### Stop conditions

Stop the affected work and report the evidence if a split overlap, missing cluster, config-hash mismatch, unexplained count discrepancy, missing OOF lineage, NaN/Inf, changed feature ordering, incomplete fold set, stale `running` registry row, external-data contamination, or storage-cap breach appears. Do not weaken checks or reinterpret failed/incomplete rows as passed. If documentation and saved provenance disagree, investigate and document the disagreement before editing the status claim.

## Evidence checked in the current workspace

The table below distinguishes the current per-stage summaries from older combined reports. Fold means and pooled metrics answer different questions and must not be substituted for one another.

| Package | Folds represented | Fold-mean micro F1 | Fold-mean scene-macro F1 | Fold-mean AP | Pooled micro F1 | Mean tiny-fire IoU | Pooled tiny-fire IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 ResNet18 U-Net | 5 | **0.7868** | **0.6691** | 0.8364 | **0.8144** | 0.1556 | 0.1543 |
| M4 LightGBM, D-09 | 5 | 0.6788 | 0.6119 | 0.8149 | 0.6631 | 0.1814 | 0.1397 |
| M4 XGBoost, D-09 | 5 | 0.6986 | 0.6249 | **0.8571** | 0.7037 | 0.1827 | 0.1556 |
| M1, D-09 | **1 of 5** | Not a five-fold result | Not a five-fold result | Not a five-fold result | Not comparable | Not comparable | Not comparable |

Sources: [M2 summary](../outputs/tables/m2_summary.csv), [M4 summary](../outputs/tables/m4_summary.csv), [M1 summary](../outputs/tables/m1_summary.csv), and [M4 fold metrics](../outputs/tables/m4_fold_metrics.csv). M2 and current M4 use split manifest `fusioka_24c_5f_seed42_v1`; M4 rows use D-09 config hash `868103e4df50e0e0`. The M2 results use config hash `834683611a2a081d`.

The paired outer-fold differences, calculated from the current M2 and D-09 M4 fold tables, sharpen the interpretation:

| Current M4 minus M2 | Mean micro-F1 difference | Mean scene-macro-F1 difference | Mean AP difference | Mean tiny-IoU difference | Folds better on micro F1 |
|---|---:|---:|---:|---:|---:|
| LightGBM | -0.1080 | -0.0572 | -0.0215 | +0.0258 | 1/5 |
| XGBoost | -0.0882 | -0.0442 | +0.0207 | +0.0270 | 1/5 |

The tiny-fire result needs care: M4 has higher **fold-mean** tiny IoU, while its pooled tiny IoU is lower for LightGBM and effectively tied with M2 for XGBoost. Do not summarize that as an across-the-board tiny-fire improvement. Five folds are also too few to support strong claims from small mean differences; report every fold and its variability.

### What changed, and what remains stale

- **D-09 is already accepted and configured** for M1/M4: 1,900 inner-fold cutoffs from 0.05 through 0.9999, retaining the D-04 tie rule and D-07 weighted scene-macro objective. All five M4 folds now exist. Their selected thresholds range from about 0.9459 to 0.9994. This shows that the old 0.95 ceiling was restrictive. It does not establish that threshold expansion alone caused the full score change, because tree counts were also refit.
- The current [M4 summary](../outputs/tables/m4_summary.csv) reports fold-mean F1 of 0.6788 / 0.6986 for LightGBM / XGBoost. The combined [Phase 3 comparison summary](../outputs/tables/phase3_model_comparison_summary.csv) still reports the earlier 0.5816 / 0.5423 values. Its M4 rows and the M1 rows therefore cannot be presented as the D-09 comparison.
- The current [M1 fold table](../outputs/tables/m1_fold_metrics.csv) contains only fold 0 for each library. The M1 summary correctly has `n_folds = 1`; older five-fold M1 rows in the combined report are from the prior protocol. Finish folds 1–4 before making a current M1 claim.
- The current Phase 4 external summaries and provenance use older M1/M4 package hashes (`254305e72e6453fe` and `3d5cb5acb8cd3517`), not the D-09 hashes. Existing M2-versus-M4 Seamlines and CalFire comparisons are useful historical context, but must be recomputed after D-09 before being used to choose the final pipeline.
- D-08 corrected the conformal order-statistic calculation on 11 December. The saved Phase 5 package was generated on 10 December and uses `nested_v2`; its coverage/triage numbers predate that correction. Regenerate M5a before interpreting it as corrected evidence.
- Phase 6 TreeSHAP/ablation artifacts are complete for their recorded package, but their provenance points to the old M1/M4 hashes. Rerun or regenerate the affected analysis on the finally selected model package if M1/M4 changes.
- `metric_contract_version` remains `v1.0` even though D-09 widened the M1/M4 threshold policy. Clarify its meaning before regenerating final tables: keep `v1.0` only if this field versions metric formulas/masks/aggregation and the threshold policy is identified separately by the D-09 decision and config/provenance hash. If the field represents the full evaluation policy, version that policy consistently across comparable rows and update the reporting contract; do not silently mix policy versions or relabel old outputs.

## Confirmed discrepancies and modeling questions

These are evidence-backed issues or experiments, not all proven defects.

1. **Wrong prevalence in active documentation.** The manifest-backed aggregate is 19,274 positive pixels out of 741,372,707 valid pixels, about **0.00260% (1 in 38,465)**. `docs/DATABASE_AND_DATA_SPEC.md` and `docs/exact_implementation.md` say about 0.024%; `docs/RESEARCH_MODEL_MAP_2021_2026.md` also uses 0.024% in its project comparison. Correct all three statements before final reporting; retain the exact numerator, denominator, and calculation.
2. **Current versus stale result files are easy to confuse.** D-09 M4 summaries are newer than the combined Phase 3 comparison and Phase 4 external package. M1 D-09 is incomplete. Phase 5 predates D-08. Phase 6 uses older model hashes. Do not quote one of these artifacts without its config hash, fold count, and protocol status.
3. **M2 checkpoint selection and final threshold use different targets.** `train_single_inner_model` selects checkpoints by validation micro F1 at 0.50, while the reported outer-fold cutoff is selected using inner-cluster OOF scene-macro F1. This is a real objective mismatch to test, not proof that the saved M2 weights are wrong.
4. **One M2 cutoff reaches the old grid ceiling.** Fold 1 selects 0.95 on the current 0.05–0.95, 181-point grid. Assess a wider candidate grid using only saved or regenerated OOF predictions inside outer training. Any M2 protocol change needs its own recorded decision; D-09 applies to M1/M4, not M2.
5. **M4 fitting and M4 cutoff selection handle sampling differently.** M4 is fit on sampled rows without `sample_weight`; D-07 applies Horvitz–Thompson stratum weights to threshold selection. The code also selects tree count using unweighted AP on the sampled inner validation rows. Test whether population-aware fitting and/or a weighted validation objective improves full-population ranking and maps. Do not assume weighting helps: it may increase variance or hurt hard-negative discrimination.
6. **M4 sees different M2 feature-generation regimes.** M4 training rows use a single held-out inner-fold M2 prediction. Outer-test and OOD rows use the four-model M2 ensemble. This is documented in provenance, but its effect on feature distributions and M4 decisions has not been isolated. Measure it with leakage-free predictions before changing the stack.
7. **Small-fire quality is a clear M2 weakness.** M2 pooled IoU for 1–2 pixel fires is 0.154, despite much stronger overall F1. The current sampler balances positive patches against background/clutter patches; it does not establish that tiny positive components are adequately represented. Audit component-size exposure before changing the sampler.
8. **AP and F1 disagree for M4 XGBoost.** Its current mean AP is above M2, but its thresholded F1 and scene-macro F1 are lower. This suggests that ranking, threshold calibration, sampled-distribution effects, or feature mismatch deserve diagnosis; it is not evidence that one model is universally better.
9. **No result supports a structural model change yet.** The BCE-plus-Dice loss option is defined but has not been run. The ImageNet-versus-random-initialization check is disabled and has no result. This plan tests the existing model families first; the disabled initialization check is optional only if it fits the current-model experiment budget.
10. **Project status wording conflicts.** `README.md` says Phase 2 is next; `ENVIRONMENT_AND_EXECUTION_GUIDE.md` says later modules remain pending; `PRD.md`, `PHASE_ROADMAP.md`, and `IMPLEMENTATION_PLAN.md` record later phases as completed or passed. Those statements refer to different documentation revisions and, in part, earlier protocol packages. Reconcile historical phase completion versus current-package readiness from provenance; do not mark this plan complete merely because an older phase checklist says “passed.”
11. **Historical outer-fold results have already been inspected.** The next comparison is not a blinded first look. Predeclare the short experiment list, use only inner folds for tuning, and disclose that selecting a model after looking at outer-fold comparisons can bias the reported CV estimate. Do not make repeated outer-score-driven changes.
12. **LightGBM row subsampling is configured but appears disabled.** Both M1/M4 YAMLs set LightGBM `subsample: 0.8`, but `_make_lgbm_classifier` does not set `subsample_freq`/`bagging_freq`. The installed LightGBM is 4.7.0, whose default frequency is 0; the official documentation says bagging is disabled at zero and requires a nonzero frequency. Verify the effective parameters, then test enabling it as a separately versioned inner-fold experiment. This is a confirmed configuration-effectiveness discrepancy, not evidence that enabling bagging will improve scores. XGBoost is unaffected.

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

## Ordered experiment plan

### Phase A — Make the evidence package trustworthy first

1. **Snapshot and preflight.** Preserve the starting worktree state and record the current M1/M2/M4 config hashes, split ID, registry state, disk use, and output/cache size. Confirm the split manifest passes its existing audit. Do not regenerate data or splits if these checks pass.
2. **Finish M1 D-09.** Use `src.models.tabular_gbdt` for M1, both libraries, all five folds, and resume mode. Its resume path must verify saved rows against the current config/provenance and skip a completed fold only when the hash matches. Confirm two libraries × five unique folds, no duplicates, complete metrics, and completed registry rows. Do not retrain M4 or M2 in this step.
3. **Regenerate Phase 3 comparison outputs.** Use `src.eval.reporting` after M1 is complete. Rebuild the comparison summary, fold table, paired deltas, tile table, and figures from current B_RULES/M1/M2/M4 fold metrics. Verify every M1/M2/M4 row has the same split ID and metric contract; label D-09 hashes and the D-09 threshold policy. Never copy stale aggregate values into the new table.
4. **Recompute external checks after D-09.** First run the provenance-only mode of `src.eval.phase4_external`. Proceed to full Seamlines/CalFire evaluation only when the hashes match the selected current checkpoints and thresholds. Do not use “finalize from existing tables” to relabel old scores as D-09. Keep rule-mask and analyst-review results separate and record their denominators.
5. **Mark M5a as stale pending final model selection.** Its saved results predate D-08 and use a separate `nested_v2` package. Run the audit-only mode of `src.uq_xai.conformal` when checking suitability, but do not launch an expensive nested rebuild until the final current-model package is selected. Regenerate M5a once against that package.
6. **Mark M5b as package-specific.** Its existing analysis is complete for older hashes. Refresh it after model selection if final M1/M4 artifacts differ; retain the `1e-4` SHAP additivity check and Leave-One-Group-Out delta AP.
7. **Correct documentation status and known factual errors.** Reconcile the status claims across the Docs Hub, PRD, Phase Roadmap, Implementation Plan, and Environment Guide using saved evidence. Correct the prevalence statements in `DATABASE_AND_DATA_SPEC.md`, `exact_implementation.md`, and `RESEARCH_MODEL_MAP_2021_2026.md` (19,274 of 741,372,707 valid pixels = about 0.00260%). Label old Phase 3 metrics in status docs as pre-D-09 results and stale Phase 4–6 packages by their recorded hashes; retain their historical values with links to provenance. Edit only affected factual/status text and evidence links; keep operational docs code-free.

**Exit gate:** No “current” table combines different threshold protocols or model hashes without labeling them. All M1 D-09 folds exist; D-09 M4 summary matches its five fold rows; regenerated same-fold comparison uses current artifacts; external outputs match their exact model package; M5a/M5b are labeled stale until the final package is selected; status docs agree with evidence.

### Phase B — Improve M2 without changing the architecture

Run these as separate experiments against the current M2 baseline:

1. **Threshold sensitivity, no retraining first.** Verify the existing M2 OOF prediction provenance and resweep only inner-cluster OOF scores above the current 0.95 ceiling. Save threshold curves for inner scene-macro F1, precision, recall, and weighted/unweighted diagnostics where applicable. Any new grid requires a recorded decision and its own config/protocol hash. Outer-test scores are evaluation-only.
2. **Checkpoint objective.** Current best-checkpoint selection is validation micro F1 at 0.50; final threshold selection is inner-OOF scene-macro F1. Compare the current rule with a threshold-independent objective such as full-validation AP, and a valid inner-cluster estimate aligned to the locked scene-macro objective. Keep the same fold assignment, data, epoch budget, loss, optimizer, seed, and batch draws. Record epoch curves and selected epochs. Do not use outer-test scores to select epochs.
3. **Loss.** Run the existing `bce_plus_dice` M2 ablation against Focal-Tversky on identical folds, seed, optimizer, schedule, patch sampling, and threshold-selection procedure. Use the M2 CLI ablation entry point; write to its separate ablation artifacts and never merge it into the Focal-Tversky summary. Compare micro/scene metrics, AP, all size bins, zero-fire FPR, and fold variability.
4. **Training schedule and hyperparameters.** Inspect train/validation curves first. If curves show a plausible underfit/overfit or unstable-learning-rate pattern, choose a small, predeclared candidate set for one factor (for example learning rate, weight decay, or epoch/checkpoint rule) at a time. Use inner clusters only. Keep initialization and architecture fixed.
5. **Sampling, only if component exposure justifies it.** Count training positive patches/components by size and cluster. If 1–2 pixel fire examples are underrepresented, test one size-aware positive-patch sampling rule against the existing sampler. Keep all validation/test scenes at the natural distribution. Do not alter the locked D-03 M1/M4 sampling ratio as part of this M2 experiment.
6. **Optional initialization check.** The ImageNet-versus-random-initialization switch is disabled. Run it only after the higher-priority current-model experiments, with the same architecture, folds, data, and fixed budget; otherwise record it as deferred for compute/time.

**Exit gate:** Select M2 training settings using the pre-recorded inner-cluster rule only. Report all outer-fold metrics for the frozen candidate recipe, including any regressions; do not keep/reject or retune a candidate based on those scores. If no candidate passes the inner-only rule, retain the current M2 settings. Do not use M2-only results to imply M4 has improved; rebuild its OOF stack before evaluating a changed M2 inside M4.

If M2 weights, loss, sampling, or training settings change, regenerate that candidate’s OOF and outer-test handoff features and retrain M4 before comparing the hybrid. A threshold-grid-only resweep changes the M2 operating point, not its raw probability features; do not retrain M4 for that analysis alone.

### Phase C — Test the M4 sample-design and feature-shift hypotheses

1. **Verify effective LightGBM parameters and test row bagging.** Inspect the fitted and inner-fold LightGBM parameters for M1 and M4. Compare current `subsample: 0.8` with bagging disabled against a separately hashed candidate with a nonzero `subsample_freq`; select only among a small, predeclared frequency set using inner folds. Keep XGBoost unchanged in this experiment. Before the run, add a pre-registration entry (use the next available ID, D-10 if appropriate) with the hypothesis, candidate frequencies, inner-fold selection rule, and stop criteria. Mark it as a proposed experiment, not an accepted protocol change; do not imply bagging will improve performance. Then evaluate both LightGBM stages on all five outer folds.
2. **Population-aware fitting and tree selection.** Confirm per-fold `N_available` and `n_sampled` for positive, hard-clutter, and ordinary-background strata. Compare current unweighted fits with inverse-inclusion-weighted LightGBM/XGBoost fits using the actual D-03 sampling probabilities. Separately test stratum-weighted inner-validation AP/log-loss for tree-count selection using the library’s supported evaluation-weight mechanism. Keep D-07 threshold objective and D-09 grid fixed. Evaluate ranking and maps on every valid held-out outer pixel.
3. **Bounded GBDT parameter search.** After parameter activation and weighting checks, inspect inner-fold curves and errors. If justified, test a small candidate set for one parameter family at a time (tree complexity, minimum child constraints, or regularization) using only inner-cluster folds. Do not do a broad blind grid. Keep feature schema, sampling design, threshold objective, and outer evaluation fixed. Record candidate table and selection reason.
4. **Calibration and error diagnosis.** Plot inner-fold reliability and precision-recall curves and stratify errors by hard clutter, ordinary background, saturation, and fire-size group. Calibration is a separate candidate, applied only if it improves a predeclared inner objective. A global monotone logit shift is not a substitute for the correct two-stratum sampling treatment and cannot improve the best attainable F1 with a freely retuned cutoff.
5. **M2 feature-generation match.** Quantify the difference between single held-out inner-model features used for M4 training and four-model-mean features used at inference. Use cluster-held-out predictions for any diagnostic that informs a change. If the mismatch matters, design and document a cross-fitted scheme that never predicts a training row with a model that saw its cluster and produces a matching inference distribution. Estimate its compute/storage cost before implementing it. Do not use in-sample M2 scores.
6. **No new M4 formulation in this plan.** If weighting, bounded tuning, and feature-matching fail, document the evidence and recommend a follow-up. Do not silently replace the current 18-feature M4 formulation with a residual model or new feature schema.

**Exit gate:** Select M4 fit/parameter settings using the predeclared inner-cluster rule only. Report all five paired outer-fold results and the post-selection external checks, including regressions; do not choose thresholds or model settings from Seamlines/CalFire or use their scores to rank candidates. If a predeclared hard operational constraint fails, report the candidate as unsuitable and stop rather than adapting it on the external data. Any selected M4 parameter/fit change requires current M4 rows for both libraries across all five folds, fresh provenance, and downstream Phase 4–6 results regenerated from those exact hashes.

### Run record required for every experiment

Before fitting, record an experiment ID, hypothesis, baseline artifact/config hash, single change, fixed factors, inner-fold selection metric, output paths, and expected resource budget. After fitting, record the entry point and arguments, start/end time, seed, hardware profile, config hash, split ID, completed/failed status, selected hyperparameters/threshold, all outer-fold metrics, pooled metrics, paired deltas, artifact hashes, and any deviation. Set a SQLite run to `completed` only after the required files and metrics are verified. Failed runs remain failed; never edit registry state to make a run appear successful.

For every code change, add or update focused tests for the changed behavior, run those focused checks, then run the full required suite before milestone closeout. A training run does not replace tests, and passing tests do not replace fold-level model evidence.

### Exact completion evidence

| Gate | Required artifacts/checks before calling it complete |
|---|---|
| M1 D-09 resume | `m1_fold_metrics.csv` contains exactly 10 current rows (2 libraries × 5 unique folds); `m1_summary.csv` reports five folds for each library; every row uses the same split/config policy, has complete metrics, and maps to a completed registry row. |
| Same-fold comparison | `phase3_model_comparison_fold.csv` contains five rows per learned model; `phase3_model_comparison_summary.csv` includes the five B_RULES variants plus both M1, M2, and M4 libraries; `phase3_m4_paired_deltas.csv` and `phase3_tile_metrics.csv` are rebuilt from those rows. Confirm no stale hash or duplicate fold. |
| Each M2 candidate | Five outer-fold rows, candidate-specific config hash and artifact names, complete inner-OOF provenance, finite outputs, threshold-selection provenance, metric suite, and a preserved training/validation curve. M2-only threshold analysis must be clearly separated from retrained candidates. |
| Each M4 candidate | Five folds for each affected library, all 18 features in the locked order, effective library parameters in provenance, inner-fold tree/threshold selection, full valid-pixel outer metrics, and stratum-weight provenance for any weighted fit. |
| External evaluation | Phase 4 provenance matches current M1/M2/M4 config hashes and thresholds; Seamlines covers the expected patches; CalFire rule-mask scores and 233-chip/component review scores have separate units and denominators; no external data were used for selection. |
| Final M5a/M5b | M5a uses the D-08 rank and selected model package, has `empty_fraction == 0.0`, and reports raw-empty/set-size/coverage diagnostics without a guarantee claim. M5b uses matching final packages, passes log-odds additivity `<=1e-4`, and includes the required group-removal AP results. |
| Milestone closeout | No stale `running` registry rows; complete run provenance and metrics; full required test suite passes; exact data/split integrity checks pass; retained active checkpoints plus `outputs/` remain `<200 MB`; feature Parquet remains `<2 GB`; no temporary archives or untracked large binaries. |

### Phase D — Freeze and publish one coherent result package

After selecting M2/M4 and all training settings using inner-fold evidence:

- For each frozen selected recipe, complete all five cluster-disjoint outer folds with all selection confined to each fold's `outer_train`, then regenerate every dependent Phase 3–6 table from the selected hashes. Because prior outer results were already inspected and experiment ideas were chosen in light of them, describe these as development CV estimates, not as a fresh untouched benchmark. Do not revise the recipe after looking at these outer metrics.
- Run the required `>=1,000 km` macro-regional holdout as a separate sensitivity analysis. It is not a threshold-tuning set.
- Re-run Seamlines and CalFire zero-shot checks with no fitting or threshold adjustment. Preserve the separate CalFire rule-mask and analyst-review interpretations.
- Regenerate corrected M5a and final M5b outputs once for the selected package.
- Verify dataset counts, cluster isolation, zero NaN/Inf, M5a non-empty output sets, SHAP additivity, registry records, output-size/cleanup rules, and the full project verification suite before calling the milestone complete.
- Build the report from saved tables, include fold-level results, pooled metrics, model/config hashes, thresholds, metric definitions, failure cases, and limitations. Label `pr_auc` as AP.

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
