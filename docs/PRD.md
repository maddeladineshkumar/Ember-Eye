# Product Requirements Document

**Project:** ConformalFire-MLDL — Sentinel-2 Active-Fire Segmentation  
**Document status:** Product baseline completed and verified through Phases `0–6` and `A–D` (`D-01`–`D-18`). The locked `D-09` baseline (`base` `d213602c8df6458c`, `M1` `359f46fe4ef5c9cd`, `M2` `834683611a2a081d`, `M4` `868103e4df50e0e0`, `M5` `6ff30bfae6e2380c`) was retained after Phases B–C (`D-17`) and closed out in Phase D with the `>= 1,000 km` macro-regional holdout (`5,873.47 km`), audited Phase 4 external checks, refreshed `M5a` (`D-08` rank on `nested_v2`) and `M5b` (`TreeSHAP` + LOGO ΔAP), rebuilt [Finished/FINAL_PROJECT_REPORT.md](../Finished/FINAL_PROJECT_REPORT.md), and passing verification/storage gates; historical pre-`D-09` outputs remain preserved in `outputs/tables/historical_pre_d09/`. See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for evidence details.
**Document owner:** Student project lead  
**Authority:** This PRD defines intended users, product scope, requirements, constraints, and acceptance criteria. `IMPLEMENTATION_PLAN.md` defines execution order. The data, pipeline, and exact implementation specifications define technical details.

## 1. Purpose and problem statement

The project will evaluate whether a compact two-stage model can combine spatial context from Sentinel-2 imagery with native-20 m SWIR physics to segment active-fire pixels. It will also measure uncertainty and provide auditable explanations while preventing leakage between geographically related scenes.

The primary benchmark is Fusioka Sentinel-2 Active-Fire. Fusioka Seamlines and CalFire S2-25Fires are separate held-out stress and transfer evaluations. This is an academic research prototype; it is not an operational fire-alert service and must not be represented as one.

## 2. Users and intended use

- **Primary users:** the student/research team implementing and evaluating the pipeline, and academic supervisors/reviewers assessing whether its claims follow from the evidence.
- **Product question answered:** whether the proposed DL+ML method improves segmentation and useful triage over the stated baselines under leakage-controlled evaluation, including tiny fires and external distribution shifts.
- **Out of scope:** dispatch, evacuation, incident command, real-time alerting, or decisions about public safety. No output is a substitute for human or agency assessment.

## 3. Objectives and success measures

1. Establish reproducible, tile-cluster-disjoint evaluation across the primary benchmark.
2. Compare classical rules, pure-physics GBDTs (M1), spatial DL (M2), and the hybrid (M4) under one locked split and metric protocol.
3. Evaluate M4 transfer on held-out Seamlines and CalFire without using those sets for fitting, normalization, threshold choice, or model selection.
4. Report M5a as empirical non-empty triage diagnostics under spatial dependence, with no finite-sample coverage claim; verify M5b TreeSHAP additivity and grouped feature impact.
5. Produce a reviewable report, fold-level machine-readable results, configuration/run provenance, and compact retained artifacts.

Success is evidence-backed completion of the acceptance criteria in Section 6. No target score is promised. A negative or inconclusive model result is an acceptable research outcome if the protocol and logs pass.

## 4. Scope

### Included

- Three core bands `(B12, B11, B8A)` at native 20 m resolution; unclipped non-negative L1C reflectance, explicit valid and saturation masks, and `eps`-guarded ratios.
- Five tile-cluster-disjoint outer folds across 24 clusters, with the specified tile pairs locked together, plus a separate macro-regional sensitivity analysis when the required geography is available.
- B_RULES, M1, M2, M4, M5a, and M5b. B_DAFDM is an optional secondary adapted baseline and is not a prerequisite for the main result.
- Fusioka Seamlines zero-fine-tuning OOD evaluation and CalFire zero-shot external evaluation, with rule-mask agreement separated from analyst-review results.
- SQLite run/audit records, fold-isolated Parquet feature data, CSV result tables, figures, and reproducibility metadata.

### Excluded

- Sen2Fire/MOD14A1 as an active training or evaluation label source; new neural architecture complexity beyond the locked M2 baseline; 160 m block aggregation; mixing Fusioka L1C and CalFire stretched L2A training batches; use of prohibited upstream mixed folds; and any claim of operational readiness.
- Editing the protected literature corpus, paper metadata, or archived legacy material.

## 5. Operating and scientific constraints

- Fit normalizers, feature-selection choices, model parameters, tree counts, and thresholds using only the relevant outer-training clusters. Stage-1 M2 features used to train M4 must be inner-cluster OOF predictions.
- Keep outer-test clusters, Seamlines, and all CalFire data out of fitting and tuning. CalFire's published train/validation partitions are not repurposed for this project; the published test incidents are used only for zero-shot evaluation.
- Apply only discrete D4 transforms. Mask `NO_DATA == 0` and CalFire `ignore == 255` in supported losses/metrics. Do not clip L1C reflectance above 1.0.
- Record empirically observed dataset counts and file checksums before treating the expected counts in configuration as verified facts.
- The `<200 MB` cap applies to retained active checkpoints and all retained `outputs/` artifacts, including transfer bundles. Raw data and the separately capped `<2 GB` regenerable feature cache are outside that cap. Temporary training checkpoints must be cleaned after their required outputs are verified.

## 6. Requirements and acceptance criteria

| ID | Requirement | Acceptance evidence |
|---|---|---|
| PR-01 | Dataset ingestion is reproducible and integrity checked. | Manifest records source, file inventory/checksums, observed counts, radiometry/label dtype, and valid/no-data statistics; discrepancies from expected counts stop the phase for investigation. |
| PR-02 | Outer evaluation has no tile or cluster overlap. | Versioned split manifest assigns every tile/cluster exactly once per outer test fold; automated audit reports zero train/test cluster intersection and verifies locked pairs. |
| PR-03 | Preprocessing preserves radiometry and masks. | Verification demonstrates valid and saturation masks are made before scaling, no upper reflectance clipping is applied, ignore/no-data cells are excluded, and normalized values/features contain no NaN or Inf. |
| PR-04 | Baseline and proposed models share the evaluation protocol. | Fold-level results cover B_RULES, M1, M2, and M4 on the same outer folds, including each model's configuration, seed, tuning boundary, and supported metrics. B_DAFDM is explicitly marked optional/adapted unless reproduction criteria are met. |
| PR-05 | M4 uses only cross-fitted M2 training features. | Provenance links each M4 training row to a held-out inner-fold M2 prediction; outer-test/OOD predictions use only the specified four-model inner-fold ensemble. |
| PR-06 | External evaluation is zero-shot and annotation provenance is honest. | No external data enters fitting/tuning/normalization. CalFire rule-mask agreement and analyst review are separate tables with annotation unit and denominators stated. Seamlines is evaluated without fine-tuning. |
| PR-07 | Metrics are fully defined and reported. | A versioned metric contract defines micro aggregation, scene-macro aggregation, PR-AUC aggregation, zero-positive handling, connected-component connectivity/size bins, threshold selection, and missing-label handling before model scoring. Results include F1/IoU, PR-AUC, size strata, and external diagnostics. |
| PR-08 | M5a is auditable and claims are bounded. | Calibration rows come from inner-cluster held-out predictions inside outer-train; empty sets route to Review; `empty_fraction=0`; raw empty rate, alpha, quantiles, calibration/evaluation unit, and empirical pixel/patch/cluster summaries are logged. No finite-sample or OOD guarantee is claimed. |
| PR-09 | M5b explanations are checked. | Both M1 and M4 are evaluated; TreeSHAP log-odds additivity is within `1e-4`; grouped impact is checked by Leave-One-Group-Out ΔPR-AUC; sample and strata are recorded. |
| PR-10 | Results can be reproduced and reviewed. | Each completed run has a registry row with model/stage, fold, status, seed, config hash, hardware profile, metric contract version, metrics, and artifact references; outputs pass storage and cleanup limits. |

## 7. Assumptions and decisions to lock before scoring

The following are implementation gates, not facts to silently assume:

1. Verify actual archive/file counts and the meaning of the `11,983 valid patches` count against the source files and mask semantics.
2. Freeze the cluster assignment algorithm, seed, balancing objective, and split-manifest format before model fitting. The mandated 24-cluster structure does not itself specify a unique fold assignment.
3. Freeze the negative-sampling quota and per-stratum allocation. Interpret `20×` as the total sampled negative-to-positive ratio, with ordinary background and high-SWIR clutter as explicit strata; record the chosen allocation and seed in config/run metadata.
4. Freeze the metric contract (especially connected-component connectivity, object-size attribution, scene aggregation, and AP aggregation) before comparing models.
5. Use the pinned CalFire v1.0.0 published test incidents (Slater, Hopkins, Windy, CALDWELL; 432 chips) as the planned external subset; verify identifiers and annotation schema against the local archive manifest before scoring. If analyst labels support only chip/component agreement, do not infer pixel truth from them.
6. Confirm available local/Colab storage and RAM against measured preflight output. Hardware names and capacity statements in older notes are planning assumptions until measured.

If a decision changes after any model has been scored, version the protocol, rerun affected comparisons, and report the change. Never select a protocol based on outer-test or external-set performance.

## 8. Risks and mitigations

| Risk | Mitigation / response |
|---|---|
| Extreme class imbalance makes patch or pixel accuracy misleading. | Preserve all fire pixels, report precision/recall/F1/IoU and PR-AUC, and include fire-size strata and zero-fire scenes. |
| Spatial dependence invalidates naive pixel-level uncertainty claims. | Treat conformal results as empirical diagnostics; include cluster/scene and patch summaries; make no standard finite-sample guarantee. |
| Cross-sensor stretch and label provenance confound CalFire results. | Keep the transform explicit, never refit it on CalFire, and label distributed-mask scores as rule-mask agreement. |
| OOF/inference feature distributions differ. | Record single held-out-model OOF features versus four-model mean evaluation features; quantify this protocol and avoid fitting an all-train model inconsistent with the defined design. |
| Large source archive and intermediate outputs exceed available resources. | Preflight disk/RAM, stream full-resolution predictions, use compact sampled features, enforce separate transfer/output and feature-cache caps. |
| Literature or dataset claims are stale or not locally verified. | Preserve source citations and record access/version/checksum and verification date during Phase 1; distinguish source-reported counts from locally observed counts. |

## 9. Document precedence

This PRD owns product intent and acceptance. [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) owns phase order and gates; [DECISIONS.md](DECISIONS.md) records protocol choices; [DATABASE_AND_DATA_SPEC.md](DATABASE_AND_DATA_SPEC.md) owns data/schema rules; [PIPELINE_AND_EXPERIMENTS.md](PIPELINE_AND_EXPERIMENTS.md) owns model and evaluation protocol; [exact_implementation.md](exact_implementation.md) owns detailed formulas and model contracts; [ENVIRONMENT_AND_EXECUTION_GUIDE.md](ENVIRONMENT_AND_EXECUTION_GUIDE.md) and [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md) own runtime and storage policy. If documents conflict, pause the affected work, correct the owning specification, and record the decision in [DECISIONS.md](DECISIONS.md).

---

**Docs Navigation (01/13 · Track 1: Plan & Scope):** [Docs Hub](README.md) · **Next:** [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) →
