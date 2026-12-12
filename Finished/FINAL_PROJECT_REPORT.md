# ConformalFire-MLDL — Final Project Report

> **Historical Notice (Pre-D-09 Snapshot):** This document is a historical pre-D-09 report summarizing an earlier Phase 0–6 package (`M1` config hash `254305e72e6453fe`, `M4` config hash `3d5cb5acb8cd3517`, `M5a` `nested_v2` prior to `D-08`). Its Phase 3–6 results and recommendations (including Landsat-8 initialization) are **superseded** for current model selection and active planning. See [docs/FINAL_RESULTS_IMPROVEMENT_PLAN.md](../docs/FINAL_RESULTS_IMPROVEMENT_PLAN.md) and [docs/DECISIONS.md](../docs/DECISIONS.md) for current provenance and the active improvement workflow; this report will not be refreshed with new final results until Phase D.

**Project:** Two-stage spatial deep learning and native-20 m SWIR physics stacking for Sentinel-2 active-fire segmentation, with empirical conformal triage and grouped TreeSHAP  
**Report date:** 11 December 2026  
**Scope:** Completed Phase 0–6 experiment package in this repository

## 1. Executive summary

ConformalFire-MLDL evaluates whether a spatial deep-learning model, combined with physical spectral features and tabular machine learning, can segment active-fire pixels in Sentinel-2 imagery while preserving strict geographic separation between training and test data.

The project completed data checks, five-fold cluster-disjoint evaluation, the DL and ML model ladder, zero-shot Seamlines and CalFire checks, empirical uncertainty triage, and grouped TreeSHAP/feature-group ablations. The strongest current segmenter is **M2, a three-band ResNet18 U-Net**. It achieved a fold-mean F1 of **0.7868 ± 0.1250** and pooled F1 of **0.8144**. The hybrid **M4** did not beat M2 on thresholded F1: LightGBM achieved fold-mean F1 **0.5816 ± 0.0819** and XGBoost **0.5423 ± 0.1360**. M4 XGBoost did achieve the highest fold-mean PR-AUC (**0.8628**), suggesting useful ranking signal despite weak precision at the selected threshold.

**Conclusion:** The architecture is technically feasible and the DL stage works well. The current results do not establish that the ML+DL fusion improves segmentation quality over DL alone. The main model-selection choice supported by the evidence is to retain M2 as the current reference segmenter, retain M1 and M4 as evaluated ML/hybrid models, and describe M5a/M5b as empirical uncertainty and explanation analyses. Any new hybrid should be tested against this baseline on the same strict folds.

## 2. Project objective and data

The primary task is active-fire **segmentation**, predicting fire/not-fire at each valid 20 m pixel. The primary Sentinel-2 inputs are **B12, B11, and B8A**. The project preserves raw SWIR radiometry above reflectance 1.0, derives the saturation flag before normalization, excludes invalid pixels, and does not coarsen the native 20 m grid.

| Dataset / track | Verified project scope | Use in this project |
|---|---:|---|
| Fusioka Sentinel-2 | 12,584 patches; 26 tiles grouped into 24 spatial clusters | Primary five-fold cluster-disjoint training and evaluation |
| Fusioka Seamlines | 1,278 patches | Held-out zero-shot false-alarm / OOD evaluation |
| CalFire S2-25Fires | 2,148 total chips; 432 designated test chips; 233 analyst-reviewed test chips | Held-out zero-shot evaluation; rule-mask and analyst-review results reported separately |

The Fusioka split keeps clusters disjoint between outer folds, including the two locked nearby/shared-swath tile pairs. The evaluation manifest and split audit are in `outputs/tables/split_manifest_fusioka_24c_5f_seed42_v1.json` and `outputs/tables/split_audit_fusioka_24c_5f_seed42_v1.json`.

### Dataset and label cautions

- CalFire rule-mask metrics measure agreement with a distributed SWIR-derived mask; they are not independent human pixel-ground-truth scores.
- CalFire analyst agreement is reported only at reviewed chip and connected-component units supported by the annotations.
- Seamlines is an OOD false-alarm audit, not a fully labeled independent fire-segmentation benchmark.
- The five-fold Fusioka result is the primary quantitative comparison. External tracks answer different questions and are not pooled with it.

## 3. Evaluated architecture and model selection

The project follows this model flow:

```text
Sentinel-2 B12, B11, B8A at 20 m
                 │
                 ├── B_RULES: Kato, Liu, Murphy, Voting, Intersection
                 ├── M1: spectral/texture features → LightGBM or XGBoost
                 └── M2: ResNet18 U-Net → spatial fire probabilities
                                      │
                                      └── OOF spatial features + SWIR/texture
                                                   ↓
                                      M4: LightGBM or XGBoost hybrid
                                                   ↓
                               M5a: empirical conformal review triage
                               M5b: grouped TreeSHAP and LOGO ablation
```

| Stage | Architecture / role | Selection status |
|---|---|---|
| B_RULES | Five classical spectral-rule baselines | Completed on the same primary folds |
| M1 | 13-feature native-20 m physics/texture GBDT; LightGBM and XGBoost | Completed; pure-ML reference |
| M2 | 3-band ResNet18 U-Net; inner-fold OOF features for stacking | Completed; strongest current thresholded segmenter |
| M4 | 18-feature fusion of M2 spatial outputs, SWIR physics, and local texture; LightGBM and XGBoost | Completed; useful ranking signal, weaker thresholded F1 than M2 |
| B_DAFDM | Optional DAFDM-inspired VGG16/EFPM/ECA adaptation | Not a matched reproduction and not included in the completed numeric model comparison |
| M5a | Non-empty three-way empirical conformal triage | Completed on the separately identified `nested_v2` M4 package |
| M5b | Grouped TreeSHAP and retrained Leave-One-Group-Out ablation | Completed on matched Phase 3 M1/M4 packages |

All learned primary models use the same five outer folds. Stage-1 predictions used as M4 training features are out-of-fold within outer-train. External datasets are evaluation-only. The documented M2 stack has a feature-generation distinction: a training row uses a single held-out inner-fold M2 prediction, while outer-test/OOD features use the four-model mean. This is disclosed in the provenance and remains an important follow-up for a revised fusion experiment.

## 4. Procedure completed

| Phase | Work completed | Main evidence / outcome |
|---|---|---|
| 0 — Readiness and protocol | Environment and protocol checks; decision records and experiment contracts | Preflight record and locked project decisions |
| 1 — Data and splits | Dataset inventory, radiometric checks, registry initialization, 24-cluster/five-fold construction, leakage audit, rule baselines | Dataset manifest, split manifest/audit, B_RULES tables |
| 2 — Spatial DL | Trained M2 across five outer folds; generated inner-fold OOF features and four-model outer-test handoffs | `m2_fold_metrics.csv`, `m2_summary.csv`, M2 OOF provenance |
| 3 — ML and hybrid CV | Built fold-isolated 13-feature M1 and 18-feature M4 stores; trained both GBDT libraries; compared against rules and M2 | Primary comparison, per-fold metrics, paired deltas, provenance |
| 4 — External evaluation | Zero-shot Seamlines and CalFire evaluation; separated rule-mask and analyst-review evidence | Seamlines false-alarm tables and CalFire rule/analyst tables |
| 5 — Empirical triage | Marginal and class-Mondrian modes at α = 0.05 and 0.10; empty sets routed to Review | 10 runs, 120 conformal audit rows; `empty_fraction = 0` by routing rule |
| 6 — Explanation and closeout | M1/M4 grouped TreeSHAP, additivity checks, LOGO group ablations, collinearity disclosure, registry/storage cleanup | 70 M5b records; maximum additivity residual `1.5017e-5`; storage gate recorded as passed |

The repository closeout record reports that the full verification suite passed during Phase 6. It was not rerun solely to prepare this handoff. The phase evidence and provenance remain in the original `outputs/` and registry locations.

## 5. Primary five-fold results

Values below are the **mean of the five outer-fold metrics**, except columns explicitly marked pooled. F1 and IoU are thresholded segmentation metrics. PR-AUC measures ranking quality and does not by itself establish a good binary operating point.

| Model | Precision | Recall | Fold-mean F1 ± SD | Fold-mean IoU | Fold-mean PR-AUC | Pooled F1 | Pooled IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Murphy rule | 0.652 | 0.828 | 0.7220 ± 0.1067 | 0.5733 | — | 0.7371 | 0.5837 |
| M1 LightGBM | 0.339 | 0.969 | 0.4976 ± 0.0543 | 0.3326 | 0.8117 | 0.4854 | 0.3204 |
| M1 XGBoost | 0.370 | 0.952 | 0.5179 ± 0.0924 | 0.3539 | 0.7954 | 0.4905 | 0.3249 |
| **M2 ResNet18 U-Net** | **0.844** | **0.766** | **0.7868 ± 0.1250** | **0.6615** | 0.8364 | **0.8144** | **0.6870** |
| M4 LightGBM | 0.420 | 0.978 | 0.5816 ± 0.0819 | 0.4139 | 0.8149 | 0.5706 | 0.3992 |
| M4 XGBoost | 0.387 | 0.978 | 0.5423 ± 0.1360 | 0.3811 | **0.8628** | 0.5009 | 0.3341 |

![Phase 3 primary cross-validation comparison](figures/phase3_primary_cv_comparison.png)

### Interpretation

- **M2 is the current best segmenter on the primary folds.** It leads the learned models in F1, IoU, and precision/recall balance.
- **M4 XGBoost has the highest PR-AUC**, but its selected point has very high recall and low precision. It is not currently the best binary fire-mask model.
- **M4 LightGBM threshold search is at its upper limit:** the average selected threshold is 0.949, and the configured maximum is 0.95. A revised, versioned run should search higher using inner-training data only. This is a real tuning limitation, not proof that a higher threshold will solve all hybrid errors.
- The current M2 size-stratified fold-mean IoU is 0.1556 for 1–2-pixel fires, 0.4511 for 3–10-pixel fires, and 0.7574 for fires larger than 10 pixels. Tiny fires remain difficult for all models.
- Fold variation is material, especially for M2 and M4 XGBoost. Report the fold spread alongside any single pooled score.

The full primary table and per-fold measurements are copied into [`tables/`](tables/README.md).

![Phase 3 fire-size and fold-variability results](figures/phase3_size_stratified_and_fold_variability.png)

## 6. External results

### Seamlines

On the 1,278 held-out Seamlines patches, the reported false-positive pixel rates were:

| Model | Seamlines false-positive rate |
|---|---:|
| M2 ResNet18 U-Net | **1.06 × 10⁻⁶** |
| M4 LightGBM | 5.26 × 10⁻⁵ |
| M4 XGBoost | 6.30 × 10⁻⁵ |
| M1 LightGBM | 1.25 × 10⁻⁴ |

This supports M2 as the strongest model in this particular commission-control audit. It does not establish overall OOD segmentation accuracy because the Seamlines set is used here as a false-alarm audit.

![Phase 4 Seamlines commission and CalFire transfer diagnostics](figures/phase4_seamlines_commission_and_calfire_transfer.png)

### CalFire

The 432-chip distributed rule-mask track and 233-chip analyst review are intentionally separated.

| Model | Rule-mask F1 on 432 test chips | Analyst chip agreement | Analyst component agreement |
|---|---:|---:|---:|
| M2 ResNet18 U-Net | **0.6773** | **0.8567** | **0.8437** |
| M4 LightGBM | 0.3789 | 0.4240 | 0.3011 |
| M1 LightGBM | — | 0.4137 | 0.1811 |

Rule-mask F1 means agreement with the distributed algorithmic mask. Analyst agreement describes chip/component overlap on the reviewed subset; it is not a pixel-level human-ground-truth score. These CalFire results favor M2 among the evaluated models, but they do not replace the primary Fusioka CV comparison.

![Phase 4 CalFire incident and saturation diagnostics](figures/phase4_calfire_incident_and_saturation_diagnostics.png)

## 7. Phase 5 — empirical uncertainty triage

M5a completed marginal and class-Mondrian triage at α = 0.05 and 0.10. Empty raw boundary sets were routed to the `{fire, background}` review set, so the final `empty_fraction` is zero by construction. The raw-empty rate is retained in the audit outputs.

**Important scope note:** the clean Phase 5 package uses the separate fixed-40-epoch `nested_v2` M4 rebuild, not the Phase 3 M4 checkpoints used for the primary comparison and Phase 6. Its metrics must not be presented as if all phases used a single identical M4 model package.

The results are empirical diagnostics under spatial dependence and distribution shift. They do **not** establish a finite-sample coverage guarantee or an OOD guarantee. The CalFire review fractions also indicate that triage may send many cases—including negatives—to review, so `empty_fraction = 0` alone is not evidence of operational efficiency.

![Phase 5 conformal triage diagnostics](figures/phase5_m5a_triage_diagnostics.png)

## 8. Phase 6 — grouped TreeSHAP and group ablations

TreeSHAP was evaluated for M1 and M4 in raw log-odds, using both LightGBM and XGBoost. It covered at least 16,744 stratified samples per stage/library package. All 80 additivity checks passed; the maximum absolute residual was **1.5017 × 10⁻⁵**, below the `1 × 10⁻⁴` criterion. Cross-group collinearity was disclosed, so SHAP share should be read as model attribution under correlated inputs rather than isolated causal importance.

Selected five-fold Leave-One-Group-Out (LOGO) mean changes, computed as **ablated minus base**:

| Model | Removed feature group | Δ PR-AUC | Δ micro F1 | Reading |
|---|---|---:|---:|---|
| M4 XGBoost | `dl_spatial` | −0.0674 | −0.0243 | Removing DL features reduced average precision ranking quality |
| M4 XGBoost | `swir_physics` | −0.0201 | −0.0438 | Removing SWIR reduced both ranking quality and F1 |
| M4 XGBoost | `local_contrast_texture` | +0.0118 | +0.0072 | Removing texture slightly improved the five-fold means |
| M4 LightGBM | `dl_spatial` | −0.0032 | −0.0840 | DL removal reduced F1, while average PR-AUC change was small |
| M4 LightGBM | `swir_physics` | +0.0055 | −0.0995 | F1 declined, while average PR-AUC changed slightly upward |
| M4 LightGBM | `local_contrast_texture` | −0.0150 | −0.0485 | Removing texture reduced both average metrics |
| M1 LightGBM | `swir_physics` | −0.0494 | −0.0456 | SWIR physics was important to this pure-ML model |

The effect of texture is learner-dependent, so the project does not support removing it universally. The ablation does support retaining DL and SWIR information in the hybrid comparisons, while motivating a focused reduced-feature retrain.

![Phase 6 grouped TreeSHAP comparison](figures/phase6_m5b_treeshap_m1_vs_m4.png)

![Phase 6 LOGO ablation and collinearity diagnostics](figures/phase6_m5b_logo_ablation_and_collinearity.png)

## 9. Comparison with published work

| Work | Reported result | How it relates to this project |
|---|---|---|
| Fusioka et al., IEEE GRSL 2024 | Fine-tuned U-Net: F1 **88.4 ± 3%**, mIoU **79.3 ± 5%**, precision 91.6%, recall 85.6% | Same Sentinel-2 active-fire dataset family and core B12/B11/B8A bands. Their U-Net was pretrained on 22,097 Landsat-8 patches and fine-tuned on Sentinel-2. Their five-fold protocol is patch-based and does not establish the same 24-cluster geographic holdout used here. This is a useful reference, not a strict apples-to-apples score comparison. [Paper](https://doi.org/10.1109/LGRS.2024.3443775) |
| Gao et al., IEEE JSTARS 2025 (DAFDM) | F1 **93.21%**, IoU **87.28%** on Landsat-8 | Different sensor/dataset and protocol. It is not a direct target score for this Sentinel-2 result. The local B_DAFDM config is an adaptation pending a matched source architecture/protocol, not a reproduced result. [Paper](https://doi.org/10.1109/JSTARS.2025.3545114) |

Our M2 fold-mean F1 is 78.7% and pooled F1 is 81.4%, below the Fusioka paper’s reported 88.4%. The difference plausibly reflects both **evaluation difficulty** (cluster-disjoint geographic testing) and **training setup** (our ImageNet-initialized M2 versus their Landsat-fire-pretrained and Sentinel-fine-tuned U-Net). The current runs do not isolate the contribution of each factor, so the report does not assign a precise number of F1 points to either one.

## 10. Limitations and follow-up priorities

These do not invalidate the completed results, but they limit the strength and scope of claims:

1. **Macro-regional holdout not executed.** The assigned South America sensitivity split exists, but a separate 22-vs-4 regional retraining was not completed.
2. **M4 threshold ceiling.** The primary M4 threshold grid stops at 0.95 and LightGBM selects 0.949 on average. A versioned inner-fold-only search above 0.95 is needed before finalizing its best operating point.
3. **OOF/inference feature mismatch.** M4 meta-training rows use single held-out M2 predictions; outer-test/OOD rows use a four-model mean. A revised hybrid should make these feature distributions more comparable without allowing leakage.
4. **Phase 5 model-package difference.** M5a uses `nested_v2`; Phase 3 and Phase 6 use the matched primary package. Compare those analyses only with this provenance visible.
5. **DAFDM not reproduced.** Do not quote the Landsat-8 DAFDM paper result as a result from this project or call the local adaptation a faithful reproduction.
6. **No guarantee of a higher score from retraining.** The current F1 is the honest cluster-disjoint result. A fair next experiment is to retain the same spatial folds and test fire-specific Landsat initialization, a complete inner-fold threshold search, the configured BCE+Dice M2 ablation, and a calibrated/residual M4 fusion.

Recommended next model-selection sequence:

1. Keep the existing M2 ImageNet initialization as the fixed reference.
2. Train the same M2 architecture with fire-specific Landsat initialization on the same leakage-free folds, using only fold-training data for fitting and inner-fold validation for decisions.
3. Expand M4 threshold tuning above 0.95 within outer-train; do not use outer-test or external data to select a threshold.
4. Rebuild M4 with better-matched cross-fitted M2 features and compare full 18-feature against a reduced texture ablation.
5. Compare all candidates on the same folds and report F1, IoU, PR-AUC, precision, recall, size-stratified IoU, and external tracks with their distinct evaluation units.

## 11. Figures and evidence

The copied figures are in [`figures/`](figures/README.md). Curated CSVs are in [`tables/`](tables/README.md). The original provenance and detailed outputs remain under `outputs/tables/`, `outputs/figures/`, `outputs/predictions/`, and `outputs/checkpoints/`.

This report summarizes saved evidence. It does not overwrite source outputs, and it does not claim a newly rerun experiment or a new verification suite.
