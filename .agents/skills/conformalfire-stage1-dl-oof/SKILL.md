---
name: conformalfire-stage1-dl-oof
description: >-
  Implement, train, and audit Stage-1 spatial deep learning models (M2 ResNet18-UNet and
  optional B_DAFDM VGG16 adaptation) on 3-band (B12, B11, B8A) Sentinel-2 inputs, including
  inner-4-fold OOF feature generation, 4-model test/OOD ensemble inference, streaming feature
  extraction, and the <200 MB checkpoint/output budget. Use when working on Phase 2,
  src/models/m2_unet.py, src/models/b_dafdm.py, or Colab T4 / local GPU training.
---

# ConformalFire Stage-1 DL & OOF Feature Generation (Phase 2)

Follow [exact_implementation.md](../../../docs/exact_implementation.md), [PIPELINE_AND_EXPERIMENTS.md](../../../docs/PIPELINE_AND_EXPERIMENTS.md), `configs/m2_unet.yaml`, and `configs/b_dafdm.yaml`.

## Model & Training Rules

1. **Inputs & Normalization**:
   - Use strictly `3` core bands `["B12", "B11", "B8A"]` at native `20 m` resolution (`256×256`).
   - Fit z-score mean/std (`float64`, `std >= 1e-6`) **only** on each fold's `outer_train` valid pixels (`NO_DATA != 0`). Never include `outer_test`, `Seamlines`, or `CalFire` in normalization.
2. **Discrete `D4` Augmentations Only**:
   - Allow only `random_horizontal_flip`, `random_vertical_flip`, and `random_rot90`.
   - **Never** use bilinear rotations, MixUp, or CutMix—they smear single-pixel `1–2 px` fire cores.
3. **`M2` (`ResNet18-UNet`) Specification**:
   - `smp.Unet(encoder_name="resnet18", encoder_weights="imagenet", in_channels=3, classes=1)`.
   - Compute `Focal-Tversky` (`0.5 * Focal(alpha=0.75, gamma=2.0) + 0.5 * max(1 - TI, eps)^0.75` with `tversky_alpha=0.3, tversky_beta=0.7`) in **`float32`** even under `fp16` AMP, masking `NO_DATA == 0`.
   - Run `bce_plus_dice` ablation cleanly on the identical splits when scheduled.
4. **`B_DAFDM` Optional Secondary Baseline**:
   - Keep `VGG16` (`features[:5]`, `weights=None`) + `custom_efpm_eca`, `BCEWithLogitsLoss`, and `0.50` fixed threshold (+ inner-OOF threshold logged).
   - **Labeling discipline:** Report `B_DAFDM` explicitly as a *DAFDM-inspired adaptation* unless the published topology, preprocessing, and training protocol are individually verified and matched.

## Strict Inner-Fold OOF vs. Evaluation Ensemble Protocol

1. For each outer fold (`0..4`), partition **only `outer_train` clusters** into `4` inner cluster folds (`inner_cluster_4fold`).
2. Train `4` inner `M2` models, each holding out 1 inner cluster fold:
   - Generate `outer_train` `dl_spatial` OOF features (`p_dl`, `dl_logit`, `h_dl_entropy`, plus `3×3` reflect-padded mean `p_dl_3x3_mean` and `9×9` max `p_dl_9x9_max`) strictly from the **held-out single inner model**.
   - Generate `outer_test`, `Seamlines`, and `CalFire` `dl_spatial` features as the **4-model probability mean** (and logit of clipped mean probability).
   - **Do not** train an extra all-`outer_train` `M2` model for `M4` inference; explicitly log this single-model OOF vs. 4-model ensemble protocol difference.

## Streaming & `< 200 MB` Artifact Budget

- Stream full-resolution `M2` probability/logit maps patch-by-patch directly into neighborhood operators (`3×3` mean, `9×9` max) and row sampling. **Do not** persist full-scene raw probability tensors.
- Keep model checkpoints temporary during training; delete fold checkpoints after sampled OOF features, `outer_test` / OOD metrics, and provenance metadata are verified.
- Confirm combined retained active checkpoints + all `outputs/` artifacts remain strictly **`< 200 MB`**.

## Exit Verification Gate

- Every `M4` training row maps back to a held-out inner-fold `M2` prediction (`zero` in-sample DL predictions).
- Zero `NaN`/`Inf` in exported OOF tensors and sampled feature bundles; `M2` fold metrics logged in `active_fire_registry.db`.
