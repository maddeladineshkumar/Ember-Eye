# Exact Implementation Blueprint (`exact_implementation.md`)

This document is the complete, leak-free engineering blueprint for **`ConformalFire-MLDL`** on **Fusioka Sentinel-2 Active-Fire** (+ **Fusioka Seamlines** and **CalFire `S2-25Fires`** external checks), aligned 1-to-1 with `configs/*.yaml` and `tests/test_environment.py`.

---

## 1. Dual-Hardware Compute Split & `< 200 MB` Output Budget

| Compute Tier | Hardware Profile (`preflight.py`) | Exact Responsibilities | Synced / Retained Artifacts |
|---|---|---|---|
| **Google Colab T4 GPU (`15 GB` VRAM)** | `gpu_t4_fp16` (`vram_free_gb >= 12.0`) | Trains **`M2` (`ResNet18-UNet`, 3-band `(B12, B11, B8A)`)** to generate outer-fold inner-cluster `OOF` features; `B_DAFDM` is an optional secondary baseline | Compact transfer bundle **`< 200 MB`**: sampled OOF feature rows, fold/run metadata, and metrics. Full-resolution maps are streamed through feature extraction and discarded; model checkpoints remain temporary on the training runtime and are not part of the transfer bundle. |
| **Local Machine (`Ryzen 9 8945HS`, `14.85 GiB` RAM)** | `cpu_tabular_uq` *(or `gpu_small_crop_fp16` if CUDA enabled)* | Runs **Phase 1** ingestion & 24-cluster fold generation, **Phase 3** `20 m` feature Parquet + `M1` & `M4` (`LightGBM`/`XGBoost`), **Phase 4** external `Seamlines` & `CalFire` inference, **Phase 5** `M5a` Conformal Triage, **Phase 6** `M5b` 3-Group `TreeSHAP`, tables/figures & `pytest` | `data/active_fire_registry.db`, `data/features/*.parquet` (`< 2 GB`), final GBDT models (`< 20 MB`), `outputs/tables/*.csv`, `outputs/figures/*` |

> **Storage Hygiene:** The `< 200 MB` cap applies to retained model outputs and Colab-to-local transfer artifacts, not raw data or the separately capped `< 2 GB` feature Parquet cache. Stream full-resolution `float16` M2 maps patch-by-patch to compute neighborhood features, persist only sampled OOF feature rows and metadata, and delete temporary checkpoints after the fold's features and metrics are safely recorded. Delete raw `.zip` downloads once verified.

---

## 2. Clean Datasets & Leakage-Free Splits

1. **Primary Benchmark (`Fusioka S2`, `14.76 GB`, `10.1109/jstars.2024.3436811`):**
   - `26` MGRS tiles (`22` fire + `4` zero-fire: `T19FDA`, `T43TGH`, `T21WXU`, `T30PYB`), `12,584` `256×256` patches (`11,983` valid `NO_DATA != 0`), `387` fire patches, `19,274` human-marked `mask1` pixels (`~0.024%`).
   - **Fix Upstream Fold Leakage:** Never load `hybrid/sentinel_extracted_folds.csv` (`26/26` tiles overlapped) or `seamlines/generate_folds.py` (`KFold` mixed).
   - **24-Cluster 5-Fold CV (`splits.cv_strategy = tile_cluster_disjoint_5fold`):** Lock nearby pairs `{T52WES, T52VFQ}` (`223.1 km`) and `{T39TWN, T39UXT}` (`509.8 km`, shared swath `20200823T072619`) together, then stratify the `24` clusters across `5` outer folds balancing fire pixels, fire-patch count (`T36LWL`, `T30SUG`), and the `4` zero-fire tiles. Also run a `>= 1,000 km` macro-regional holdout sensitivity check.
2. **External OOD Commission Benchmark (`Fusioka Seamlines`, `422.16 MB`, `10.1109/lgrs.2024.3443775`):**
   - `441` `256×256` Sentinel-2 L1C granule seamline patches. Strictly **zero-fine-tuning** OOD test evaluating commission errors and `{0,1}` conformal uncertainty flagging.
3. **External Cross-Region Benchmark (`CalFire S2-25Fires`, `893.65 MiB`, `Zenodo 22713948`, `10.1016/j.dib.2026.113357`):**
   - `25` California wildfires (`18 train / 3 val / 4 test`), `2,148` `512×512` `uint8` L2A chips (`[B12, B11, B8A]` clipped `[0..0.60, 0..0.50, 0..0.45]`), with `233` mask-blind human-reviewed test chips (`0=bg`, `1=fire`, `255=ignore` masked out in loss & metrics).
   - **Held-Out Zero-Shot Evaluation Only:** Train and tune the active pipeline on Fusioka only. Apply Fusioka-trained `M2+M4` to the CalFire held-out test incidents using the documented `[0..0.60, 0..0.50, 0..0.45]` transfer stretch; do not train or tune on any CalFire partition. Score against distributed SWIR-rule masks as rule-mask agreement. Evaluate the separate 233-chip analyst review only at chip/component units supported by its annotations; do not describe rule-mask metrics as human-ground-truth pixel scores.

---

## 3. Exact `18`-Feature Contract at Native `20 m` Pixels (`configs/m4_hybrid.yaml`)

Pre-scaling on Fusioka L1C `uint16`: extract `valid_mask = ∧(dn != 0)` and `sat_swir = ((dn_B11 == 65535) | (dn_B12 == 65535)) | ((R_B11 >= 1.0) & (R_B12 >= 1.0))` **before** dividing `R = max(float32(dn) / 10000.0, 0.0)` (no upper clipping at `1.0`!). On CalFire `uint8`, map `R = float32(u8) / 255.0 * stretch_max` (or `uint8 == 255` for `sat_swir`). Guard all denominators with `eps = 1e-8` and clip ratios to `[0.0, 100.0]`:

| Group (`18` total) | Exact Feature Names | Formula / Definition | Active In |
|---|---|---|---|
| **`dl_spatial` (`5`)** | `p_dl`, `dl_logit`, `h_dl_entropy`, `p_dl_3x3_mean`, `p_dl_9x9_max` | Stage-1 `ResNet18-UNet`: inner-fold held-out model predictions for outer-train OOF features; mean probabilities/logits from the four inner-fold models for outer-test and OOD inference. Apply neighborhood operators before retaining sampled feature rows. | `M4` only |
| **`swir_physics` (`8`)** | `b12_swir2`, `b11_swir1`, `b8a_nir`, `swir_ratio_12_11`, `swir_nir_ratio_12_8a`, `swir_diff_12_11`, `swir_nir_diff_12_8a`, `sat_swir` | Unclipped `R_B12, R_B11, R_B8A`, bounded ratios `B12/(B11+ε)` and `B12/(B8A+ε)`, spectral diffs, and dual-SWIR saturation indicator | `M1`, `M4` |
| **`local_contrast_texture` (`5`)** | `b12_local_contrast_15x15`, `ratio_12_8a_local_contrast_15x15`, `b12_3x3_max`, `b12_grad_energy`, `b12_laplacian_energy` | `R_B12 - median_15x15(R_B12)`, `(B12/B8A) - median_15x15(B12/B8A)`, `3×3` max `R_B12`, reflect-padded `3×3` central-diff gradient magnitude, and 4-neighbor Laplacian energy | `M1`, `M4` |

- **GBDT Sampling & Inference (`M1`, `M4`):** Train `LightGBM` and `XGBoost` on **all** valid `mask1` fire pixels in `outer_train` plus `20×` stratified background and high-SWIR hard-clutter pixels (`B12 >= 0.25 & B12/B8A < 2.0`), tuning `n_estimators` and `τ*` via `inner_cluster_4fold_oof`. At inference, predict across **every valid `20 m` pixel** (`256×256` or `512×512`) with zero block coarsening.

---

## 4. Exact Stage-1 Loss, Conformal Triage & `TreeSHAP` Specifications

1. **Stage-1 `M2` (`ResNet18-UNet`, `3`-band `(B12, B11, B8A)`):**
   - Cast logits `z` and targets `y` to `float32` inside `Focal-Tversky` (`0.5 * L_Focal(alpha=0.75, gamma=2.0) + 0.5 * max(1 - TI, eps)^0.75` with `tversky_alpha=0.3, tversky_beta=0.7`), masking `NO_DATA == 0` pixels. CalFire is not used for training; its `ignore == 255` cells are excluded from evaluation metrics. Compare M2 against `bce_plus_dice` and the optional adapted `B_DAFDM` baseline.
   - Use **discrete `D4` dihedral augmentations only** (`0°/90°/180°/270°` + H/V flips).
   - For each outer fold, train four M2 models, each excluding one inner cluster fold. Use each held-out model to create OOF features for its excluded clusters; average the four models for the outer-test and OOD inputs. Record that train features are cross-fitted single-model predictions while evaluation features are a four-model mean. Do not fit an additional all-outer-train M2 model for M4 inference in this protocol.
2. **Non-Empty 3-Way Class-Mondrian Conformal Triage (`M5a`):**
   - Calibrate via **`inner_cluster_cross_conformal`** across the `4` inner cluster folds inside `outer_train` (outer `test`, `Seamlines`, and `CalFire` remain 100% untouched).
   - Compute `q_0` (`y=0`) and `q_1` (`y=1`) using `Quantile_{min(ceil((n+1)*(1-α))/n, 1.0)}(1 - p̂(y|x), method="higher")`.
   - Raw inclusion: `raw_0 = (p̂ <= q_0)`, `raw_1 = (p̂ >= 1 - q_1)`. Route empty boundary cases `neither = (~raw_0) & (~raw_1)` to `{0, 1}` (`Review`): `in_0 = raw_0 | neither`, `in_1 = raw_1 | neither`. Guarantees **`empty_fraction == 0.0`** while preserving coverage `>=` raw LAC.
   - Route empty sets to Review, making `empty_fraction == 0.0` by construction. This does not guarantee coverage. Due to spatial dependence, report only empirical pooled pixel, patch, and cluster/scene-macro coverage diagnostics; make no standard finite-sample coverage claim even for pooled in-region pixels. Treat Seamlines and CalFire results as descriptive under shift.
3. **Disentangled 3-Group `TreeSHAP` (`M5b`):**
   - Compute exact `tree_path_dependent` log-odds `TreeSHAP` (`additivity_atol = 1e-4`, `N >= 10,000` stratified across `TP/FP/FN/TN` and `1–2 px / 3–10 px / >10 px` fire sizes + Seamline FPs) on **both `M1` and `M4`**, paired with **Leave-One-Group-Out `ΔPR-AUC`** and collinearity disclosure.

---

## 5. Target Source Module Map (`src/`)

| Module Path | Responsibility |
|---|---|
| `src/utils/config.py`, `preflight.py` | *(Active)* YAML merging (`base.yaml` + stage), config hashing, `vram_free_gb` hardware profiling |
| `src/data/ingest.py`, `registry.py` | Download/verify `Fusioka S2`, `Seamlines`, and `CalFire S2-25Fires`; build 24-cluster 5-fold CV splits; manage `data/active_fire_registry.db` |
| `src/data/datasets.py`, `normalization.py` | Fold-only `float64` stats, `(B12, B11, B8A)` GeoTIFF/PNG loaders, `NO_DATA`/`sat_swir` masking, `D4` augmentations, held-out `CalFire` zero-shot stretch transform |
| `src/features/swir_physics.py`, `build_parquet.py` | `ε`-safe `20 m` physics/saturation/local-contrast features (`13` physics + `5` DL OOF features → `18` total), split-isolated Parquet (`< 2 GB`) |
| `src/models/efpm_eca.py`, `b_dafdm.py` | Optional DAFDM-inspired VGG16 baseline. Claim faithful reproduction only after matching the source architecture and protocol; otherwise report as an adaptation. |
| `src/models/m2_unet.py` | `ResNet18-UNet` (`Focal-Tversky` / `BCE+Dice`), outer-fold inner `4`-fold OOF features, streamed full maps, and sampled feature export within the `< 200 MB` retained-artifact cap |
| `src/models/tabular_gbdt.py` | Train & infer `M1` (`13` feats) and `M4` (`18` feats) `LightGBM` & `XGBoost` at native `20 m` pixels |
| `src/uq_xai/conformal.py`, `grouped_shap.py` | Vectorized NumPy 3-way Class-Mondrian Conformal Triage (`M5a`) and `M1 vs M4` 3-Group `TreeSHAP` + drop-group ablation (`M5b`) |
| `src/eval/metrics.py`, `reporting.py` | Micro, scene-macro, connected-component size-stratified (`1–2 px`, `3–10 px`, `>10 px`), Seamline FPR, CalFire `233`-chip metrics, CSVs & figures |
