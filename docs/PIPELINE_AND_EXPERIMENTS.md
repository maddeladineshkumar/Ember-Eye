# Pipeline, Modeling & Experiment Protocol

This specification defines the dual-hardware ML + DL pipeline, Out-of-Fold (OOF) stacking guardrails, uncontaminated `scene3` validation/calibration discipline, ablation schedule (`M0`, `B_DAFDM`, `M1`–`M5`), Conformal UQ (`M5a`), and Grouped `TreeSHAP` (`M5b`).

---

## 1. Dual-Hardware Execution Modes

Probe CUDA availability, **`vram_free_gb`**, host RAM, and free disk space via `src.utils.preflight` and log `hardware_profile` accurately in `sen2fire_registry.db`:

| Resource Profile (`hardware_profile`) | Condition (`vram_free_gb`) | Exact Pipeline Responsibilities |
|---|---|---|
| **Google Colab T4 GPU (`gpu_t4_fp16`)** | `cuda_available = True` & `vram_free_gb >= 12.0` | Runs **all Stage-1 DL**: `M0` (`mode=0, 5`), `B_DAFDM` (`canonical_3band` & `+S5P`), **optical-only `12`-band `M2` + `scene_2fold` OOF (`scene1 ↔ scene2`)**, and optional **`M3` (`Galileo-Tiny` `P=4`)**. Exports compact `best_model.pth`, `cell_160m` Parquet features, and **compressed `float16` `.npz`** mosaics (`< 200 MB` bundle). |
| **Small Local GPU (`gpu_small_crop_fp16`)** | `cuda_available = True` & `4.0 <= vram_free_gb < 12.0` | Trains `B_DAFDM` / `M2` on `224×224` or `256×256` crops (`batch_size = 4`, `fp16`) with `512×512` sliding-window inference. |
| **Local CPU (`cpu_tabular_uq`)** | `cuda_available = False` or `vram_free_gb < 4.0` | Runs **Phase 1** ingestion & `train`-only stats, **Phase 3** `160 m` physics/frequency Parquet + `M1`, **Phase 6** `M4_core`/`M4_no_s5p`/opt. `M4_with_galileo`, **Phase 7** `M5a` Conformal UQ, **Phase 8** `M5b` 4-Group `TreeSHAP`, and **Phase 9** evaluation, figures, & `pytest` (`Ryzen 9 8945HS`, `14.85 GiB` RAM). *(Do not hack a 13-ch frozen ImageNet backbone on CPU for `M2`.)* |

---

## 2. Model Ablation Ladder (`M0`, `B_DAFDM`, and `M1` through `M5`)

Every stage shares identical splits (`scene1+scene2` train / `scene3` val & calibration / `scene4` held-out test), evaluates at native `512 × 512` patch and overlap-averaged `8,192 × 9,344` `scene4` mosaic resolution, and logs to `experiment_runs`:

| Stage ID | Model Architecture & Inputs | Core Role in Ablation |
|---|---|---|
| **`M0`** | **Dataset Baseline (`SEN2FIRE` U-Net)** (`mode=0` Vanilla `B1–B12`, `mode=5` `SWIR+S5P`) | Anchors `Xu et al. (2024)` Table 2 (`25.5%` / `28.1%` patch F1) while fixing `Train.py` (`mIoU = np.mean(F1)` and `UnboundLocalError`) and `Test.py` (`1`-indexed `64`-px border/overlap bugs and `--mode 10` default). |
| **`B_DAFDM`** | **Primary Active-Fire Journal Baseline (`Gao et al., 2025, IEEE JSTARS` — `configs/b_dafdm.yaml`)** (`canonical_3band`: `[B12, B11, B2]`, `canonical_3band_plus_s5p`: `[B12, B11, B2, std S5P]`, opt. `aux_indices_plus_s5p` → `1×1 Conv` (`c>3`) → 5-stage `VGG16` `features[:5]` `[H..H/16]` (`weights=null`) → **custom PyTorch `EFPM_ECA` (`k=3`)** → `BCE` + `0.50` cutoff) | Unhandicapped Sentinel-2 adaptation of `DAFDM` (reflecting `DAFDM` Table VI where `3-band` beat `+NBR`/`+NDVI`, preserving the `64@H` shallow skip rather than letting `smp.UnetDecoder` drop `features[0]`, while noting original trained `100` epochs on `161` `5×` pre-`7:1:2`-split cleaned Landsat-8 patches [`0.04%` test pixels] with `30 m ST_B10` LST vs. `SEN2FIRE`'s `1 km MOD14A1` labels without TIR/LST). |
| **`M1`** | **Pure Tabular ML (`LightGBM` & `XGBoost`, `26` feats)** (`swir_thermal` + `burn_interference` + `s5p_aerosol`, excluding `spatial_dl`) | `Corley et al. (2024)` simple baseline measuring spectral physics, `512×512` SWIR/NBR spatial gradient energy, and S5P without DL. |
| **`M2`** | **Optical-Only Lightweight DL (`MobileNetV2-UNet` + Custom `EFPM_ECA` + `Focal-Tversky`)** (`in_channels: 12` S2 bands ONLY, zero `S5P`, fixed `30`-epoch cosine schedule, `scene_2fold` OOF, scored at `0.50` & `train_oof` `τ*`; `without_eca` [`custom_efpm_no_eca`, `use_eca=False`] & `bce_only` ablations) | Isolates loss (`§2.1`), normalization, and custom `EFPM_ECA` gains with **zero S5P contamination** into Stage-1 features (`without_eca` disables only ECA channel weighting in the identical custom decoder; `with_tv` dropped due to `Zhao & Ban` SAR/bitemporal mismatch). |
| **`M3`** | **Optional Frozen EO Foundation Ablation (`Galileo-Tiny`, `5.3M`)** (`10`-band raw DN `[1,2,3,4,5,6,7,8,10,11]`, `tile_size=64, P=4 → 32×32`, `fixed_month=0`, `train`-PCA-16) | Controlled ablation (`M4_core` vs. `M4_with_galileo`) testing whether frozen SSL embeddings help fine-tuned optical U-Net + physics (accurately noting `78.0%` Table 17 is SAR and optical S2 used `P=2/4`). |
| **`M4`** | **Proposed Hybrid Fusion (`M4_core`: `37` feats = `11` Optical `M2` + `26` Physics/S5P; paired `M4_no_s5p`: `32` feats; opt. `M4_with_galileo`: `53` feats)** | **Main Technical Contribution:** Bridges `10 m/20 m` S2 morphology & `1 km` MODIS / `1,113 m` S5P via `160 m` `LightGBM`/`XGBoost` stacking (`Schuit et al., 2023` paradigm, `train` `scene_2fold` CV for `n_estimators` + `τ*`). |
| **`M5`** | **`M4` + Uncontaminated Conformal UQ (`M5a`) + Unconfounded 4-Group `TreeSHAP` (`M5b`)** | **Main Reliability & Scientific Contribution:** `scene3`-calibrated `Marginal LAC` + `Class-Mondrian` + `1 km` block support + `Low/High S5P` shift audit (`M5a`), plus exact 4-Group `TreeSHAP` (`atol=1e-4`, prevalence-weighted + `TP/FP/FN/TN`). |

### 2.1 Optical-Only `M2` Loss Formulation (`configs/m2_unet.yaml` — `focal_tversky`)
Over all `N = B · H · W` pixels in a minibatch, cast raw logits `z_i` and binary targets `y_i ∈ {0, 1}` to **`float32`** prior to reduction (avoiding `float16` AMP sum overflow), with `p_i = sigmoid(z_i)` and `eps = 1e-8` (`configs/base.yaml`):
- **Binary Focal Term (`focal_alpha = 0.75`, `focal_gamma = 2.0`):** With stable `bce_i = BCEWithLogits(z_i, y_i)`, `p_{t,i} = exp(-bce_i)`, and `alpha_{t,i} = y_i · focal_alpha + (1 - y_i) · (1 - focal_alpha)` (`0.75` for fire, `0.25` for non-fire):
  - `L_Focal(alpha=0.75, gamma=2.0) = (1 / N) · sum_{i=1..N} [ alpha_{t,i} · (1 - p_{t,i})^focal_gamma · bce_i ]`
- **Soft Tversky Index & Focal-Tversky Term (`tversky_alpha = 0.3` on FP, `tversky_beta = 0.7` on FN, `tversky_gamma = 0.75`):** Using batch-level `float32` sums `TP = sum_i (p_i · y_i)`, `FP = sum_i (p_i · (1 - y_i))`, and `FN = sum_i ((1 - p_i) · y_i)`:
  - `TI = TP / (TP + tversky_alpha · FP + tversky_beta · FN + eps)`
  - `L_FT = max(1 - TI, eps)^tversky_gamma` *(clamping `1 - TI >= eps` prevents `0.0^(-0.25) -> NaN` gradients when `TI = 1.0` in `float32`)*
- **Total Loss (`focal_weight = 0.5`, `tversky_weight = 0.5`):**
  - `L = focal_weight · L_Focal(alpha=0.75, gamma=2.0) + tversky_weight · L_FT`
*(The `ablations.bce_only` variant switches to unweighted `(1 / N) · sum_i BCEWithLogits(z_i, y_i)`.)*

---

## 3. Core Methodological & Anti-Leakage Rules

### 3.1 Leak-Free `scene_2fold` OOF & Uncontaminated `scene3`
- **Stage-1 OOF:** Generate `p_dl_unet`, `dl_logit`, and clipped `h_dl_entropy` for `train_samples.parquet` strictly via **`scene_2fold` OOF (`scene1 → scene2`, `scene2 → scene1`)** using optical-only `12`-band `M2`. Final `M2` (`1,458` `train` patches, fixed `30`-epoch cosine schedule) generates `val` (`scene3`) and `test` (`scene4`) features.
- **No `scene3` Overloading:** Never use `scene3` simultaneously for `M2`/`M4` early stopping, hyperparameter sweeps, `τ*`, and conformal `q̂`. Keep GBDT hyperparameters fixed in `configs/m1_tabular.yaml` / `m4_hybrid.yaml`, and determine `n_estimators` (`early_stopping_rounds: 50`) and binary threshold `τ*` (grid `0.05–0.95` maximizing fire `F1`) strictly via **`train` `scene_2fold` OOF** (also evaluating `M2` at both `0.50` and `train_oof` `τ*` using its existing `scene_2fold` OOF predictions)! `scene3` remains 100% pure for independent validation scoring and `M5a` Conformal Calibration.

### 3.2 Scale Alignment & Overlap-Averaged Mosaic Reconstruction
- Upsample all `cell_160m` (`32 × 32`) probability maps back to `512 × 512` via exact `nearest_16x16` block expansion (`np.repeat`) before patch and mosaic evaluation.
- Reconstruct `scene3` (`14 × 36` → `5,504 × 13,952`) and `scene4` (`21 × 24` → `8,192 × 9,344`) mosaics by averaging continuous probabilities (`sum_prob / visit_count`, handling `1×`, `2×`, and `4×` overlaps cleanly) **before** applying `τ*` or conformal prediction sets, and store stitched mosaics as **compressed `float16` `.npz`** files.

### 3.3 Support-Aware Conformal UQ (`M5a`, Vectorized NumPy — No `MAPIE`)
- Calibrate strictly on uncontaminated `scene3` (`eval_unit = 'pixel_512'`, `quantile_method = 'higher'`, `α ∈ {0.05, 0.10}`) using pure vectorized NumPy `float32` + `bool` prediction-set masks (`in_set_0`, `in_set_1`, avoiding Python `set` memory explosion) directly over `512 × 512` patches (`eval_level = 'patch'`) and the overlap-averaged, border-deduplicated `scene3` mosaic (`5,504 × 13,952`, `eval_level = 'mosaic'`).
- **Primary Calibrations:**
  1. **`marginal_lac` (`Sadinle et al., 2019`):** `q̂ = Quantile_{min(⌈(n+1)(1-α)⌉ / n, 1)}(1 - p̂(y_i | x_i))`.
  2. **`mondrian_class_conditional` (`Singh et al., 2024` Sec. 5.2):** Separate `q̂_0` (non-fire) and `q̂_1` (fire) correcting `96.4% / 3.6%` class imbalance.
- **`1 km` Block Support Accounting & Smoke-Regime Shift Audit (`Low vs. High S5P`):**
  - Because `1` `MOD14A1` `1 km` block equals `100 × 100 = 10,000` `10 m` pixels, a `250`-pixel threshold (`2.5%` of 1 block) is physically invalid. Report effective independent `1 km` block counts `effective_blocks_1km = n_dedup_pixels / 10,000` alongside raw pixel counts (`min_stratum_blocks_1km = 30`, gated strictly on deduplicated `scene3` counts).
  - **Always** audit `Low S5P` vs. `High S5P` (`s5p_aerosol < train_p50` vs. `>= train_p50`, plus `train_p75` check) empirical/fire coverage & uncertain `{0, 1}` fraction on `scene4` as a **distribution-shift stress test**. Execute 4-way `(Class × Smoke)` calibration (`smoke_regime_mondrian`) **only if** every deduplicated `scene3` stratum satisfies `>= 30` `1 km` blocks.
  - **Exchangeability Disclosure:** Never claim finite-sample coverage guarantees on `scene4`; frame `scene3 → scene4` gaps transparently as out-of-region shift + `1 km` spatial autocorrelation diagnostics (`Ploton et al., 2020`).

### 3.4 Unconfounded 4-Group `TreeSHAP` (`M5b`, `atol = 1e-4`)
- Compute exact `tree_path_dependent` log-odds `TreeSHAP` on **both** `LightGBM` and `XGBoost` (`additivity_atol = 1e-4`, accommodating measured `XGBoost` `float32` drift `~1.34e-5` at `400+` trees) over stratified `N >= 10,000` `scene4` cells (`TP / FP / FN / TN`).
- Aggregate strictly across the 4 disjoint groups (`spatial_dl` [optical-only `M2` + opt. `Galileo`], `swir_thermal`, `burn_interference`, `s5p_aerosol`) comparing `M4_core` vs. `M4_no_s5p`.
- Report **BOTH prevalence-weighted global SHAP** (post-stratifying per-stratum means with exact `scene4` stratum weights `w_s = N_s / N_total` so global totals match `~5.8%` fire / `94.2%` non-fire prevalence) **AND per-stratum (`TP, FP, FN, TN`) SHAP**, while explicitly disclosing cross-group monotone collinearity (`swir_nir_ratio_12_8` [`B12/B8`] vs. `nbr`, `b11`/`b12` vs. `nbr2`/`mirbi`) and interpreting values as descriptive model associations rather than causal claims.
