# Pipeline, Modeling & Experiment Protocol

This specification defines the dual-hardware **`DL + ML`** active-fire pipeline, inner-fold `OOF` stacking rules, ablation comparisons (`B_RULES`, `B_DAFDM`, `M1`, `M2`, `M4`, `M5`), Non-Empty 3-Way Conformal Triage (`M5a`), and `M1 vs M4` 3-Group `TreeSHAP` (`M5b`).

---

## 1. Dual-Hardware Execution Modes

Probe CUDA availability, **`vram_free_gb`**, host RAM, and free disk via `src.utils.preflight`:

| Hardware Profile | Condition (`vram_free_gb`) | Exact Responsibilities |
|---|---|---|
| **Google Colab T4 GPU (`gpu_t4_fp16`)** | `cuda_available = True` & `vram_free_gb >= 12.0` | Trains `B_DAFDM` and `M2` (`ResNet18-UNet`, 3-band `(B12, B11, B8A)`) across 5 cluster-disjoint folds + inner `4`-fold OOF, exporting `< 200 MB` compressed `float16` `.npz` prediction bundles & `best_model.pth`. |
| **Small Local GPU (`gpu_small_crop_fp16`)** | `cuda_available = True` & `4.0 <= vram_free_gb < 12.0` | Runs `B_DAFDM` / `M2` at `bs=8` `fp16` on `256×256` patches locally. |
| **Local CPU (`cpu_tabular_uq`)** | `cuda_available = False` or `vram_free_gb < 4.0` | Runs **Phase 1** ingestion & 24-cluster splits, **Phase 3** `20 m` feature engineering + `M1` & `M4` (`LightGBM`/`XGBoost`), **Phase 4** external `Seamlines`/`CalFire` scoring, **Phase 5** `M5a` Conformal Triage, **Phase 6** `M5b` `TreeSHAP`, figures & `pytest`. |

---

## 2. Model Ablation Ladder (Exact Same 5 Cluster-Disjoint Folds)

| Stage ID | Architecture & Inputs | Role in Scientific Evaluation |
|---|---|---|
| **`B_RULES`** | Classical Sentinel-2 rules bundled in Fusioka (`Kato`, `Liu`, `Murphy`, `Voting`, `Intersection`) | Physics-only heuristic baseline showing the precision/recall asymmetry on clean 5-fold splits (with `NO_DATA == 0` masked out). |
| **`B_DAFDM`** | `DAFDM` (*IEEE J-STARS 2025*, [`10.1109/jstars.2025.3545114`](https://doi.org/10.1109/jstars.2025.3545114)) — `VGG16` `features[:5]` + custom `EFPM_ECA` (`k=3`) + `BCE` (`0.50` cutoff) on `(B12, B11, B8A)` | Fair active-fire IEEE journal DL baseline (custom `EFPM_ECA` used solely for reproduction, never claimed as our novelty). |
| **`M1`** | Pure Tabular ML (`LightGBM` & `XGBoost`, `13` feats: `swir_physics` + `local_contrast_texture` at `20 m`) | Measures how well pixel SWIR physics + local contrast perform **without** DL spatial context. |
| **`M2`** | Stage-1 Spatial DL: **`ResNet18-UNet`** (`3`-band `(B12, B11, B8A)`, ImageNet init, `Focal-Tversky` vs `bce_plus_dice`, `D4` dihedral augmentations only) | Clean spatial DL prior (`p_dl`, `dl_logit`, `h_dl_entropy`) trained with inner `4`-fold OOF; optional `all_available_fusioka_bands` check if GeoTIFFs carry >3 bands. |
| **`M4`** | **Proposed `DL + ML` Hybrid (`18` feats at native `20 m` pixels):** `5` `dl_spatial` + `8` `swir_physics` (incl. `sat_swir`) + `5` `local_contrast_texture` | **Core Methodological Contribution:** Fuses U-Net spatial shape context with sharp `20 m` SWIR thresholds and saturation protection, evaluated across all metrics + `Seamlines` + `CalFire`. |
| **`M5`** | `M4` + **Non-Empty 3-Way Conformal Triage (`M5a`)** + **`M1 vs M4` 3-Group `TreeSHAP` (`M5b`)** | **Reliability & Interpretability Contribution:** Vectorized NumPy `{0} Safe / {0,1} Review / {1} Fire` triage + `TreeSHAP` (`atol = 1e-4`) + Leave-One-Group-Out `ΔPR-AUC`. |

---

## 3. Evaluation, Conformal Triage & `TreeSHAP` Rules

### 3.1 Leakage-Free OOF & Balanced Active-Fire Metrics
- Within each outer fold's `outer_train`, split clusters into `4` inner folds to produce `M2` **OOF** `dl_spatial` features, tune `M1`/`M4` `n_estimators` (`early_stopping_rounds: 50`) and binary threshold `τ*` (`scene_macro_fire_f1`), keeping `outer_test`, `Seamlines`, and `CalFire` 100% untouched.
- **Required Metric Suite:** Global Micro `Precision/Recall/F1/IoU`, **Scene-Macro `F1/IoU`** (preventing top-4 megafires `67.87%` from masking `T36LWL` small fires), **`PR-AUC`**, **Size-Stratified `IoU` (`tiny 1–2 px`, `small 3–10 px`, `large >10 px`)**, zero-fire tile & **`Seamlines` FPR**, and **`CalFire` `233`-chip `F1/IoU`** (`Track B1` & `Track B2` stretch-matched).

### 3.2 Non-Empty 3-Way Class-Mondrian Conformal Triage (`M5a`)
- Calibrate strictly via **`inner_cluster_cross_conformal`** inside `outer_train` (`α ∈ {0.05, 0.10}`, `quantile_method = 'higher'`, vectorized NumPy `bool` masks, `use_mapie: false`).
- Compute `q_0` (`y=0`) and `q_1` (`y=1`); let `raw_0 = (p̂ <= q_0)` and `raw_1 = (p̂ >= 1 - q_1)`. Map empty boundary pixels `neither = (~raw_0) & (~raw_1)` to `{0, 1}` (`Review`), ensuring **`empty_fraction == 0.0`** and coverage `>=` raw LAC (logging `raw_empty_rate`).
- Report both `pixel_20m` and `patch_256` units, plus explicit shift/commission diagnostics on `Seamlines` (`441`) and `CalFire` (`233`). Never claim distribution-free coverage guarantees under out-of-region or `L1C → L2A` shifts (`Donha & Vignatti, IEEE GRSL 2026`).

### 3.3 Stage-Disentangled 3-Group `TreeSHAP` (`M5b`)
- Compute `tree_path_dependent` log-odds `TreeSHAP` (`additivity_atol = 1e-4`) on `N >= 10,000` stratified pixels for both `LightGBM` and `XGBoost`, comparing **`M1` (intrinsic physics)** vs. **`M4` (DL-conditioned residual physics)** across `dl_spatial`, `swir_physics`, and `local_contrast_texture`.
- Verify group importance directly via **Leave-One-Group-Out `ΔPR-AUC`**, and inspect `TP/FP/FN/TN`, `1–2 px` tiny fires, `sat_swir == 1` megafire cores, and `Seamline` FPs.
