# Pipeline, Modeling & Experiment Protocol

This specification defines the dual-hardware **`DL + ML`** active-fire pipeline, inner-fold `OOF` stacking rules, ablation comparisons (`B_RULES`, `B_DAFDM`, `M1`, `M2`, `M4`, `M5`), Non-Empty 3-Way Conformal Triage (`M5a`), and `M1 vs M4` 3-Group `TreeSHAP` (`M5b`).

---

## 1. Dual-Hardware Execution Modes

Probe CUDA availability, **`vram_free_gb`**, host RAM, and free disk via `src.utils.preflight`:

| Hardware Profile | Condition (`vram_free_gb`) | Exact Responsibilities |
|---|---|---|
| **Google Colab T4 GPU (`gpu_t4_fp16`)** | `cuda_available = True` & `vram_free_gb >= 12.0` | Trains `M2` (`ResNet18-UNet`, 3-band `(B12, B11, B8A)`) for outer-fold inner-cluster OOF features. Full maps are streamed through feature extraction; only sampled OOF feature rows are transferred. `B_DAFDM` is a separate optional baseline run. |
| **Small Local GPU (`gpu_small_crop_fp16`)** | `cuda_available = True` & `4.0 <= vram_free_gb < 12.0` | Runs `B_DAFDM` / `M2` at `bs=8` `fp16` on `256×256` patches locally. |
| **Local CPU (`cpu_tabular_uq`)** | `cuda_available = False` or `vram_free_gb < 4.0` | Runs **Phase 1** ingestion & 24-cluster splits, **Phase 3** `20 m` feature engineering + `M1` & `M4` (`LightGBM`/`XGBoost`), **Phase 4** external `Seamlines`/`CalFire` scoring, **Phase 5** `M5a` Conformal Triage, **Phase 6** `M5b` `TreeSHAP`, figures & `pytest`. |

---

## 2. Model Ablation Ladder (Exact Same 5 Cluster-Disjoint Folds)

| Stage ID | Architecture & Inputs | Role in Scientific Evaluation |
|---|---|---|
| **`B_RULES`** | Classical Sentinel-2 rules bundled in Fusioka (`Kato`, `Liu`, `Murphy`, `Voting`, `Intersection`) | Physics-only heuristic baseline showing the precision/recall asymmetry on clean 5-fold splits (with `NO_DATA == 0` masked out). |
| **`B_DAFDM`** | DAFDM-inspired adaptation of the published VGG16/EFPM_ECA design on `(B12, B11, B8A)` | Secondary journal-motivated baseline. Call it a reproduction only if the published module topology, preprocessing, loss, and training protocol are individually matched and recorded; otherwise label it an adaptation. It is not a blocker for M2/M4. |
| **`M1`** | Pure Tabular ML (`LightGBM` & `XGBoost`, `13` feats: `swir_physics` + `local_contrast_texture` at `20 m`) | Measures how well pixel SWIR physics + local contrast perform **without** DL spatial context. |
| **`M2`** | Stage-1 Spatial DL: **`ResNet18-UNet`** (`3`-band `(B12, B11, B8A)`, ImageNet init, `Focal-Tversky` vs `bce_plus_dice`, `D4` dihedral augmentations only) | Clean spatial DL prior (`p_dl`, `dl_logit`, `h_dl_entropy`) trained with inner `4`-fold OOF; optional `all_available_fusioka_bands` check if GeoTIFFs carry >3 bands. |
| **`M4`** | **Proposed `DL + ML` Hybrid (`18` feats at native `20 m` pixels):** `5` `dl_spatial` + `8` `swir_physics` (incl. `sat_swir`) + `5` `local_contrast_texture` | **Core Methodological Contribution:** Fuses U-Net spatial shape context with sharp `20 m` SWIR thresholds and saturation protection, evaluated across all metrics + `Seamlines` + `CalFire`. |
| **`M5`** | `M4` + **Non-Empty 3-Way Conformal Triage (`M5a`)** + **`M1 vs M4` 3-Group `TreeSHAP` (`M5b`)** | **Reliability & Interpretability Contribution:** Vectorized NumPy `{0} Safe / {0,1} Review / {1} Fire` triage + `TreeSHAP` (`atol = 1e-4`) + Leave-One-Group-Out `ΔPR-AUC`. |

---

## 3. Evaluation, Conformal Triage & `TreeSHAP` Rules

### 3.1 Leakage-Free OOF & Balanced Active-Fire Metrics
- Within each outer fold's `outer_train`, split clusters into `4` inner folds to produce M2 **OOF** `dl_spatial` features. For the outer-test and OOD inputs, average predictions from the four M2 inner-fold models; do not train or tune on `outer_test`, Seamlines, or CalFire. Record this ensemble rule and the OOF-versus-ensemble feature-generation distinction with each run. Tune `M1`/`M4` `n_estimators` and binary threshold `τ*` strictly inside `outer_train` (`metric_contract_version = "v1.0"` versions metric formulas, masks, 8-CC size bins, and aggregation; stage threshold search grids are tracked separately via `D-04`, `D-07`, `D-09`, `threshold_policy`, and `config_hash`).
- **Required Metric Suite:** Global Micro `Precision/Recall/F1/IoU`, **Scene-Macro `F1/IoU`**, **`PR-AUC`**, **Size-Stratified `IoU` (`tiny 1–2 px`, `small 3–10 px`, `large >10 px`)**, zero-fire tile and **Seamlines FPR**. On CalFire, report segmentation metrics against the distributed SWIR-rule masks as rule-mask agreement; report analyst-review agreement separately at chip/component units supported by the review annotations. Do not call rule-mask metrics human-ground-truth performance.

### 3.2 Non-Empty 3-Way Class-Mondrian Conformal Triage (`M5a`)
- Calibrate strictly inside `outer_train` using cluster-held-out predictions (`α ∈ {0.05, 0.10}`) and the exact finite-sample `k`th order statistic (counting from 1), with vectorized NumPy Boolean masks. Because pixels within patches/scenes are spatially dependent, treat all coverage figures as empirical diagnostics; do not claim standard finite-sample coverage guarantees, including for pooled in-region pixels. Report cluster/scene-macro summaries alongside pooled pixel and patch summaries.
- Evaluate both configured modes. **Marginal:** pool nonconformity scores `1 - p̂(y_i|x_i)` over all inner-held-out calibration pixels and use one `q` for both labels (`q_0=q_1=q`). **Class-Mondrian:** compute separate higher quantiles `q_0` and `q_1` from calibration pixels whose true class is 0 and 1, respectively. For either mode, `raw_0 = (p̂ <= q_0)` and `raw_1 = (p̂ >= 1 - q_1)`; in marginal mode substitute the shared `q`. Route empty boundary pixels `neither = (~raw_0) & (~raw_1)` to `{0, 1}` (`Review`), so **`empty_fraction == 0.0` by construction** (log `raw_empty_rate`). This is an output-set property, not a coverage guarantee.
- Report empirical pixel, patch, and cluster/scene diagnostics, plus shift/commission diagnostics on Seamlines and CalFire. Treat OOD coverage and abstention as descriptive under distribution shift.

### 3.3 Stage-Disentangled 3-Group `TreeSHAP` (`M5b`)
- Compute `tree_path_dependent` log-odds `TreeSHAP` (`additivity_atol = 1e-4`) on `N >= 10,000` stratified pixels for both `LightGBM` and `XGBoost`, comparing **`M1` (intrinsic physics)** vs. **`M4` (DL-conditioned residual physics)** using the shared groups `swir_physics` and `local_contrast_texture`, plus `dl_spatial` for M4. `M1` has no `dl_spatial` inputs; report that group as not applicable for M1, not as a zero-valued learned attribution.
- Verify group impact directly via **Leave-One-Group-Out `ΔPR-AUC`** for groups present in each model (two groups for M1, three for M4), and inspect `TP/FP/FN/TN`, `1–2 px` tiny fires, `sat_swir == 1` megafire cores, and `Seamline` FPs.

---

**Docs Navigation (11/13 · Track 3: Engineering & Data):** ← [DATABASE_AND_DATA_SPEC.md](DATABASE_AND_DATA_SPEC.md) · [Docs Hub](README.md) · **Next:** [ENVIRONMENT_AND_EXECUTION_GUIDE.md](ENVIRONMENT_AND_EXECUTION_GUIDE.md) →
