# Research Novelty Blueprint (`novelty.md`)

**Project Title:** *Unconfounded Optical–Tabular Hybrid Learning with Support-Aware Split Conformal Uncertainty and Grouped TreeSHAP for Multi-Sensor Satellite Wildfire Detection*  
**Short Name:** `ConformalFire-MLDL`  
**Benchmark Dataset:** `SEN2FIRE` (`Xu et al., IEEE IGARSS 2024` — `2,466` patches across `4` Australian bushfire regions, `12` Sentinel-2 L2A bands + `Sentinel-5P` UVAI + `1 km` `MOD14A1 V6.1` labels)  
**Primary Active-Fire Journal Baseline:** `DAFDM` (`Gao et al., IEEE JSTARS 2025`, adapted cleanly onto Sentinel-2 as `B_DAFDM`)

---

## 1. Why Existing Wildfire Pipelines Fail on `SEN2FIRE` (The Four Verified Gaps)

Detecting active wildfires from multi-sensor Sentinel imagery under real operational conditions exposes four coupled bottlenecks that neither single-stage CNNs nor naive tabular baselines resolve:

1. **Extreme Spatial-Resolution Mismatch & Unexplained Early-Fusion Interference (`Hong et al., 2020`; `Gao et al., 2025`; `Xu et al., 2024`):**
   - Sentinel-2 supplies `10 m` visible/NIR bands (`B2, B3, B4, B8`) and `20 m` red-edge/SWIR bands (`B5, B6, B7, B8A, B11, B12`, resampled to a `10 m` grid), whereas Sentinel-5P UV Aerosol Index is **`1,113 m`** native and `MOD14A1 V6.1` active-fire labels are **`1 km` (`100 × 100` S2 pixels)** native.
   - `Hong et al. (2020, IEEE TGRS)` warns against naive early concatenation across heterogeneous satellite resolutions.
   - `Gao et al. (2025, IEEE JSTARS — DAFDM)` Table VI demonstrated empirically on Landsat-8 (`7/6/2`) that appending derived spectral indices (`NBR`, `NDVI`) directly into early CNN layers actually **reduced** IoU (`87.28%` → `85.45%` with `NBR`, `84.85%` with `NDVI`), whereas `3-band (7/6/2)` outperformed both index-augmented inputs (only `30 m` thermal `ST_B10` LST improved to `87.49%` IoU — a thermal band absent from Sentinel-2 / `SEN2FIRE`).
   - Similarly, `Xu et al. (2024)` Table 2 showed an unexplained **`+S5P` aerosol paradox**: appending coarse S5P aerosol to a U-Net boosted `RGB` (`14.4% → 17.4%` F1) and `NDVI` (`13.2% → 15.2%`) yet **degraded** `NBR` (`25.1% → 22.1%` F1).
2. **Severe Class Imbalance (`2.5%–5.8%`) & Boundary/Loss Instability (`Gao et al., 2025`; `Rashkovetsky et al., 2021`):**
   - Original `DAFDM` trained on `161` visually cleaned Landsat-8 positive `256×256` blocks (`0.04%` test pixel prevalence: `8,497` positive out of `99.96%` non-fire pixels), augmented `5×` *before* its `7:1:2` train/val/test split into `1:1` balanced patch counts (`805` pos / `805` neg) using `BCE` + fixed `0.50` cutoff.
   - On uncleaned `SEN2FIRE` patches with noisy `1 km` `MOD14A1` block labels and `2.5%` train fire rate (`Xu et al., 2024`), unweighted `BCE` + fixed `0.50` collapses into severe precision–recall imbalance (`20%–29%` recall in `M0`).
3. **Zero Calibrated Uncertainty Under Smoke & Geographic Shift (`Singh et al., 2024`; `Garshasbi et al., 2025`; `Ploton et al., 2020`):**
   - `Singh et al. (2024)` found that `80%` (`70/87`) of EO ML datasets quantify no uncertainty; `Shaik et al. (2025, FUELVISION)` inspects raw uncalibrated probabilities.
   - `Garshasbi et al. (2025, IEEE JSTARS — BHED-U-Net)` quantifies flood uncertainty via **Bayes-by-Backprop Bayesian Variational Inference (BVI)**, requiring variational network retraining and **`100` stochastic posterior forward passes** at inference.
   - Moreover, naively tuning early stopping, hyperparameters, threshold `τ*`, and conformal quantiles `q̂` on the same validation scene (`scene3`) leaks selection optimism into conformal calibration, and treating raw `10 m` pixels as independent calibration units ignores that `1` `MOD14A1` `1 km` pixel spans `10,000` `10 m` pixels.
4. **Black-Box Fusion & Unadapted EO Attribution (`Taşkın et al., 2024`; `Kakogeorgiou & Karantzalos, 2021`; `Temenos et al., 2023`):**
   - Qualitative `Grad-CAM` (`DAFDM`) or slow perturbation saliency (`LIME`, `Occlusion`) cannot isolate whether performance gains come from spatial optical morphology, SWIR thermal emission, burn/interference indices, or coarse S5P aerosol — and cannot disentangle `S5P` if `S5P` already leaked into Stage-1 DL features.

---

## 2. Four Interlocking, Practical Novelty Pillars

Our novelty is **not** adding bloated neural layers or making impossible distribution-free claims across regions. Instead, it solves all four gaps with **four clean, mathematically unconfounded mechanisms** engineered to run smoothly across **Google Colab T4 GPU (`gpu_t4_fp16`)** and **Local CPU (`cpu_tabular_uq`)**.

### Pillar 1 — Unconfounded Decoupled Multi-Sensor Architecture (`Optical-Only Stage-1 DL → 160 m Scale-Bridge Stage-2 GBDT`)
- **Strict Modality Decoupling (`Optical Stage 1` vs. `Multi-Sensor Stage 2`):**
  - Unlike naive early concatenation (`M0`, `B_DAFDM + S5P`), our Stage-1 segmentation network **`M2` (`MobileNetV2-UNet + Custom PyTorch EFPM_ECA + Focal-Tversky`)** is **strictly optical-only (`12` Sentinel-2 bands `B1–B12`, zero S5P aerosol)**.
  - We implement `DAFDM`'s `EFPM` (`ECA-Net` `Conv1D(GAP, k=3)` skip-enhancement) as a **custom PyTorch decoder module** (solving `segmentation-models-pytorch 0.6.0`'s `ValueError: Attention efpm_eca is not implemented`, while preserving all 5 `VGG16` stages `H..H/16` in `B_DAFDM`), paired with `Focal + Tversky` loss (`0.5 / 0.5`) to handle `2.5%` fire sparsity (`without_eca` toggles `use_eca = False` in the identical decoder topology).
  - **Why this is scientifically clean:** Because `S5P` never enters `M2`, Stage-1 spatial representations (`p_dl_unet`, `dl_logit`, clipped binary Shannon entropy `H_DL`) carry **zero S5P contamination**. Consequently, Stage-2's paired ablation **`M4` vs. `M4_no_s5p`** and our **4-Group TreeSHAP** are **100% unconfounded**.
- **Leak-Free 2-Fold Geographic Out-of-Fold (`OOF`) Stacking (`Ploton et al., 2020`; `Schuit et al., 2023`; avoiding `Nasios, 2026` leakage):**
  - Instead of feeding memorized in-sample `M2` training predictions to GBDTs or committing `Nasios (2026)` Sec. 2.1.3's train+test scaling leakage, we generate `train` Stage-1 features strictly via **2-fold geographic OOF (`scene1 → scene2` and `scene2 → scene1`)**, following `Schuit et al. (2023)`'s two-stage DL→tabular refinement paradigm.
  - Even better: **tree early stopping (`n_estimators`) and binary threshold `τ*` are tuned strictly on `train` 2-fold OOF**, keeping `scene3` (`504` patches) completely untouched prior to independent validation & Conformal Calibration (`M5a`)!
- **Multi-Scale `160 m` Resolution Bridge (`16×16` exact blocks → `32×32` cells/patch):**
  - Bridges `10 m/20 m` Sentinel-2 texture and `1 km` `MOD14A1` / `1,113 m` S5P granularity across **`37` exhaustive, disjoint core features** (or `53` in the optional controlled `M3 Galileo-Tiny` ablation) grouped into four physical domains:
    1. `spatial_dl` (`11` core / `27` w/ optional Galileo): OOF/Full `M2` probability, logit, clipped `H_DL`, cell `max`/`std`, and reflect-padded `3×3` (`30 m`), `15×15` (`150 m`), `51×51` (`510 m`) neighborhood statistics (+ optional `galileo_0..15`).
    2. `swir_thermal` (`8`): `B11`, `B12`, `B12/B11`, `B12/B8`, `15×15`/`51×51` `B12` means, plus pixel-grid gradient & Laplacian spatial energy (`b12_grad_energy`, `b12_laplacian_energy` computed on `20 m` native `B12` resampled to the `10 m` grid — motivated by VHR frequency separation in `AFENet 2025`).
    3. `burn_interference` (`13`): `ε = 1e-8`-guarded `NBR`, `NBR2`, bounded `BAIS2` (`[-10, 10]`, wired to verified `0.865 µm` `B8A = image[8]`), **unclipped active-fire `MIRBI`** (`10·B12 - 9.8·B11 + 2.0` on `R >= 0.0`, preserving `B12 > 1.0` radiances instead of truncating at `[0, 1]`), `15×15`/`51×51` `NBR` means, `nbr_grad_energy`, `NDVI`, `NDWI`, `Haze_blue_red`, and `B2/B4/B8` (omitting redundant `CSI = B8/B12`).
    4. `s5p_aerosol` (`5`, excluded solely in `M4_no_s5p`): `s5p_aerosol`, `s5p_patch_mean`, `s5p_patch_std`, `s5p_patch_max`, and `s5p_local_contrast`.
- **Controlled Optional Foundation Ablation (`M3`, `Galileo-Tiny` `5.3M`):**
  - Rather than overclaiming foundation performance (noting `Galileo` Table 17's `78.0%` is `Sen1Floods11` SAR and optical S2 benchmarks used `P = 2/4` while lagging `CROMA`), we isolate `M3` (`10`-band raw-DN input `image[[1,2,3,4,5,6,7,8,10,11]]`, `P = 4` on `64×64` tiles, `fixed_month = 0`, `train`-PCA-16) cleanly as **`M4_core` (`37` feats) vs. `M4_with_galileo` (`53` feats)**.

### Pillar 2 — Uncontaminated, `1 km`-Support-Aware Conformal Risk Audit & Smoke-Regime Shift Stress Test (`M5a`)
- **Zero-Retraining `1`-Pass UQ vs. `100`-Pass Variational Inference (`Singh et al., 2024`; `Garshasbi et al., 2025`):**
  - Produces operational four-way masks — `{1}` Confident Fire, `{0}` Confident Non-Fire, `{0, 1}` Uncertain (human review), `∅` Empty — in **one vectorized NumPy pass** directly over `512 × 512` and stitched mosaic probability grids (eliminating `MAPIE` as a heavy pixel-grid bottleneck).
- **Three Rigorous Statistical Fixes Over Naive Split Conformal:**
  1. **Zero `scene3` Selection Contamination:** Because `M2` uses a fixed cosine schedule and `M1`/`M4` tune `n_estimators` + `τ*` on `train` 2-fold OOF, `scene3` (`504` patches) is **never overloaded** for early stopping or threshold selection before conformal calibration.
  2. **Overlap-Deduplicated Mosaic Calibration + `1 km` Block Support Accounting:** For mosaic evaluation, quantiles calibrate via vectorized `bool`-mask conformal set rules on the overlap-averaged `scene3` mosaic (`5,504 × 13,952` px) so `128`-px overlapping borders are never double/quadruple-counted. Instead of a statistically meaningless `250`-pixel threshold (`2.5%` of one `1 km` MODIS block!), every stratum reports effective independent **`1 km` `MOD14A1` block counts (`n_dedup_pixels / 10,000`)** alongside pixel counts (`>= 30` deduplicated `1 km` blocks required).
  3. **Primary `Marginal LAC` + `Class-Mondrian` + Honest Smoke-Regime Shift Audit:** `Marginal LAC` and `Class-Conditional Mondrian` (`q̂_0`, `q̂_1` correcting `96.4% / 3.6%` class imbalance) serve as primary calibrated regimes; `Low vs. High S5P` (`s5p_aerosol < train_p50` vs. `>= train_p50`, plus `train_p75` sensitivity) is evaluated mandatorily on `scene4` as a **smoke-plume shift diagnostic**, with 4-way `(Class × Smoke)` calibration triggered **only** if all four deduplicated `scene3` strata meet `>= 30` independent `1 km` blocks. Geographic `scene3 → scene4` coverage drops are transparently reported as **distribution shift + spatial autocorrelation diagnostics** (`Ploton et al., 2020`), never falsely sold as finite-sample out-of-region guarantees.

### Pillar 3 — Unconfounded 4-Group `TreeSHAP` Diagnostics (`M5b`)
- **Quantifying the `+S5P` Paradox Without Leakage (`Taşkın et al., 2024`; `Xu et al., 2024`):**
  - Computes exact `tree_path_dependent` log-odds `TreeSHAP` on **both** `LightGBM` and `XGBoost` (`additivity_atol = 1e-4`, accounting for measured `float32` margin accumulation drift `~1.34e-5` at `400+` trees) over `N >= 10,000` stratified `scene4` cells (`TP / FP / FN / TN`).
  - Reports **both prevalence-weighted global SHAP** (weighting strata by `w_s = N_s / N_total` to respect `scene4`'s true `~5.8%` fire / `94.2%` non-fire prevalence) **and per-stratum (`TP, FP, FN, TN`) SHAP** across the exact 4 disjoint physical groups, comparing `M4` vs. `M4_no_s5p` to diagnose descriptively when `S5P` rescues smoke-obscured fires vs. induces coarse false alarms — while transparently disclosing cross-group monotone collinearity (`B12/B8` vs. `NBR`; `B11/B12` vs. `NBR2/MIRBI`).

### Pillar 4 — Unhandicapped Journal Benchmarking & Bug-Corrected Spatial Evaluation
- **Fair Baseline Engineering (`M0`, `B_DAFDM`, `M1`, `M2`):**
  - `B_DAFDM` evaluates **both canonical `3-band (B12, B11, B2)` and `3-band + S5P`** (plus optional `+NDVI/NBR` sensitivity matching `DAFDM` Table VI) so the journal baseline is never artificially handicapped.
  - Fixes `Baseline_code.zip`'s bugs: `Train.py` (`mIoU = mean(F1)` bug & zero-F1 `UnboundLocalError`) and `Test.py` (1-indexed border zeroing / inner overlap overwriting & `--mode 10` default), evaluating every stage identically at **patch level** and **overlap-averaged `8,192 × 9,344` `scene4` mosaic level** (`Precision`, `Recall`, `F1`, `Fire IoU`, `Non-Fire IoU`, `mIoU`, `PR-AUC`).

---

## 3. Falsifiable Scientific Hypotheses

| Hypothesis | Exact Comparison | What Confirms It | What Would Refute It (Honest Outcome) |
|---|---|---|---|
| **H1 (Imbalance & Loss)** | `B_DAFDM` (`BCE + 0.50`) vs. optical `M2` (`Focal-Tversky` at `0.50` & `train_oof` `τ*`) | `M2` gains substantial `Fire IoU`, `F1`, and `PR-AUC` over `M0` & `B_DAFDM` on `scene4` | `BCE + 0.50` matches `Focal-Tversky` under `2.5%` fire prevalence |
| **H2 (Scale Bridge)** | Pixel `M2` & Pure-Tabular `M1` vs. `M4_core` (`37` feats at `160 m`) | `M4_core` beats both `M1` and `M2` on `PR-AUC`, `mIoU`, and `scene4` mosaic `F1` | Stage-2 `160 m` aggregation blurs crisp boundaries and trails pixel `M2` |
| **H3 (Unconfounded S5P Effect)** | `M4_core` (`37` feats) vs. `M4_no_s5p` (`32` feats) + `M5b` `TreeSHAP` | Paired difference isolates true `S5P` gain/drift across `TP`/`FP` smoke regimes | Dropping `S5P` improves or matches `M4`, proving `S5P` adds coarse `1,113 m` noise |
| **H4 (Optional Foundation Prior)** | `M4_core` (`37`) vs. `M4_with_galileo` (`53`) | `Galileo-Tiny` (`P=4`) improves `PR-AUC` / `F1` over fine-tuned optical `M2` alone | Frozen `M3` adds negligible or negative gain (`PhilEO Bench` expectation) |
| **H5 (Conformal Risk & Smoke Shift)** | `Marginal LAC` vs. `Class-Mondrian` + `Low/High S5P` audit on `scene4` | `Class-Mondrian` preserves fire coverage near `1 - α` vs. `LAC`; `High-S5P` exposes shift via `{0,1}` uncertainty expansion | `Class-Mondrian` collapses under `scene3 → scene4` shift or produces near-100% `{0,1}` sets |

---

## 4. Corrected Role of Every Selected Paper

| Paper | Verified Scope & Exact Contribution Here | What We Explicitly Avoid / Correct |
|---|---|---|
| **#01 `Gao et al. (2025, IEEE JSTARS)` — `DAFDM`** | **Primary Base Journal (`B_DAFDM`):** `1×1 Conv` early fusion + `VGG16` + custom `EFPM_ECA` (`k=3`) + `BCE` `0.50`; Table VI shows `3-band (7/6/2)` beats adding `NBR`/`NDVI` | Do NOT handicap `B_DAFDM` with `NDVI+NBR+S5P` only; note original trained `100` epochs on `161` cleaned `0–255` Landsat-8 patches (`0.04%` test pixels, 5× aug pre-split, no ImageNet mention) with `30 m` LST |
| **#11 `Xu et al. (2024, IEEE IGARSS)` — `SEN2FIRE`** | **Dataset Side Paper + `M0`:** `2,466` patches, `scene1+2/scene3/scene4` split, `B9=B8A (0.865 µm)` mapping, `+S5P` paradox | Fix `Train.py` `mIoU = mean(F1)` / `UnboundLocalError` and `Test.py` `1`-indexed `64`-px border/overlap bugs |
| **#09 `Garshasbi et al. (2025, IEEE JSTARS)`** | **UQ Contrast (`BHED-U-Net`):** Uses **Bayes-by-Backprop Bayesian Variational Inference (BVI)** (`100` posterior samples) vs. our `1`-pass conformal audit | Never mislabel `BHED-U-Net` as `"Bayesian MC dropout"` |
| **#02 `Nasios (2026, Elsevier RSASE)`** | **Anti-Leakage Contrast:** `64×64` landslide ViT+GBDT prob-averaging exposing train+test normalization leakage (`Sec. 2.1.3`) & OOF+LB blending (`Sec. 3`) | Do NOT claim `M4` extends `Nasios`'s architecture; cite **`Schuit et al. (2023)`** for genuine 2-stage DL → tabular ML stacking |
| **#03 `Hong et al. (2020, IEEE TGRS)`** | **Early-Concatenation Warning:** Multimodal fusion taxonomy motivating decoupled optical Stage-1 DL before `1,113 m` S5P Stage-2 fusion | Avoid naive early fusion across `10 m` and `1,113 m` grids |
| **#04 `Gao et al. (2025, IEEE TGRS)` — `AFENet`** | **VHR Analogy Only:** Frequency-domain VHR segmentation analogy motivating `512×512` `B12`/`NBR` gradient & Laplacian energy features | Never describe `B12` (`20 m` native resampled to `10 m` grid) as `"10 m native"` |
| **#05 `Rashkovetsky et al. (2021, IEEE JSTARS)`** | **Multisensor Wildfire Anchor:** `BCE + Dice` loss & strict fire-event splits (`0.83` S2 pixel F1) | Upgrade linear prob averaging to non-linear Stage-2 GBDTs |
| **#06 `FLOGA (2024)` & #07 `Zhao & Ban (2025)`** | **Peripheral Burned-Area Context:** Canonical reflectance `MIRBI` (`#06`); bitemporal/SAR burned-area framing (`#07`) | Drop `#07` `with_tv` ablation bloat (bitemporal SAR mismatch) |
| **#08 `FUELVISION (2025)` & #10 `Temenos (2023)`** | **Peripheral Context Only:** Uncalibrated fuel probabilities (`#08` Sec. 4.5); Sentinel-2 SHAP band attribution (`#10`) | Not core architectural templates; replaced by `M5a` & 4-Group `TreeSHAP` |
| **Supporting (`Tseng 2025 Galileo`, `Singh 2024`, `Taşkın 2024`, `Ploton 2020`, `Schuit 2023`)** | Optional `M3` (`P=4` S2 ablation; note `78.0%` Table 17 is SAR), split conformal UQ, EO-adapted XAI, spatial validation, 2-stage ML+DL | Never claim finite-sample coverage guarantees under `scene3 → scene4` shift |
