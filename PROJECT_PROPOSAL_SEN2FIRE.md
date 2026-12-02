# Research Project Proposal: Uncertainty-Aware Hybrid Deep & Machine Learning for Multi-Sensor Satellite Wildfire Detection (`SEN2FIRE`)

> **Project Profile**: 4th Semester B.Tech Solo Research Project | **Domain**: Artificial Intelligence → Environmental Intelligence → Earth Observation Wildfire Monitoring | **Dataset**: `SEN2FIRE` (`5.91 GiB` on Zenodo [`10881058`](https://zenodo.org/records/10881058), CC-BY-4.0) | **Full Novelty & Engineering Blueprints**: [novelty.md](novelty.md) · [exact_implementation.md](exact_implementation.md)

---

## 1. Proposed Working Title

**Unconfounded Optical–Tabular Hybrid Learning with Support-Aware Split Conformal Uncertainty and Grouped TreeSHAP for Multi-Sensor Satellite Wildfire Detection**

*(Short version: **ConformalFire-MLDL: Uncertainty-Aware Hybrid Deep and Tabular Learning for Sentinel-2 + Sentinel-5P Wildfire Mapping**)*

---

## 2. Grounded Problem Statement & Literature-Backed Novelty Defense

### 2.1 Why `SEN2FIRE` Is a Rigorous Solo Benchmark
Introduced by **Xu, Berg, & Haglund (2024)** ([PDF](papers/05_Wildfire_Disaster_and_Damage_Monitoring/2024_Xu_SEN2FIRE_A_Challenging_Benchmark_Dataset_for_Wildfire_Detection_Using.pdf)), `SEN2FIRE` covers four bushfires from the 2019–2020 New South Wales, Australia fire season (`> 30,000 km²` total area), packaged cleanly on Zenodo (`Sen2Fire.zip` = `6,346,737,700` bytes / `5.91 GiB`; `Baseline_code.zip` = `16,373` bytes / `16.0 KiB`). It contains **`2,466` `.npz` patches** (`image` `(12, 512, 512)` S2 L2A + `aerosol` `(512, 512)` S5P + `label` `(512, 512)` fire mask) with `128`-pixel overlap split strictly across **four geographically non-overlapping study areas**:
- **Training set** (Study Areas 1 & 2, `scene1` `864` + `scene2` `594`): **`1,458` patches** (`2.5%` fire / `97.5%` non-fire pixels)
- **Validation & Conformal Calibration set** (Study Area 3, `scene3` `14 × 36` grid → `5,504 × 13,952` px): **`504` patches** (`3.6%` fire / `96.4%` non-fire pixels)
- **Held-Out Test set** (Study Area 4, `scene4` `21 × 24` grid → `8,192 × 9,344` px mosaic): **`504` patches** (`5.8%` fire / `94.2%` non-fire pixels)

Each patch combines **12 Sentinel-2 L2A bands** (`10 m` B2/B3/B4/B8, `20 m` B5/B6/B7/B8A/B11/B12, `60 m` B1/B9 resampled to a `10 m` grid) with **1 Sentinel-5P UV Aerosol Index channel** (`1,113 m` native, resampled to `10 m`), labeled using NASA **MOD14A1 V6.1** daily fire masks (`1 km` = `100 × 100` S2 pixels per block).

Despite its clean benchmark design, baseline U-Net performance in **Xu et al. (2024) Table 2** is low (`25.5%` Vanilla B1–B12, `28.1%` SWIR+aerosol F1), and appending `S5P` helps `RGB` (`+3.0`) and `NDVI` (`+2.0`) while degrading `NBR` (`25.1% → 22.1%` F1).

### 2.2 Four Concrete Research Gaps Solved by This Proposal
1. **Gap 1 — Early-Fusion Interference Across Heterogeneous Sensor Resolutions (`Hong et al., 2020`; `Gao et al., 2025`; `Xu et al., 2024`)**:
   - `Hong et al. (2020)` warns against naive early fusion across disparate resolutions (`10 m/20 m` S2 vs. `1,113 m` S5P).
   - `Gao et al. (2025, DAFDM)` Table VI proved `3-band (7/6/2)` (`87.28%` IoU) outperformed adding raw `NBR` (`85.45%`) or `NDVI` (`84.85%`), while relying on `30 m` Landsat-8 `ST_B10` LST and `161` visually cleaned `1:1` positive blocks (`0.04%` test pixel prevalence, `5×` augmented pre-`7:1:2`-split, `100` epochs).
2. **Gap 2 — `10 m/20 m` Optical vs. `1 km` Label & `1,113 m` S5P Mismatch + `2.5%` Fire Imbalance (`Xu et al., 2024`; `Rashkovetsky et al., 2021`; `Schuit et al., 2023`)**:
   - Unweighted `BCE` + `0.50` threshold destabilizes recall/precision (`20.5%–29.5%` recall), whereas an optical-only U-Net (`Focal-Tversky` + custom `EFPM_ECA`) coupled via leak-free `2-fold` OOF (`scene1 ↔ scene2`) into a `160 m` (`16×16` cell) GBDT meta-learner bridges fine spatial fires and `1 km` block physics cleanly (`Schuit et al., 2023` paradigm, strictly avoiding `Nasios, 2026`'s train+test scaling leakage).
3. **Gap 3 — Missing Retraining-Free Uncertainty Quantification & Support-Aware Shift Auditing (`Singh et al., 2024`; `Garshasbi et al., 2025`; `Ploton et al., 2020`)**:
   - `80%` (`70/87`) of EO ML datasets omit UQ (`Singh et al., 2024`), while `BHED-U-Net` (`Garshasbi et al., 2025`) requires Bayes-by-Backprop BVI retraining and `100` stochastic passes. We use `1`-pass vectorized Split/Class-Mondrian Conformal calibration on uncontaminated `scene3` (deduplicated `5,504 × 13,952` mosaic) with `1 km` block support accounting (`>= 30` blocks) and `Low vs High S5P` `scene4` shift diagnostics.
4. **Gap 4 — Unconfounded EO-Adapted Attribution (`Taşkın et al., 2024`; `Kakogeorgiou et al., 2021`)**:
   - Because Stage-1 `M2` is strictly optical-only (`12` S2 bands, zero `S5P`), our Stage-2 `4-Group TreeSHAP` (`LightGBM` & `XGBoost`, `additivity_atol = 1e-4`, prevalence-weighted + per-stratum `TP/FP/FN/TN`) quantifies `S5P`'s exact trade-offs cleanly without Stage-1 modality leakage.

---

## 3. Proposed Hybrid ML + DL Architecture (Dual-Hardware Pipeline)

```
Input .npz Patch (image: 12×512×512 S2 L2A + aerosol: 512×512 S5P)
   │
   ├──► [Stage 1 — Colab T4 GPU (gpu_t4_fp16): Optical-Only Spatial-Spectral DL]
   │      • M2: MobileNetV2-UNet + Custom PyTorch EFPM_ECA (12 S2 bands ONLY, NO S5P)
   │            (Focal-Tversky Loss, 30-epoch cosine schedule, 2-fold scene1 <-> scene2 OOF on train)
   │      • Optional M3 Ablation: Frozen Galileo-Tiny (5.3M) over 10 raw-DN bands [1,2,3,4,5,6,7,8,10,11]
   │            (tile_size=64, P=4 -> 4×4 pooled to 32×32 160m cells, fixed_month=0, train-PCA-16)
   │      └─► Outputs: p_dl_unet, dl_logit, clipped H_DL, cell max/std, 3×3/15×15/51×51 context (+ opt. PCA-16)
   │
   ├──► [Stage 1B — Local CPU (cpu_tabular_uq): Guarded Physics & High-Pass Spatial Features]
   │      • Floor R = max(float32(image)/10000.0, 0.0) (NO [0,1] upper clip!)
   │      • swir_thermal (8): B11, B12, B12/B11, B12/B8 [0,100], 15×15/51×51 B12, b12_grad/laplacian_energy
   │      • burn_interference (13): NBR, NBR2, BAIS2 [-10,10] (B8A=image[8]), unclipped MIRBI,
   │                                15×15/51×51 NBR, nbr_grad_energy, NDVI, NDWI, Haze_blue_red, B2/B4/B8
   │      • s5p_aerosol (5): s5p_aerosol, patch mean/std/max, local_contrast (Stage 2 ONLY!)
   │
   ▼
[Stage 2 — Local CPU: Tabular ML Meta-Learner (LightGBM & XGBoost on 160m 32×32 Grid)]
   • M4_core (37 feats) vs. M4_no_s5p (32 feats) vs. Optional M4_with_galileo (53 feats)
   • Early stopping (n_estimators) & threshold τ* tuned strictly on train 2-fold OOF (scene3 untouched!)
   • Upsampled to 512×512 + overlap-averaged compressed float16 mosaics
   │
   ▼
[Stage 3 — Local CPU: Conformal Risk Audit (M5a) + 4-Group TreeSHAP (M5b)]
   • M5a: Vectorized NumPy Marginal LAC + Class-Mondrian calibrated on untouched scene3
     (deduplicated 5,504×13,952 mosaic) + 1km block support accounting + Low/High S5P scene4 shift audit
   • M5b: Exact 4-Group TreeSHAP (LightGBM & XGBoost, atol=1e-4, prevalence-weighted + TP/FP/FN/TN)
```

---

## 4. Ablation & Evaluation Matrix

| Model Variant | Purpose in Study | Expected Key Insight |
|---|---|---|
| **M0: Published `SEN2FIRE` U-Net** (`mode=0` Vanilla / `mode=5` SWIR+S5P) | Exact benchmark anchor | Reproduce `Baseline_code.zip` on `scene4` with fixed `mIoU` & overlap-averaged mosaic evaluators |
| **`B_DAFDM`: Sentinel-2 `DAFDM` (`Gao et al., 2025, IEEE JSTARS`)** | Active-fire IEEE Journal baseline | Canonical `3-band (B12, B11, B2)` & `+S5P` (+ optional `+NDVI/NBR`) with `VGG16` `features[:5]` + custom `EFPM_ECA` + `BCE` `0.50` |
| **M1: Pure Tabular ML (`LightGBM` / `XGBoost`)** (`26` feats, no DL) | Simple baseline (`Corley et al., 2024`) | Measures spectral physics + spatial gradient energy + S5P without DL |
| **M2: Optical-Only `MobileNetV2-UNet + Custom EFPM_ECA`** (`12` S2 bands) | Imbalance-aware Stage-1 DL (+ `without_eca` [`use_eca=False`] / `bce_only`) | Isolates `Focal-Tversky` + optical `EFPM_ECA` gains with zero `S5P` leakage |
| **M3: Frozen `Galileo-Tiny` (`5.3M`)** *(Optional Controlled Ablation)* | Compact EO SSL probe (`P=4`) | Tests whether `10`-band raw-DN `Galileo` features add value (`M4_core` `37` vs `M4_with_galileo` `53`) |
| **M4: Proposed Hybrid (`M4_core` `37` feats vs. `M4_no_s5p` `32` feats)** | **Unconfounded ML + DL synergy** | Tests whether multi-scale spatial optical DL + SWIR/S5P ML resolves `1 km` vs `10 m` mismatch |
| **M5: `M4` + Conformal UQ (`M5a`) & 4-Group `TreeSHAP` (`M5b`)** | **Reliability & Explainability** | Audits `scene3 → scene4` coverage & smoke shift + explains `+S5P` trade-offs cleanly |

**Primary Metrics**: Fire `Precision`, `Recall`, `F1`, `Fire IoU`, `Non-Fire IoU`, **`mIoU`**, **`PR-AUC`** — at both patch level and overlap-averaged `8,192 × 9,344` `scene4` mosaic level — plus Conformal coverage/uncertain metrics and compute efficiency (`params`, memory, latency).

---

## 5. Phase-by-Phase Execution Plan (`Phases 1–9` / `Weeks 1–9`)

| Phase / Week | Target Compute | Concrete Deliverables |
|---:|---|---|
| **1** | Local CPU | Download `Sen2Fire.zip` & `Baseline_code.zip`, verify MD5s, extract `2,466` `.npz` patches, delete `.zip` archives, populate `sen2fire_registry.db` (`train`-only stats incl. `p25/p50/p75`). |
| **2** | Colab T4 (`gpu_t4_fp16`) | Build `src/eval/` (`metrics.py`, `mosaic.py`) & `efpm_eca.py`; run `M0` (`mode=0, 5`) & unhandicapped `B_DAFDM` (`3-band`, `3-band+S5P`, opt. `+NDVI/NBR`); export compressed `float16` mosaics & metrics. |
| **3** | Local CPU | Engineer `160 m` Parquet store (`R >= 0.0`, unclipped `MIRBI`, bounded `BAIS2 ∈ [-10, 10]`, pixel-grid SWIR/NBR gradients); train `M1` (`LightGBM` & `XGBoost`) via `train` `2-fold` CV. |
| **4** | Colab T4 (`gpu_t4_fp16`) | Train optical-only `12`-band `M2` (`30`-epoch cosine schedule, `2-fold` `scene1 ↔ scene2` OOF + full `train`, plus `without_eca`/`bce_only` ablations); export compact `m2_cell160m_*.parquet` + `float16` mosaics. |
| **5** | Colab T4 *(Optional)* | Fetch `single_file_galileo.py` & `normalization.json` from GitHub `nasaharvest/galileo` + `models/tiny` weights; extract `10`-band raw DN (`P=4` on `64×64` → `32×32`), fit `train`-PCA-16, benchmark probes (`M3`). |
| **6** | Local CPU | Train `M4_core` (`37` feats), paired `M4_no_s5p` (`32` feats), and optional `M4_with_galileo` (`53`) via `train` `2-fold` CV (`n_estimators` + `τ*`); score patch & `scene4` `float16` mosaics. |
| **7** | Local CPU | Calibrate `Marginal LAC` & `Class-Mondrian` via vectorized NumPy on untouched `scene3` (deduplicated mosaic for mosaic level) with `1 km` block support accounting; run `Low/High S5P` `scene4` shift audit (+ conditional 4-way if `>= 30` `1 km` blocks/stratum). |
| **8** | Local CPU | Run exact 4-Group `TreeSHAP` (`LightGBM` & `XGBoost`, `atol = 1e-4`, `N >= 10,000` stratified `TP/FP/FN/TN`); export prevalence-weighted global + per-stratum CSVs & plots comparing `M4_core` vs `M4_no_s5p`. |
| **9** | Local CPU | Freeze `configs/`, verify `< 200 MB` active outputs & DB integrity, pass full `pytest` suite, run [docs/CLEANUP_AND_MAINTENANCE.md](docs/CLEANUP_AND_MAINTENANCE.md), and write final report. |
