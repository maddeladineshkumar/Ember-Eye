# Experimental Design, Baselines, Metrics & Statistical Protocol (`EXPERIMENT_PLAN.md`)

---

## 1. Core Scientific Questions & Supervision Regimes

Every experiment runs under our **strict 5-fold geographic & swath-cluster-disjoint CV** (`valid_mask == True` pixels only across **100% of test-cluster patches**, zero pre-filtering) plus **100% held-out `441`-patch OOD seamlines**:

1. **Regime 0 — `0`-Manual Weak Supervision *(Primary Causal Contribution)*:**  
   Zero manual `mask1` pixels seen during training (`AMDR-HN` vs. `Voting`, `Intersection`, `Murphy`, `Liu`, `Kato`, `Soft-Mean`, `OHEM`, `AIO2/BAKD-style` self-training using identical `ResNet18-UNet`).
2. **Regime 1 — Low-Label Hybrid (`1`-Scene & `3`-Scene Annotated + Remaining Weak Train Scenes):**  
   Quantifies label-efficiency curves: how rapidly combining `1` or `3` manual `mask1` training scenes with `AMDR-HN` weak supervision closes the gap to full-manual supervision (`comparing against Fusioka 2024's single-scene fine-tuning setup without tile leakage!`).
3. **Regime 2 — Full-Manual Oracle Supervision (`All train_clusters` `mask1`):**  
   Benchmarks `ResNet18-UNet`, `U-Net-BN`, `SegFormer-B0`, `DAFDM (3-band)`, `DAFDM + ThermalAnomalyBranchPP`, `DualSight-Fire` (`SpatialFocalLoss`), and `AMDR-HN (HN-only on clean mask1)` under unbiased cluster-disjoint CV.
4. **Leakage Audit (`Fusioka 26/26-Tile Patch Split vs. Cluster-Disjoint Split`):**  
   Re-evaluates `ResNet18-UNet` and `DAFDM+IndexBranch` under Fusioka's `sentinel_extracted_folds.csv` vs. our cluster-disjoint folds to quantify exact F1/IoU/Seamline-FPR inflation caused by same-tile patch overlap.

---

## 2. Systematic Ablation Matrix

| Ablation Group | Variants Compared | Specific Causal Question Answered |
|---|---|---|
| **Component Decomposition (`0`-Manual)** | `Voting U-Net` -> `+AMDR only` -> `+HN only (on Voting)` -> `AMDR-HN (Full)` | Isolates marginal contribution of **asymmetric disagreement reliability** vs. **hard-negative suppression** vs. synergy |
| **Singleton Arbitration** | `AMDR-HN (Full EMA)` vs. `AMDR-HN (w/o EMA: w(S_cand)=0)` vs. `Force S_cand=0` | Tests whether delayed EMA arbitration recovers real isolated ignitions without raising seamline FPs |
| **Geodesic Fringe Radius (`r_max`)** | `r_max ∈ {1, 3, 4, 5}` px (`20–100 m`) | Evaluates sensitivity between perimeter recall recovery and halo blur |
| **Hard-Negative Loss & Subtypes** | Drop `H_halo` / Drop `S_viol` / Drop `H_swir`; sweep `λ_HN ∈ {1.0, 1.5, 2.0, 3.0}` | Isolates which negative trap (`halo` vs. `parallax violators` vs. `high-SWIR clutter`) dominates FP reduction |
| **Spectral Input & Dynamic Range** | `3-band (B12, B11, B8A)` vs. **`6-band (B5..B12)`** (on `26` scenes); `log1p(R)` vs. `linear R z-score` | Tests Red-Edge `[B5..B7]` FP reduction (**Supporting Contrib. #2**) and non-saturated log radiometry |
| **Calibration & Threshold Sensitivity** | Uncalibrated `τ=0.50` vs. Inner-Val `τ*` vs. Temperature-Scaled `T*` | Quantifies threshold robustness and probability calibration |

---

## 3. Justification of Primary vs. Secondary Evaluation Metrics

Standard pixel-pooled F1 is dominated (`67.87%`) by the top 4 giant fire scenes. Reporting pooled scores alone hides failures on small fires (`8` fire scenes with `< 200` fire px, and `18` non-top-4 fire scenes overall) and fire-free false-positive traps! Therefore we adopt a balanced, non-cherry-picked metric suite computed **strictly on `valid_mask == True`**:

### Primary Metrics (`Required Across All Tables`)
1. **Pooled (Micro) Fire IoU & Fire F1 (`Dice`):** Exact dataset-wide TP/FP/FN sums over valid test pixels (`apples-to-apples` comparison with published literature; note binary Dice == Fire F1).
2. **Macro Scene-Mean Fire F1 & IoU (Across the `22` Fire Scenes):** Average per-scene Fire F1 treating tiny/moderate fires (`7–400` px) equally alongside megafires (`4,681` px), preventing top-4 domination!
3. **Threshold-Free PR-AUC (`Average Precision`):** Evaluates continuous foreground ranking across extreme `~0.024%` foreground sparsity regardless of decision cutoff `τ*`.
4. **False-Positive Burden on Zero-Fire Stress Benchmarks:**
   - **OOD Seamline FPR, Total `FP Pixels`, & `FP / 100 km²`** (`441` patches in `seamline_patches.zip`, where `TP = 0` makes IoU/F1 undefined!).
   - **`4` Fire-Free Clean Scenes `FP Pixels` & `FP / 100 km²`** (`T30PYB`, `T21WXU`, `T19FDA`, `T43TGH`).

### Diagnostic & Calibration Metrics (`Secondary / Error Breakdown`)
5. **`ScaleActiveFire` Component-Size Recall & IoU (`Kovaleski et al., 2026`):** Stratified across connected fire component areas **`Small (< 5 px / < 0.2 ha)`**, **`Medium (5–20 px)`**, and **`Large (> 20 px)`** to prove small-fire preservation.
6. **Near-Fire Halo Ring False-Positive Rate (`Ring FPR`):** FPR specifically inside `2–6 px` dilated rings around ground-truth `mask1` fire perimeters (`directly testing perimeter localization vs. halo blur`).
7. **Probability Calibration & Selective Risk:** **Expected Calibration Error (`ECE`, 15 bins)**, **Brier Score**, and **Area Under Risk-Coverage Curve (`AURC`)** using `inner_val` Temperature Scaling (`T*`).
8. **Computational Footprint (`RTX 4060 6 GB`):** Parameter count (`M`), `GFLOPs` at `256×256`, peak training VRAM (`GB`), wall-clock training time (`min/fold`), and inference throughput (`ms/patch` & `ms/scene`).

---

## 4. Defensible Statistical Significance Protocol (`n = 22` Fire Scenes)

With `n = 22` fire scenes (`n_clusters = 20` fire clusters), pixel-level hypothesis tests (`e.g. N > 10^8` pixels) commit extreme spatial autocorrelation pseudoreplication (`p < 1e-100` for trivial differences!). Instead:
- **Multi-Seed Variance:** Every key model runs **`3` seeds (`42, 1337, 2026`)**, reporting **`mean ± std`**.
- **Scene-Level Paired Non-Parametric Test:** Compute **Paired Wilcoxon Signed-Rank Test** (`two-sided`, Holm-Bonferroni corrected across primary comparisons) on per-scene Fire F1 across `n = 22` fire scenes (`or n = 20` spatial fire clusters) and per-scene clean/seamline FP counts.
- **Cluster-Block Bootstrap `95%` Confidence Intervals (`B = 10,000`):** Resample with replacement over the **`24` spatial scene clusters** (NOT independent pixels or patches!) to report honest empirical CIs on pooled Fire F1, IoU, and PR-AUC, explicitly disclosing width limits imposed by `n = 22` fire scenes.
