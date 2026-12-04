# Experimental Plan, Baselines & Falsification Criteria — AMDR-HN v2

> **Rigorous Validation Standard:** Every comparison matches backbone architecture, optimizer, `D4` augmentations, sampler, compute budget, and inner validation protocol. Training targets (`P`, `U`, `N_HN`, rules) **never** touch validation or test evaluation.

---

## 1. Benchmark Experiments (`Exp 1 – Exp 4`)

### **Exp 1 — Main Supervision Benchmark (`ResNet18-UNet`, `3`-band, Fusioka 5-Fold Cluster-Disjoint CV, `3` Seeds)**
Evaluate **all methods strictly against clean consensus `mask1`** (with `valid_mask = ∧(dn != 0)`):
1. **Physics Heuristics (Inference-Only Rules):**
   - `Kato–Nakamura (2017)`, `Liu (2021 TAI)`, `Murphy (2016 HOTMAP)`, `CalFire-HOTMAP rule` (`Mitra 2026`), `Voting (>=2/3)`, `Intersection (3/3)`.
   *(Re-evaluated cleanly over all 26 tiles × 5 outer test folds with `valid_mask`, replacing Fusioka's leaked `21`-scene fixed test subset.)*
2. **Naive Heuristic Supervision (`U-Net + BCE/Focal`):**
   - `U-Net (Voting + BCE)` (`Fusioka 2024a` paradigm), `U-Net (Voting + Focal)`, `U-Net (Intersection + Focal)`.
3. **Literature Noise-Robust, Semi-Supervised & PU Baselines (Identical Weak Labels):**
   - `U-Net (GCE)` (`Zhang & Sabuncu, 2018` Generalized CE on `Voting`)
   - `U-Net (SCE)` (`Wang et al., 2019` Symmetric CE on `Voting`)
   - `U-Net (Co-teaching)` (`Han et al., 2018` small-loss peer selection on `Voting`)
   - `U-Net (Mean Teacher EMA)` (`Tarvainen & Valpola, 2017` initialized on `P_core`)
   - **`U-Net (nnPU)`** (`Kiryo et al., 2017` non-negative PU risk on `P_core` vs unlabeled `Ω \ P_core`)
4. **Proposed Method Variants:**
   - **`AMDR-HN v2 (Masked Focal + HN)`:** Clean 3-stratum supervision (`P_core`, `U` ignored `w=0`, `S_viol_clean ∪ H_swir` at `λ_HN, γ_HN`, `4` params).
   - **`AMDR-PU`:** Integrates `nnPU` over `P_core ∪ U` with explicit `N_HN` negative weighting.
5. **Human Oracle & Hybrid Label Efficiency (`Contribution C2`):**
   - `U-Net (mask1 Human Oracle)` trained on `100%` human labels within the same outer train folds, plus `AMDR-HN v2` fine-tuned on `{10%, 25%, 50%, 100%}` human train scenes (`vs random-init` & `Voting-init`).

### **Exp 2 — Controlled Component Ablation Ladder (`ResNet18-UNet`, 5-Fold)**
Isolate one change per row cleanly:
- `B0`: `Intersection (V=3)` + Focal
- `B0-nosat`: `P_core` **without** saturation exemption (`reproduces v1 Φ bug` to prove impact on core megafire recall!)
- `+A1`: Add asymmetric saturation-safe core `P_core = (Kato=1) ∨ (V=3 ∧ Φ_fire_sat)`
- `+A2`: Add PU ambiguous fringe masking (`U` ignored `w=0`)
- `+A3`: Add non-saturated rule contradictions `S_viol_clean` (`λ_HN=2.0, γ_HN=1.5`)
- `+A4` *(Full Clean `AMDR-HN v2`)*: Add unsupervised background clutter traps `H_swir` (`B12>=0.25 ∧ B12/B8A<2.0`)
- **`Opt-1` (`+C_sec_ratio`)**: Contrast-gated `Murphy ∩ Liu` (`B12/B8A>=2.5`) — pruned if `< +0.3% F1` or zero-fire FP rises
- **`Opt-2` (`+F_geo_rad`)**: 1-param radiance-weighted geodesic growth — pruned if boundary/small-fire IoU doesn't gain `>= +0.3%`
- **`Opt-3` (`+EMA_arb`)**: Guarded Mean-Teacher arbitration on `U` vs clean `U=0 / nnPU`
- **`Opt-4` (`+H_halo`)**: Test v1 `[2, 6] px` negative halo ring to quantify potential cool-fire recall drop

### **Exp 3 — Architecture Generality & Spectral-Band Control (`3`-band vs `6`-band)**
- **Crossed Matrix (`3`-band `(B12, B11, B8A)`):** `{U-Net(Voting), U-Net(nnPU), AMDR-HN v2, Oracle(mask1)}` tested on **`ResNet18-UNet`**, **`ResNet34-UNet`**, **`UNetFormer`**, and **`DAFDM`** (plus `SegFormer-B0` exploratory check).
- **Controlled `6`-Band Ablation (`[B5, B6, B7, B8A, B11, B12]`):** On `ResNet18-UNet` and `UNetFormer` across Fusioka 5-Fold (`AMDR-HN v2` vs `Voting` vs `Oracle`), testing whether Red-Edge channels reduce `H_swir` roof/soil false alarms.

### **Exp 4 — External Generalization (`CalFire S2-25Fires`), Seamlines & Calibration**
1. **Track A Sensitivity (`>= 1,000 km` Macro-Regional Holdout):** Evaluate Siberia (`T49WFM+T52WES+T52VFQ`) and Eurasia (`T39TWN+T39UXT+T37TEN+T35ULR`) held-out completely as macro-regional generalization blocks.
2. **Track B1 (`CalFire S2-25Fires` Native `18/3/4 -> 233` Human Chips):** Train `ResNet34-UNet` & `ResNet18-UNet` using CalFire rule labels vs `AMDR-HN v2` weak partitioning natively on CalFire `18 train / 3 val` fires; evaluate strictly on the **`233` mask-blind human test chips**.
3. **Track B2 (Stretch-Matched Cross-Dataset Transfer Fusioka → CalFire):** Train `AMDR-HN v2` & `Voting` on Fusioka L1C stretched through CalFire's `[0..0.60, 0..0.50, 0..0.45]` linear scaling; evaluate zero-shot on `CalFire 233` human chips!
4. **Track C (`441`-Patch Seamline OOD):** Evaluate best fold ensembles & single-fold models zero-shot on `seamline_patches.zip` (IoU, F1, seamline FP pixels).
5. **Track D (False-Alarm Traps & Size-Regime Stratification):**
   - `4` zero-fire Fusioka tiles (`FP pixels`, `FPR per megapixel`) + `H_swir` roof/glint patches.
   - Connected-component size bins (`1–2 px`, `3–10 px`, `>10 px`, following `Kovaleski 2026`).
6. **Track E (Calibration & Selective Risk):** Fit Temperature `T` on inner validation NLL; report `ECE`, `NLL`, and **Selective Risk–Coverage (`AURC`)** across Fusioka Test, Seamlines, and CalFire.

---

## 2. Metrics & Paired Statistical Protocol
- **Primary Metrics:** `Global Micro F1 / IoU`, **`Scene-Macro F1 / IoU`** (unweighted mean across all `22` fire tiles so Top-4 tiles never dominate), `PR-AUC`, `Precision / Recall`, `Connected-Component Fire Event F1`, and `Size-Stratified IoU`.
- **Statistical Testing (`Mandatory Before Any Superiority Claim`):**
  1. `3` random seeds per configuration on Fusioka 5-Fold (`mean ± std`).
  2. **Paired Scene-Level Wilcoxon Signed-Rank Test & `10,000`-Sample Cluster Bootstrap `95% CI`** (`n = 26` Fusioka tiles / `24` clusters; `n = 233` CalFire chips).
  3. **Exact Pixel/Patch McNemar's Test** (`Liu et al., 2026 JSTARS`) comparing `AMDR-HN v2` vs `Voting`, `SCE`, and `nnPU`.

---

## 3. Explicit Falsification / Kill-Switch Criteria
1. **Physics Sanity Kill-Switch (Phase 1 EDA):** If `Φ_fire_sat` misses `>= 5%` of high-intensity `mask1` core pixels (`DN=65535` or `B12>=1`), inspect spectra and revise `Φ_fire_sat` *before* Phase 2 training.
2. **Minimum Margin vs Standard Weak Baselines:** If `AMDR-HN v2` fails to surpass **all three** of `Voting`, `SCE`, and `nnPU` by `>= +1.5%` Scene-Macro F1 (`or p >= 0.05` paired bootstrap) on Fusioka OR CalFire across 2 backbones (`ResNet18-UNet` & `UNetFormer`), **abandon method superiority claims** and pivot cleanly to **Scenario C (Diagnostic & Audit Paper)**.
3. **Parsimony Kill-Switch:** Prune any optional extension (`Opt-1 C_sec`, `Opt-2 Geo`, `Opt-3 EMA`, `Opt-4 H_halo`) whose delta IoU/F1 is `< +0.3%` or increases zero-fire FPs.
4. **Generalization Kill-Switch:** If gains hold only on one backbone or disappear on CalFire external human masks, explicitly scope claims accordingly rather than overclaiming universality.
