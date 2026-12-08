# Research Novelty Blueprint (`novelty.md`)

**Project Title:** *ConformalFire-MLDL: Two-Stage Spatial Deep Learning and Native `20 m` SWIR Physics Stacking with Non-Empty Conformal Triage and Disentangled TreeSHAP for Sentinel-2 Active-Fire Segmentation*  
**Primary Benchmark:** **Fusioka Sentinel-2 Active-Fire** (`Fusioka et al., IEEE J-STARS 2024`, `10.1109/jstars.2024.3436811` — `26` global MGRS scenes, `12,584` patches, `19,274` human-marked fire pixels)  
**Generalization Benchmarks:** **Fusioka Seamlines OOD** (`Fusioka et al., IEEE GRSL 2024`, `10.1109/lgrs.2024.3443775` — `1,278` sensor-edge false-alarm patches in `gdal_patches_441/`) + **CalFire `S2-25Fires`** (`Mitra et al., Elsevier Data in Brief 2026`, `10.1016/j.dib.2026.113357` — `25` California wildfires, `233` analyst-reviewed test chips)  
**Optional Secondary Adaptation (`B_DAFDM`):** `DAFDM`-inspired `VGG16` adaptation (`Gao et al., IEEE J-STARS 2025`, `10.1109/jstars.2025.3545114` / S2 adaptation per `Fusioka et al., IEEE TGRS 2026`, `10.1109/tgrs.2026.3754182`)

> **Evidence status:** This document states the project's research hypotheses and literature positioning; it is not proof of exhaustive novelty. Dataset counts are source-reported until verified against the local release manifest. Recheck the cited literature and benchmark facts before making thesis or publication claims.

---

## 1. Why We Replaced `Sen2Fire` (And Keep the Pipeline Simple)

1. **`Sen2Fire` (`Xu et al., IGARSS 2024`) was retired** because its `1 km` `MOD14A1` masks do not match `10 m` active-fire boundaries (`~49.5%` of positive test patches show no visible fire/scar within `1 km`, and `Sen2Fire` is excluded from top remote sensing journals).
2. **Staying strictly on our `DL + ML` track without architectural bloat:** Rather than building heavy multi-decoder transformers, diffusion generators, or pure-DL noisy-label losses, we keep our clean two-stage structure (**Stage-1 Spatial DL → Stage-2 Tabular GBDT + Conformal UQ + TreeSHAP**) and fix every methodological gap verified against the **last 6 years (`2020–2026`) of peer-reviewed IEEE and Elsevier journals**.

---

## 2. Four Real Gaps Verified in `2020–2026` IEEE & Elsevier Journals

1. **Spatial DL vs. Pixel Physics Trade-Off in Active-Fire Mapping (`Gao 2025`; `Fusioka 2024a/2026`; `Liu 2021`; `Gui 2026`):**
   - Pure CNN/U-Net models (`Fusioka 2024a/2026`, `DAFDM 2025`, `DualSight-Fire 2026`) capture spatial context and reject large bright rooftops/clouds, **but** convolutional downsampling smears tiny `1–2` pixel fires (`T36LWL` averages `7.1` fire px/patch) and early index concatenation actually *hurt* `DAFDM` IoU (`Gao 2025`, Table VI).
   - Pure SWIR physics rules (`Murphy 2016`, `Liu 2021`, `Gui 2026`, `Liu 2026 MSC`) preserve sharp single-pixel thresholds, **but** lack spatial shape awareness and trigger false alarms on hot industrial roofs, glint (`B12/B8A = 0.76–1.33`, `Mitra 2026`), and Sentinel-2 granule seamlines (`Fusioka 2024b`).
   - Across **2020–2026 IEEE TGRS, IEEE J-STARS, IEEE GRSL, Elsevier RSE, and ISPRS JPRS**, **no published paper** pairs an Out-of-Fold U-Net spatial prior with a native `20 m` `LightGBM`/`XGBoost` residual physics classifier for active-fire segmentation.
2. **SWIR Dual-Saturation Breakdown (`Mitra 2026`; `Liu 2021`):**
   - Peak megafire cores saturate both Sentinel-2 SWIR bands (`B11`, `B12`), breaking monotonic `B12 > B11` rules (`Mitra 2026` lost `5,290` Caldor fire pixels). Explicit saturation awareness inside tabular physics prevents intense-core dropouts.
3. **Scene-Mixed CV Leakage & Zero Active-Fire Conformal UQ (`Song 2026`; `Donha & Vignatti 2026`; `Li et al. 2026`):**
   - Fusioka's upstream `hybrid` split CSV (`sentinel_extracted_folds.csv`) mixes patches from **all `26/26` tiles** across train, validation, and test splits, while `seamlines` mixes folds via `KFold(shuffle=True)` — violating **Song (*ISPRS JPRS*, 2026)** spatial block independence.
   - Across **2020–2026 IEEE Xplore and ScienceDirect journals**, Conformal Prediction has been applied to LULC (*RSE* 2023; *IEEE TGRS* 2026), forestry (*IEEE GRSL* 2026), bathymetry (*IEEE GRSL* 2026), and SAR floods (*IEEE TGRS* 2026) — **zero peer-reviewed journal papers** apply Conformal UQ to active-fire segmentation or test how **Class-Mondrian** uncertainty flags sensor seamlines and cross-region `L1C → stretched L2A` shifts (`Donha & Vignatti, IEEE GRSL 2026`).
4. **Unexplained Multimodal / Collinear Physics Contributions (`Xu et al., ISPRS JPRS 2025`):**
   - Existing wildfire XAI papers run flat feature importance on standalone GBDTs or band-level CNNs (`Temenos 2023 IEEE GRSL`), without decomposing what **pure physics (`M1`)** relies on vs. **what residual SWIR/contrast physics (`M4`) still adds beyond spatial DL (`M2`)** across tiny fires, saturated cores, and false alarms.

---

## 3. Three Clean, Simple Novelty Pillars Inside Our `DL + ML` Track

### Pillar 1 — Unconfounded `ResNet18-UNet (OOF) → Native 20 m SWIR Physics GBDT` Stacking (`M2 → M4`)
- **Shared 3-Band Core `(B12, B11, B8A)` at Native `20 m` Resolution:** Using the common three fire bands across `Fusioka S2`, `Fusioka Seamlines`, and `CalFire S2-25Fires` avoids extra-band mismatches and `160 m` block-coarsening distortion. It does not remove radiometric or geographic distribution shift; CalFire inputs require the documented uint8-to-reflectance mapping and Fusioka-fold normalization.
- **Stage-1 DL (`M2`):** Standard `ResNet18-UNet` (`Focal-Tversky` loss, `D4` dihedral flips/rotations only so `1–2 px` fire cores are never smeared) generates leak-free **inner-cluster Out-of-Fold (`OOF`)** probabilities, logits, and entropies (`5` `dl_spatial` features).
- **Stage-2 ML (`M4`):** `LightGBM` & `XGBoost` fuse those `5` DL spatial context cues with **`8` saturation-safe SWIR physics features** (including `sat_swir`) and **`5` `15×15` local contrast & edge-texture cues** (`18` total features across `3` clean disjoint groups) at every `20 m` pixel under strict **24-cluster 5-fold tile-disjoint CV** (plus a `>= 1,000 km` macro-regional holdout check).

### Pillar 2 — Non-Empty 3-Way Class-Mondrian Conformal Fire Triage (`M5a`)
- **Zero Retraining, Zero Empty Sets (`∅ = 0%`):** Pure vectorized NumPy calibration (`inner_cluster_cross_conformal` strictly inside `outer_train` clusters so `outer_test`, `Seamlines`, and `CalFire` remain untouched) produces three clear operational zones:
  - **`{0}` Confident Non-Fire (Safe)**
  - **`{0, 1}` Uncertain — Human / Secondary Review** (also absorbs raw empty boundary points, so the emitted set is never empty; this changes set size and does not itself guarantee coverage)
  - **`{1}` Confident Active Fire**
- **Real OOD & Shift Audit:** Reports empirical coverage/abstention diagnostics by pixel, patch, and cluster/scene across: (1) small `1–2 px` vs. megafire scenes, (2) **`1,278` Fusioka Seamlines** OOD parallax artifacts, and (3) held-out CalFire zero-shot transfer under the `L1C → stretched L2A` shift. Spatial dependence prevents standard pixel-level finite-sample coverage claims; shifted-dataset results are descriptive. CalFire pixel scores against distributed masks are rule-mask agreement; the separate 233-chip analyst review is reported only at annotation-supported chip/component units.

### Pillar 3 — Stage-Disentangled `M1 vs. M4` Grouped `TreeSHAP` + Group-Ablation (`M5b`)
- Contrasts **Pure-Physics `M1` (`13` feats)** against **Hybrid `M4` (`18` feats)** using exact `TreeSHAP` (`additivity_atol = 1e-4`) across the `3` disjoint feature groups (`dl_spatial`, `swir_physics`, `local_contrast_texture`), verified by **Leave-One-Group-Out `ΔPR-AUC`**.
- Stratifies explanations across **`TP / FP / FN / TN`**, **fire size (`1–2 px`, `3–10 px`, `> 10 px`)**, **saturated cores (`sat_swir = 1`)**, and **`Seamline` false alarms** — directly quantifying how DL kills background clutter while ML rescues tiny and saturated fire pixels.

---

## 4. Falsifiable Scientific Hypotheses (`H1–H4`)

| Hypothesis | Exact Comparison | What Confirms It | What Would Refute It (Honest Outcome) |
|---|---|---|---|
| **H1 (DL + ML Synergy at `20 m`)** | `M4` (`ResNet18-UNet + 20 m GBDT`) vs. `M1` (pure physics GBDT), `M2` (pure `ResNet18-UNet`), `B_DAFDM`, and classical rules (`Kato/Liu/Murphy`) | `M4` achieves higher scene-macro `F1`, `Fire IoU`, and `PR-AUC` across 5 cluster-disjoint folds, especially on `1–2 px` fires & saturated cores | `M2` alone matches or beats `M4` across all fire-size strata and zero-fire scenes |
| **H2 (OOD Generalization)** | `M1`, `M2`, optional adapted `B_DAFDM`, `M4` on **Fusioka Seamlines (1,278)** and **held-out CalFire test incidents** (stretch-matched zero-shot) | `M4` suppresses Seamline FPs better than `M1` and improves empirical transfer metrics relative to `M2`; distinguish rule-mask agreement from analyst-review agreement | `M4` degrades on held-out CalFire relative to `M2`, or does not reduce Seamline false alarms |
| **H3 (Non-Empty Conformal Triage)** | Marginal vs. Class-Mondrian non-empty triage (`M5a`) on CV folds, Seamlines, and CalFire | Review routing yields zero empty sets by construction; empirically, classwise and cluster/scene summaries characterize trade-offs in coverage and abstention | Review collapses to nearly all pixels, or empirical in-region classwise coverage is poor; no finite-sample coverage guarantee is claimed under spatial dependence |
| **H4 (`M1 vs. M4` Attribution)** | `M1` vs. `M4` 3-Group `TreeSHAP` + Leave-One-Group-Out `ΔPR-AUC` | `M4` shifts weight onto `dl_spatial` on clutter/seamlines while keeping positive `swir_physics`/`local_contrast` importance on `1–2 px` & saturated fires | `M4` ignores `swir_physics` and `local_contrast_texture` completely (`ΔPR-AUC ≈ 0`) |

---

**Docs Navigation (05/13 · Track 2: Research & Novelty):** ← [PHASE_ROADMAP.md](PHASE_ROADMAP.md) · [Docs Hub](README.md) · **Next:** [IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md) →
