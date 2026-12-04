# Novelty Defense & Defensible Contributions — AMDR-HN v2

> **Audit Rule:** This document eliminates overclaims identified in the v1 `docs/` review. Individual mechanisms (threshold ensemble voting, PU risk, focal hard-negative mining, temperature scaling, spatial blocking) already exist in literature. `AMDR-HN v2` does **not** claim to be the "first multi-detector wildfire paper" or "first weakly supervised active-fire paper." Its scientific contribution rests cleanly on **reformulating asymmetric physical active-fire detectors into a saturation-safe 3-stratum Positive–Unlabeled & Physics-Trapped Hard-Negative risk framework**, verified without leakage across **47 global + California Sentinel-2 fires**.

---

## 1. Defensible Contributions (`C0`–`C2`) Under Strict Scrutiny

### **Contribution C1 (Primary Methodological Contribution): Saturation-Safe Asymmetric Positive–Unlabeled & Physics-Trapped Hard-Negative Supervision (`AMDR-HN v2`)**
- **What prior active-fire works do (`[VERIFIED]`):**
  - **Symmetric rule voting / intersections** (`Fusioka et al., 2024a/2026`): treat `Kato` (`97.03% P / 27.05% R`), `Liu` (`52.50% P / 87.35% R`), and `Murphy` (`64.65% P / 91.46% R`) uniformly via majority (`Voting >= 2/3`) or unanimous (`3/3`) agreement, or rely on single-rule `HOTMAP` thresholds (`Mitra et al., 2026 CalFire`), either discarding recall (`Intersection`) or poisoning precision (`Voting`).
  - **EM / Confusion-Matrix Consensus (`Warfield et al., 2004 STAPLE`; `Tanno et al., 2019`) & Unconstrained EMA Self-Training (`Tarvainen 2017`; `AIO2 2024`; `BAKD 2025`):** assume independent annotators or balanced foregrounds, failing when detectors share underlying SWIR/NIR inputs and foreground prevalence is `~0.024%` (`Ulman et al., 2023`).
  - **Manual Hard-Negative Block Cleaning (`Gao et al., 2025 DAFDM`):** requires human inspection of `161` false-alarm blocks (`factories/roofs/PV`).
- **What `AMDR-HN v2` contributes cleanly (reduced from ~30 v1 heuristics to **4 tunable parameters**):**
  1. **Asymmetric Role Partitioning (`P_core` vs `U` vs `N_HN`):** Exploit high-precision `Kato` + unanimous saturation-safe consensus `V=3 ∧ Φ_fire_sat` as confirmed positives (`P_core`), decouple uncertain single-detector fringes + `1 px` transition halos into a **Positive–Unlabeled masked/PU zone (`U`)**, and turn physical contradictions + high-SWIR low-NIR clutter into targeted hard negatives (`N_HN`).
  2. **Radiometric Saturation Fix (`Φ_fire_sat`):** Explicitly exempt pre-scaling `DN = 65535` / dual-saturated `(R_B12 >= 1.0 ∧ R_B11 >= 1.0) ∧ (R_B12 > R_B8A)` cores so extreme burning pixels are never inverted into hard negatives (solving the real failure verified in both `Fusioka generate_afi_masks.py` and `Mitra 2026` Caldor fires).
  3. **Automated Unsupervised Clutter Trapping (`H_swir + S_viol_clean`):** Automatically isolates non-saturated rule contradictions and high-SWIR / low-NIR-contrast glint/roof traps (`B12 >= 0.25 ∧ B12/B8A < 2.0`, decoupled from near-fire halos) without `DAFDM`-style manual annotation.
  4. **Architecture-Agnostic Empirical Verification:** Demonstrates whether this supervision cleanly outperforms standard noise-robust & PU baselines (`Focal(Voting)`, `GCE`, `SCE`, `Co-teaching`, `Mean Teacher`, **`nnPU`**) across **CNN (`ResNet18/34-UNet`)**, **Hybrid CNN-Transformer (`UNetFormer`)**, and **Fire-Specific (`DAFDM`)** models under identical `3`-band budgets.

### **Contribution C0 (Supporting Benchmark & Rigor Contribution): Exposure & Remediation of Spatial/Seamline Leakage + Dual-Product Benchmark (`47` Fires)**
- Exposes verbatim code/CSV leakage in Fusioka `hybrid` (`sentinel_extracted_folds.csv`: `26/26` tiles shared across train/val/test in all `5` folds), `seamlines` (`KFold(shuffle=True)` over `441` seamlines), and `tl_l8_s2` (`21`-scene fixed test subset omitting `63.31%` of fire patches; dead post-scaling `==65535` check; missing `NO_DATA==0` metric mask).
- Corrects the v1 distance error (`9` MGRS tile pairs within `757–1,612 km` + `3` shared-swath acquisition dates) via dual validation: `24`-cluster 5-fold CV + `1,000 km` macro-regional sensitivity check.
- Integrates `CalFire S2-25Fires` (`Mitra et al., 2026`, `233` human-reviewed chips across 4 held-out CA fires) cleanly as **Track B external validation** without mixing L1C/L2A pixels.

### **Contribution C2 (Supporting Characterization Contribution): Label-Efficiency, Spectral Budget (`3` vs `6` Band), Size-Regime & Selective Calibration Analysis**
- Quantifies zero-human-label `AMDR-HN v2` vs `10%/25%/50%/100% mask1` fine-tuning, strictly separates `3`-band (`B12, B11, B8A`) from `6`-band (`B5, B6, B7, B8A, B11, B12`) gains, stratifies IoU by fire component size (`1–2 px`, `3–10 px`, `>10 px` per `Kovaleski 2026`), and reports honest **Temperature Scaling + AURC + ECE** (removing unverified finite-sample conformal claims).

---

## 2. Explicit Scope Pruning from v1 (`What Was Removed as Low-Novelty / Flawed`)
1. **`H_halo` (`2–6 px` near-fire penalty ring):** Removed from default loss (risks crushing true cool/subpixel fire edges); retained solely as `Opt-4` falsification ablation.
2. **Unweighted BFS Geodesic Fringe (`F_conn` `d_geo<=4`):** Removed (redundant on top of `Murphy 3×3` / `Liu 15×15` dilations and risks glow bloat); replaced with optional 1-param radiance-cost geodesic `Opt-2` kept **only** if empirical F1 improves `>= +0.3%`.
3. **Default EMA Teacher Pseudo-Flip (`S_cand`):** Demoted to `Opt-3` ablation arm vs clean PU (`w=0` / `nnPU`), addressing `Ulman et al. (2023)` confirmation bias risk under `0.024%` positivity.
4. **Conformal Prediction Coverage Guarantees:** Replaced with honest **Temperature Scaling + AURC + ECE** (`Donha et al., 2026`).
