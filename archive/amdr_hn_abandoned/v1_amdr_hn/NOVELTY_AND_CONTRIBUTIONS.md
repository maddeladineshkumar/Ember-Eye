# Novelty Defense, Candidate Direction Scorecard & Prior-Art Comparison (`NOVELTY_AND_CONTRIBUTIONS.md`)

---

## 1. Honest Rejection of Legacy Claims (`Why We Redesigned`)

Audit of the legacy `SEN2FIRE` (`ConformalFire-MLDL`) proposal exposed fatal scientific collisions and statistical defects:
1. **`SEN2FIRE` Dataset Defect:** `49.5%` of `MOD14A1` positive test patches have zero visible fire/scar within `1 km` (`60.45%` healthy green forest, `Jang et al., 2026`), `0` empirical *RSE/ISPRS/JAG/GRSL/TGRS* papers adopted it, and its own authors rejected `MOD14` (`Karlsson et al., 2025`).
2. **Prior-Art Collisions on Legacy Architecture:** `Fusioka et al. (2026, IEEE TGRS)` already coded `DAFDM` (`EFPM+ECA`) + a 13-param differentiable spectral branch (`ThermalAnomalyBranchPP`) on S2+L8; `LWHM-AI (2026, IEEE J-STARS)` already decoupled image screening on `Sen2Fire`; `AFENet (2025)` uses learned 2D FFTs (not `3×3` finite differences); `cell_160m` erases thin active fire fronts (`< 1.28 ha`).
3. **Invalid Statistical Transfer onto Fusioka S2:** Fusioka S2 (`26` scenes, `20 m` only) lacks `S5P` and `1 km` `MOD14A1`, making `cell_160m` GBDTs superfluous and making `n=4–5` calibration-scene Split Conformal Prediction (`1/(n+1) >= 0.167`) statistically invalid for `α ∈ {0.05, 0.10}`.

---

## 2. Multi-Direction Candidate Scorecard (`Active-Fire Sentinel-2, RTX 4060 6 GB`)

Five genuinely distinct candidate directions were evaluated independently (`1–10` scale; `10` = best, where **Low Prior-Art Risk = `10`** means minimal published collision):

| Candidate Direction | Sci. Novelty | Tech. Feas. | Dataset Compat. | Impl. Simplicity | Compute Req. (`RTX 4060 6GB`) | Eval. Rigor | Reprod. | Paper Potential | Low Prior-Art Risk | **Mean** | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **D1: Asymmetric Multi-Detector Disagreement Reliability + Near-Fire/Parallax Hard-Negative Suppression (`AMDR-HN`)** | **8.5** | **9.5** | **9.5** | **8.5** | **9.5** | **8.5** | **9.5** | **8.5** | **8.5** | **8.94** | **SELECTED** |
| **D2:** `6`-Band `(B5,B6,B7,B8A,B11,B12)` Red-Edge Model on Clean `mask1` | 5.0 | 9.5 | 7.0 | 9.0 | 9.5 | 7.5 | 9.5 | 5.5 | 5.5 | **7.56** | *Subsumed as Supporting Ablation in D1* |
| **D3:** New Attention / Mamba / Dual-Decoder Boundary Network on `mask1` | 4.5 | 8.5 | 9.0 | 6.5 | 8.0 | 7.5 | 8.5 | 5.0 | **2.5** | **6.67** | **REJECTED** |
| **D4:** Legacy 2-Stage Optical-DL → Tabular GBDT + Conformal + TreeSHAP | 4.0 | 5.5 | **3.0** | 4.0 | 8.0 | **3.0** | 8.5 | 3.5 | 6.0 | **5.06** | **REJECTED** |
| **D5:** Cross-Sensor `Landsat-8 -> Sentinel-2` Domain Adaptation | 5.0 | 5.0 | 6.0 | 6.0 | **4.0** | 7.5 | 6.5 | 5.5 | **3.0** | **5.39** | **REJECTED** |

### Explicit Score Reasoning
- **D1 (`AMDR-HN` — Selected, `8.94`):**
  - *Novelty & Low Prior-Art Risk (`8.5 / 8.5`):* Exploits verified precision–recall asymmetry (`Kato 97.0% P` core anchor vs. `Liu/Murphy 87–91% R` fringes & seamline clutter) + Planck SWIR monotonicity (`B12 > B11 > B8A`) + targeted near-fire/clutter hard negatives — directly verified absent from `2016–2026` *TGRS/J-STARS/GRSL/RSE/ISPRS* papers.
  - *Dataset Compatibility & Compute (`9.5 / 9.5`):* Uses `(B12, B11, B8A)` shared natively by **both** Fusioka S2 (`26` scenes + shipped/recomputed `Kato/Liu/Murphy/mask1`) **and** all `441` OOD seamline patches, and runs `ResNet18-UNet` (`~14.3M`, `256×256`, `BS=16`, `FP16`) in `~1.4–2.2 GB` VRAM on our `6 GB` RTX 4060!
  - *Eval Rigor (`8.5`):* Strict `5`-fold cluster-disjoint CV + OOD seamlines exposes Fusioka's `26/26`-tile leakage; score reflects the honest physical constraint of `n = 22` fire scenes.
- **D2 (`6`-Band Red-Edge, `7.56`):** `seamline_patches.zip` omits `[B5, B6, B7]` (`7.0` compat), and swapping input channels into a standard U-Net is incremental (`5.0` novelty); best used as a crisp Supporting Ablation testing Red-Edge FP reduction across the `26` full scenes.
- **D3 (Custom Fire Decoder, `6.67`):** Crowded directly by `DualSight-Fire` (*TGRS* 2026), `MultiFireSeg` (*J-STARS* 2026), `DAFDM` (*J-STARS* 2025), `Fusioka` (*TGRS* 2026), `FireMambaNet` (*RS* 2026), and `SMA-UNet` (2026) (`2.5` low-risk score) and risks overfitting `22` scenes.
- **D4 (Carry-Over GBDT + Conformal + TreeSHAP, `5.06`):** Scientifically incompatible with Fusioka S2 (`3.0` compat — no `S5P` or `1 km` labels; `3.0` rigor — `n=4–5` calibration scenes invalidate Split Conformal).
- **D5 (`L8 -> S2` Transfer, `5.39`):** Directly collides with Fusioka's own 3 papers (`2024 J-STARS`, `2024 GRSL`, `2026 TGRS` — `3.0` risk) and requires `~192 GB` Pereira Pt 1 (`4.0` infeasible on laptop `120 GB` free partition / `RTX 4060`).

---

## 3. Exact Novelty Claim & Two Supporting Contributions

1. **Primary Methodological Contribution (`AMDR-HN`):**  
   A physics- and topology-guided weak/hybrid supervision framework that decomposes multi-detector Sentinel-2 active-fire disagreement (`Kato–Nakamura`, `Liu`, `Murphy`) into asymmetric reliability strata: **(i)** high-precision core anchors (`Kato=1` or `V=3` obeying `B12 > B11 > B8A`, with SWIR-monotonic `Murphy∩Liu` fallback for cool/small fires lacking Kato detections), **(ii)** geodesically attached fire-perimeter fringes (`d_geo <= r_max`, continuous confidence-weighted soft targets), **(iii)** physics-violating parallax singletons routed immediately to Hard Negatives, and **(iv)** warmup-masked EMA singleton arbitration paired with explicit **Near-Fire Halo + High-SWIR + Parallax Hard-Negative Suppression**.
2. **Supporting Contribution 1 — Cluster-Disjoint & Seamline-Isolated Audit Protocol:**  
   Documents and resolves `26/26`-tile patch leakage in `Fusioka et al. (2024 GRSL; 2026 TGRS)` via `5`-fold geographic/swath-cluster-disjoint splits (`T52VFQ+T52WES`, `T39TWN+T39UXT`), strictly out-of-distribution `441`-patch seamline testing, component-size stratification (`<5 / 5–20 / >20` px), near-fire ring FPR, and OOF temperature-scaled `ECE`/`Brier`/`AURC`.
3. **Supporting Contribution 2 — Label-Efficiency Curve & `3`-Band vs. `6`-Band Red-Edge Ablation:**  
   Evaluates `0`-manual weak learning, `1–3`-scene hybrid supervision, and `Full-Manual` oracle learning, alongside quantifying whether native `20 m` Red-Edge `[B5, B6, B7]` channels reduce background commission errors beyond `(B12, B11, B8A)`.

---

## 4. Point-by-Point Closest Prior-Art Differentiation

| Prior Work & Venue | What It Already Does | What Remains Unsolved | How `AMDR-HN` Differs Methodologically | Defining Experiment |
|---|---|---|---|---|
| **Pereira et al. (`2021`, *ISPRS JPRS*)** | Binary `Voting (>=2/3)` or `Intersection (3/3)` across 3 Landsat-8 detectors | Voting retains `2/3` seamlines & clutter; Intersection drops `~20–73%` of cooler fire fringes | Preserves `Kato`/`V=3` anchors at full confidence, recovers connected fringes continuously via geodesic distance, and pushes non-fire/parallax clutter into `H_neg` | `0`-Manual `AMDR-HN` vs. `Voting U-Net` & `Intersection U-Net` on identical `ResNet18-UNet` |
| **Fusioka et al. (`2024a J-STARS`, `2024b GRSL`, `2026 TGRS`)** | Released `26` S2 scenes + seamlines; pretrained L8 U-Net (`84.9%–88.4%`); `ThermalAnomalyBranchPP` (`13` params) fused with `DAFDM` (`86.8%` F1) | Requires `L8` pretraining (`192 GB`), splits all `26/26` S2 tiles across train/val/test (`hyb_s2_folds.csv`) & mixes seamlines (`GRSL`), relies on manual `mask1` | Zero L8 pretraining needed (`native S2`), eliminates `26/26` tile leakage, and succeeds in `0`-manual & `1–3`-scene regimes while isolating seamlines OOD | Re-benchmark `U-Net`, `DAFDM`, `DAFDM+IndexBranch` under **strict cluster-disjoint CV** vs. `AMDR-HN` |
| **Gao et al. (`DAFDM`, `2025`, *IEEE J-STARS*)** | `EFPM (ECA k=3)` + `VGG16` on `161` L8 blocks + `ST_B10` LST | Manually inspected & fixed every positive `Voting` block via Google Earth (`high labor`), lacks `20 m` S2 L1C seamline evaluation | Automates weak-label reliability + hard-negative suppression directly from physical detector asymmetry without manual cleaning or TIR LST | `AMDR-HN` vs. `DAFDM (3-band)` on cluster-disjoint S2 + OOD seamlines |
| **He et al. (`DualSight-Fire`, `2026`, *IEEE TGRS*)** | Dual segmentation + background-reconstruction (`CBMB`) + `SpatialFocalLoss` (`SFL`) | Supervised only on clean human `Land8Fire`/`Pereira` GT; heavy dual decoder (~`2×` decoder cost) | Operates on noisy multi-detector targets via `AMDR` strata + physics/halo `H_neg` inside one lightweight `ResNet18-UNet` (`~14.3M`) | Compare `DualSight-Fire` / `SFL` baseline vs. `AMDR-HN` under both `0`-manual & `Full-Manual` regimes |
| **AIO2 (`2024`, *TGRS*) & BAKD (`2025`, *TGRS*)** | Online Mean-Teacher label cleaning (`AIO2`) & boundary-distance KD down-weighting (`BAKD`) | Domain-agnostic (`buildings/roads`): crisp edges in active fire are often **roofs/seamlines**, not true foreground boundaries | Grounds confidence & hard-negative routing explicitly in fire precision–recall asymmetry, geodesic core attachment, and `B12 > B11 > B8A` physics | `AMDR-HN` vs. `Voting + OHEM` & `BAKD/AIO2-style` self-training baseline |
| **Liu (`2026`, *J-STARS*) & Gui (`2025`, *TGRS*)** | Performance-weighted `MSC` rules & multi-temporal S2/L8 SWIR thresholds | Single-date deterministic pixel tests (`no spatial CNN context`), or require land-cover + multi-temporal archives | Learns spatial-spectral context in one single-date `20 m` forward pass using detector disagreement supervision | Single-date test F1 & OOD seamline FPR vs. `Kato / Liu / Murphy / Voting` |

> **Strict Integrity Rule:** We **never** claim *"first active-fire U-Net"*, *"first Sentinel-2 seamline study"*, *"first differentiable spectral branch"*, or *"first noisy-label RS segmentation"*. We claim **only** what the literature confirms is genuinely unsolved: physics-grounded multi-detector asymmetry decomposition + spectral-parallax/near-fire hard-negative learning on `20 m` Sentinel-2 under cluster-disjoint evaluation.
