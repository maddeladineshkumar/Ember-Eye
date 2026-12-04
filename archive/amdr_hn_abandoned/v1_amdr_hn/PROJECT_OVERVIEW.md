# Project Overview (`PROJECT_OVERVIEW.md`)

**Project Title:** *Asymmetric Multi-Detector Disagreement Reliability and Hard-Negative Suppression for Label-Efficient Sentinel-2 Active-Fire Segmentation Under Cluster-Disjoint Evaluation*  
**Short Project Name:** `AMDR-HN` (`ActiveFire-S2`)  
**Domain:** Artificial Intelligence → Earth Observation Wildfire Monitoring → Active-Fire Pixel Segmentation  
**Primary Dataset:** **Fusioka Sentinel-2 Active-Fire Dataset (`Fusioka et al., 2024, IEEE J-STARS`)** + **Fusioka Seamlines Stress Set (`Fusioka et al., 2024, IEEE GRSL`)**  
**Compute Target:** **Local Student Workstation (`NVIDIA RTX 4060 Laptop GPU, 6 GB VRAM`, `16 GB RAM`, `1 TB SSD`, Python ML/DL Stack)**  
**Project Status:** **Pre-Phase 1 Scientific Redesign Finalized** *(No dataset downloaded yet; no training started; Phase 0.5 environment/config updates required before Phase 1 ingestion)*

---

## 1. Exact Problem Statement

Operational monitoring of **ongoing, actively burning wildfires** at moderate-to-high spatial resolution (`20 m` Sentinel-2 Multispectral Instrument, MSI) is far more actionable for tactical suppression than coarse `375 m–1 km` thermal hotspots (`VIIRS` / `MODIS`), yet pixel-level Sentinel-2 active-fire segmentation suffers from three coupled scientific bottlenecks:

1. **Extreme Cost & Geographic Skew of Pixel-Accurate Human Annotations:**  
   Manually delineating glowing flames and mixed smoldering fronts at `20 m` globally is labor-intensive. Even the strongest public pixel-annotated Sentinel-2 active-fire corpus (**Fusioka et al., 2024**) spans **`26` global MGRS tiles (`22` fire, `4` fire-free; `12,584` `256 × 256` patches)** containing only **`19,274` labeled fire pixels (`~0.024%` valid pixel prevalence)**, with **`67.87%` (`13,081 / 19,274`) concentrated in just `4` scenes** (`T49WFM`, `T21LVK`, `T39TWN`, `T30SUG`). Meanwhile, our inspection of the official repository of **Fusioka et al. (`2024 GRSL`; `2026 IEEE TGRS`)** confirms their `5`-fold splits (`sentinel_extracted_folds.csv`) randomly partition patches across **all `26/26` tiles** into train, validation, and test—inflating reported `F1` (`86.8%–88.4%`) via same-scene spatial autocorrelation rather than unseen-incident generalization.
2. **Asymmetric Precision–Recall Errors in Automated Physical Fire Detectors:**  
   Unlabeled Sentinel-2 imagery can be labeled automatically at scale using physics-based spectral rules (**Kato & Nakamura, 2017**; **Liu et al., 2021**; **Murphy et al., 2016**), but these detectors exhibit extreme **precision–recall asymmetry** verified directly on the Fusioka benchmark: **`Kato–Nakamura`** achieves **`97.03%` precision** with only **`27.05%` recall** (cleanest flaming cores, omits `73%` of cooler perimeters), whereas **`Murphy`** (`91.46%` recall / `64.65%` precision) and **`Liu`** (`87.35%` recall / `52.50%` precision) capture cooler edges while committing **`35%–48%` false positives** on bright soils, industrial roofs, and Sentinel-2 L1C **sub-detector parallax seamlines**. Standard consensus baselines (`Pereira et al., 2021` **Intersection `3/3`** vs. **Majority Voting `>= 2/3`**) either discard `~73%` of active edges or bake commission noise into training targets (`Gao et al., 2025` had to manually inspect and clean `Voting` blocks).
3. **Hard-Negative Commission Confusions Without Thermal Infrared (`TIR`):**  
   Unlike Landsat-8 (`ST_B10` at `30 m`), Sentinel-2 lacks thermal infrared channels and relies exclusively on `20 m` SWIR/NIR (`B12 2.19 µm`, `B11 1.61 µm`, `B8A 0.865 µm`). Bright urban roofs, solar panels, hot bare surfaces, near-fire smoke halos (`2–8` px around flames), and L1C cloud-edge parallax seamlines trigger severe commission errors unless models are trained explicitly against these spectral and geometric distractors.

---

## 2. Explicit Scope Boundaries

To prevent task drift and preserve strict scientific comparability:

| Included Scope (**Our Problem**) | Strictly Excluded (**Out of Scope / Retired**) |
|---|---|
| **Single-date active-fire pixel segmentation** (`ongoing combustion` at `20 m` Sentinel-2 L1C TOA reflectance) | **Burned-area / burn-scar mapping** (`CaBuAr`, `HLS Burn Scars`, `FLOGA`) — measures post-fire char rather than active flames |
| **Fusioka Sentinel-2 Active-Fire (`26` scenes, `12,584` patches)** + **`441` OOD Seamline Patches** | **`SEN2FIRE` (`Xu et al., 2024`)** — retired due to `49.5%` uncorroborated `1 km` `MOD14A1` test labels (`Jang et al., 2026`), `0` top-journal adoption, and `Karlsson et al. (2025)`'s own rejection of `MOD14` |
| **`20 m` native Sentinel-2 physics `(B12, B11, B8A)`** (+ `6`-band Red-Edge `[B5, B6, B7]` ablation on full scenes) | Multi-sensor coarse `1,113 m` `S5P` + `160 m` tabular `LightGBM`/`XGBoost` stacking + `Split Conformal` + `TreeSHAP` (inappropriate without `S5P`/`MOD14A1` and invalid at `n=4–5` calibration scenes) |
| **Cluster-disjoint cross-validation (`Ploton et al., 2020`)** + **`OOF` Temperature Scaling + `AURC`** + **`441`-patch OOD seamlines** | **Fire-risk ignition forecasting** (`CanadaFireSat`) and **next-day fire-spread forecasting** (`NDWS`, `PyroStack`, `WildfireSpreadTS`) |

---

## 3. Selected Primary Research Direction & Maximum Two Supporting Contributions

- **Primary Novelty (`AMDR-HN`):**  
  **Asymmetric Multi-Detector Disagreement Reliability and Targeted Hard-Negative Suppression (`AMDR-HN`)** — exploits physical precision–recall asymmetry (`Kato / V=3` flaming core anchor + SWIR-monotonic consensus fallback → **geodesically connected cooler fire fringes** → **Planck monotonicity `B12 > B11 > B8A` parallax rejection** + **warmup-masked EMA singleton arbitration**) paired with **explicit hard-negative suppression** (`2–8 px` near-fire halos, physics-violating seamlines, and top-SWIR background clutter) via a mathematically verified confidence-weighted Asymmetric Focal + Masked Tversky objective inside a standard lightweight `ResNet18-UNet`.
- **Supporting Contribution 1 — Unbiased Cluster-Disjoint & Seamline-Isolated Audit Protocol:**  
  Exposes and eliminates the `26/26`-tile patch leakage in `Fusioka et al. (2024 GRSL; 2026 IEEE TGRS)` via **5-fold geographic & swath-cluster-disjoint CV** (`T52VFQ+T52WES` `223.1 km` and `T39TWN+T39UXT` `509.8 km` grouped cleanly), strictly held-out `441`-patch OOD seamline evaluation, component-size stratification (`<5 / 5–20 / >20` px), near-fire ring FPR, and inner-validation temperature-scaled `ECE`/`Brier`/`AURC`.
- **Supporting Contribution 2 — Label-Efficiency Curves & `3`-Band vs. `6`-Band Red-Edge Ablation:**  
  Systematically compares `0`-manual weak learning, `1–3`-scene hybrid supervision, and `Full-Manual` oracle supervision, while testing whether native `20 m` Sentinel-2 Red-Edge bands `[B5, B6, B7]` suppress soil/urban false positives beyond `(B12, B11, B8A)` across full scenes.

---

## 4. Document Map

| Document | Core Contents |
|---|---|
| [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) | Problem statement, strict scope boundaries, selected direction, and overview |
| [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) | Critical `2016–2026` synthesis across journals, preprints, physical detectors, noisy RS labels, and active fire |
| [NOVELTY_AND_CONTRIBUTIONS.md](NOVELTY_AND_CONTRIBUTIONS.md) | Multi-direction scorecard (`D1–D5`), defensible novelty defense, and closest prior-art matrix |
| [DATASET_AND_DATA_SPEC.md](DATASET_AND_DATA_SPEC.md) | Dataset comparison, Fusioka `26`-tile geometry/inventory, band schema, radiometry fixes, and `5`-fold cluster splits |
| [METHODOLOGY.md](METHODOLOGY.md) | End-to-end `AMDR-HN` mathematical specification, geodesic fringe reliability, parallax screening, hard negatives, and calibration |
| [MODEL_AND_TRAINING_DESIGN.md](MODEL_AND_TRAINING_DESIGN.md) | `ResNet18-UNet` + baseline models, balanced sampling, loss math, D4 augs, and `6 GB` RTX 4060 execution plan |
| [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) | Regimes, competitive baselines, ablations, metrics (`Global/Scene-Macro F1/IoU`, `PR-AUC`, `Seamline FPR`, `AURC`), and stats |
| [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) | Phase 0.5–4 engineering roadmap (incl. fixing `tests/test_environment.py`, `requirements.txt`, CUDA driver, and EDA gate) |
| [RISKS_AND_LIMITATIONS.md](RISKS_AND_LIMITATIONS.md) | Scientific, statistical (`n=22` scenes, top-4 skew), falsification, and hardware risks |
| [REFERENCES.md](REFERENCES.md) | Verified bibliography distinguishing journals, conferences, preprints, and repos with DOIs/URLs |
| [DOCUMENTATION_CHANGELOG.md](DOCUMENTATION_CHANGELOG.md) | Complete audit trail of legacy `SEN2FIRE` archival and workspace redesign decisions |
| [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md) | Disk lifecycle rules (`14 GB` zip removal, `< 200 MB` active outputs, protected folders) |
