# Project Overview — AMDR-HN v2

> **Related Report:** See [`MASTER_RESEARCH_REPORT.md`](MASTER_RESEARCH_REPORT.md) for the full independent critical audit and [`CHANGES_FROM_V1.md`](CHANGES_FROM_V1.md) for differences relative to the original v1 `docs/` specifications.

## 1. Method Identity & Scope Boundary
- **Project Title:** **AMDR-HN v2 — Physics-Guided Asymmetric Positive–Unlabeled & Hard-Negative Disagreement Learning for Sentinel-2 Active-Wildfire Segmentation** (refined from v1 *Asymmetric Multi-Detector Disagreement Reliability & Targeted Hard-Negative Suppression*).
- **Exact Task Definition:** Pixel-level **active-wildfire segmentation** (currently burning thermal anomalies and active fire fronts) from **Sentinel-2 `20 m` multispectral imagery**.
- **Strict Non-Overlap Boundary:** This project is **not** post-fire burned-area mapping (`SEN2FIRE`, `FLOGA`, `CaBuAr`, `Zhao & Ban 2025` SAR BA), pre-ignition fire-danger forecasting, or fire-spread progression modeling (`TS-SatFire` progression task).
- **Current Stage:** **Pre-implementation (`Phase 0` verified; `Phase 0.5` environment/CUDA remediation pending; `0 B` of raw Fusioka/CalFire GeoTIFF imagery downloaded locally).** Zero training runs or empirical scores exist yet; all method hypotheses carry explicit falsification gates.

---

## 2. Core Problem Statement
Pixel-level active-fire mapping from high-resolution (`20 m`) Sentinel-2 Multispectral Instrument (`MSI`) scenes faces five tightly coupled bottlenecks:
1. **Extreme Supervision Scarcity & Sparsity:** Human pixel annotation across `20 m` global tiles is prohibitively costly; in Fusioka S2 (`de Almeida Pereira / Fusioka et al., 2024a`), only `387 / 12,584` patches (`19,274` pixels, `~0.024%` of valid patch pixels) contain active fire, and `67.87%` of fire pixels sit in just `4` tiles (`T49WFM`, `T21LVK`, `T39TWN`, `T30SUG`).
2. **Severe Detector Asymmetry (Precision vs Recall Trade-off):** Rule-based SWIR/NIR indices diverge sharply (`[VERIFIED]` on Fusioka 21-scene test split): **Kato–Nakamura (2017)** reaches `97.03%` precision at only `27.05%` recall (`F1 = 42.31%`), whereas **Liu (2021)** (`52.50% P / 87.35% R`, `F1 = 65.58%`) and **Murphy HOTMAP (2016)** (`64.65% P / 91.46% R`, `F1 = 75.76%`) attain high recall with high commission errors. Symmetric `Voting` and `Intersection` waste this structural asymmetry.
3. **SWIR Dual-Saturation Radiometric Inversion:** Under intense flaming cores, both Sentinel-2 SWIR channels (`B11 ~ 1.61 μm`, `B12 ~ 2.19 μm`) approach saturation (`uint16 DN = 65535` or plateau reflectance `>= 1.0`), breaking naive `B12 > B11` monotonicity rules (verified in both `Fusioka tl_l8_s2` `generate_afi_masks.py` pre-/post-scaling bug and `Mitra et al., 2026 CalFire` losing `5,290` Caldor pixels).
4. **High-SWIR Background Clutter & Granule Seamline Artifacts:** Bright industrial roofs, solar PV panels (`Gao et al., 2025 DAFDM`), dry soils, cloud-top glint (`B12/B8A = 0.76–1.33`, `Mitra et al., 2026`), and `~1 s` staggered detector parallax along Sentinel-2 granule seamlines (`Fusioka et al., 2024b`) trigger recurring false positives.
5. **Spatial Data Leakage & Single-Dataset Overfitting:** Fusioka `hybrid/resources/folds/landsat-sentinel/sentinel_extracted_folds.csv` splits patches from all `26/26` Sentinel-2 tiles across train/val/test (`ov_tr_test = 26`), and `seamlines/src/generate_folds.py` mixes `441` seamline patches with `KFold(shuffle=True)`. Single-dataset internal tests also omit cross-product transfer checks.

---

## 3. Dual-Benchmark & Local Hardware Envelope
- **Primary Benchmark (`Track A` + `Track C`):** **Fusioka Sentinel-2 Active-Fire Dataset** (`26` MGRS tiles, `12,584` patches, `11,983` valid `max_val_swir_nir > 0`, `387` fire patches, `19,274` `mask1` pixels, `~14.76 GB` archive) + held-out **`441`-patch Fusioka Seamline OOD set** (`~422 MB` archive).
- **External Benchmark (`Track B` — Added in v2):** **CalFire S2-25Fires** (`Mitra et al., Data in Brief 2026`; `Zenodo 22713948`, `893.65 MiB`; `25` California wildfires `2020–2026`; `2,148` `512×512` stretched L2A `[B12, B11, B8A]` chips; incident-disjoint `18 train / 3 val / 4 test`; **`233` mask-blind human-reviewed test chips**). Strictly isolated from Fusioka L1C raw pixel distributions (`Track B1` native weak-to-human + `Track B2` stretch-matched Fusioka→CalFire zero-shot transfer), doubling independent fire scenes from `22` to `47`.
- **Target Local Compute (`[VERIFIED]`):** AMD Ryzen 9 8945HS, `14 Gi` usable Linux RAM, `NVIDIA RTX 4060 Laptop (6 GB VRAM)` *(currently blocked by `nouveau` driver; remediation is `Phase 0.5`)*, `120 GiB` free on `/dev/nvme0n1p4`.
- **Retired Legacy Line (`SEN2FIRE`):** `SEN2FIRE` (`Xu et al., 2024 IGARSS`; 4 Australian events labeled via coarse VIIRS/MODIS thermal overlays over burned polygons, only `0.21%` S2 thermal active fire), LightGBM/XGBoost tabular baselines, `Colab T4`, `ConformalFire-MLDL`, and `AFENet` remain permanently retired in `docs/archive_sen2fire_legacy/`.

---

## 4. Authoritative v2 Document Map
| File (`docs_v2/`) | Scope |
|---|---|
| [`MASTER_RESEARCH_REPORT.md`](MASTER_RESEARCH_REPORT.md) | Complete Deliverables 1–9 critical validation report & Decision B |
| [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) | Method identity, problem statement, benchmarks & scope rules |
| [`NOVELTY_AND_CONTRIBUTIONS.md`](NOVELTY_AND_CONTRIBUTIONS.md) | Prior-art matrix (11 components) & defensible `C0`–`C2` claims |
| [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) | 2021–2026 + foundational survey across 10 domains (12 fields/paper) |
| [`METHODOLOGY.md`](METHODOLOGY.md) | `AMDR-HN v2` 3-stratum PU+HN risk, saturation fix & 4-param loss |
| [`DATASET_AND_DATA_SPEC.md`](DATASET_AND_DATA_SPEC.md) | Fusioka + CalFire + Seamlines specs, MGRS distance audit & CV splits |
| [`MODEL_AND_TRAINING_DESIGN.md`](MODEL_AND_TRAINING_DESIGN.md) | `ResNet18/34-UNet`, `UNetFormer`, `DAFDM`, `SegFormer-B0`, `6 GB` config |
| [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) | Baselines (`nnPU`/`GCE`/`SCE`), ablations, stats & kill-switches |
| [`RISKS_AND_LIMITATIONS.md`](RISKS_AND_LIMITATIONS.md) | Threats, biases, small-fire skew, hardware & negative-result plans |
| [`IMPLEMENTATION_ROADMAP.md`](IMPLEMENTATION_ROADMAP.md) | Gated `Phase 0.5` → `Phase 4` execution & storage caps |
| [`REFERENCES.md`](REFERENCES.md) | Verified DOI/arXiv/Zenodo bibliography (Peer-reviewed vs Preprints) |
| [`CHANGES_FROM_V1.md`](CHANGES_FROM_V1.md) | Complete ledger of corrections, removals & upgrades over `docs/` v1 |
