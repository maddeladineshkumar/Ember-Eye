# IEEE & Elsevier Journal Landscape (`2020–2026`) and Novelty Positioning

> **Verification Policy:** All benchmark comparisons and gap claims below are restricted strictly to **peer-reviewed IEEE Transactions, IEEE Journals/Letters/Magazines, and Elsevier Journals from 2020–2026** (verified via local PDFs, Crossref/DOIs, and live search). Conference papers and preprints are excluded from core novelty positioning.

> **Evidence status:** Treat this as a dated literature-positioning snapshot, not an exhaustive systematic review. The paper folders are not present in the current checkout, and the references/gap claims were not independently rechecked during the implementation-plan audit. Revalidate cited sources and the closest-rival search before thesis submission.

---

## 1. Active-Fire Segmentation & SWIR Physics in IEEE & Elsevier Journals (`2020–2026`)

| Study | Journal & Year | DOI | Verified Scope & Limitation Relative to Our Track |
|---|---|---|---|
| **de Almeida Pereira et al.** | *ISPRS JPRS* (2021) | [`10.1016/j.isprsjprs.2021.06.002`](https://doi.org/10.1016/j.isprsjprs.2021.06.002) | Gold-standard Landsat-8 `30 m` active-fire dataset (`9,044` manual Pt 2 patches) + U-Net benchmark; no Sentinel-2 GBDT stacking, conformal UQ, or SHAP. |
| **Hu et al.** / **Liu et al.** | *Elsevier JAG* (2021) / *ISPRS JPRS* (2021) | [`10.1016/j.jag.2021.102347`](https://doi.org/10.1016/j.jag.2021.102347), [`10.1016/j.isprsjprs.2021.05.008`](https://doi.org/10.1016/j.isprsjprs.2021.05.008) | Global Sentinel-2 multi-criteria / Thermal Anomaly Index (`TAI`) physics rules (`Liu` includes dual-SWIR saturation dilation `(b12>=1)&(b11>=1)`). Pure pixel thresholds suffer bright-soil/roof false positives without CNN context. |
| **Rashkovetsky et al.** | *IEEE J-STARS* (2021) | [`10.1109/jstars.2021.3093625`](https://doi.org/10.1109/jstars.2021.3093625) | Multi-sensor (`S1/S2/S3/MODIS`) wildfire U-Net with linear probability fusion; no tabular GBDT meta-learner, conformal triage, or TreeSHAP. |
| **Fusioka et al.** | *IEEE J-STARS* (2024a) | [`10.1109/jstars.2024.3436811`](https://doi.org/10.1109/jstars.2024.3436811) | **Primary Dataset Source:** `26` global S2 scenes (`12,584` patches, `(B12, B11, B8A)` `20 m` bands, specialist `mask1` + `Kato/Liu/Murphy`). Original single-scene `80/20` splits omit `21` scenes from fine-tuning; no GBDT/UQ/SHAP. |
| **Fusioka et al.** | *IEEE GRSL* (2024b) | [`10.1109/lgrs.2024.3443775`](https://doi.org/10.1109/lgrs.2024.3443775) | **OOD Stress Benchmark Source:** `1,278` Sentinel-2 granule seamline patches (`gdal_patches_441/`) exposing detector-parallax false alarms; upstream `hybrid` & `seamlines` splits mix tiles/patches across folds. |
| **Gao et al.** (`DAFDM`) | *IEEE J-STARS* (2025) | [`10.1109/jstars.2025.3545114`](https://doi.org/10.1109/jstars.2025.3545114) | **Optional Secondary Adaptation (`B_DAFDM`):** `VGG16` + custom module + `BCE` (report as an adaptation unless published topology/protocol are matched); Table VI proves `3`-band `(7/6/2)` beats concatenating derived spectral indices (`NBR`/`NDVI`) directly into CNN inputs. |
| **Li et al.** (`PDENet`) / **Shi et al.** (`MultiFireSeg`) | *IEEE TGRS* (2025) / *IEEE J-STARS* (2026) | [`10.1109/TGRS.2025.3587755`](https://doi.org/10.1109/TGRS.2025.3587755), [`10.1109/jstars.2026.3703816`](https://doi.org/10.1109/jstars.2026.3703816) | Dual-stream and CNN–Mamba interactive-prompt wildfire networks; pure DL architectures without tabular ML fusion or distribution-free UQ. |
| **Fusioka et al.** | *IEEE TGRS* (2026) | [`10.1109/tgrs.2026.3754182`](https://doi.org/10.1109/tgrs.2026.3754182) | Integrates `DAFDM + EFPM_ECA` with a `13`-param differentiable spectral branch across L8+S2 (confirming `EFPM_ECA` is no longer novel). Pure DL without GBDTs, Conformal UQ, or TreeSHAP; inherits mixed-tile folds. |
| **He et al.** (`DualSight-Fire`) | *IEEE TGRS* (2026) | [`10.1109/tgrs.2026.3724605`](https://doi.org/10.1109/tgrs.2026.3724605) | Dual-decoder segmentation + background reconstruction (`CBMB`) + Spatial-Focal Loss on L8; pure DL without tabular physics stacking, conformal UQ, or SHAP. |
| **Gui et al.** / **Liu et al.** (`MSC`) | *IEEE TGRS* (2026) / *IEEE J-STARS* (2026) | [`10.1109/tgrs.2025.3647717`](https://doi.org/10.1109/tgrs.2025.3647717), [`10.1109/jstars.2026.3670276`](https://doi.org/10.1109/jstars.2026.3670276) | Cross-sensor SWIR physics rules (`Gui`) and hyperspectral-derived `MSC` criteria (`Liu`). Handcrafted pixel thresholds without spatial DL clutter suppression. |
| **Mitra et al.** (`CalFire S2-25Fires`) | *Elsevier Data in Brief* (2026) | [`10.1016/j.dib.2026.113357`](https://doi.org/10.1016/j.dib.2026.113357) | **External Generalization Source:** `25` CA wildfires (`18/3/4` incident-disjoint, `233` mask-blind analyst chips) on `[B12, B11, B8A]` (`893.65 MiB`). Proves SWIR dual-saturation dropped `5,290` Caldor pixels under naive `B12 > B11` rules. |
| **Traba et al.** (`THRawS`) | *Elsevier JAG* (2026) | [`10.1016/j.jag.2026.105095`](https://doi.org/10.1016/j.jag.2026.105095) | Onboard CNN segmentation on uncalibrated L0 granules (`136.6 GiB`); distinct raw-telemetry regime. |

---

## 2. Hybrid `DL + ML`, Conformal UQ & XAI in IEEE & Elsevier Journals (`2020–2026`)

| Research Pillar | Verified IEEE / Elsevier Journal Works (`2020–2026`) | Exact Gap Filled by Our `DL + ML` Track |
|---|---|---|
| **Two-Stage `DL + ML` & Multi-Modality** | **Hong et al.** (*IEEE TGRS* 2021, [`10.1109/tgrs.2020.3016820`](https://doi.org/10.1109/tgrs.2020.3016820)); **Fu et al.** (*Elsevier JAG* 2022, [`10.1016/j.jag.2022.102890`](https://doi.org/10.1016/j.jag.2022.102890)); **Pandey et al.** (*Elsevier RSE* 2023, [`10.1016/j.rse.2023.113716`](https://doi.org/10.1016/j.rse.2023.113716)); **Cheng et al.** (*IEEE TGRS* 2024, [`10.1109/tgrs.2024.3413182`](https://doi.org/10.1109/tgrs.2024.3413182), `CNN-LightGBM`); **Shaik et al.** (*Elsevier JAG* 2025, [`10.1016/j.jag.2025.104436`](https://doi.org/10.1016/j.jag.2025.104436)); **Mena et al.** (*Elsevier JAG* 2025, [`10.1016/j.jag.2025.104823`](https://doi.org/10.1016/j.jag.2025.104823)); **Bao et al.** (*Elsevier JAG* 2025, [`10.1016/j.jag.2025.104513`](https://doi.org/10.1016/j.jag.2025.104513)); **Nasios** (*Elsevier RSASE* 2026, [`10.1016/j.rsase.2026.102037`](https://doi.org/10.1016/j.rsase.2026.102037)); **Mundayatt & Sreevalsan-Nair** (*IEEE J-STARS* 2026, [`10.1109/JSTARS.2026.3743755`](https://doi.org/10.1109/JSTARS.2026.3743755)); **Dynamic GNN-XGBoost** (*IEEE J-STARS* 2026, [`10.1109/jstars.2026.3716175`](https://doi.org/10.1109/jstars.2026.3716175)) | **Zero** papers in *IEEE TGRS*, *IEEE J-STARS*, *IEEE GRSL*, *RSE*, or *ISPRS JPRS* (`2020–2026`) combine an OOF `U-Net` spatial prior with native `20 m` `LightGBM`/`XGBoost` SWIR physics for **active-fire segmentation**. (`Nasios 2026` uses patch classification with parallel prob averaging & `train+test` normalization leakage.) |
| **Conformal UQ & Spatial Validation** | **Valle et al.** (*Elsevier RSE* 2023 [`10.1016/j.rse.2023.113682`](https://doi.org/10.1016/j.rse.2023.113682); *RSE* 2025 `114949`); **Kuronen et al.** (*RSE* 2025 [`10.1016/j.rse.2025.114758`](https://doi.org/10.1016/j.rse.2025.114758)); **Garshasbi et al.** (*IEEE J-STARS* 2025 [`10.1109/jstars.2025.3610403`](https://doi.org/10.1109/jstars.2025.3610403), 100-pass Bayesian VI); **Schweden, Jung, & Zhu** (*IEEE TGRS* 2026 [`10.1109/TGRS.2026.3719780`](https://doi.org/10.1109/TGRS.2026.3719780)); **Li, Matgen, & Chini** (*IEEE TGRS* 2026 [`10.1109/TGRS.2026.3661208`](https://doi.org/10.1109/TGRS.2026.3661208)); **Donha & Vignatti** (*IEEE GRSL* 2026 [`10.1109/lgrs.2026.3734030`](https://doi.org/10.1109/lgrs.2026.3734030)); **Kong et al.** (*IEEE GRSL* 2026 [`10.1109/lgrs.2026.3743086`](https://doi.org/10.1109/lgrs.2026.3743086)); **Johnson** (*RSE* 2026 [`10.1016/j.rse.2026.115610`](https://doi.org/10.1016/j.rse.2026.115610)); **Song** (*ISPRS JPRS* 2026 [`10.1016/j.isprsjprs.2026.09.034`](https://doi.org/10.1016/j.isprsjprs.2026.09.034)) | **Zero** IEEE or Elsevier journal papers (`2020–2026`) apply **Conformal Prediction / Non-Empty 3-Way Triage** to active-fire or burned-area wildfire segmentation, or evaluate Class-Mondrian uncertainty collapse/abstention across **Sentinel-2 Seamlines (`1,278`)** and **cross-product `L1C → L2A` shift (`CalFire`)** while enforcing cluster-disjoint CV (`Song 2026`). |
| **XAI & Grouped `TreeSHAP`** | **Kakogeorgiou & Karantzalos** (*Elsevier JAG* 2021 [`10.1016/j.jag.2021.102520`](https://doi.org/10.1016/j.jag.2021.102520)); **Gevaert** (*JAG* 2022 [`10.1016/j.jag.2022.102869`](https://doi.org/10.1016/j.jag.2022.102869)); **Temenos et al.** (*IEEE GRSL* 2023 [`10.1109/lgrs.2023.3251652`](https://doi.org/10.1109/lgrs.2023.3251652)); **Pelous et al.** (*ISPRS JPRS* 2024 [`10.1016/j.isprsjprs.2024.06.021`](https://doi.org/10.1016/j.isprsjprs.2024.06.021)); **Liu** (*JAG* 2024 [`10.1016/j.jag.2024.104036`](https://doi.org/10.1016/j.jag.2024.104036)); **Xu et al.** (*ISPRS JPRS* 2025 [`10.1016/j.isprsjprs.2025.06.002`](https://doi.org/10.1016/j.isprsjprs.2025.06.002)); **Kamran et al.** (*Elsevier RSASE* 2026 [`10.1016/j.rsase.2026.102334`](https://doi.org/10.1016/j.rsase.2026.102334)) | Answers **Xu et al. (2025)**'s collinearity/interpretability gap by comparing **intrinsic physics `TreeSHAP` (`M1`)** vs. **DL-conditioned `TreeSHAP` (`M4`)** + Leave-One-Group-Out `ΔPR-AUC` across fire size (`1–2 px` vs `>10 px`), saturated cores, and Seamline FPs. |

---

## 3. Clean End-to-End Pipeline Architecture

```mermaid
flowchart LR
    I["Shared 20m Core Bands: B12, B11, B8A (Fusioka S2 5-Fold Cluster CV + Seamlines OOD + Held-Out CalFire Zero-Shot Test)"] --> M1["M1: Pure 20m Physics GBDT (13 feats)"]
    I --> M2["M2: ResNet18-UNet (3-band, OOF priors)"]
    I --> BD["B_DAFDM: Optional DAFDM-Inspired Adaptation"]
    M2 --> M4["M4: Hybrid DL + ML at Native 20m (18 feats: 5 DL + 8 SWIR/Sat + 5 Local Contrast/Edge)"]
    M1 --> M5B["M5b: M1 vs M4 3-Group TreeSHAP + Drop-Group Ablation"]
    M4 --> M5A["M5a: Non-Empty 3-Way Class-Mondrian Conformal Triage ({0} Safe / {0,1} Review / {1} Fire)"]
    M4 --> M5B
```

---

**Docs Navigation (06/13 · Track 2: Research & Novelty):** ← [novelty.md](novelty.md) · [Docs Hub](README.md) · **Next:** [READING_GUIDE.md](READING_GUIDE.md) →
