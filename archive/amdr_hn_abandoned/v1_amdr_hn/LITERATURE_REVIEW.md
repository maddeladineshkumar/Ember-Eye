# Literature Review (`2016–2026`) (`LITERATURE_REVIEW.md`)

> **Verification Policy:** All works cited below were independently verified via primary workspace PDFs (`papers/`, `EXTRA_RESEARCH/`), live GitHub source repositories, arXiv metadata (`literature-search-arxiv`), and OpenAlex/Crossref APIs (`literature-search-openalex`). Publications are explicitly distinguished as **Peer-Reviewed Journal**, **Peer-Reviewed Conference / Procedia**, **Preprint**, or **Code/Data Release**.

---

## 1. Physics-Based Thresholding & Multi-Mask Consensus for Active Fire

Classical multispectral active-fire detection exploits Planck's and Wien's radiation laws: combustion at `500–1200 K` disproportionately elevates **SWIR2 (`~2.19 µm`)** over **SWIR1 (`~1.61 µm`)** and **NIR (`~0.865 µm`)**, yielding sharp positive SWIR-to-NIR contrasts even in daylight without Thermal Infrared (`TIR`).

1. **Landsat-8 (`30 m`) Foundations:**
   - **Schroeder et al. (2016, *Remote Sensing of Environment*, Peer-Reviewed Journal, `10.1016/j.rse.2015.08.032`):** Introduced multi-criteria SWIR/NIR/visible/saturation rules for Landsat-8 OLI active-fire detection.
   - **Murphy et al. (2016, *Remote Sensing of Environment*, Peer-Reviewed Journal, `10.1016/j.rse.2016.02.027`):** Proposed **HOTMAP**, combining non-contextual SWIR ratios (`B12/B11 >= 1.4`, `B12/B8A >= 1.4`, `B12 >= 0.15` on S2 equivalents) with `3×3` neighborhood dilation over saturated/hot pixels. Captures faint/cooler fire fringes (`91.46%` recall on Fusioka S2) at the expense of substantial commission clutter (`64.65%` precision).
   - **Kumar & Roy (2018, *Int. J. Digital Earth*, Peer-Reviewed Journal, `10.1080/17538947.2017.1391341`):** Formulated the GOLI Landsat-8 SWIR reflectance algorithm (`B7/B4`, `B6/B4`, and visible water rejection).
2. **Sentinel-2 (`20 m`) Physical Detectors & Multi-Criteria Updates:**
   - **Kato & Nakamura (2017, *IEEE IGARSS*, Peer-Reviewed Conference, `10.1109/igarss.2017.8127081`):** Converts Sentinel-2 `B12` reflectance to TOA radiance (`L12 > 0.3`) paired with `B12/B8A > 5`, `B8A < 0.6`, and `(B12-B8A)/(B11-B8A) ∈ (1.65, 33)`. On Fusioka's 21 test scenes (`results_5folds.ipynb`), this achieves **`97.03%` precision** but only **`27.05%` recall (`42.31%` F1)**—missing cooler fire edges while acting as a near-clean flaming core anchor.
   - **Liu, Zhi, Xu, Xu, & Wu (2021, *ISPRS JPRS*, Peer-Reviewed Journal, `10.1016/j.isprsjprs.2021.05.008`):** Proposed the `15×15` local contextual Thermal Anomaly Index **`TAI = (B12 - B11) / B8A`**. Achieves **`87.35%` recall** on Fusioka S2 but suffers **`47.5%` false positives (`52.50%` precision)**, especially along cloud/granule seamlines (`noted explicitly in Fusioka general.py`).
   - **Hu et al. (2021, *Elsevier JAG*, Peer-Reviewed Journal, `10.1016/j.jag.2021.102347`):** Developed biome-adaptive Sentinel-2 SWIR2/SWIR1/Red thresholding (`10.1016/j.jag.2021.102347`).
   - **Gui, Li, Tao, et al. (2025/2026, *IEEE TGRS*, Peer-Reviewed Journal, `10.1109/tgrs.2025.3647717`):** Combined Sentinel-2 and Landsat-8/9 SWIR tests with land-cover priors and multi-temporal industrial filtering (`< 1–3%` visual commission across test sites; showed `1 km` MODIS and `375 m` VIIRS miss `> 90%` of small S2 active fires). Relies on auxiliary multi-temporal stack / land-cover masks rather than single-date weak segmentation training.
   - **Liu, Sun, Fan, et al. (2026, *IEEE J-STARS*, Peer-Reviewed Journal, `10.1109/jstars.2026.3670276`):** Introduced a hyperspectral AVIRIS-calibrated Multiple Spectral Criteria (`MSC`) weighted fusion algorithm (`0.92` F1 vs. `TAI`/`GOLI`). Demonstrates value of weighting multiple physical tests, but remains a deterministic pixel-wise test rather than a spatial CNN trained to reject seamlines and near-fire halos.
3. **Symmetric Multi-Mask Weak Fusion (`Pereira et al., 2021`):**
   - **de Almeida Pereira, Fusioka, Nassu, & Minetto (2021, *ISPRS JPRS*, Peer-Reviewed Journal, `10.1016/j.isprsjprs.2021.06.002`):** Released `146,214` automatically labeled Landsat-8 patches (`Schroeder`, `Murphy`, `Kumar–Roy`) plus `9,044` manually annotated gold patches (`13` scenes). Evaluated training U-Nets against single detectors, symmetric **Majority Voting (`>= 2/3`)** (`87.2% P / 92.4% R / 89.7% F1`), and rigid **Intersection (`3/3`)** (`90.8% P / 72.8% R`). **Unresolved gap:** Symmetric voting preserves `2/3` commission clutter (`requiring manual visual cleaning by Gao et al., 2025`) while hard intersection amputates cooler fire perimeters.

---

## 2. Deep Learning Active-Fire Segmentation & The Fusioka Series (`2021–2026`)

1. **Multi-Sensor Transfer & Sentinel-2 Active-Fire Line (`Fusioka et al., 2024–2026`):**
   - **Rashkovetsky et al. (2021, *IEEE J-STARS*, Peer-Reviewed Journal, `10.1109/jstars.2021.3093625`):** Showed multi-sensor fusion with Sentinel-3 SLSTR `F1/F2` MWIR/TIR + Sentinel-2 (`BCE + Dice`, strict event splits, `0.83` S2 pixel F1). Single-date Sentinel-2 lacks SLSTR thermal cues.
   - **Fusioka, Pereira, Nassu, & Minetto (2024a, *IEEE J-STARS*, Peer-Reviewed Journal, `10.1109/jstars.2024.3436811`):** Released our primary dataset (`26` global Sentinel-2 L1C scenes, `12,584` `256×256` patches, `6` `20 m` bands + manual `mask1` + `Kato/Liu/Murphy/Voting/Intersection` masks). Showed Landsat-8 pretraining + `1`-scene S2 `freeze_encoder` fine-tuning on `Intersection` reaches **`84.95%` F1** across the remaining `21` scenes (`vs. 75.76%` Murphy).
   - **Fusioka, Pereira, Nassu, & Minetto (2024b, *IEEE GRSL*, Peer-Reviewed Journal, `10.1109/lgrs.2024.3443775`):** Extended to `U-Net`, `DeepLabV3+`, `SegFormer-B0` (`88.4%` F1) and released `441` fire-free **`seamline_patches.zip`** (`(B12, B11, B8A)`). **Verified Repository Audit Defect:** `src/generate_folds.py` randomly mixes patches across `26/26` tiles and `441` seamline patches across folds.
   - **Fusioka, Pereira, Nassu, Menotti, & Minetto (2026, *IEEE TGRS*, Peer-Reviewed Journal, `10.1109/tgrs.2026.3754182`):** Directly implemented **`DAFDM` (`ECALayer`, `EFPMBlock`)** on Sentinel-2 + Landsat-8 and proposed **`ThermalAnomalyBranchPP`** (`13` trainable parameters computing `STGI, ACST, SAI, SATI` on `(SWIR2, SWIR1, NIR)`) fused with deep backbones (`89.0% P / 85.1% R / 86.8% F1`, outperforming `SpectralGPT`). **Verified Repository Audit Defect:** `sentinel_extracted_folds.csv` splits patches randomly across all **`26/26`** S2 scenes into train, val, and test! **Scientific Consequence:** Standalone differentiable SWIR-NIR index branches on `DAFDM` have zero remaining architectural novelty, while Fusioka's leaked `26/26`-tile numbers must be re-evaluated under cluster-disjoint CV.
2. **2022–2026 Competing Deep Active-Fire Architectures (Crowded Supervised Decoder Space):**
   - **Gao, Shi, Zhang, & Wang (`DAFDM`, 2025, *IEEE J-STARS*, Peer-Reviewed Journal, `10.1109/jstars.2025.3545114`):** Manually removed false alarms across `161` Landsat-8 `Voting` blocks (`> 30` pos px), augmented `5×` pre-split (`805 + 805`), trained `VGG16 + EFPM (ECA k=3) + BCE` (`87.28% IoU / 93.21% F1`; `87.49%` with `ST_B10` LST). Explicitly proved `Voting >= 2` still injects harmful background false alarms into DL training unless corrected!
   - **He, Chen, Ma, et al. (`DualSight-Fire`, 2026, *IEEE TGRS*, Peer-Reviewed Journal, `10.1109/tgrs.2026.3724605`):** Dual segmentation + contextual background reconstruction (`CBMB`) with feature discrepancy fusion and area/shape-weighted `SpatialFocalLoss` (`SFL`) on clean `ActiveFire` & `Land8Fire` GT masks. Heavy dual-decoder setup solving clean supervised imbalance rather than noisy multi-detector supervision.
   - **Shi, Yang, Luo, et al. (`MultiFireSeg`, 2026, *IEEE J-STARS*, Peer-Reviewed Journal, `10.1109/jstars.2026.3703816`):** `GLMamba` multi-task framework (`flames, smoke, burned areas`) with interactive prompts and boundary supervision.
   - **Lv, Sun, Liu, et al. (2026, *IEEE TGRS*, Peer-Reviewed Journal, `10.1109/tgrs.2026.3681799`):** Cross-verified small-fire sampling + `LEAP-Transformer` on `3.9/11.2 µm` Himawari-9 geostationary MIR/TIR (`not` 20 m SWIR S2).
   - **Wu, Wang, Meng, et al. (`Wildfire-Diff`, 2026, *IEEE TGRS*, Peer-Reviewed Journal, `10.1109/tgrs.2026.3690189`):** Controllable diffusion synthesis of wildfire images & masks (`high training cost`).
   - **Sakib & Choudhury (`LWHM-AI`, 2026, *IEEE J-STARS*, Peer-Reviewed Journal, `10.1109/jstars.2026.3734074`):** Two-stage satellite-edge hierarchical multimodal fire screening (`Sen2Fire` / `L8` / `TS-SatFire`).
   - **Cassimon, Reiter, & Mercelis (2025, *IEEE J-STARS*, Peer-Reviewed Journal, `10.1109/jstars.2025.3556550`):** Reinforcement-learning Neural Architecture Search (`NAS`) for compact multispectral fire classifiers.
   - **Conference / Preprint / MDPI Context:** `Rostami et al. (2022, Remote Sensing, 10.3390/rs14040992)` (`MultiScale-Net`); `Song et al. (2026, Remote Sensing, 10.3390/rs18071021)` (`FireMambaNet`); `Kovaleski et al. (2026, IEEE CONTROLO / arXiv:2609.01392)` (IQR connected-component size shift on `Land8Fire`); `Zhulamanova (2026, Vibroengineering Procedia, 10.21595/vp.2026.26610)` (`TinyFireNet`); `Zeng & Wu (2026 Preprint, arXiv:2607.16472)` (`SMA-UNet`).

---

## 3. Noisy-Label Learning, Disagreement Exploitation & Hard-Negative Mining in EO

1. **Noisy-Label Remote Sensing Segmentation:**
   - **Ulman, Gütter, & Niebling (2023, *Frontiers in Remote Sensing*, Peer-Reviewed Journal, `10.3389/frsen.2022.1100012`):** Demonstrated empirically that model uncertainty alone cannot reliably separate omission/boundary label noise in remote-sensing binary segmentation—motivating **topology- and physics-grounded filtering** rather than relying solely on softmax entropy.
   - **Liu, Albrecht, Wang, & Zhu (`AIO2`, 2024, *IEEE TGRS*, Peer-Reviewed Journal, `10.1109/tgrs.2024.3373908`):** Online object-wise correction with adaptive trigger & Mean Teacher on incomplete LULC/building annotations. Does not encode spectral physics or multi-detector asymmetry.
   - **Liu, Albrecht, Wang, & Zhu (`CromSS`, 2025, *IEEE TGRS*, Peer-Reviewed Journal, `10.1109/tgrs.2025.3552642`):** Uses cross-modal SAR–optical consistency to filter noisy pretraining labels; inapplicable to optical-only single-date Sentinel-2 active fire.
   - **Sun, Liang, & Li (`BAKD`, 2025, *IEEE TGRS*, Peer-Reviewed Journal, `10.1109/tgrs.2025.3562073`):** Boundary-Aware Knowledge Distillation down-weights pixels near semantic boundaries and high teacher-student predictive disagreement. Crucially, for active fires, crisp sharp edges often belong to **building rooftops and cloud seamlines** (false positives!), whereas real fires have diffuse smoldering fringes—meaning generic boundary down-weighting is sub-optimal without fire physics anchors.
   - **Karim, Chen, & Wang (`VegeSSL`, 2026, *Photogrammetric Record*, Peer-Reviewed Journal, `10.1111/phor.70069`):** Multistage contrastive SSL + label-guided segment refinement (`vegetation mapping`, heavy SSL compute).
   - **Bhagate, Polisetty, & Minu (2026, *ACRS / arXiv:2610.05040*, Conf./Preprint):** Calibrated weak supervision from S2+VIIRS+MODIS for **burned cropland** (`not active fire`) highlighting circularity hazards when identical indices define predictors and pseudo-labels.
   - **Weakly Supervised Fire & Hard-Negative Works:** `Park, Tran, & Bak (2022, Elsevier JAG, 10.1016/j.jag.2022.103052)` combines GAN augmentation with weakly supervised fire localization (`image-level CAM`); `GeoReVis (2026 Preprint, arXiv:2611.20183)` decomposes spatial disagreements across referring segmentation candidates (`vision-language masks`); and generic aerial hard-negative mining (`arXiv:2608.27290`, 2026) confirms hard negatives dramatically raise rare-target `PR-AUC`.

---

## 4. Spatial Validation, Calibration & XAI Rigor (`2020–2026`)

1. **Spatial Autocorrelation & Group Shift:**  
   **Ploton et al. (2020, *Nature Communications*, `10.1038/s41467-020-18321-y`)** and **Song (2026, *ISPRS JPRS*, `10.1016/j.isprsjprs.2026.09.034`)** prove random/patch-level CV yields severely inflated generalization metrics under spatial autocorrelation. **Donha & Vignatti (2026, *IEEE GRSL*, `10.1109/lgrs.2026.3734030`)** confirm conformal coverage collapses (`mean 58.6%`) under leave-one-group-out (`LOSO`) shift—further cautioning against claiming Split Conformal guarantees with only `4–5` calibration scenes/fold in Fusioka S2 (`alpha = 0.05/0.10 < 1/(n+1) = 0.167`).
2. **Valid Probability Calibration Without Conformal Overclaiming:**  
   **Guo et al. (2017, *ICML*, Peer-Reviewed Conf.)** Temperature Scaling on held-out `inner_val` cluster logits + **Expected Calibration Error (`ECE`)**, **Brier Score**, and **Area Under the Risk-Coverage Curve (`AURC`)** provide statistically honest confidence evaluation for small `n = 22` scene counts (**Singh et al., 2024, *Sci. Rep.*, `10.1038/s41598-024-65954-w`**).
3. **Multispectral XAI Caution:**  
   **Illusion of Explainability (`arXiv:2611.19889`, Nov 2026 Preprint)** demonstrates across `PASTIS` Sentinel-2 models that correlated spectral bands (`effective dimensionality 1.35–2.62`) yield unstable band-level SHAP/Occlusion rankings, supporting direct architectural ablations (`3-band vs. 6-band`, `AMDR vs. HN vs. Voting`) over post-hoc `TreeSHAP` storytelling.

---

## 5. Synthesized Research Gap

To date (`2016–2026`), **no peer-reviewed journal study** exploits the verified **precision–recall asymmetry among multi-detector physical Sentinel-2 active-fire algorithms (`Kato 97.0% P / 27.1% R` core anchor vs. geodesically connected `Liu/Murphy 87–91% R` cooler fringes vs. disconnected `1/3` parallax/clutter singletons)** jointly with **Planck SWIR monotonicity screening (`B12 > B11 > B8A`)** and **near-fire halo + high-SWIR + parallax hard-negative suppression** to achieve label-efficient (`0` or `1–3` manual scenes) `20 m` active-fire segmentation under **strict geographic/swath-cluster-disjoint and held-out seamline evaluation**.
