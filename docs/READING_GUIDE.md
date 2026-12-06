# Journal Reading Guide (Focused `2020–2026` IEEE & Elsevier List)

A crisp reading order covering the **peer-reviewed journals** that directly underpin our active **Fusioka Sentinel-2 Active-Fire (`DL + ML`)** system ([novelty.md](novelty.md), [IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md), and [ConformalFire_13_Paper_Guide.pdf](../output/pdf/ConformalFire_13_Paper_Guide.pdf)).

---

## Core Journal Papers (Read First)

1. **Primary Benchmark, Seamlines OOD & Cross-Sensor Active Fire (`Fusioka et al., 2024a/b & 2026`)**
   - *IEEE J-STARS* (2024a): [`10.1109/jstars.2024.3436811`](https://doi.org/10.1109/jstars.2024.3436811) ([local copy](../Selected_13_Research_Papers/Active_Fire_Segmentation_A_Transfer_Learning_Study_From_Landsat-8_to_Sentinel-2.pdf)) — Introduces the `26`-tile `12,584`-patch Sentinel-2 `(B12, B11, B8A)` benchmark, specialist `mask1`, and classical masks (`Kato`, `Liu`, `Murphy`).
   - *IEEE GRSL* (2024b): [`10.1109/lgrs.2024.3443775`](https://doi.org/10.1109/lgrs.2024.3443775) ([local copy](../Selected_13_Research_Papers/Sentinel-2_Active_Fire_Segmentation_Analyzing_Convolutional_and_Transformer_Architectures_Knowledge_Transfer_Fine-Tuning_and_Seam_Lines.pdf)) — Introduces the `441`-patch Sentinel-2 Seamlines OOD false-alarm benchmark.
   - *IEEE TGRS* (2026): [`10.1109/tgrs.2026.3754182`](https://doi.org/10.1109/tgrs.2026.3754182) — Shows `DAFDM + EFPM_ECA` + differentiable index branches on S2/L8 (explaining why we keep Stage-1 DL simple and put novelty in Stage-2 `DL + ML` + Conformal + `TreeSHAP`).

2. **Optional Secondary DL Adaptation & Early-Index Lesson (`Gao et al., 2025 — DAFDM`)**
   - **Local PDF:** [2025_Gao_DAFDM_A_Discerning_Deep_Learning_Model_for_Active_Fire.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2025_Gao_DAFDM_A_Discerning_Deep_Learning_Model_for_Active_Fire.pdf) (*IEEE J-STARS*, [`10.1109/jstars.2025.3545114`](https://doi.org/10.1109/jstars.2025.3545114))
   - **Focus on:** Optional `B_DAFDM` adaptation, roof/solar-PV clutter problem (`Fig. 8`), and **`Table VI`** showing 3-band inputs outperformed concatenating derived indices (`NBR`/`NDVI`) directly into CNN inputs.

3. **SWIR Physics & Compact 3-Band Active-Fire U-Net (`Hu et al., 2021`; `Kato et al., 2021`; `de Almeida Pereira et al., 2021`; `Rashkovetsky et al., 2021`)**
   - *Elsevier JAG* (2021): **Hu et al.** ([`10.1016/j.jag.2021.102347`](https://doi.org/10.1016/j.jag.2021.102347)) & **Kato et al.** ([`10.1016/j.jag.2021.102491`](https://doi.org/10.1016/j.jag.2021.102491)) — `20 m` Sentinel-2 SWIR physics, `B12` saturation, and CNN + Decision Tree hotspot classification precedent.
   - *ISPRS JPRS* (2021): **de Almeida Pereira et al.** ([`10.1016/j.isprsjprs.2021.06.002`](https://doi.org/10.1016/j.isprsjprs.2021.06.002)) — Proves compact 3-band active-fire U-Nets match 10-band models.
   - **Local PDF:** [2021_Rashkovetsky_Wildfire_Detection_From_Multisensor_Satellite_Imagery_Using_Deep_Semantic.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2021_Rashkovetsky_Wildfire_Detection_From_Multisensor_Satellite_Imagery_Using_Deep_Semantic.pdf) (*IEEE J-STARS*, [`10.1109/jstars.2021.3093625`](https://doi.org/10.1109/jstars.2021.3093625)) — Event-disjoint wildfire U-Nets (`BCE + Dice`) & why we upgrade linear blending to `M4` GBDTs.

4. **External California Validation & SWIR Dual-Saturation (`Mitra et al., 2026 — CalFire S2-25Fires`)**
   - *Elsevier Data in Brief* (2026): [`10.1016/j.dib.2026.113357`](https://doi.org/10.1016/j.dib.2026.113357)
   - **Focus on:** `18/3/4` incident-disjoint split, `[0..0.60, 0..0.50, 0..0.45]` linear stretch, separate `233`-chip analyst review vs. SWIR-rule masks, and the `5,290`-pixel Caldor dropout proving why `sat_swir` is essential.

5. **Conformal Uncertainty & Spatial Shift in EO (`Schweden et al., 2026`; `Li et al., 2026`; `Donha & Vignatti, 2026`)**
   - *IEEE TGRS* (2026): **Schweden, Jung, & Zhu** ([`10.1109/tgrs.2026.3719780`](https://doi.org/10.1109/tgrs.2026.3719780)) — Conformal prediction (`LAC/APS/RAPS`) on Sentinel-2 ambiguity; **Li, Matgen, & Chini** ([`10.1109/TGRS.2026.3661208`](https://doi.org/10.1109/TGRS.2026.3661208)) — Conformal risk control for disaster segmentation.
   - *IEEE GRSL* (2026): **Donha & Vignatti** ([`10.1109/lgrs.2026.3734030`](https://doi.org/10.1109/lgrs.2026.3734030)) — Proves Mondrian improves subgroup balance while geographic extrapolation breaks naive coverage.
   - *IEEE J-STARS* (2025, Bayesian contrast, local corpus): [09_IEEE_JSTARS_Garshasbi_2025_Uncertainty_Aware_Mapping.pdf](../Selected_13_Research_Papers/09_IEEE_JSTARS_Garshasbi_2025_Uncertainty_Aware_Mapping.pdf).

6. **Spatial Block Validation & EO Explainability (`Song, 2026`; `Xu et al., 2025`; `Kakogeorgiou & Karantzalos, 2021`)**
   - *ISPRS JPRS* (2026): **Song** ([`10.1016/j.isprsjprs.2026.09.034`](https://doi.org/10.1016/j.isprsjprs.2026.09.034)) — Proves random CV inflates spatial generalization vs. block CV (`9.9%` mean inflation).
   - **Local PDF:** [2025_Xu_Deep_learning_for_wildfire_risk_prediction_Integrating_remote_sensing.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2025_Xu_Deep_learning_for_wildfire_risk_prediction_Integrating_remote_sensing.pdf) (*ISPRS JPRS* 2025, [`10.1016/j.isprsjprs.2025.06.002`](https://doi.org/10.1016/j.isprsjprs.2025.06.002)) — Wildfire collinearity (`VIF`) & SHAP interpretability gaps.
   - **Local PDF:** [2021_Kakogeorgiou_Evaluating_explainable_artificial_intelligence_methods_for_multi-label_deep_l.pdf](../papers/10_XAI_Physics_Informed_and_Domain_Adaptation/2021_Kakogeorgiou_Evaluating_explainable_artificial_intelligence_methods_for_multi-label_deep_l.pdf) (*Elsevier JAG* 2021, [`10.1016/j.jag.2021.102520`](https://doi.org/10.1016/j.jag.2021.102520)) — Quantitative perturbation checks (`AUC-MoRF`) & pixel coarseness of CNN saliency maps.
   - **Local PDF (Anti-Leakage Contrast):** [2026_Nasios_Multi-Modal_Landslide_Detection_from_Sentinel-1_SAR_and_Sentinel-2_Optical.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2026_Nasios_Multi-Modal_Landslide_Detection_from_Sentinel-1_SAR_and_Sentinel-2_Optical.pdf) (*Elsevier RSASE* 2026, `Sec. 2.1.3`).

---

## Comprehensive `2021–2026` Model Comparison Reference

- See **[RESEARCH_MODEL_MAP_2021_2026.md](RESEARCH_MODEL_MAP_2021_2026.md)** for the full side-by-side mapping across optical active-fire, hybrid `DL + ML`, and conformal UQ / XAI works versus `B_RULES`, `B_DAFDM`, `M1`, `M2`, `M4`, `M5a`, and `M5b`.
- See **[ConformalFire_13_Paper_Guide.pdf](../output/pdf/ConformalFire_13_Paper_Guide.pdf)** for structured summaries of all 13 implementation-aligned papers (`01–13`).
