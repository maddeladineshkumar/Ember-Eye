# Journal Reading Guide (Focused `2020–2026` IEEE & Elsevier List)

A crisp reading order covering **only peer-reviewed journals** that directly underpin our active **Fusioka Sentinel-2 Active-Fire (`DL + ML`)** system ([novelty.md](../novelty.md) & [IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](../IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md)).

---

## Core Journal Papers (Read First)

1. **Primary Benchmark & Cross-Sensor Active Fire (`Fusioka et al., 2024a/b & 2026`)**
   - *IEEE J-STARS* (2024): [`10.1109/jstars.2024.3436811`](https://doi.org/10.1109/jstars.2024.3436811) — Introduces the `26`-tile `12,584`-patch Sentinel-2 `(B12, B11, B8A)` benchmark, specialist `mask1`, and classical masks (`Kato`, `Liu`, `Murphy`).
   - *IEEE GRSL* (2024): [`10.1109/lgrs.2024.3443775`](https://doi.org/10.1109/lgrs.2024.3443775) — Introduces the `441`-patch Sentinel-2 Seamlines OOD false-alarm benchmark.
   - *IEEE TGRS* (2026): [`10.1109/tgrs.2026.3754182`](https://doi.org/10.1109/tgrs.2026.3754182) — Shows `DAFDM + EFPM_ECA` + differentiable index branches on S2/L8 (explaining why we keep Stage-1 DL simple and put novelty in Stage-2 `DL + ML` + Conformal + `TreeSHAP`).

2. **Primary DL Baseline & Why Early Index Concatenation Hurts (`Gao et al., 2025 — DAFDM`)**
   - **Local PDF:** [2025_Gao_DAFDM_A_Discerning_Deep_Learning_Model_for_Active_Fire.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2025_Gao_DAFDM_A_Discerning_Deep_Learning_Model_for_Active_Fire.pdf) (*IEEE J-STARS*, [`10.1109/jstars.2025.3545114`](https://doi.org/10.1109/jstars.2025.3545114))
   - **Focus on:** `EFPM_ECA` baseline (`B_DAFDM`), roof/solar-PV clutter problem (`Fig. 8`), and **`Table VI`** showing 3-band inputs outperformed concatenating derived indices (`NBR`/`NDVI`) directly into CNN inputs.

3. **External California Validation & SWIR Dual-Saturation Bug (`Mitra et al., 2026 — CalFire S2-25Fires`)**
   - *Elsevier Data in Brief* (2026): [`10.1016/j.dib.2026.113357`](https://doi.org/10.1016/j.dib.2026.113357)
   - **Focus on:** `18/3/4` incident-disjoint split, `233` analyst-reviewed test chips, `[0..0.60, 0..0.50, 0..0.45]` linear stretch, glint ratios (`B12/B8A = 0.76–1.33`), and the `5,290`-pixel Caldor dropout proving why `sat_swir` is essential.

4. **Conformal Uncertainty & Spatial Shift in EO (`Li et al., 2026`; `Donha & Vignatti, 2026`; `Valle et al., 2023`)**
   - *IEEE TGRS* (2026): [`10.1109/TGRS.2026.3661208`](https://doi.org/10.1109/TGRS.2026.3661208) (Conformal Risk Control for disaster segmentation) & [`10.1109/TGRS.2026.3719780`](https://doi.org/10.1109/TGRS.2026.3719780) (Conformal Prediction on Sentinel-2).
   - *IEEE GRSL* (2026): [`10.1109/lgrs.2026.3734030`](https://doi.org/10.1109/lgrs.2026.3734030) — Proves Mondrian fixes subgroup balance while geographic extrapolation breaks naive coverage.
   - *IEEE J-STARS* (2025, Bayesian contrast): [09_IEEE_JSTARS_Garshasbi_2025_Uncertainty_Aware_Mapping.pdf](../Selected_13_Research_Papers/09_IEEE_JSTARS_Garshasbi_2025_Uncertainty_Aware_Mapping.pdf).

5. **Wildfire XAI, Spatial Validation & Anti-Leakage (`Xu et al., 2025`; `Song et al., 2026`; `Nasios, 2026`)**
   - **Local PDF:** [2025_Xu_Deep_learning_for_wildfire_risk_prediction_Integrating_remote_sensing.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2025_Xu_Deep_learning_for_wildfire_risk_prediction_Integrating_remote_sensing.pdf) (*ISPRS JPRS* 2025, [`10.1016/j.isprsjprs.2025.06.002`](https://doi.org/10.1016/j.isprsjprs.2025.06.002)) — Collinearity & interpretability gaps.
   - *ISPRS JPRS* (2026): [`10.1016/j.isprsjprs.2026.09.034`](https://doi.org/10.1016/j.isprsjprs.2026.09.034) — Block CV necessity against spatial autocorrelation.
   - **Local PDF (Anti-Leakage Contrast):** [2026_Nasios_Multi-Modal_Landslide_Detection_from_Sentinel-1_SAR_and_Sentinel-2_Optical.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2026_Nasios_Multi-Modal_Landslide_Detection_from_Sentinel-1_SAR_and_Sentinel-2_Optical.pdf) (*Elsevier RSASE* 2026, `Sec. 2.1.3`).

---

## Comprehensive `2021–2026` Model Comparison Reference

- See **[RESEARCH_MODEL_MAP_2021_2026.md](RESEARCH_MODEL_MAP_2021_2026.md)** for the full side-by-side mapping across optical active-fire, hybrid `DL + ML`, and conformal UQ / XAI works versus `B_RULES`, `B_DAFDM`, `M1`, `M2`, `M4`, `M5a`, and `M5b`.
