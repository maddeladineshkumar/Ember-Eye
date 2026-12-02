# First-Time Reader's Guide (Minimal 4-Paper List for `SEN2FIRE`)

This reading list maps **1-to-1** to our `SEN2FIRE` wildfire ML + DL pipeline (`novelty.md` & `exact_implementation.md`). Read `1 → 4` first, then skim `5 → 8` for architecture, UQ, and validation context.

---

## Core Reading List (Read in Order)

1. **The Dataset, Task & Baseline (`5 pages` — Read pp. 1–4)**
   - **File:** [2024_Xu_SEN2FIRE_A_Challenging_Benchmark_Dataset_for_Wildfire_Detection_Using.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2024_Xu_SEN2FIRE_A_Challenging_Benchmark_Dataset_for_Wildfire_Detection_Using.pdf)
   - **Focus on:** Study areas & `1 km` MODIS labels vs. `10 m/20 m` Sentinel-2 (`Sec. 2`), Table 1 band naming quirk (`B9 = 0.865 µm`, `B10 = 0.945 µm`), spectral indices & band strategies (`Sec. 3`), and `Table 2` (`25.5%–28.1%` F1 baseline + the `+S5P` paradox).

2. **Primary Active-Fire IEEE Journal Base (`19 pages` — Skim `pp. 6–15`)**
   - **File:** [2025_Gao_DAFDM_A_Discerning_Deep_Learning_Model_for_Active_Fire.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2025_Gao_DAFDM_A_Discerning_Deep_Learning_Model_for_Active_Fire.pdf) *(Gao et al., 2025, IEEE JSTARS)*
   - **Focus on:** `1×1 Conv` early fusion + `VGG16` + `EFPM` (`ECA-Net` `Conv1D k=3`) decoder (`B_DAFDM`), **`Table VI`** (proving canonical `3-band (7/6/2)` `87.28%` IoU beat adding `NBR`/`NDVI`), and why `161` `5×` pre-split visually cleaned Landsat-8 patches (`0.04%` test pixel prevalence, `0–255` scaling, `100` epochs, `30 m ST_B10` LST) differ from uncleaned `SEN2FIRE`.

3. **Uncertainty Quantification via Split Conformal (`46 pages` — Read `pp. 1–11`, `pp. 21–24`, & `p. 29`)**
   - **File:** [2024_Singh_Uncertainty_quantification_for_probabilistic_machine_learning_in_earth_observation.pdf](../papers/10_XAI_Physics_Informed_and_Domain_Adaptation/2024_Singh_Uncertainty_quantification_for_probabilistic_machine_learning_in_earth_observation.pdf)
   - **Focus on:** Problem motivation & exchangeability (`Sec. 1`), 6-step **Split Conformal** workflow (`Sec. 2.2.1`), why `80%` (`70/87`) of EO ML datasets omit uncertainty (`Sec. 5.1`), and **Class-Conditional Mondrian** sets (`Sec. 5.2`).

4. **Why EO Needs Domain-Adapted XAI (`27 pages` — Read `Sec. 1` `pp. 1–2` & `Discussion` `pp. 19–20`)**
   - **File:** [2024_Takn_Explainable_AI_for_Earth_observation_current_methods_open_challenges.pdf](../papers/10_XAI_Physics_Informed_and_Domain_Adaptation/2024_Takn_Explainable_AI_for_Earth_observation_current_methods_open_challenges.pdf) *(Taşkın et al., 2024)*
   - **Focus on:** Why unadapted CV saliency maps fail multi-band remote sensing physics (`p. 19`), motivating our unconfounded **4-Group Exact TreeSHAP** (`M5b`).

---

## Optional Short Skims (2-Stage Precedent, UQ Contrast, Validation & Optional `M3`)

5. **Two-Stage DL → Tabular ML Precedent & Anti-Leakage Warning:**
   - **Authentic 2-stage precedent:** [2023_Schuit_Automated_detection_and_monitoring_of_methane_super-emitters_using_satellite.pdf](../EXTRA_RESEARCH/07_Air_Quality_GHG_Methane_and_Urban_Climate/2023_Schuit_Automated_detection_and_monitoring_of_methane_super-emitters_using_satellite.pdf) *(Schuit et al., 2023 — CNN segmenter + handcrafted tabular classifier filtering artifacts)*.
   - **Cautionary anti-leakage benchmark:** [2026_Nasios_Multi-Modal_Landslide_Detection_from_Sentinel-1_SAR_and_Sentinel-2_Optical.pdf](../papers/05_Wildfire_Disaster_and_Damage_Monitoring/2026_Nasios_Multi-Modal_Landslide_Detection_from_Sentinel-1_SAR_and_Sentinel-2_Optical.pdf) *(Nasios, 2026 — skim `Sec. 2.1.3` on `p. 8` & `Sec. 3` on `p. 13` solely to see the train+test scaling leakage & OOF+LB blending we strictly avoid)*.

6. **Variational Bayes UQ Contrast (`BHED-U-Net` — Skim `pp. 3–6`)**
   - **File:** [09_IEEE_JSTARS_Garshasbi_2025_Uncertainty_Aware_Mapping.pdf](../Selected_11_Research_Papers/09_IEEE_JSTARS_Garshasbi_2025_Uncertainty_Aware_Mapping.pdf) *(full archive copy: [2025_Garshasbi...pdf](../EXTRA_RESEARCH/06_Water_Flood_Drought_and_Cryosphere/2025_Garshasbi_Uncertainty-Aware_Flood_Inundation_Mapping_With_a_Bayesian_Deep_Learning.pdf))*
   - **Focus on:** `Algorithm 1` **Bayes-by-Backprop Bayesian Variational Inference (BVI)** needing `100` stochastic weight samples at test time, contrasted against our `1`-pass Conformal audit (`M5a`).

7. **Why Geographic Split Isolation Matters (`11 pages` — Skim `pp. 1–2`)**
   - **File:** [2020_Ploton_Spatial_validation_reveals_poor_predictive_performance_of_large-scale_ecological.pdf](../papers/04_Forest_Carbon_Biomass_and_Deforestation/2020_Ploton_Spatial_validation_reveals_poor_predictive_performance_of_large-scale_ecological.pdf)
   - **Focus on:** Abstract + Introduction explaining spatial autocorrelation inflation and why `scene3 → scene4` transfer cannot claim unconditional out-of-region guarantees.

8. **Optional `M3` Compact Foundation Probe (`Galileo` — Skim `pp. 5, 16–20`)**
   - **File:** [2025_Tseng_Galileo_Learning_Global_Local_Features_of_Many_Remote_Sensing.pdf](../papers/02_EO_Foundation_Models_and_SSL/2025_Tseng_Galileo_Learning_Global_Local_Features_of_Many_Remote_Sensing.pdf)
   - **Focus on:** `10`-band S2 exclusion rule (`p. 5`), `ViT-Tiny` (`5.3M`, `Table 12`), and **`Table 17`** (`78.0%` mIoU is `Sen1Floods11` SAR; optical S2 segmentation used `P = 2/4` and lags `CROMA`, motivating keeping `M3` strictly as an optional ablation `M4 w/ vs w/o Galileo`).
