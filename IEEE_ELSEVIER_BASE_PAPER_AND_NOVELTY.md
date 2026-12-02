# IEEE / Elsevier Base Paper Framing, Verified Literature Audit & Novelty Defense

> **Purpose of This Document:** Aligns our B.Tech research framing strictly with verified literature facts and feasible execution (`novelty.md` & `exact_implementation.md`):
> - **`SEN2FIRE` (`Xu et al., 2024`, IEEE IGARSS)** serves strictly as our **benchmark dataset & geographic split reference ("dataset side paper")**.
> - **`DAFDM` (`Gao et al., 2025`, *IEEE JSTARS*)** serves as our **Primary Active-Fire Journal Baseline (`B_DAFDM`)**, adapted faithfully without handicapping it.
> - Weak or domain-mismatched analogies are cleanly demoted; all novelty claims rest on unconfounded architecture decoupling, uncontaminated Conformal UQ + `1 km` block support accounting, and 4-Group `TreeSHAP`.

---

## 1. Base Journal Paper vs. Dataset Paper & Supporting Anchors

| Role in Thesis / Paper | Citation & Venue | DOI & Local File | Verified Technical Scope in Our System |
|---|---|---|---|
| **Primary IEEE Journal Base (`B_DAFDM`)** | **Gao, Shi, Zhang, & Wang (2025)** — *DAFDM*, **IEEE JSTARS**, Vol. 18, pp. 7982–8000 | [`10.1109/jstars.2025.3545114`](https://doi.org/10.1109/jstars.2025.3545114) · [PDF](papers/05_Wildfire_Disaster_and_Damage_Monitoring/2025_Gao_DAFDM_A_Discerning_Deep_Learning_Model_for_Active_Fire.pdf) | **Sentinel-2 Adaptation (`B_DAFDM`, `configs/b_dafdm.yaml`):** Original `DAFDM` trained `100` epochs (`0–255` scaling, no ImageNet mention) on `161` visually cleaned Landsat-8 `256×256` positive patches (`0.04%` test pixel prevalence, `5×` augmented before splitting) with `30 m ST_B10` LST. Crucially, **Table VI proved 3-band `(7/6/2)` (`87.28%` IoU / `93.21%` F1) outperformed adding `NBR` (`85.45%`) or `NDVI` (`84.85%`)**. Hence `B_DAFDM` benchmarks **canonical 3-band `(B12, B11, B2)`** alongside **`3-band + S5P`** (`1×1 Conv 4→3`) + custom PyTorch `EFPM_ECA` (`Conv1D GAP k=3`) + `BCE` + `0.50` cutoff (plus optional `+NDVI/NBR` Table VI check). |
| **2-Stage DL → Tabular Precedent** | **Schuit et al. (2023)** — *Automated detection of methane super-emitters*, **ACP** *(+ cautionary **Nasios, 2026**, **Elsevier RSASE**)* | [Schuit PDF](EXTRA_RESEARCH/07_Air_Quality_GHG_Methane_and_Urban_Climate/2023_Schuit_Automated_detection_and_monitoring_of_methane_super-emitters_using_satellite.pdf) <br> [`10.1016/j.rsase.2026.102037`](https://doi.org/10.1016/j.rsase.2026.102037) · [Nasios PDF](papers/05_Wildfire_Disaster_and_Damage_Monitoring/2026_Nasios_Multi-Modal_Landslide_Detection_from_Sentinel-1_SAR_and_Sentinel-2_Optical.pdf) | **Schuit et al. (2023)** supplies the authentic **2-stage CNN → handcrafted tabular ML** refinement precedent (`[1, 41]` features rejecting false-alarm artifacts). **Nasios (2026)** (`64×64` landslide classification via parallel probability averaging) is cited **solely as a cautionary anti-leakage benchmark** exposing train+test normalization leakage (`Sec. 2.1.3`) and OOF+LB metric mixing (`Sec. 3`). |
| **Multimodal Fusion & Early-Concat Warning** | **Hong et al. (2020, IEEE TGRS)** · **Rashkovetsky et al. (2021, IEEE JSTARS)** | [`10.1109/tgrs.2020.3016820`](https://doi.org/10.1109/tgrs.2020.3016820) · [Hong PDF](EXTRA_RESEARCH/02_EO_Foundation_Models_and_SSL/2020_Hong_More_Diverse_Means_Better_Multimodal_Deep_Learning_Meets_Remote-Sensing.pdf) <br> [`10.1109/jstars.2021.3093625`](https://doi.org/10.1109/jstars.2021.3093625) · [Rashkovetsky PDF](papers/05_Wildfire_Disaster_and_Damage_Monitoring/2021_Rashkovetsky_Wildfire_Detection_From_Multisensor_Satellite_Imagery_Using_Deep_Semantic.pdf) | **Hong et al. (2020)** warns against blind early concatenation across heterogeneous resolutions (`10 m/20 m` S2 vs. `1,113 m` S5P); **Rashkovetsky et al. (2021)** anchors multi-sensor wildfire U-Net (`BCE + Dice`, event splits, `0.83` S2 pixel F1) and motivates replacing linear probability fusion with Stage-2 GBDTs. |
| **Dataset Side Paper (`SEN2FIRE`)** | **Xu, Berg, & Haglund (2024)** — **IEEE IGARSS 2024** | [`10.1109/igarss53475.2024.10641441`](https://doi.org/10.1109/igarss53475.2024.10641441) · [PDF](papers/05_Wildfire_Disaster_and_Damage_Monitoring/2024_Xu_SEN2FIRE_A_Challenging_Benchmark_Dataset_for_Wildfire_Detection_Using.pdf) | Supplies `2,466` patches (`12` S2 bands + `S5P` UVAI + `MOD14A1` `1 km` labels), strict `scene1+2 / scene3 / scene4` split, and `M0` dataset-continuity U-Net (`25.5%–28.1%` F1). |

---

## 2. Verified Literature Roles Across UQ, XAI, Spatial Validation & Peripheral Context

| Research Pillar | Selected Key Papers & DOIs | Accurate Role & Methodological Guardrails |
|---|---|---|
| **Uncertainty Quantification (UQ)** | **Singh et al. (2024)** ([PDF](papers/10_XAI_Physics_Informed_and_Domain_Adaptation/2024_Singh_Uncertainty_quantification_for_probabilistic_machine_learning_in_earth_observation.pdf)) · **Garshasbi et al. (2025, IEEE JSTARS — `BHED-U-Net`)** ([`10.1109/jstars.2025.3610403`](https://doi.org/10.1109/jstars.2025.3610403)) | *Singh 2024* proves `80%` of EO ML datasets omit UQ and grounds retraining-free Split/Class-Mondrian conformal calibration. *Garshasbi 2025* uses **Bayes-by-Backprop Bayesian Variational Inference (BVI)** (`100` stochastic posterior samples at test time), contrasted with our `1`-pass `scene3`-calibrated `Marginal LAC` + `Class-Mondrian` + `1 km` block support audit + `Low/High S5P` shift diagnostic (`M5a`). |
| **EO Explainable AI (XAI)** | **Taşkın et al. (2024)** ([PDF](papers/10_XAI_Physics_Informed_and_Domain_Adaptation/2024_Takn_Explainable_AI_for_Earth_observation_current_methods_open_challenges.pdf)) · **Kakogeorgiou & Karantzalos (2021, Elsevier JAG)** ([`10.1016/j.jag.2021.102520`](https://doi.org/10.1016/j.jag.2021.102520)) · *Peripheral:* **Temenos et al. (2023, IEEE GRSL)** | Establishes why Grad-CAM/LIME/Occlusion lack domain physics transparency; drives our unconfounded **4-Group Exact TreeSHAP** (`M5b`) reporting **prevalence-weighted global + per-stratum (`TP/FP/FN/TN`)** attributions & disclosing cross-group collinearity (`B12/B8` vs. `NBR`). |
| **Spatial Validation & Shift** | **Ploton et al. (2020, Nature Comms)** ([`10.1038/s41467-020-18321-y`](https://doi.org/10.1038/s41467-020-18321-y)) · **Kasmi et al. (2024, EDS 2025)** ([PDF](papers/10_XAI_Physics_Informed_and_Domain_Adaptation/2024_Kasmi_Space-scale_Exploration_of_the_Poor_Reliability_of_Deep_Learning.pdf)) | Enforces strict `scene1+2 / scene3 / scene4` split, `scene1 ↔ scene2` OOF DL stacking, `train` OOF `n_estimators`/`τ*` tuning (preventing `scene3` overloading!), overlap-averaged `8,192×9,344` `scene4` scoring, and honest shift reporting without claiming out-of-region conformal guarantees. |
| **Optional `M3` EO Foundation Ablation** | **Tseng et al. (2025, ICML — `Galileo`)** ([PDF](papers/02_EO_Foundation_Models_and_SSL/2025_Tseng_Galileo_Learning_Global_Local_Features_of_Many_Remote_Sensing.pdf)) · **Fibæk et al. (2024, PhilEO Bench)** · **Corley et al. (2024, CVPRW)** | **Controlled Optional Ablation Only (`M4 w/ vs w/o Galileo`):** Accurately note `Galileo` Table 17 `78.0%` mIoU is `Sen1Floods11` SAR (`MADOS` S2 is `60.8%`), optical S2 segmentation used `P = 2/4` (`P = 8` was never tested for segmentation in Galileo) and lags `CROMA`, and `single_file_galileo.py` + `config/normalization.json` live on **GitHub `nasaharvest/galileo`** (not HuggingFace). |
| **Peripheral / Demoted Context** | **AFENet (`Gao 2025, TGRS`)** · **FLOGA (`Sdraka 2024, JSTARS`)** · **Zhao & Ban (`2025, JSTARS`)** · **FUELVISION (`Shaik 2025, JAG`)** | *AFENet* is a VHR (`0.05–0.3 m`) FFT analogy motivating pixel-grid `B12`/`NBR` spatial-gradient & Laplacian energy (`B12` is `20 m` native resampled to `10 m` grid); *FLOGA* & *Zhao & Ban* are bitemporal/SAR burned-area papers (hence `with_tv` is dropped); *FUELVISION* provides peripheral uncalibrated-probability motivation. |

---

## 3. Clean Four-Layer Research & Execution Architecture

See [novelty.md](novelty.md) for full scientific framing and [exact_implementation.md](exact_implementation.md) for the complete dual-hardware engineering playbook:

```mermaid
flowchart TB
    D["SEN2FIRE Dataset (Xu et al., IGARSS 2024) - 2466 Patches, 12 S2 + S5P, 1 km MOD14A1"] --> L1
    L1["Layer 1 (Colab T4): M0 (Bug-Fixed U-Net) + B_DAFDM (Canonical 3-Band B12/B11/B2 & +S5P, Custom EFPM_ECA)"] --> L2
    L2["Layer 2: M1 (26-Feat Pure Physics GBDT, CPU) + M2 (Optical-Only 12-Band MobileNetV2-UNet + Custom EFPM_ECA + Focal-Tversky + 2-Fold OOF, T4)"] --> L3
    L3["Layer 3 (CPU + Opt. T4 M3): M4_core (37 Disjoint Feats at 160m: OOF M2 + SWIR/Freq + Unclipped MIRBI/Bounded BAIS2 + S5P) & Paired M4_no_s5p (32) + Opt. M3 Ablation (53)"] --> L4
    L4["Layer 4 (CPU): M5a (Uncontaminated scene3 LAC + Class-Mondrian + 1km Block Support + S5P Shift Audit) & M5b (Prevalence-Weighted + Stratum 4-Group TreeSHAP)"]
```

### Summary of Key Architectural & Algorithmic Corrections
1. **Optical-Only `M2` (`in_channels: 12`, zero `S5P`):** Ensures `M4` vs. `M4_no_s5p` and 4-Group `TreeSHAP` have zero `S5P` leakage through Stage-1 DL features.
2. **Custom PyTorch `EFPM_ECA` Decoder:** `segmentation-models-pytorch 0.6.0` raises `ValueError` for `decoder_attention_type="efpm_eca"`, so both `B_DAFDM` and `M2` use a custom PyTorch `EFPM_ECA` decoder module (`ECA-Net Conv1D k=3`).
3. **Uncontaminated `scene3`:** `M2` uses a fixed `30`-epoch cosine schedule; `M1`/`M4` tune `n_estimators` and `τ*` via `train` `2-fold` `scene1 ↔ scene2` OOF (fixed YAML hyperparameters). `scene3` stays strictly reserved for validation & Conformal `q̂` calibration.
4. **Clean Scope Pruning:** Dropped `cpu_frozen_backbone` 13-ch RGB-tiling hack for `M2` (replaced by Colab T4 `gpu_t4_fp16` + local CPU `cpu_tabular_uq`), `spatial_4fold`, `with_tv`, `cell_100m`, `train_boundary_confidence_weighting`, and `MAPIE` as a mandatory pixel-grid dependency.
5. **Exact Numerics & Metrics:** Unclipped `MIRBI` (`R >= 0.0`, preserving `B12 > 1.0`), clipped `BAIS2 ∈ [-10, 10]`, `additivity_atol = 1e-4` for float32 `TreeSHAP`, compressed `float16` `.npz` mosaics (`< 200 MB` active outputs), and `1 km` block support accounting (`>= 30` blocks) for Conformal UQ.
