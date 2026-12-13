# ConformalFire-MLDL — Final Project Report (Phase D Closeout)

- **Project:** *Two-Stage Spatial Deep Learning and Native `20 m` SWIR Physics Stacking with Non-Empty Conformal Triage and Disentangled `TreeSHAP` for Sentinel-2 Active-Fire Segmentation*
- **Report date:** `13 December 2026`
- **Package scope:** Phase D frozen baseline package (`D-09` retained under `D-17`) across Phases `0–6` and the `>= 1,000 km` macro-regional holdout
- **Locked config hashes:** `base = d213602c8df6458c` · `M1 = 359f46fe4ef5c9cd` · `M2 = 834683611a2a081d` · `M4 = 868103e4df50e0e0` · `M5 = 6ff30bfae6e2380c` · `split_manifest_id = fusioka_24c_5f_seed42_v1` · `metric_contract_version = v1.0`

---

## 1. Executive Summary

`ConformalFire-MLDL` tests whether pairing an out-of-fold spatial deep-learning model (`M2`, 3-band `ResNet18-UNet`) with `8` saturation-safe SWIR physics features and `5` native-`20 m` local contrast/texture features in tabular `LightGBM`/`XGBoost` (`M4`) improves Sentinel-2 active-fire segmentation under strict geographic cluster separation, out-of-distribution (OOD) shift, empirical uncertainty triage (`M5a`), and grouped attribution (`M5b`).

Following completion of Phases `A–C` under corrected inner-selection evidence gates (`D-17`), **no candidate passed the predeclared `>= +0.020` inner screening bar**, so the locked **`D-09` baseline** is retained unchanged for Phase D verification:

1. **Primary five-fold benchmark (`Fusioka S2`, development CV estimates):** **M2 (`ResNet18-UNet`)** is the strongest thresholded binary segmenter, reaching fold-mean micro F1 **`0.7868 ± 0.1250`**, scene-macro F1 **`0.6691 ± 0.0302`**, pooled F1 **`0.8144`**, pooled IoU **`0.6870`**, and zero-fire tile FP rate **`1.41 × 10⁻⁷`** (`17` FP pixels across `107.1M` valid zero-fire pixels). Expanding the `M1`/`M4` threshold grid in `D-09` (`[0.05, 0.9999]`, `1,900` points) substantially raised `M4` and `M1` thresholded scores relative to the superseded `D-07` (`<= 0.95`) baseline (`M4` XGBoost micro F1 `0.5423 → 0.6986`, pooled F1 `0.7037`; `M4` LightGBM `0.5816 → 0.6788`; `M1` LightGBM `0.4976 → 0.6898`), with **M4 XGBoost achieving the highest ranking AP (`0.8571 ± 0.0773`)** and **highest fold-mean tiny (`1–2 px`) IoU (`0.1827`)** while still trailing `M2` on micro/scene-macro F1 and IoU. Because pre-`D-09` outer-fold scores were inspected before `D-09`, these five-fold CV figures must be treated as **development CV estimates**, not untouched final test estimates.
2. **Macro-regional `>= 1,000 km` sensitivity check (`22-vs-4` South America holdout, executed once):** At `min_haversine_km = 5,873.47 km`, single-pass retraining strictly inside the `22` non-South-America tiles confirmed the same primary hierarchy on the untouched `4` South America holdout tiles (`104,912,780` valid px, `4,354` GT fire px): **M2** achieved **`0.9009`** micro F1 / **`0.7982`** scene-macro F1 / **`0.9507`** AP / `0` zero-fire FPs; **M4 LightGBM** led tiny `1–2 px` IoU (**`0.2842`**) and reached **`0.8514`** micro F1 / `0` zero-fire FPs; **M1 XGBoost** reached **`0.8317`** micro F1 / **`0.9057`** AP.
3. **Zero-shot external tracks (`Fusioka Seamlines` & `CalFire S2-25Fires`):** On `Seamlines` (`1,278` patches, `83,623,905` valid px), **M2** achieved the lowest commission rate (**`1.06 × 10⁻⁶`**, `88.6` FP px/fold), followed by `M4` XGBoost (`1.28 × 10⁻⁵`) and `M4` LightGBM (`1.68 × 10⁻⁵`), both cleanly suppressing false alarms relative to `M1` (`2.73–3.27 × 10⁻⁵`). On `CalFire`, **M2** led both the `432`-chip distributed SWIR rule-mask agreement (`0.6773` F1, `0.7654` AP) and the strictly separate `233`-chip analyst review (`0.8567` chip agreement, `0.8437` component overlap agreement).
4. **Refreshed `M5a` & `M5b`:** Full-population `D-08` conformal triage on the separate fixed-40-epoch `nested_v2` `D-09` `M4` package guaranteed **`empty_fraction == 0.0`** across all `120` SQLite conformal audits (`pixel_20m`, `patch_256`, `cluster_scene_macro`, `Seamlines`, `CalFire`) while exposing large empty-to-review escalation on difficult folds (`Fold 2/3`) and shifted CalFire imagery (`99.3%–99.9%` review chips), reinforcing that results are **empirical spatial diagnostics with zero finite-sample or OOD coverage guarantees**. Matched `D-09` `M5b` verified **`TreeSHAP` log-odds additivity (`max residual = 9.800 × 10⁻⁶ <= 1e-4` across 80 checks)**, showing `M4` retains `49%–52%` SWIR + contrast attribution alongside `dl_spatial` (`50.6%` LightGBM, `47.9%` XGBoost) and drops `-0.0617` AP (XGBoost) when `dl_spatial` is removed under Leave-One-Group-Out retraining.

**Scientific conclusion:** The `DL + ML` hybrid is technically feasible, mathematically well-calibrated on ranking AP and tiny-core recall, and substantially stronger at OOD seamline commission control than standalone pixel GBDTs (`M1`). However, under locked `D-09` settings and strict cluster-disjoint evaluation, **hybrid tabular stacking (`M4`) does not outperform standalone Stage-1 spatial DL (`M2`) on primary thresholded segmentation F1/IoU or zero-shot CalFire transfer**, so `M2` remains the strongest thresholded segmenter in this study while `M1` and `M4` serve as reference baselines for tiny-fire sensitivity, commission control, triage, and physics-vs-DL attribution.

---

## 2. Dataset Provenance & Radiometric Contract

All core models operate strictly on shared 3-band native **`20 m`** Sentinel-2 inputs **`(B12, B11, B8A)`** with zero `160 m` block coarsening, discrete `D4` dihedral augmentations only (`0°/90°/180°/270°` + H/V flips), pre-scaling `valid_mask = ∧(dn != 0)` and `sat_swir` extraction, unclipped `float32` L1C reflectance (`max(dn / 10000.0, 0.0)`), and `eps = 1e-8` denominator guards (`ratios ∈ [0.0, 100.0]`).

| Dataset | Role in Protocol | Verified Counts (`dataset_manifest.csv`) | Radiometry & Mask Contract |
|---|---|---|---|
| **Fusioka Sentinel-2** (*IEEE J-STARS* 2024) | Primary 5-fold development CV & `22-vs-4` macro holdout | `12,584` patches (`11,983` `max > 0`, `11,978` jointly valid across 3 core bands), `26` MGRS tiles, `24` clusters, `19,274` fire px across `741,372,707` valid px (`387` positive patches; `4` zero-fire tiles) | `uint16` L1C; `sat_swir`: `dn_B11==65535 \| dn_B12==65535 \| (R_B11>=1.0 & R_B12>=1.0)` (`2,835` sat px); `83,332,317` nodata px masked |
| **Fusioka Seamlines** (*IEEE GRSL* 2024) | Held-out OOD commission audit (zero fine-tuning) | `1,278` patches (`83,623,905` valid px, `131,103` nodata px, `716` sat px, `0` GT fire px) | `uint16` L1C; evaluated across all `1,278` patches for FP rates & connected-component noise |
| **CalFire S2-25Fires** (*Data in Brief* 2026) | Held-out zero-shot transfer (never mixed in training) | `2,148` total chips (`432` designated test chips across `Slater`, `Hopkins`, `Windy`, `CALDWELL` = `113,245,630` valid px; **`233` analyst-reviewed test chips** = `55` hand-pos, `178` hand-neg, `1,008` components) | `uint8` stretched L2A mapped via `[0..0.60, 0..0.50, 0..0.45]`; `uint8==255` saturation; `ignore==255` masked (`578` test px); **rule-mask pixel agreement strictly separated from `233`-chip/component analyst review** |

The 24-cluster 5-fold manifest (`outputs/tables/split_audit_fusioka_24c_5f_seed42_v1.json`) keeps `{T52WES, T52VFQ}` (`C_SIBERIA_52`, `223.05 km`) locked in Fold 4 and `{T39TWN, T39UXT}` (`C_CASPIAN_39`, `509.83 km`, shared swath `20200823T072619`) locked in Fold 0, with zero train/test cluster overlap (`0` overlaps) and zero NaN/Inf across raw patches (`data/active_fire_registry.db`) and fold-isolated Parquets (`1,211.1 MB < 2,048 MB`).

---

## 3. Architecture, `D-09` Baseline Freeze & Phases B–C Selection Audit

```text
Sentinel-2 (B12, B11, B8A) at native 20 m
   ├── B_RULES: Kato, Liu, Murphy, Voting, Intersection [hash d213602c8df6458c]
   ├── M1 (13 feats): 8 SWIR physics + 5 15×15 local contrast/edges → LGBM / XGB [hash 359f46fe4ef5c9cd]
   └── M2: 3-band ResNet18-UNet (Focal-Tversky, D4) [hash 834683611a2a081d]
            │  (5 dl_spatial feats: inner-cluster 4-fold OOF for outer_train; 4-model mean for test/OOD)
            ▼
       M4 (18 feats): M2 dl_spatial + M1 SWIR physics & texture → LGBM / XGB [hash 868103e4df50e0e0]
            ├── M5a: Non-empty 3-way Conformal Triage ({0}, {0,1} Review, {1}) on nested_v2 [hash 6ff30bfae6e2380c]
            └── M5b: Disentangled 3-Group TreeSHAP (log-odds atol ≤ 1e-4) + LOGO ΔAP (M1 vs. M4)
```

- **Protocol Decisions `D-07`–`D-09` & Feature-Generation Distinction:** Stage-2 GBDTs use `20:1` Horvitz-Thompson stratum weighting (`D-03`), `100`-round early-stopping warmup (`D-07`), and `1,900`-point `[0.05, 0.9999]` inner-OOF weighted scene-macro F1 threshold selection (`D-09`). M4 training Parquets use single held-out inner-fold M2 OOF predictions, while outer-test/OOD inference uses the 4-model inner-fold M2 ensemble mean (explicitly tracked in provenance).
- **Phases B–C Ablation Audit (`D-10`–`D-17`, Zero Candidates Adopted):** After fixing a zero-fire inclusion discrepancy in an exploratory B/C sweep helper (`D-17`), recomputing all Phase B (`B1` threshold rerun, `B2` checkpoint criterion `+0.0032`, `B3` `bce_plus_dice` hash `8abde764c98def20` `+0.0027`, `B4` epoch check, `B5` `2×` tiny oversampling `+0.0103`) and Phase C inner-only ablations (`C1` sampling freq max `+0.0056`, `C2a`/`C2b` sample/val weighting max `+0.0113` failing AP guardrails, `C3` `reg_lambda` failing guardrails, `C4` calibration `cal_none` won all 4 learners) showed **no candidate passed the pre-registered `>= +0.020` inner `oof_ht_scene_macro_f1` bar and AP guardrails**. Therefore, **`D-09` was retained unchanged**.
- **Exploratory & Pilot Boundaries:** Earlier pre-fix Stage B outer outputs in `outputs/tables/experiments/` carry `EXPLORATORY_STAGE_B_NOTICE.md` under the retired sweep metric and are excluded from model selection. `C5` (`C5_M2_FEATURE_MISMATCH`) remains bounded strictly as a **Fold 0 / inner-fold 0 pilot** (`69,828` held-out pixels, `4,307` `fire_pos`; `dl_logit` +`5.851` mean shift between 4-model ensemble and single-model OOF on `fire_pos`, downstream M4 `mae_p <= 9.84 × 10⁻⁵`). Optional `B_DAFDM` was omitted (`not_implemented_optional_baseline`).

---

## 4. Primary Five-Fold Results (`Fusioka S2`, Development CV Estimates)

All learned models and classical rules were scored identically across `741,372,707` valid pixels (`19,274` GT fire pixels; `D-04`/`D-07`/`D-09` metric contract `v1.0`). Because prior pre-`D-09` outer-fold outputs were inspected before `D-09`, treat these scores as **development CV estimates**.

| Model | Hash | Precision | Recall | Fold-Mean Micro F1 ± SD | Fold-Mean IoU | Scene-Macro F1 ± SD | Fold-Mean AP ± SD | Pooled F1 | Pooled IoU | Tiny (`1–2 px`) IoU | Zero-Fire FP Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule: Kato | `d213602c` | 0.9699 | 0.2351 | 0.3735 ± 0.1008 | 0.2332 | 0.2788 ± 0.0369 | — | 0.3908 | 0.2428 | 0.0135 | `5.39e-7` |
| Rule: Liu | `d213602c` | 0.5543 | 0.7997 | 0.6459 ± 0.1011 | 0.4835 | 0.5984 ± 0.1014 | — | 0.6482 | 0.4795 | 0.1314 | `2.88e-5` |
| Rule: Murphy | `d213602c` | 0.6520 | 0.8276 | 0.7220 ± 0.1067 | 0.5733 | 0.6309 ± 0.0809 | — | 0.7371 | 0.5837 | 0.1757 | `3.82e-6` |
| Rule: Voting | `d213602c` | 0.6661 | 0.7927 | 0.7171 ± 0.1140 | 0.5685 | 0.6247 ± 0.0963 | — | 0.7317 | 0.5769 | 0.1788 | `2.90e-6` |
| Rule: Intersect | `d213602c` | **0.9794** | 0.2195 | 0.3541 ± 0.0980 | 0.2184 | 0.2628 ± 0.0374 | — | 0.3711 | 0.2278 | 0.0134 | `1.33e-7` |
| **M1 LightGBM** | `359f46fe` | 0.6245 | **0.8732** | 0.6898 ± 0.1468 | 0.5429 | 0.6361 ± 0.1038 | 0.8117 ± 0.1079 | 0.6737 | 0.5079 | 0.1726 | `6.53e-6` |
| **M1 XGBoost** | `359f46fe` | 0.6011 | 0.8249 | 0.6555 ± 0.1533 | 0.5039 | 0.6197 ± 0.1024 | 0.8104 ± 0.0978 | 0.6276 | 0.4573 | 0.1355 | `5.92e-6` |
| **M2 ResNet18-UNet** | `83468361` | 0.8436 | 0.7661 | **0.7868 ± 0.1250** | **0.6615** | **0.6691 ± 0.0302** | 0.8364 ± 0.1353 | **0.8144** | **0.6870** | 0.1556 | **`1.41e-7`** |
| **M4 LightGBM** | `868103e4` | 0.6282 | 0.8535 | 0.6788 ± 0.1336 | 0.5261 | 0.6119 ± 0.1215 | 0.8149 ± 0.1462 | 0.6631 | 0.4960 | 0.1814 | `3.72e-6` |
| **M4 XGBoost** | `868103e4` | 0.6260 | 0.8598 | 0.6986 ± 0.0738 | 0.5407 | 0.6249 ± 0.1114 | **0.8571 ± 0.0773** | 0.7037 | 0.5428 | **0.1827** | `2.00e-6` |

- **Thresholds & Tree Counts (`D-09` vs `D-04`):** `M2` selected fold thresholds `[0.74, 0.95, 0.945, 0.905, 0.82]` (`0.872` mean). Under `D-09`, `M1` selected mean thresholds `0.9920` (`298.0` trees, LGBM) / `0.9885` (`239.4` trees, XGB); `M4` selected `0.9866` (`239.0` trees, LGBM) / `0.9922` (`230.8` trees, XGB).
- **Size-Stratified Trade-off:** `M2` dominates large (`> 10 px`) and medium (`3–10 px`) fires (fold-mean IoU `0.7574` and `0.4511`; `pooled` `0.7885` and `0.4424`). By contrast, `M4` XGBoost (`0.1827` tiny IoU, `0.5534` pooled tiny recall) and `M4` LightGBM (`0.1814` tiny IoU, `0.5789` pooled tiny recall) improve over `M2` on average single/double-pixel (`1–2 px`) IoU (`0.1556`) and tiny recall (`0.2201` pooled) via native-`20 m` SWIR physics cues, while incurring higher background FP counts (`12,067` / `14,655` vs. `2,902`).

![Phase 3 primary CV comparison](figures/phase3_primary_cv_comparison.png)
![Phase 3 size-stratified and fold-variability results](figures/phase3_size_stratified_and_fold_variability.png)

---

## 5. Macro-Regional `>= 1,000 km` Sensitivity Analysis (South America Holdout)

Executed **once** after freezing `D-09` (`outputs/tables/macro_regional_summary.csv`, `macro_regional_provenance.json`):
- **Geographic separation:** `min_haversine_km = 5,873.47 km >= 1,000 km`.
- **Partition membership:**
  - **Training region (`20` clusters, `22` tiles, `10,287` valid patches, `636,459,927` valid px, `14,920` fire px):** `T12TUQ`, `T16SCD`, `T21WXU`, `T30PYB`, `T30SUG`, `T30UYC`, `T35ULR`, `T36LWL`, `T37MCM`, `T37TEN`, `T38SPA`, `T39TWN`, `T39UXT`, `T43TGH`, `T43VED`, `T47RPJ`, `T49WFM`, `T50TLK`, `T52LFL`, `T52VFQ`, `T52WES`, `T55HGV`. Train-region normalization (`B12, B11, B8A`): mean `[0.17212, 0.25074, 0.30647]`, std `[0.12756, 0.14956, 0.17407]`.
  - **Holdout region (`4` South America clusters/tiles, `1,936` total / `1,691` valid patches, `104,912,780` valid px, `4,354` fire px):** `T19FDA` (`0` fire px, zero-fire), `T20JQR` (`401` fire px), `T21LVK` (`3,662` fire px), `T22MEA` (`291` fire px). All fitting, inner-4-fold M2 OOF, `20:1` sampling, tree tuning, and threshold search remained confined inside the 22-tile training region.

| Model | Hash | Trees / `tau*` | Precision | Recall | Micro F1 | Micro IoU | Scene-Macro F1 | AP | Tiny (`1–2 px`) IoU | `T19FDA` Zero-Fire FP |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Rule: Kato | `d213602c` | — | **0.9862** | 0.3121 | 0.4742 | 0.3108 | 0.4158 | — | 0.0545 | `0` (`0.0`) |
| Rule: Liu | `d213602c` | — | 0.6597 | 0.8020 | 0.7240 | 0.5673 | 0.6647 | — | 0.1577 | `26` (`8.88e-7`) |
| Rule: Murphy | `d213602c` | — | 0.7249 | 0.8695 | 0.7906 | 0.6538 | 0.7187 | — | 0.1770 | `10` (`3.42e-7`) |
| Rule: Voting | `d213602c` | — | 0.7153 | 0.8165 | 0.7625 | 0.6162 | 0.7055 | — | 0.1749 | `10` (`3.42e-7`) |
| Rule: Intersect | `d213602c` | — | 0.9848 | 0.2832 | 0.4399 | 0.2820 | 0.3909 | — | 0.0545 | `0` (`0.0`) |
| **M2 ResNet18-UNet** | `83468361` | `tau*=0.935` | 0.9038 | 0.8980 | **0.9009** | **0.8197** | **0.7982** | **0.9507** | 0.1965 | **`0` (`0.0`)** |
| **M1 LightGBM** | `359f46fe` | `167` / `0.9924` | 0.8534 | 0.7797 | 0.8149 | 0.6877 | 0.7540 | 0.8748 | 0.2825 | `1` (`3.42e-8`) |
| **M1 XGBoost** | `359f46fe` | `287` / `0.9984` | 0.8677 | 0.7986 | 0.8317 | 0.7119 | 0.7659 | 0.9057 | 0.2626 | **`0` (`0.0`)** |
| **M4 LightGBM** | `868103e4` | `150` / `0.9889` | 0.8186 | 0.8870 | 0.8514 | 0.7413 | 0.7564 | 0.8526 | **0.2842** | **`0` (`0.0`)** |
| **M4 XGBoost** | `868103e4` | `296` / `0.9964` | 0.7794 | **0.9022** | 0.8363 | 0.7186 | 0.7376 | 0.8986 | 0.2294 (`rec=0.7429`) | `5` (`1.71e-7`) |

**Holdout limitations:** This test covers only `4` South America MGRS tiles (`3` fire-bearing, `1` zero-fire), with `T19FDA` and `T20JQR` sharing swath `20200827T141049`, and `T21LVK` dominating positive fire count (`3,662 / 4,354` px). It validates cross-continental robustness qualitatively as a sensitivity check and was not used to adjust any model or threshold.

![Phase D macro-regional sensitivity comparison](figures/phase_d_macro_regional_comparison.png)

---

## 6. Zero-Shot External Evaluation (`Seamlines` & `CalFire`)

All 25 frozen Phase 3 fold checkpoints and exact `D-09` thresholds (`max |Δtau| = 0.0`) were verified cleanly against `outputs/tables/phase4_provenance.json` without refitting or recalibration.

### 6.1 Fusioka Seamlines OOD Commission (`1,278` Patches, `83,623,905` Valid Pixels)

| Model | Mean FP Pixels / Fold | Mean FP Rate (`± SD`) | FP per `1M` Valid px | Mean FP Patches (`/ 1,278`) | Mean Sat FP px |
|---|---:|---:|---:|---:|---:|
| Rule: Intersection (`d213602c`) | 8.0 | `9.57 × 10⁻⁸` | 0.10 | 7.0 | 0.0 |
| Rule: Kato (`d213602c`) | 12.0 | `1.43 × 10⁻⁷` | 0.14 | 9.0 | 0.0 |
| **M2 ResNet18-UNet (`83468361`)** | **88.6 ± 30.5** | **`1.06 × 10⁻⁶ ± 3.65 × 10⁻⁷`** | **1.06** | **15.8** | **0.0** |
| **M4 XGBoost (`868103e4`)** | 1,071.6 ± 929.7 | `1.28 × 10⁻⁵ ± 1.11 × 10⁻⁵` | 12.81 | 210.4 | 0.4 |
| **M4 LightGBM (`868103e4`)** | 1,401.2 ± 1,026.7 | `1.68 × 10⁻⁵ ± 1.23 × 10⁻⁵` | 16.76 | 236.8 | 1.0 |
| **M1 XGBoost (`359f46fe`)** | 2,282.2 ± 2,312.2 | `2.73 × 10⁻⁵ ± 2.76 × 10⁻⁵` | 27.29 | 475.8 | 0.4 |
| **M1 LightGBM (`359f46fe`)** | 2,732.6 ± 2,274.8 | `3.27 × 10⁻⁵ ± 2.72 × 10⁻⁵` | 32.68 | 566.0 | 1.0 |
| Rule: Voting / Murphy / Liu (`d213602c`) | 2,694 / 3,094 / 5,675 | `3.22e-5` / `3.70e-5` / `6.79e-5` | 32.2 / 37.0 / 67.9 | 667 / 677 / 1,278 | 0.0 |

`M2` suppresses Seamlines sensor-edge false positives by ~`12×–16×` relative to `M4` and ~`26×–31×` relative to `M1`, while `M4` cuts commission by `~2×` relative to `M1`. Because Seamlines has zero positive labels, this evaluates OOD commission only.

### 6.2 CalFire `S2-25Fires` (Rule-Mask vs. Analyst-Review Kept Separate)

`CalFire` maps stretched `uint8` L2A pixels (`[0..0.60, 0..0.50, 0..0.45]`) and keeps two fundamentally different reference tracks completely separate:

| Model | Rule-Mask F1 (`432` Test Chips) | Rule-Mask IoU | Rule-Mask AP | Sat Rule-Mask F1 | Analyst Chip Agreement (`233` Chips) | Analyst Chip F1 (`55+ / 178-`) | Analyst Component Agreement (`1,008` Comp.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M2 ResNet18-UNet** | **0.6773 ± 0.0566** | **0.5141** | **0.7654** | **0.7353** | **0.8567 ± 0.0262** | **0.7615** | **0.8437 ± 0.0389** |
| **M4 LightGBM** | 0.6274 ± 0.0914 | 0.4622 | 0.7174 | 0.7229 | 0.6601 ± 0.1890 | 0.6072 | 0.6759 ± 0.1708 |
| **M4 XGBoost** | 0.5850 ± 0.1954 | 0.4331 | 0.7417 | 0.6502 | 0.6137 ± 0.1655 | 0.5698 | 0.5650 ± 0.2418 |
| **M1 LightGBM** | 0.5073 ± 0.2210 | 0.3622 | 0.7185 | 0.5597 | 0.6455 ± 0.1702 | 0.5909 | 0.5815 ± 0.2596 |
| **M1 XGBoost** | 0.4501 ± 0.2227 | 0.3128 | 0.6759 | 0.4496 | 0.6936 ± 0.1949 | 0.6349 | 0.5786 ± 0.2918 |
| Distributed Rule Mask | *(1.0000 ref)* | *(1.0000 ref)* | — | — | 0.8970 | 0.8182 | 0.7388 |

Rule-mask F1 reflects pixel agreement against the distributed hotmap SWIR heuristic across `113,245,630` valid pixels (`71,451` heuristic fire px; `55,433` SWIR-saturated), not human pixel truth. Analyst agreement reflects only the reviewed `233`-chip subset (`chip recall = 0.967–1.000` across learned models vs. `0.369–0.591` unconfirmed positive chip rate).

![Phase 4 Seamlines commission and CalFire transfer](figures/phase4_seamlines_commission_and_calfire_transfer.png)
![Phase 4 CalFire incident and saturation diagnostics](figures/phase4_calfire_incident_and_saturation_diagnostics.png)

---

## 7. Phase 5 — Refreshed Empirical Non-Empty Conformal Triage (`M5a`)

Following `D-08` (`quantile_method = "higher"`, `cfg_m5 = 6ff30bfae6e2380c`), `M5a` was rebuilt cleanly across all five folds (`nested_v2` under frozen `D-09` `M2 = 834683611a2a081d` and `M4 = 868103e4df50e0e0`, verified by `conformal --audit-only --source clean_nested_v2` across `591.9M–607.2M` valid `outer_train` pixels per fold, zero leakage). Empty boundary predictions (`∅`) are deterministically routed to `{0, 1}` Review so **`empty_fraction == 0.0` across all 120 `conformal_audit` rows**.

**Model-package distinction (`nested_v2` vs. Phase 3 `D-09`):** `M5a` uses the separate `nested_v2` fixed-40-epoch nested `M4` rebuild (`micro F1 = 0.7786` LGBM / `0.6858` XGB; `AP = 0.8599` / `0.8441`, `outputs/tables/m5_clean_v2/nested_v2_vs_baseline_comparison.csv`) rather than the Phase 3 early-stopped `D-09` `M4` checkpoints used in Phases 3, 4, and 6 (`0.6788` / `0.6986`). These packages must not be conflated.

| Dataset / Track (`pixel_20m` or Analyst) | Model (`nested_v2`) | Mode (`α`) | Empirical Coverage | Empirical Fire Coverage | `{0}` Safe Fraction | `{0,1}` Review (`= Raw Empty`) | `{1}` Fire Fraction | Mean Set Size | Empty Fraction |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fusioka CV (`pixel_20m`) | `M4 LightGBM` | `marginal (0.05 / 0.10)` | `0.999994` | `0.999953` | `0.5943 ± 0.5426` | `0.4057 ± 0.5426` | `1.48e-5` | `1.4057` | **`0.0`** |
| Fusioka CV (`pixel_20m`) | `M4 LightGBM` | `mondrian (0.05 / 0.10)` | `0.999966 / 0.999978` | `0.999953` | `0.5943 ± 0.5426` | `0.4057 / 0.4057` | `5.57e-5 / 3.76e-5` | `1.4057` | **`0.0`** |
| Fusioka CV (`pixel_20m`) | `M4 XGBoost` | `marginal (0.05 / 0.10)` | `0.9999997` | `0.999933` | `0.7861 / 0.7770` | `0.2139 / 0.2230` | `3.73e-6` | `1.2139 / 1.2230` | **`0.0`** |
| Fusioka CV (`pixel_20m`) | `M4 XGBoost` | `mondrian (0.05 / 0.10)` | `0.999965 / 0.999978` | `0.999933` | `0.7861 / 0.7770` | `0.2138 / 0.2230` | `5.92e-5 / 4.62e-5` | `1.2138 / 1.2230` | **`0.0`** |
| Fusioka CV (`patch_256` / `macro`) | Both (`M4`) | `all` | `0.99996–0.9999996` | `0.99950–0.99997` | `0.594–0.788` | `0.212–0.406` | `≤ 5.8e-5` | `1.212–1.406` | **`0.0`** |
| Seamlines (`pixel_20m`) | `M4 LGBM / XGB` | `mondrian (0.05)` | *(no human GT)* | — | `0.5982 / 0.7923` | `0.4018 / 0.2077` | `3.49e-5 / 3.68e-5` | `1.4018 / 1.2077` | **`0.0`** |
| CalFire Rule Mask (`pixel_20m`) | `M4 LGBM / XGB` | `mondrian (0.05)` | `0.9974 / 0.9969` | `0.9998 / 0.99996` | `0.5339 / 0.7046` | `0.4630 / 0.2917` | `0.0031 / 0.0037` | `1.4630 / 1.2917` | **`0.0`** |

- **Operational triage takeaway & disclaimer:** Across `patch_256` Fusioka chips (`mondrian α = 0.05`), `77.1%` (`LGBM`) and `85.8%` (`XGB`) trigger review and `12.6%` / `13.7%` emit `{1}` confident fire (`raw_empty_rate = 1.000` on Folds 2/3 for `LGBM` and Fold 2 for `XGB`, where unscaled background `1 - p` exceeds small `q_hat_0`). On CalFire `233`-chip analyst review, **`{1 or Review}` catches `100%` of the 55 hand-positive chips (`recall = 1.0`)**, but `99.6%–99.9%` of hand-negative chips trigger `{0,1}` review escalation (`all_safe` negative specificity `0.0045` / `0.0011`; `{1}` chip agreement `0.5348–0.8266`, `{1}` F1 `0.2599–0.5544`). **No finite-sample coverage guarantee (spatial pixel correlation) or out-of-region distribution-shift guarantee is claimed** (`coverage_claim = empirical_only_spatial_dependence`).

![Phase 5 M5a triage diagnostics](figures/phase5_m5a_triage_diagnostics.png)

---

## 8. Phase 6 — Refreshed `M5b` Disentangled `TreeSHAP` & LOGO Ablation

Refreshed directly on the frozen **`D-09` Phase 3 `M1` (`359f46fe4ef5c9cd`) and `M4` (`868103e4df50e0e0`) checkpoints** (`outputs/tables/phase6_m5b_provenance.json`, `completed_at = 2026-12-13T08:25:19Z`; note its embedded informational `m5a_clean_rebuild_package` metadata block reflects the earlier `nested_v2` snapshot on disk prior to `M5a` finalization, without touching `M5b` models or data):
- **Additivity audit (`tree_path_dependent`, raw log-odds):** Evaluated on `16,853` (`M1 LGBM`), `17,131` (`M1 XGB`), `16,725` (`M4 LGBM`), and `16,616` (`M4 XGB`) stratified held-out pixels. All `80/80` checks passed `atol = 1e-4` with global max absolute residual **`9.800 × 10⁻⁶`**.
- **Pure-physics `M1` vs. hybrid `M4` attribution shares (`all_stratified_samples`):**
  - **M1 LightGBM / XGBoost (`dl_spatial = N/A`):** `swir_physics` carries **`71.41% ± 4.64%`** / **`69.76% ± 4.42%`**, and `local_contrast_texture` carries **`28.59%`** / **`30.24%`**.
  - **M4 LightGBM / XGBoost:** `dl_spatial` carries **`50.59%`** / **`47.85%`** (`p_dl_9x9_max` leads at `41.43%` / `36.20%` overall), while `swir_physics` (`28.23%` / `29.46%`) and `local_contrast_texture` (`21.18%` / `22.69%`) retain `49.4%–52.2%` combined attribution (`swir_nir_diff_12_8a` `11.20%` / `11.05%`, `ratio_12_8a_local_contrast_15x15` `7.71%` / `7.27%`).
- **Collinearity disclosure:** Cross-group `VIF` reaches `7.51` on `fusioka_cv_test` (`R² = 0.867` predicting `dl_logit` from the 13 SWIR/texture features) and `8.70` on sampled `outer_train` (`p_dl_3x3_mean`), meaning `TreeSHAP` splits marginal credit across correlated spatial-DL and SWIR/contrast predictors.

### Five-Fold Retrained Leave-One-Group-Out (LOGO) Impacts (`ablated - base`)

| Base Model (`D-09`) | Removed Group | Base AP | Ablated AP | `ΔAP` Mean (`± SD`) | `ΔMicro F1` Mean | `ΔTiny (1–2 px) IoU` | Interpretation |
|---|---|---:|---:|---:|---:|---:|---|
| `M1 LightGBM` | `swir_physics` | `0.8117` | `0.7623` | **`−0.0494 ± 0.1307`** | `−0.0618` | `−0.0569` | Pure-physics ranking and tiny cores depend heavily on `swir_physics` |
| `M1 LightGBM` | `local_contrast_texture` | `0.8117` | `0.8217` | `+0.0101 ± 0.0709` | `+0.0288` | `−0.0040` | Texture adds tiny-core detail but slightly hurts `M1` mean F1/AP |
| `M1 XGBoost` | `swir_physics` | `0.8104` | `0.7784` | **`−0.0320 ± 0.0205`** | `−0.0369` | `−0.0168` | Consistent unique drop across folds when removing `swir_physics` |
| `M1 XGBoost` | `local_contrast_texture` | `0.8104` | `0.8167` | `+0.0063 ± 0.0367` | `+0.0489` | `+0.0307` | Removing texture improves `M1 XGBoost` thresholds & tiny IoU |
| `M4 LightGBM` | `dl_spatial` | `0.8149` | `0.8117` | `−0.0032 ± 0.0711` | `+0.0110` | `−0.0088` | Under `D-09`, `M4 LGBM` tiny IoU drops without DL, while mean F1 is near `M1` |
| `M4 LightGBM` | `swir_physics` | `0.8149` | `0.8205` | `+0.0055 ± 0.0578` | `+0.0059` | `+0.0053` | Correlated `dl_spatial` + texture largely compensate for SWIR in `M4 LGBM` |
| `M4 LightGBM` | `local_contrast_texture` | `0.8149` | `0.7999` | **`−0.0150 ± 0.0276`** | `−0.0146` | **`−0.0211`** | Removing texture consistently lowers `M4 LightGBM` AP, F1, and tiny IoU |
| `M4 XGBoost` | `dl_spatial` | `0.8571` | `0.7954` | **`−0.0617 ± 0.0417`** | **`−0.0513`** | **`−0.0388`** | Largest unique group contribution: `dl_spatial` drives `M4 XGBoost` AP/F1/tiny IoU |
| `M4 XGBoost` | `swir_physics` | `0.8571` | `0.8427` | **`−0.0144 ± 0.0427`** | `−0.0368` | `+0.0090` | `swir_physics` retains positive unique AP & F1 signal even with `dl_spatial` |
| `M4 XGBoost` | `local_contrast_texture` | `0.8571` | `0.8746` | `+0.0175 ± 0.0610` | `−0.0102` | `+0.0080` | Texture hurts `M4 XGBoost` AP mean slightly, unlike `M4 LightGBM` |

![Phase 6 TreeSHAP M1 and M4 comparison](figures/phase6_m5b_treeshap_m1_vs_m4.png)
![Phase 6 LOGO ablation and collinearity diagnostics](figures/phase6_m5b_logo_ablation_and_collinearity.png)

---

## 9. Comparison With Published Reference Context & Limitations

- **Fusioka et al. (*IEEE GRSL* 2024):** Reported `88.4 ± 3%` F1 and `79.3 ± 5%` mIoU with Landsat-pretrained/Sentinel-fine-tuned U-Net using patch-level random CV (without 24-cluster geographic isolation). Our ImageNet-initialized 3-band `M2` (`78.68%` development fold-mean F1, `81.44%` pooled F1) operates under strict `24`-cluster spatial holdout and ImageNet initialization; those two differences are not decomposed numerically.
- **Gao et al. (*IEEE J-STARS* 2025, DAFDM):** Reported `93.21%` F1 / `87.28%` IoU on Landsat-8 data. Different sensor, labels, and split protocol; optional local `B_DAFDM` is excluded/unimplemented (`not_implemented_optional_baseline`) and not claimed as a reproduced score.

### Key Scientific & Protocol Limitations

1. **Development CV disclosure:** Five-fold Fusioka CV metrics under `D-09` are development estimates because prior outer-fold scores were inspected prior to grid expansion (`[0.05, 0.9999]`), even though `D-09` was subsequently retained without re-selection under `D-17`.
2. **Macro-regional single-holdout scope:** Covers only `4` South America tiles with shared-swath coupling (`T19FDA`/`T20JQR`). It provides directional reassurance, not a multi-continent statistical guarantee.
3. **OOF vs. 4-model ensemble shift (`C5` pilot):** `M4` trains on single-model inner-fold M2 OOF features but infers on 4-model ensemble means; Fold-0/inner-0 pilot quantified `+5.851` `dl_logit` shift on positives (`<= 9.84 × 10⁻⁵` downstream probability shift).
4. **Conformal package difference & review volume:** `M5a` evaluates `nested_v2` `M4` (not `phase3_gbdt` checkpoints) and triggers high `{0,1}` review volume under Folds `2–3` and CalFire distribution shift (`empty_fraction = 0.0` by construction; no finite-sample or OOD coverage guarantee).
5. **Learner-dependent texture effects:** Removing `local_contrast_texture` helps `M4 XGBoost` AP (`+0.0175`) and `M1` micro F1 while hurting `M4 LightGBM` (`−0.0150` AP, `−0.0211` tiny IoU), so feature pruning is non-universal.

---

## 10. Verification & Artifact Locations

- Curated tables and provenance live in [`tables/`](tables/README.md) (`44` synced CSV/JSON files) and plots in [`figures/`](figures/README.md) (`8` synced PNG figures).
- Raw source files (`outputs/tables/`, `outputs/figures/`, `outputs/checkpoints/`, `outputs/predictions/`, `data/features/`, `data/active_fire_registry.db`) pass all dataset-count, zero-leakage, NaN/Inf, `M5a`/`M5b` audit gates, storage budgets (`outputs/ < 200 MB`, `outputs/logs/ < 5 MB`, `data/features/ < 2 GB`), registry checks (`0` stale `running` rows), and the full `pytest` + `git diff --check` suite closed out at Phase D.
