# SEN2FIRE — One Prompt for Each Project Phase

Each section below is a **standalone prompt** aligned 1-to-1 with [novelty.md](novelty.md), [exact_implementation.md](exact_implementation.md), `configs/*.yaml`, and `docs/*.md`. Copy and use only the prompt for the phase you want to execute.

---

## Phase 1 — Project Setup and Dataset Audit (`Local CPU`)

````text
Act as the lead research engineer for the SEN2FIRE project: “Unconfounded Optical–Tabular Hybrid Learning with Support-Aware Split Conformal Uncertainty and Grouped TreeSHAP for Multi-Sensor Satellite Wildfire Detection.” Complete Phase 1: project setup, source-data integrity, and dataset audit on Local CPU. Work end-to-end and do not report the phase complete unless its acceptance gate passes.

START BY READING
Read AGENTS.md, exact_implementation.md, docs/DATABASE_AND_DATA_SPEC.md, docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md, and docs/CLEANUP_AND_MAINTENANCE.md before changing files, downloading data, or running pipelines. Treat existing files and workspace state as authoritative evidence. Keep all documentation code-free. Do not modify or delete papers/, EXTRA_RESEARCH/, Selected_11_Research_Papers/*.pdf, metadata/papers_catalog.json, or metadata/papers_summary.csv.

PHASE OBJECTIVE
Validate the Phase 0 foundation, acquire/validate SEN2FIRE and Baseline_code.zip, audit every patch via streaming, and populate the SQLite registry and train-only normalization statistics.

REQUIRED WORK
1. Inspect the repository, Python runtime, hardware preflight (`src/utils/preflight.py` using `vram_free_gb` and `cpu_tabular_uq`), Git/ignore state, RAM, and free disk (`>= 20 GB` before Zenodo download).
2. Validate `.gitignore`, `configs/*.yaml`, `src/`, `tests/`, `outputs/`, and initialize `data/sen2fire_registry.db` (`PRAGMA foreign_keys = ON`, `normalization_stats` incl. `p25/p50/p75`, `experiment_runs`, and `conformal_audit` supporting `1 km` block counts).
3. Download and verify exact byte sizes and MD5s before extraction: Sen2Fire.zip = 6,346,737,700 bytes, MD5 135be2af2a8577c6deb12cbd7cc76c1a; Baseline_code.zip = 16,373 bytes, MD5 ca9f5ef752e19b0dfcf76eab8413d8db. Extract `scene1`–`scene4` directly under `data/raw/sen2fire/` and baseline files under `data/reference_baseline/`.
4. Stream-audit all 2,466 NPZ files: confirm `train = scene1+scene2 = 1,458 (864+594)`, `val = scene3 = 504 (14×36 → 5,504×13,952)`, `test = scene4 = 504 (21×24 → 8,192×9,344)`. Verify keys, shapes (`image` 12×512×512; `aerosol` & `label` 512×512), binary `{0,1}` labels, finite values, overlap label agreement, and fire ratios (~2.5% / ~3.6% / ~5.8%). Populate `patches`.
5. Verify the band map (`image[8] = B8A 0.865 µm`; `image[9] = B9 0.945 µm`). Compute two-pass `float64` `train`-only normalization statistics (`mean, std >= 1e-6, min_val, max_val, p01, p25, p50, p75, p99`) across `B1–B12` reflectance (`R = max(float32(image)/10000.0, 0.0)`, NO `[0, 1]` upper clipping!) and `B13` S5P aerosol (`computed_from_split='train'`).
6. Add focused `pytest` checks for split isolation, band mapping, finite-value handling, and registry constraints. Delete `Sen2Fire.zip` and `Baseline_code.zip` immediately after verifying all 2,466 patches.

ACCEPTANCE GATE
Exact counts 1,458/504/504 (2,466 total); zero NaN/Inf flags; zero scene crossing splits; finite `train`-only stats; `.gitignore` valid; `.zip` archives deleted; all tests and cleanup checks pass. State whether Phase 2 is ready and stop.
````

---

## Phase 2 — M0 & Unhandicapped B_DAFDM Baseline Reproduction (`Colab T4 GPU`)

````text
Act as the lead research engineer for SEN2FIRE. Complete Phase 2: build the corrected evaluation harness (`src/eval/`) and custom PyTorch `EFPM_ECA` decoder (`src/models/efpm_eca.py`), and reproduce both `M0` (`Xu et al., 2024`) and our Sentinel-2-adapted IEEE JSTARS journal baseline `B_DAFDM` (`Gao et al., 2025`, `configs/b_dafdm.yaml`) on Google Colab T4 GPU (`gpu_t4_fp16`). Do not start later phases.

FIRST: Read AGENTS.md, exact_implementation.md, docs/PIPELINE_AND_EXPERIMENTS.md, docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md, docs/DATABASE_AND_DATA_SPEC.md, docs/CLEANUP_AND_MAINTENANCE.md, and configs/b_dafdm.yaml. Verify Phase 1 passed. Protect raw data and literature/metadata.

RUNS
1. Reproduce `M0` (`Baseline_code.zip`): `mode=0` (Vanilla B1–B12) and `mode=5` (SWIR+S5P), `baseline_seed=1234`, `num_steps=5000`.
2. Run `B_DAFDM` (`configs/b_dafdm.yaml`) without handicapping it: implement custom PyTorch `EFPM_ECA` (`Conv1D GAP k=3`) because `smp 0.6.0` raises `ValueError` for `efpm_eca`, preserving 5 `VGG16` stages `features[:5]` `[H..H/16]` (`[64,128,256,512,512]` — do NOT drop `64@H`). Evaluate BOTH `canonical_3band` (`[B12, B11, B2]`, identity path `c=3`) and `canonical_3band_plus_s5p` (`[B12, B11, B2, std S5P]`, `1×1 Conv 4→3`), plus optional `aux_indices_plus_s5p` (`+NDVI/NBR` Table VI check), `VGG16` (`weights=null`), `BCE` loss, and `0.50` fixed cutoff. Note explicitly that original DAFDM trained 100 epochs on 161 cleaned 0–255 Landsat-8 patches (5× augmented pre-split, 0.04% test pixels) with 30 m LST, whereas SEN2FIRE lacks TIR/LST and has uncleaned 1 km MOD14A1 labels.

EVALUATION & COMPACT STORAGE (< 200 MB)
- Correct `Train.py`'s `mIoU = np.mean(F1)` and `UnboundLocalError` bugs, and fix `Test.py`'s 1-indexed 64-px border/overlap bugs and `--mode 10` default.
- Build an overlap-averaged mosaic stitcher covering both `scene3` (`5,504×13,952`) and `scene4` (`8,192×9,344`) at `stride=384` before thresholding. Report fire Precision, Recall, F1, Fire IoU, Non-Fire IoU, mIoU, PR-AUC, params, memory, time, and latency.
- Store stitched mosaics as compressed `float16` `.npz` files (never dump 504 raw `512×512` `float32` patch predictions). Log every run to `sen2fire_registry.db`, prune `last.pth` and superseded heavy `M0`/`B_DAFDM` checkpoints after exporting mosaics/metrics so active outputs stay `< 200 MB`.

ACCEPTANCE GATE
Both `M0` variants and `B_DAFDM` (`3-band` + `+S5P`) completed and logged; metrics & mosaic reconstruction `pytest` tests pass; `scene4` never tuned; cleanup & `< 200 MB` active budget pass. State whether Phase 3 is ready and stop.
````

---

## Phase 3 — 160 m Spectral/Frequency Parquet Store & M1 Tabular Baselines (`Local CPU`)

````text
Act as the lead research engineer for SEN2FIRE. Complete Phase 3 on Local CPU (`cpu_tabular_uq`): build the `160 m` (`cell_160m`) spectral/frequency Parquet store and train `M1` pure tabular baselines. Do not start later phases.

READ BEFORE WORK
Read AGENTS.md, exact_implementation.md, docs/DATABASE_AND_DATA_SPEC.md, docs/PIPELINE_AND_EXPERIMENTS.md, configs/m1_tabular.yaml, and configs/m4_hybrid.yaml. Confirm Phase 1 audit passed.

FEATURE ENGINEERING (`cell_160m` ONLY)
Build split-isolated `data/features/train_samples.parquet`, `val_samples.parquet`, and `test_samples.parquet` at `cell_160m` (`16×16` blocks → `32×32 = 1,024` cells/patch; `1,492,992 / 516,096 / 516,096` rows, total `< 2 GB`). Do NOT build `cell_100m`.
Convert optical DN to reflectance `R = max(float32(image)/10000.0, 0.0)` with NO `[0, 1]` upper clipping so active-fire `B12 > 1.0` radiances are preserved. Implement `eps = 1e-8`-guarded:
- `NBR` (`image[7], image[11]`), `NBR2` (`image[10], image[11]`), `NDVI` (`image[7], image[3]`), `NDWI` (`image[2], image[7]`), `Haze_blue_red` (`image[1], image[3]`);
- `BAIS2` wired to `B8A = image[8]`, clipped explicitly to `[-10.0, 10.0]`;
- Canonical reflectance `MIRBI = 10.0 * B12 - 9.8 * B11 + 2.0` on unclipped `R >= 0.0` (omit redundant `CSI = B8/B12`);
- `SWIR_ratio_12_11` & `SWIR_NIR_ratio_12_8` clipped to `[0.0, 100.0]`;
- Reflect-padded `512×512` pixel-grid central-difference `3×3` gradient & 4-neighbor Laplacian energy (`b12_grad_energy`, `b12_laplacian_energy`, `nbr_grad_energy` — noting `B12` is 20 m native resampled to 10 m grid) and `15×15` / `51×51` contexts block-averaged to `160 m`;
- `s5p_aerosol` (raw `B13` UVAI scale untouched by `/10000.` or z-scoring so `train_p50`/`p75` align 1:1) plus `s5p_patch_mean`, `s5p_patch_std`, `s5p_patch_max`, `s5p_local_contrast = s5p_aerosol - s5p_patch_mean`.
Assert zero `NaN`/`Inf` and record zero-denominator counts.

M1 TRAINING & SCORING (NO `scene3` OVERLOADING)
Train `LightGBM` & `XGBoost` (`M1`, `26` features: `swir_thermal` + `burn_interference` + `s5p_aerosol`; strictly exclude `spatial_dl`). Determine `best_n_estimators` (`early_stopping_rounds: 50`) and binary threshold `tau*` strictly via `2-fold` `scene1 ↔ scene2` OOF inside `train` (fixed YAML hyperparameters — do NOT tune on `scene3`), refit on full `train`, `nearest_16x16` upsample `32×32` predictions to `512×512`, save compressed `float16` `scene3`/`scene4` mosaics, evaluate patch + mosaic metrics, and log to `sen2fire_registry.db`.

ACCEPTANCE GATE
Finite Parquet splits (< 2 GB), unclipped `MIRBI` & bounded `BAIS2` verified by `pytest`, `M1` trained/tuned strictly on `train` without `scene3` leakage, completed DB rows, and cleanup pass. State whether Phase 4 is ready and stop.
````

---

## Phase 4 — Optical-Only M2 Lightweight DL & 2-Fold OOF (`Colab T4 GPU`)

````text
Act as the lead research engineer for SEN2FIRE. Complete Phase 4 on Google Colab T4 GPU (`gpu_t4_fp16`): train optical-only `M2` (`12` S2 bands, zero `S5P`), generate leak-free `scene_2fold` OOF training predictions, and export compact artifacts (`< 100 MB`) back locally.

READ BEFORE WORK
Read AGENTS.md, exact_implementation.md, docs/PIPELINE_AND_EXPERIMENTS.md, docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md, and configs/m2_unet.yaml.

MODEL & ANTI-LEAKAGE RULES
- Build `MobileNetV2-UNet` (`in_channels: 12`, `optical_bands_only: true`, strictly NO `S5P` aerosol!) with custom PyTorch `EFPM_ECA` (`src/models/efpm_eca.py` — do NOT pass `"efpm_eca"` to `smp.Unet`) and the exact 8-parameter `Focal + Tversky` compound loss (`0.5 / 0.5`, `float32` reduction with `max(1 - TI, eps)^0.75`). Do NOT implement `with_tv` or `spatial_4fold`.
- Train with `train`-only channel standardization, flip/90°-rot augmentations, and fixed `30`-epoch cosine LR schedule (`select_schedule_without_val_leakage: true`, never early-stopping on `scene3`). Run controlled `without_eca` (`custom_efpm_no_eca`, `use_eca=False`) and `bce_only` ablations.
- Mandatory `scene_2fold` OOF: train Fold 1 (`scene1`) → predict `scene2`; train Fold 2 (`scene2`) → predict `scene1`; then train final `M2` on all `1,458` `train` patches → predict `val` (`scene3`) and `test` (`scene4`). Score `M2` at both `fixed_threshold: 0.50` and `train_oof` `τ*` (tuned from existing `scene_2fold` OOF predictions with zero extra training).
- Extract `11` `spatial_dl` cell features (`p_dl_unet`, raw pre-sigmoid `float32` `dl_logit`, pixel-level `h_dl_entropy` averaged to `16×16` cell, `p_dl_cell_max`, `p_dl_cell_std` [`ddof=0`], reflect-padded `3×3`, `15×15`, `51×51` means/stds [`ddof=0`] aggregated to `32×32` cells) into `m2_cell160m_{train_oof,val,test}.parquet`, save active `M2` `best_model.pth`, and save compressed `float16` `scene3`/`scene4` mosaics. Prune fold checkpoints once OOF Parquet is verified.

ACCEPTANCE GATE
Proof `M2` is optical-only (`12` ch), OOF predictions are genuinely out-of-fold (`scene1 ↔ scene2`), `scene3` never leaked into training/stopping, compressed `float16` mosaics + `m2_cell160m_*.parquet` finite & `< 200 MB`, DB rows & `pytest` pass. State whether Phase 5 (optional) / Phase 6 is ready and stop.
````

---

## Phase 5 — Optional M3 Frozen Galileo-Tiny Ablation (`Colab T4 GPU`)

````text
Act as the lead research engineer for SEN2FIRE. Complete Phase 5 on Google Colab T4 GPU (`gpu_t4_fp16`) as a strictly controlled optional ablation (`M4_core` vs. `M4_with_galileo`). Do not bet core novelty on `M3` and do not start Phase 6.

READ BEFORE WORK
Read AGENTS.md, exact_implementation.md, docs/DATABASE_AND_DATA_SPEC.md, configs/m3_galileo.yaml, and docs/CLEANUP_AND_MAINTENANCE.md.

WEIGHTS & EXACT PREPROCESSING
1. Fetch `single_file_galileo.py` and `config/normalization.json` from GitHub `github.com/nasaharvest/galileo` (NOT HuggingFace) and `models/tiny/{config.json, encoder.pt}` into `data/pretrained/galileo_tiny/`. Omit `decoder.pt`/`target_encoder.pt`/`base`.
2. Pass exact `10`-band sequence `image[[1,2,3,4,5,6,7,8,10,11]]` (`image[8] = B8A`, `image[9]` excluded) in raw DN scale matching `normalization.json` (`~1300–2750`, never `/10000.`). Verify 0-indexed `month` in `single_file_galileo.py` and set `fixed_month: 0` (Jan NSW bushfire peak).
3. Extract tiled features at `tile_size = 64, patch_size = 4` (`P = 4` aligns with Galileo's tested optical S2 segmentation regime; `P = 8` was never tested for segmentation in Galileo), `4×4` average-pooled from `128×128` tokens directly into `32×32` (`160 m`) cells without materializing dense `512×512×192` arrays. Fit `192 → 16` PCA strictly on `train` embeddings (`m3_galileo_pca16_{train,val,test}.parquet`).
4. Train linear/tree probes on `train` (tuning `tau*` on `train` CV), upsample to `512×512`, evaluate `scene4` patch & compressed `float16` mosaic metrics, and log `M3` to `sen2fire_registry.db`.

ACCEPTANCE GATE
Correct `10`-band raw DN & `P=4` preprocessing, `train`-only PCA, finite compact Parquet output, DB log & `pytest` pass. State whether Phase 6 is ready and stop.
````

---

## Phase 6 — M4 Hybrid Fusion & Unconfounded M4_no_s5p Ablation (`Local CPU`)

````text
Act as the lead research engineer for SEN2FIRE. Complete Phase 6 on Local CPU (`cpu_tabular_uq`): train and evaluate `M4_core` (`37` features), paired `M4_no_s5p` (`32` features), and optional `M4_with_galileo` (`53`) / `M4_with_galileo_no_s5p` (`48`) if Phase 5 ran. Do not start Conformal UQ.

READ BEFORE WORK
Read AGENTS.md, exact_implementation.md, docs/DATABASE_AND_DATA_SPEC.md, docs/PIPELINE_AND_EXPERIMENTS.md, configs/m4_hybrid.yaml, and verify Phase 3 & Phase 4 artifacts exist and passed gates.

ASSEMBLY & TRAINING
1. Join `m2_cell160m_*.parquet` (`11` optical-only `spatial_dl` features) onto `data/features/{train,val,test}_samples.parquet` (`26` physics+S5P features) using exact 1-to-1 keys (`patch_id, cell_row, cell_col`). Assert complete spatial coverage and zero `NaN`/`Inf`. Do NOT build `cell_100m` or boundary confidence weighting.
2. Train `LightGBM` & `XGBoost` for **`M4_core`** (`37` features) and paired **`M4_no_s5p`** (`32` features, dropping ONLY the 5-feature `s5p_aerosol` group — 100% unconfounded because `M2` is optical-only!). Also run `M4_with_galileo` (`53`) if `M3` Parquet exists.
3. Determine `best_n_estimators` (`early_stopping_rounds: 50`) and binary threshold `tau*` strictly via `2-fold` `scene1 ↔ scene2` OOF inside `train` (fixed YAML hyperparameters; do NOT peek at `scene3`!), then refit on all `1,458` `train` patches.
4. Upsample `32×32` predictions to `512×512`, save compressed `float16` `scene3` & `scene4` probability mosaics, compute patch + `8,192×9,344` mosaic metrics (`Precision, Recall, F1, Fire IoU, Non-Fire IoU, mIoU, PR-AUC`) and compute efficiency, and log all runs to `sen2fire_registry.db`.

ACCEPTANCE GATE
OOF lineage verified, 1-to-1 joins finite, `scene3` untouched during training/tuning, unconfounded `M4_core` vs `M4_no_s5p` logged with compressed `float16` mosaics (`< 200 MB`), `pytest` & cleanup pass. State whether Phase 7 is ready and stop.
````

---

## Phase 7 — M5a Support-Aware Conformal Risk Audit & Smoke Shift (`Local CPU`)

````text
Act as the lead research engineer for SEN2FIRE. Complete Phase 7 on Local CPU (`cpu_tabular_uq`): calibrate and audit `M5a` Conformal Uncertainty for the top completed `M4` model without using `MAPIE` or overloaded `scene3` data. Do not start SHAP.

READ BEFORE WORK
Read AGENTS.md, exact_implementation.md, docs/PIPELINE_AND_EXPERIMENTS.md, docs/DATABASE_AND_DATA_SPEC.md, and configs/m5_uq_xai.yaml. Confirm `scene3` was untouched by early stopping, hyperparam sweeps, and `tau*`.

CALIBRATION & SHIFT DIAGNOSTIC (VECTORIZED NUMPY — NO MAPIE)
1. Use pure vectorized NumPy `float32` + `bool`-mask (`in_set_0`, `in_set_1`, avoiding Python `set` OOM) `np.quantile(..., method='higher')` directly at `eval_unit='pixel_512'` for `alpha ∈ {0.05, 0.10}` on uncontaminated `scene3`:
   - `eval_level='patch'`: `scene3` `512×512` patches;
   - `eval_level='mosaic'`: overlap-averaged, border-deduplicated `scene3` mosaic (`5,504×13,952`) for both probabilities and `s5p_aerosol`.
2. Run both **Primary Modes**: `marginal_lac` and `mondrian_class_conditional` (`q_hat_0`, `q_hat_1`). Compute explicit **`1 km` `MOD14A1` block support counts** (`effective_blocks_1km = n_dedup_pixels / 10000.0`) alongside raw pixel counts (`min_stratum_blocks_1km = 30` gated strictly on deduplicated `scene3` counts; never use `250` raw pixels!).
3. **Smoke-Regime Audit (`Low vs High S5P` via `train_p50`, plus `train_p75` sensitivity):** Always evaluate `Low S5P` vs `High S5P` empirical/fire coverage & `{0,1}` uncertain fraction on `scene4` as a shift diagnostic (logging into every `conformal_audit` row). Run conditional 4-way `(Class × Smoke)` calibration (`smoke_regime_mondrian`) ONLY if all four deduplicated `scene3` strata satisfy `cal_blocks_1km >= 30` (otherwise mark `four_way_support_sufficient = 0` cleanly).
4. Evaluate valid sets `{∅, {0}, {1}, {0,1}}` on `scene4` patches & `8,192×9,344` mosaic; log all metrics, block counts, and honest distribution-shift / spatial-autocorrelation notes into `conformal_audit`, `outputs/tables/conformal_audit.csv`, and `outputs/figures/conformal_coverage_shift.png`. Never claim out-of-region finite-sample guarantees.

ACCEPTANCE GATE
Pure NumPy calibration used `scene3` only (deduplicated for mosaic), cutoffs from `train` only, `1 km` block support logged, `conformal_audit` + CSV + `pytest` pass. State whether Phase 8 is ready and stop.
````

---

## Phase 8 — M5b Unconfounded 4-Group TreeSHAP & Aerosol Diagnostics (`Local CPU`)

````text
Act as the lead research engineer for SEN2FIRE. Complete Phase 8 on Local CPU (`cpu_tabular_uq`): compute exact 4-Group `TreeSHAP` explanations comparing `M4_core` and `M4_no_s5p` (plus optional `M4_with_galileo` if run). Treat as post-hoc descriptive analysis only.

READ BEFORE WORK
Read AGENTS.md, exact_implementation.md, docs/PIPELINE_AND_EXPERIMENTS.md, and configs/m5_uq_xai.yaml.

EXACT EXPLANATIONS & REPORTING
1. Compute exact `TreeSHAP` (`tree_path_dependent`, log-odds space) for BOTH `LightGBM` and `XGBoost` on a deterministic stratified `scene4` cell sample (`N >= 10,000` balanced across `TP, FP, FN, TN` using each model's `train_oof` `tau*`).
2. Verify per-row log-odds additivity (`base + sum(phi) == raw_margin`) within **`additivity_atol = 1.0e-4`** (accounting for measured `XGBoost` `float32` margin drift `~1.34e-5` at `400+` trees).
3. Assign every active feature exhaustively and disjointly to the 4 groups in `m4_hybrid.yaml` (`spatial_dl`, `swir_thermal`, `burn_interference`, `s5p_aerosol`).
4. Report **BOTH prevalence-weighted global SHAP** (post-stratifying per-stratum means by `w_s = N_s / N_total` to match `scene4`'s true `~5.8%` fire / `94.2%` non-fire rate) **AND per-stratum (`TP, FP, FN, TN`) SHAP** across `M4_core` vs `M4_no_s5p` in `outputs/tables/grouped_shap_summary.csv` and `outputs/figures/grouped_treeshap_summary.png`. Explicitly disclose cross-group monotone collinearity (`swir_nir_ratio_12_8` [`B12/B8`] vs. `nbr`; `b11`/`b12` vs. `nbr2`/`mirbi`) and make zero causal claims.

ACCEPTANCE GATE
Additivity passes at `1e-4` for both LightGBM & XGBoost; exhaustive disjoint 4-group mapping verified; both prevalence-weighted & per-stratum summaries exported; `pytest` & cleanup pass. State whether Phase 9 is ready and stop.
````

---

## Phase 9 — Final Verification, Results Synthesis, and Report (`Local CPU`)

````text
Act as the SEN2FIRE lead research engineer and final scientific auditor. Complete Phase 9 on Local CPU: verify all project gates, finalize tables/figures, enforce `< 200 MB` active output hygiene, and prepare the final evidence-based report.

READ AND INSPECT
Read AGENTS.md, novelty.md, exact_implementation.md, docs/DATABASE_AND_DATA_SPEC.md, docs/PIPELINE_AND_EXPERIMENTS.md, docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md, and docs/CLEANUP_AND_MAINTENANCE.md. Keep documentation code-free and protected literature/metadata untouched.

FINAL AUDIT & DELIVERABLES
1. Verify all 5 AGENTS.md gates with measured workspace evidence (exact `1,458/504/504=2,466` counts, zero NaN/Inf, zero split leakage, optical-only `M2`, uncontaminated `scene3`, completed `experiment_runs` & `conformal_audit`, passing `pytest`).
2. Verify `< 200 MB` active checkpoints/outputs (`float16` compressed `.npz` mosaics, `last.pth`/fold checkpoints pruned, `Sen2Fire.zip` removed, `.gitignore` compliant).
3. Finalize `outputs/tables/` (`ablation_m0_m5.csv`, `efficiency_profile.csv`, `conformal_audit.csv`, `grouped_shap_summary.csv`) and `outputs/figures/` (`scene4_mosaic_comparison.png`, `grouped_treeshap_summary.png`, `conformal_coverage_shift.png`), reconciling every figure and number against `sen2fire_registry.db`.
4. Write the concise final B.Tech thesis report tying every claim strictly to measured tables/runs and stating honest limitations (1 km MOD14A1 label granularity, missing TIR/LST, spatial autocorrelation, `scene3 → scene4` conformal shift, TreeSHAP collinearity). Mark complete ONLY if every mandatory gate passes.
````
