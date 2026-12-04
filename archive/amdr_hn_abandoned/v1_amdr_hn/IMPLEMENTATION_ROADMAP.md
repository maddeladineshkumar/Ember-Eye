# Phased Implementation Roadmap (`IMPLEMENTATION_ROADMAP.md`)

> **Execution Restriction Status:** Documentation redesign is **finalized**. **Do NOT start dataset download, Python Phase 1 coding, or GPU training until Pre-Phase 1 Alignment (`Phase 0.5`) is completed and approved.**

---

## Phase 0.5 — Environment, Dependency & Config Alignment *(Immediate Prerequisite)*

1. **Resolve Host CUDA Runtime (`RTX 4060 6 GB`):**
   - Switch Linux host from `nouveau` to proprietary NVIDIA drivers (`verify nvidia-smi` and `torch.cuda.is_available() == True`), **OR** set up and test the identical Python `3.11` CUDA virtual environment on Windows on the same `RTX 4060` laptop.
2. **Update Dependencies & Environment Tests (Unblock GeoTIFF + `torchmetrics`):**
   - Update `requirements.txt` & `pyproject.toml`: add `rasterio` (or `tifffile` + `imagecodecs`) and `torchmetrics`; remove unused tabular-stacking/SHAP packages (`lightgbm`, `xgboost`, `shap`) if pruning dead dependencies.
   - Update `src/utils/preflight.py` & `tests/test_environment.py`:
     - Replace `test_no_heavy_gis_packages_installed` prohibition on `rasterio` with positive GeoTIFF round-trip verification (`uint16`, `NO_DATA == 0`, `SATURATION == 65535`).
     - Realign `select_hardware_profile` thresholds for local **`RTX 4060 6 GB VRAM`** (`>= 4.0 GB` -> `gpu_rtx4060_fp16`, removing `gpu_t4_min_free_gb >= 12.0` Colab dependency).
     - Replace `SEN2FIRE` assertion checks (`2,466` patches, `B8A=image[8]`, `37` features) with Fusioka S2 (`26` scenes, `12,584` patches, `5`-fold cluster splits, `441` OOD seamline patches).
3. **Replace Legacy YAML Configs (`configs/`):**
   - Archive or replace `configs/{base, m0_baseline, b_dafdm, m1_tabular, m2_unet, m3_galileo, m4_hybrid, m5_uq_xai}.yaml` with clean active-fire configs: `base.yaml`, `m0_rules.yaml`, `m1_weak_baselines.yaml`, `m2_supervised_baselines.yaml`, `m3_amdr_hn.yaml`, `m4_ablations.yaml`.

---

## Phase 1 — Acquisition, Integrity & Mandatory Exploratory Data Analysis (`EDA`) Gate

1. **Data Acquisition (`Google Drive`, `14 GB + 403 MB`):**
   - Download `sentinel2_manual_annotated_croped_and_scene.zip` (`1IiROeFcxoLwSLZrDjstqN7nRxxMcgDa9`) and `seamline_patches.zip` (`1zp2tQ1jCSyw2B2hB5ZquliXGcRq9Sqf_`). Verify zip readability, unpack clean directories under git-ignored `data/raw/fusioka_s2/`, and **delete both `.zip` files immediately** (`< 15 GB` steady-state, well under `120 GB` free).
2. **Mandatory Pre-Training EDA Verification Gate (`Exit Criteria Before Phase 2`):**
   - **Check 1 (`Inventory Parity`):** Confirm exact match to `26` scenes, `12,584` patches (`11,983` non-zero SWIR/NIR), `19,274` `mask1` fire px (`top-4 = 67.87%`).
   - **Check 2 (`Seamline Provenance`):** Inspect filenames & geo-headers inside `seamline_patches.zip` (`441` patches) to confirm whether they belong to `1` or multiple scenes and verify `(B12, B11, B8A)` channel order + `uint16` scaling.
   - **Check 3 (`Detector Saturation & Coverage Audit`):** Compute `Kato`, `Liu`, `Murphy`, `Voting`, and `Intersection` **both** from shipped TIFs (if included in zip) and recomputed with fixed pre-scaling integer `sat == 65535`; measure **per-scene `C` (`Kato`/`V=3`) and `C_sec` (`Murphy ∩ Liu`) coverage across the `18` smaller/medium scenes** strictly on `train_clusters` to calibrate $\tau_{\text{swir}}$ for `C_sec`!
   - **Check 4 (`5`-Fold Cluster Split Generation & Leakage Test`):** Generate deterministic JSON/CSV manifests for all `5` geographic/swath-cluster-disjoint folds + `inner_val_clusters`, verified by `pytest` (`0` tile overlap, `0` cluster-pair splits `T52VFQ/T52WES` or `T39TWN/T39UXT`, `0` seamline train overlap).

---

## Phase 2 — Physical Detectors, Leakage Audit & Baseline Implementations

1. **Evaluation & SQLite Harness (`src/eval/`, `src/data/registry.py`):**
   - Masked `valid_mask` metrics (`Global` & `Scene-Macro` Fire IoU/F1, PR-AUC, `ScaleActiveFire` size bins `<5 / 5–20 / >20`, near-fire `Ring FPR`, OOD `Seamline FPR` & `FP/100 km²`, `ECE`, Brier, `AURC`, `3-seed`, cluster-bootstrap CIs, Wilcoxon test).
2. **Physical Baselines (`M0`) & Literature Leakage Audit:**
   - Reproduce `Kato`, `Liu`, `Murphy`, `Voting`, and `Intersection` across the `5` cluster-disjoint folds and OOD seamlines.
   - Run `ResNet18-UNet` / `DAFDM + ThermalAnomalyBranchPP` under Fusioka's leaked `sentinel_extracted_folds.csv` vs. clean `5`-fold cluster-disjoint splits to quantify exact patch-leakage inflation.
3. **Weak & Supervised Baselines (`M1` & `M2`):**
   - Implement `Voting U-Net`, `Intersection U-Net`, `Soft-Mean U-Net`, `Label-Smoothing Voting`, `Voting + OHEM`, `AIO2/BAKD-style EMA`, plus supervised `SegFormer-B0`, `DAFDM (3-band)`, `DAFDM+IndexBranch`, and `DualSight-Fire`.

---

## Phase 3 — Core `AMDR-HN` Development, Multi-Regime Runs & Full Ablation Sweep

1. **Implement & Unit-Test `AMDR-HN` (`pytest`-Gated):**
   - Verify geodesic distance `d_geo`, `Φ_fire` (`B12 > B11 > B8A`), `C` + `C_sec` fallback, `S_viol -> H_neg`, warmup `w=0` masking on `S_cand`, EMA updates, `H_halo`/`H_swir` separation, and exact FP32 loss numerics (`λ_HN > 1`, `γ_HN <= γ_-`, `D4` geometric invariances).
2. **Execute All 3 Supervision Regimes × 5 Folds × 3 Seeds (`M3`):**
   - **`0`-Manual Weak Supervision** (primary test), **`1`- & `3`-Scene Hybrid**, and **`Full-Manual`** across all `5` folds (`~15–20 min` per 5-fold CV on RTX 4060 `FP16`).
3. **Run Ablations & Supporting Analyses:**
   - Component drop (`AMDR only`, `HN only`, `w/o EMA`, `w/o C_sec`), `r_max ∈ {1, 3, 4, 5}`, `λ_HN` sensitivity, `H_halo / S_viol / H_swir` removal, `log1p(R)` vs. linear `R`, **`3`-band vs. `6`-band Red-Edge (`B5..B12`)**, and Temperature Scaling `T*` + `AURC`.

---

## Phase 4 — Statistical Validation, Paper Tables/Figures & Cleanup Audit

1. Run **Paired Wilcoxon (`n=22`)** and **10,000× Cluster-Block Bootstrap CIs** (`B = 10,000`).
2. Generate visual error-overlay maps (`TP/FP/FN` on small fires & OOD seamline patches), calibration reliability plots, label-efficiency curves (`0`, `1`, `3`, `Full` manual scenes), and summary CSV tables in `outputs/tables/`.
3. Execute [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md) gate (`< 200 MB` active checkpoints/outputs, `.gitignore` verified, full `pytest` green) and finalize paper/thesis manuscript.
