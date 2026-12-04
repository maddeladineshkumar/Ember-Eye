# Gated Implementation Roadmap — AMDR-HN v2

> **Execution Constraint:** Legacy `src/`, `configs/*.yaml`, `requirements.txt`, `pyproject.toml`, and `tests/test_environment.py` (which enforce `SEN2FIRE` settings and missing `rasterio`) remain **untouched until Phase 0.5**. No data downloads or training start prior to clearing Gate 0.5.

---

## Phase 0.5 — Environment, CUDA & Repository Alignment `[PRE-DATA BLOCKER]`
- **Actions:**
  1. Replace `nouveau` with proprietary NVIDIA kernel driver (`nvidia-smi` clean; confirm `torch.cuda.is_available() == True` for `RTX 4060 Laptop 6 GB`).
  2. Install geospatial & DL dependencies into `.venv` (`rasterio`, `geopandas`, `segmentation-models-pytorch`, `timm`, `albumentations`, `scikit-image`, `scipy`, `gdown`, updating `pyproject.toml` & `requirements.txt`).
  3. Archive/update `tests/test_environment.py` & `src/utils/preflight.py` from retired `SEN2FIRE`/`Colab T4` checks to local `AMDR-HN v2` (`RTX 4060 >= 5.5 GB VRAM`, `rasterio` + `CUDA` + `120 GB` disk checks).
  4. Move approved `docs_v2/*.md` specs into active `docs/` once ready for implementation coding.
- **Exit Gate:** `pytest tests/test_environment.py` passes cleanly on local Linux with active `CUDA`.

## Phase 1 — Data Acquisition, Pixel EDA & Split Generation `[DATA GATE]`
- **Actions:**
  1. Download Fusioka S2 (`14.76 GB` + `422.16 MB` seamlines) and **CalFire S2-25Fires** (`893.65 MiB` via Zenodo `22713948`) into `data/` (total archive + extracted storage kept `< 45 GB` of `120 GB` free).
  2. Run **Pixel & Band Header Audit (`scripts/eda_fusioka.py`):** verify exact channel counts/order inside Fusioka GeoTIFF patches (e.g., 6-band vs 10-band), confirm zero `NaN/Inf`, extract pre-scaling `DN==0` & `DN==65535` counts, and compute exact `mask1` overlap with **`Φ_fire_sat`** vs `B12 > B11` vs `Kato` vs `Murphy ∩ Liu` vs `H_swir` (`B12>=0.25 ∧ B12/B8A<2.0`).
  3. **Verify Falsification Kill-Switch #1:** Check if `Φ_fire_sat` recovers `>= 95%` of high-radiance `mask1` core pixels (`DN=65535` or `B12>=1 & B11>=1`); adjust $\rho_{\text{nir}}$ only on outer-training EDA if violated.
  4. Generate leakage-free **`5`-fold cluster-disjoint (`24` clusters)** CSV, **inner validation sub-folds**, **`1,000 km` macro-regional holdout manifest**, and isolated **`CalFire` (`18/3/4`) + `Seamline` (`441`)** manifests. Run `generate_afi_masks`-corrected baseline rules (`Kato, Liu, Murphy, CalFire-HOTMAP, Voting, Intersection`) on all 26 outer test folds (`with valid_mask`).
- **Exit Gate:** 100% deterministic fold CSVs verified (`0` tile overlap across train/val/test) and rule baseline table recorded.

## Phase 2 — Core Method, PU/Noise Baselines & `6 GB` Profiling `[MODEL GATE]`
- **Actions:**
  1. Implement `ResNet18-UNet`, `ResNet34-UNet`, **`UNetFormer` (`~11.7M`)**, `DAFDM`, and `SegFormer-B0` under unified `D4` dataloader, `AMP fp16`, `batch_size=8–16` (`effective 32`), verifying `peak VRAM < 4.5 GB` & `RAM < 10 GB` (`num_workers <= 4`).
  2. Train **Exp 1 (`3`-band `ResNet18-UNet`, 5-Fold, 3 seeds):** `Voting(BCE)`, `Voting(Focal)`, `Intersection(Focal)`, `GCE`, `SCE`, `Co-teaching`, `Mean Teacher`, **`nnPU`**, **`AMDR-HN v2`**, **`AMDR-PU`**, and `mask1-Oracle`.
  3. Inspect `Exp 2` early ablation signal (`B0` -> `B0-nosat` -> `+A1` -> `+A2` -> `+A3` -> `+A4`) across Fold 1 + Fold 2 sanity checks before scaling `Opt-1..4`.
- **Exit Gate:** Clean convergence without NaNs, reproducible checkpoints, and `AMDR-HN v2` verified against `nnPU`/`SCE`/`Voting`.

## Phase 3 — Full Ablations, Architecture Matrix & External Benchmarks `[VALIDATION GATE]`
- **Actions:**
  1. Execute full `5`-fold ablations (`Opt-1 C_sec_ratio`, `Opt-2 Geo_rad`, `Opt-3 EMA`, `Opt-4 H_halo`) and **prune any component with `< +0.3% F1` or elevated zero-fire FP**.
  2. Run **Exp 3 Architecture & Spectral Matrix:** `ResNet34-UNet`, `UNetFormer`, `DAFDM`, `SegFormer-B0` (`3`-band) + `6`-band `[B5,B6,B7,B8A,B11,B12]` ablation on `ResNet18-UNet` & `UNetFormer` + label-efficiency curve (`10%–100% mask1`).
  3. Run **Exp 4 External & OOD Suite:** `CalFire S2-25Fires` native (`18/3/4 -> 233` chips) + Fusioka→CalFire stretch-matched transfer, `441`-patch Seamlines OOD, `1,000 km` macro holdouts, zero-fire FPs, and connected-component size stratification (`1–2`, `3–10`, `>10 px`).
- **Exit Gate:** Apply **Falsification Kill-Switches #2–4** transparently to lock Scenario A, B, or C narrative.

## Phase 4 — Statistical Testing, Calibration & Publication Packaging
- **Actions:**
  1. Fit inner-val Temperature Scaling (`T`), compute `ECE`, `NLL`, `AURC` across ID, Seamlines, and CalFire.
  2. Run paired Wilcoxon signed-rank, `10,000`-resample cluster bootstrap CIs, and pixel/patch McNemar tests across models.
  3. Clean large checkpoint caches (`outputs/ < 5 GB`), freeze artifact figures, release open fold CSVs/code, and compile target manuscript (`IEEE J-STARS` / `IEEE TGRS` / `ISPRS JPRS`).
