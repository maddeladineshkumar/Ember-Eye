# Environment, Repository Contract & Execution Runbook

This guide specifies the software dependency stack, modular `src/` / `configs/` / `tests/` / `outputs/` layout, YAML contract, automated `pytest` verification, and Phase 1–9 (`Week 1–9`) execution gates.

*(Constraint: Keep all operational documentation code-free; implement all Python code inside `src/` and `tests/`.)*

---

## 1. Software Stack & Environment Setup

Use **Python 3.10 or 3.11** locally (tested on `3.11.18`; `preflight.py` accepts `3.10–3.12` with a warning on `3.12` for Colab compatibility). On **Google Colab T4**, preserve Colab's preinstalled CUDA `torch` / `torchvision` wheels and install only missing lightweight packages (`segmentation-models-pytorch==0.6.0`, `einops`, `timm`, `pyyaml`, `pyarrow`, `tqdm`). Heavy compiled GIS wheels (`GDAL`, `rasterio`, `earthengine-api`) and `MAPIE` are intentionally omitted (`MAPIE` is not suited to `76M`-pixel mosaic grids; Conformal UQ uses exact vectorized NumPy `bool`-mask quantiles).

| Layer | Required Packages | Role in Pipeline |
|---|---|---|
| **Core Array & I/O** | `numpy`, `scipy`, `pandas`, `pyarrow`, `pyyaml`, `tqdm`, `psutil`, `requests` | `.npz` loading, two-pass stats, `ε`-guarded spectral math, `160 m` Parquet, compressed `float16` mosaics, YAML configs |
| **Database & Logging** | `sqlite3` (stdlib) | `data/sen2fire_registry.db` metadata, `normalization_stats`, `experiment_runs`, `conformal_audit` |
| **Deep Learning (`M0`, `B_DAFDM`, `M2`, opt. `M3`)** | `torch`, `torchvision`, `timm`, `segmentation-models-pytorch` (`0.6.0`), `einops`, `huggingface_hub` | `M0`, custom PyTorch `EFPM_ECA` decoder (`B_DAFDM`, optical `M2`), mixed precision (`amp` on Colab T4) |
| **Optional `M3` (`Galileo-Tiny`)** | `single_file_galileo.py` + `config/normalization.json` (from **GitHub `nasaharvest/galileo`**) + `models/tiny` weights (`config.json`, `encoder.pt`) | Controlled `M4 w/ vs w/o Galileo` ablation (`10`-band raw DN, `tile_size=64, P=4 → 32×32`) |
| **Tabular ML (`M1`, `M4`)** | `lightgbm`, `xgboost`, `scikit-learn` | Pure-physics `M1`, hybrid `M4_core`/`M4_no_s5p`/opt. `M4_with_galileo`, `PR-AUC`, `train` PCA-16 |
| **UQ & Explainability (`M5`)** | `numpy`, `scipy`, `shap` | Vectorized NumPy Split/Class-Mondrian Conformal UQ (`M5a`) and Exact 4-Group `TreeSHAP` (`M5b`) |
| **Figures & Testing** | `matplotlib`, `pytest` | Publication maps/plots (`outputs/figures/`) and automated anti-leakage / metric / UQ tests |

### Pre-Flight Resource Detection (`src/utils/preflight.py`)
At the start of any stage, probe and record:
1. CUDA availability, GPU model, and **`vram_free_gb`** (`>= 12.0 GB` → `gpu_t4_fp16`; `4.0–12.0 GB` → `gpu_small_crop_fp16`; `< 4.0 GB` or no CUDA → **`cpu_tabular_uq`**).
2. System RAM (`14.85 GiB` total locally; streaming keeps peak host RAM `< 8 GB`).
3. Free disk space (`>= 20 GB` free before `Sen2Fire.zip`; `>= 10 GB` steady state; `< 200 MB` active checkpoints/outputs via compressed `float16` mosaics).

---

## 2. Target Implementation Directory Layout

- **`requirements.txt` & `pyproject.toml`** — Pinned runtime dependencies (`numpy`, `torch`, `smp==0.6.0`, `lightgbm`, `xgboost`, `shap`, etc., excluding `GDAL`/`rasterio`/`MAPIE`).
- **`configs/`** — Synchronized YAML experiment configs:
  - `base.yaml`: relative paths, `seed: 42`, `stage_order`, verified band indices, `eps: 1e-8`, `reflectance_floor: 0.0` (no `[0, 1]` cap), `bais2_clip_min/max: -10.0 / 10.0`, mosaic geometry (`scene3`: `5,504 × 13,952`; `scene4`: `8,192 × 9,344`), `vram_*_min_free_gb`, `max_active_outputs_mb: 200.0`, `mosaic_storage_dtype: float16`.
  - `m0_baseline.yaml`: `M0` (`mode: 0` Vanilla, `mode: 5` SWIR+S5P, `baseline_seed: 1234`), `execution_target: gpu_t4_fp16`.
  - `b_dafdm.yaml`: `default_variant: canonical_3band_plus_s5p`, `primary_variants: [canonical_3band, canonical_3band_plus_s5p]` (+ opt. `aux_indices_plus_s5p`), `backbone: vgg16` (`encoder_stages: 5`, `weights: null`), `decoder_module: custom_efpm_eca`, `BCE`, `0.50` cutoff.
  - `m1_tabular.yaml`: `cell_160m` (`cell_size_px: 16`, `upsampling_mode: nearest_16x16`), `feature_schema_source: configs/m4_hybrid.yaml`, pure physics groups (`swir_thermal`, `burn_interference`, `s5p_aerosol`), `cv_for_trees_and_threshold` via `train` `scene_2fold_oof`.
  - `m2_unet.yaml`: optical-only `in_channels: 12` (`optical_bands_only: true`), `decoder_module: custom_efpm_eca`, `Focal-Tversky` (nested `_deep_merge` `without_eca` [`custom_efpm_no_eca`] & `bce_only` ablations), fixed `30`-epoch cosine schedule, `oof.strategy: scene_2fold`, `inference` (`fixed_threshold: 0.50` + `train` `scene_2fold_oof` `τ*`).
  - `m3_galileo.yaml`: `optional_ablation: true`, explicit GitHub `nasaharvest/galileo` subpaths (`single_file_galileo.py`, `config/normalization.json`, `models/tiny`), `10`-band raw DN, `tile_size: 64` (`tiles_per_axis: 8`), `patch_size: 4`, `pool_output_factor: 4`, `fixed_month: 0`, `train` PCA-16.
  - `m4_hybrid.yaml`: `cell_160m`, `upsampling_mode: nearest_16x16`, `s5p_parquet_scale: raw_uvai`, `spatial_grad_operator: central_diff_3x3`, `37` core features (`11` `spatial_dl` + `8` `swir_thermal` + `13` `burn_interference` + `5` `s5p_aerosol`), `use_galileo_pca: false` default (`true` for optional `53`-feat `M4_with_galileo`), `use_s5p_aerosol` toggle (`M4_no_s5p`), and `cv_for_trees_and_threshold` on `train` `scene_2fold_oof`.
  - `m5_uq_xai.yaml`: `use_mapie: false`, `encode_sets_as_bool_masks: true`, `primary_cal_modes: [marginal_lac, mondrian_class_conditional]`, `block_size_px_1km: 100`, `min_stratum_blocks_1km: 30`, `smoke_regime` shift diagnostic (`train_p50` / `train_p75`), `additivity_atol: 1.0e-4`, `reporting_modes: [prevalence_weighted_global, per_stratum_tp_fp_fn_tn]`, `prevalence_weights: scene4_stratum_fractions`, `disclose_cross_group_collinearity: true`.
- **`src/`** — Clean single-responsibility modules: `data/`, `features/`, `models/`, `uq_xai/`, `eval/`, `utils/`.
- **`tests/`** — Automated `pytest` verification suite.
- **`outputs/`** — Compressed `float16` mosaics & active weights (`< 200 MB`), commit-ready CSVs (`outputs/tables/`), publication figures (`outputs/figures/`), and logs (`outputs/logs/` `< 5 MB`).

---

## 3. Mandatory Automated Test Coverage (`tests/`)

Before completing any phase, `pytest` checks must verify:
1. **Split Isolation & Registry Integrity:** Zero `scene_id` overlap (`1,458 / 504 / 504 = 2,466`), `normalization_stats.computed_from_split == 'train'`.
2. **Band Mapping, Numerics & Decoder Safety:** `image[8]` wired to `BAIS2`, `BAIS2 ∈ [-10, 10]`, `MIRBI` unclipped above `1.0` (`R >= 0.0`), zero `NaN`/`Inf` on edge-case zero/negative DN inputs, `smp 0.6.0` rejecting `efpm_eca` and custom `EFPM_ECA` running cleanly on `12`-ch optical input.
3. **Metric & Mosaic Correctness:** `mIoU == 0.5 * (IoU_0 + IoU_1) != 0.5 * (F1_0 + F1_1)`, `PR-AUC` consuming continuous probabilities, and `scene3` (`5,504×13,952`) + `scene4` (`8,192×9,344`) overlap-averaging populating top/left borders cleanly + compressed `float16` `.npz` round-trip.
4. **Conformal & `TreeSHAP` Invariants:** Pure NumPy `q_hat` calibrated strictly from uncontaminated `scene3` (deduplicated mosaic for mosaic level), `1 km` block support counts logged (`>= 30` check), valid prediction sets `{∅, {0}, {1}, {0, 1}}`, and `TreeSHAP` log-odds additivity within **`1e-4`** for both `XGBoost` (`400+` trees) and `LightGBM`, with 100% exhaustive disjoint 4-group mapping.

---

## 4. Phase-by-Phase Execution Gates (`Phases 1–9` / `Weeks 1–9`)

Every phase executes **Execute → `pytest` → Log to `sen2fire_registry.db` → Cleanup Gate ([CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md))**:

| Phase / Week | Compute Tier | Required Actions & Exit Gate |
|---:|---|---|
| **1** | Local CPU | Download & verify Zenodo `10881058`, extract `2,466` patches, delete `.zip` archives, populate `patches` & `normalization_stats` (`train`-only incl. `p25/p50/p75`). |
| **2** | Colab T4 | Build `src/eval/` + `efpm_eca.py`; execute `M0` (`mode=0, 5`) & unhandicapped `B_DAFDM` (`canonical_3band` & `+S5P`); log patch + compressed `float16` `scene4` mosaic metrics. |
| **3** | Local CPU | Build `160 m` Parquet (`R >= 0.0`, unclipped `MIRBI`, `BAIS2 ∈ [-10,10]`, pixel-grid gradients); train `M1` (`LightGBM`/`XGBoost`) via `train` `2-fold` CV. |
| **4** | Colab T4 | Train optical-only `12`-ch `M2` (`30`-ep cosine, `scene_2fold` OOF + full `train`, plus `without_eca`/`bce_only`); export `m2_cell160m_*.parquet` + `float16` mosaics; prune fold weights. |
| **5** | Colab T4 *(Opt.)* | Fetch `single_file_galileo.py` & `normalization.json` from GitHub `nasaharvest/galileo` + `models/tiny` weights; extract `10`-band raw DN (`P=4` on `64×64` → `32×32`), fit `train`-PCA-16, score `M3` probes. |
| **6** | Local CPU | Train `M4_core` (`37`), `M4_no_s5p` (`32`), and opt. `M4_with_galileo` (`53`) via `train` `2-fold` CV (`n_estimators` + `τ*`); score native `512×512` & compressed `float16` `scene4` mosaics. |
| **7** | Local CPU | Run vectorized NumPy `Marginal LAC` + `Class-Mondrian` on untouched `scene3` (deduplicated mosaic for mosaic level) with `1 km` block support + `Low/High S5P` `scene4` shift audit (+ conditional 4-way). |
| **8** | Local CPU | Run exact 4-Group `TreeSHAP` (`LightGBM` & `XGBoost`, `atol=1e-4`, `N >= 10,000` stratified `TP/FP/FN/TN`); export prevalence-weighted global + per-stratum summaries (`M4_core` vs `M4_no_s5p`) + collinearity disclosure. |
| **9** | Local CPU | Export `outputs/tables/*.csv` + `outputs/figures/*`, verify `< 200 MB` active outputs, pass full `pytest` & DB integrity checks, and write final thesis report. |
