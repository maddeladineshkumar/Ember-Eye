# Database, Data Ingestion & Feature Store Specification

This document specifies how an agent must acquire, verify, index, normalize, and manage all raw and derived data for the **`SEN2FIRE`** project without memory blowups, disk waste, band-indexing mistakes, numerical truncation, or train/val/test leakage.

---

## 1. Source Dataset & Download Integrity

- **Repository:** Zenodo Record [`10881058`](https://zenodo.org/records/10881058) (License: `CC-BY-4.0`)
- **Required Archives & Exact Checksums:**
  1. `Sen2Fire.zip` — **`6,346,737,700` bytes (`5.91 GiB` / `6.35 GB`)**, `MD5: 135be2af2a8577c6deb12cbd7cc76c1a`
  2. `Baseline_code.zip` — **`16,373` bytes (`16.0 KiB`)**, `MD5: ca9f5ef752e19b0dfcf76eab8413d8db`
- **Agent Ingestion Rules:**
  1. Download both archives into `data/downloads/` and verify exact byte sizes and MD5 checksums before extracting.
  2. Unpack `Sen2Fire.zip` into `data/raw/sen2fire/` so that `scene1/`, `scene2/`, `scene3/`, and `scene4/` sit **directly** underneath `data/raw/sen2fire/` (move up one directory level if the archive introduces an extra wrapper folder).
  3. Unpack `Baseline_code.zip` into `data/reference_baseline/` (`dataset/{train,val,test}.txt`, `dataset/Sen2Fire_Dataset.py`, `Train.py`, `Test.py`, `model/Networks.py`, `utils/tools.py`) for split verification and `M0` baseline reproduction only.
  4. Verify exact file counts, filename format (`scene_{k}_patch_{row}_{col}.npz`), and complete rectangular grid coverage on disk after extraction:
     - `train.txt` → **`1,458` `.npz` files**: `scene1` (`864` patches, `32 × 27` grid) + `scene2` (`594` patches, `22 × 27` grid)
     - `val.txt` → **`504` `.npz` files**: `scene3` (`14 × 36` grid with `128`-pixel overlap, `stride = 384`, reconstructing to **`5,504 × 13,952` px**)
     - `test.txt` → **`504` `.npz` files**: `scene4` (`21 × 24` grid with `128`-pixel overlap, `stride = 384`, reconstructing to **`8,192 × 9,344` px**)
     - **Total:** **`2,466` `.npz` files**
  5. Immediately after verifying all `2,466` `.npz` files open cleanly without corruption, follow [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md) to delete `data/downloads/Sen2Fire.zip` (`5.91 GiB`) and `Baseline_code.zip`.

---

## 2. Raw `.npz` Schema, Band Dictionary & Spectral Formulas

### 2.1 `.npz` Array Structure & Value Domains
Each `.npz` archive contains three keys:
- `image`: shape `(12, 512, 512)` — Sentinel-2 L2A integer digital numbers (DN). Convert to non-negative physical reflectance via `R = max(float32(image) / 10000.0, 0.0)` prior to spectral index computation or z-score normalization. **Do NOT upper-clip reflectance at `1.0`**, because active fires in `B12` (`2.190 µm`) routinely exceed `1.0` (`DN > 10,000`, up to `~15,000` in `SEN2FIRE` Fig. 2).
- `aerosol`: shape `(512, 512)` — Sentinel-5P TROPOMI UV Aerosol Index (`1,113 m` native resolution resampled to a `10 m` grid; signed float values roughly `-2.0` to `+7.2`). **Never** divide `aerosol` by `10000.0`, and **never** mix raw unstandardized `aerosol` values directly with `/10000.` optical channels.
- `label`: shape `(512, 512)` — Binary NASA `MOD14A1 V6.1` daily fire mask (`0` = non-fire, `1` = fire; `1 km` native resolution = `100 × 100` S2 pixels = `10,000` pixels per block). Verify strictly binary `{0, 1}` values and verify label agreement across overlapping patch borders during Week 1 auditing.

### 2.2 Exact Channel Index Mapping (0-Indexed)

| Array Index | `SEN2FIRE` Label | ESA L2A Equivalent | Wavelength (`µm`) | Native Resolution | Fire / DL Role | Included in Optional `M3` (`Galileo-Tiny`)? |
|---:|---|---|---:|---:|---|---|
| `image[0]` | `B1` | `B1` (Coastal aerosol) | `0.443` | `60 m` | Haze / atmospheric context | **No** (excluded) |
| `image[1]` | `B2` | `B2` (Blue) | `0.490` | `10 m` | True color, smoke scattering, `Haze_blue_red` | **Yes** |
| `image[2]` | `B3` | `B3` (Green) | `0.560` | `10 m` | True color, `NDWI` | **Yes** |
| `image[3]` | `B4` | `B4` (Red) | `0.665` | `10 m` | True color, `NDVI`, `BAIS2`, `Haze_blue_red` | **Yes** |
| `image[4]` | `B5` | `B5` (Red edge 1) | `0.705` | `20 m` | Canopy stress | **Yes** |
| `image[5]` | `B6` | `B6` (Red edge 2) | `0.740` | `20 m` | `BAIS2` red-edge | **Yes** |
| `image[6]` | `B7` | `B7` (Red edge 3) | `0.783` | `20 m` | `BAIS2` red-edge | **Yes** |
| `image[7]` | `B8` | `B8` (NIR) | `0.842` | `10 m` | `NBR`, `NDVI`, `NDWI`, `B12/B8` | **Yes** |
| `image[8]` | `B9` | **`B8A`** (Narrow NIR) | `0.865` | `20 m` | `BAIS2` (`0.865 µm` band) | **Yes** |
| `image[9]` | `B10` | **`B9`** (Water vapour) | `0.945` | `60 m` | Atmospheric water vapour | **No** (excluded) |
| `image[10]` | `B11` | `B11` (SWIR-1) | `1.610` | `20 m` | `NBR2`, `MIRBI`, `B12/B11` | **Yes** |
| `image[11]` | `B12` | `B12` (SWIR-2) | `2.190` | `20 m` | **Primary active-fire & burn band** (`NBR`, `NBR2`, `BAIS2`, `MIRBI`) | **Yes** |
| `aerosol` | `B13` | S5P UV Aerosol Index | `/` | `1,113 m` | Stage-2 coarse smoke/aerosol proxy | **No** (Stage 2 ONLY) |

> **Critical Band-Mapping & Optional `Galileo-Tiny` (`M3`) Warnings:**
> 1. `SEN2FIRE` Table 1 labels `0.865 µm` (`20 m`, ESA `B8A`) as `B9` (`image[8]`) and `0.945 µm` (`60 m`, ESA `B9`) as `B10` (`image[9]`). Always map indices by physical wavelength rather than table labels.
> 2. **`M2` Modality Rule:** Stage-1 `M2` (`MobileNetV2-UNet + Custom EFPM_ECA`) is **strictly optical-only (`12` S2 bands `image[0..11]`, excluding `aerosol`)** so Stage-2 `M4` vs. `M4_no_s5p` and 4-Group `TreeSHAP` have zero `S5P` leakage through Stage-1 predictions.
> 3. **Optional `M3` (`Galileo-Tiny`, controlled ablation `M4 w/ vs w/o Galileo`):** Extract **`image[[1, 2, 3, 4, 5, 6, 7, 8, 10, 11]]`** in raw DN scale (matching `config/normalization.json` `~1300–2750` — never feed `/ 10000.0` reflectance into Galileo's normalizer). Fetch `single_file_galileo.py` and `config/normalization.json` from **GitHub `github.com/nasaharvest/galileo`** (not HuggingFace) and `models/tiny` weights (`config.json`, `encoder.pt`) from HF/GitHub. Extract tiled embeddings at **`tile_size = 64, patch_size = 4`** (`P = 4` matches Galileo's tested optical S2 segmentation regime in Table 13/17; `P = 8` was never tested for segmentation in Galileo), producing a `128 × 128` token grid per `512 × 512` patch that `4 × 4` average-pools cleanly to `32 × 32` (`160 m`) cells.

### 2.3 Exact Spectral Index Definitions & Numerical Guards
First compute non-negative physical reflectance `R = max(float32(image) / 10000.0, 0.0)` (**no `[0, 1]` upper clip!**), apply denominator epsilon `ε = 1e-8`, and assert zero `NaN`/`Inf` values:
- **Normalized Burn Ratio (`NBR`, `SEN2FIRE` Eq. 1):** `(B8 - B12) / (B8 + B12 + ε)` using `image[7]` and `image[11]`
- **Normalized Burn Ratio 2 (`NBR2`):** `(B11 - B12) / (B11 + B12 + ε)` using `image[10]` and `image[11]`
- **Normalized Difference Vegetation Index (`NDVI`, `SEN2FIRE` Eq. 2):** `(B8 - B4) / (B8 + B4 + ε)` using `image[7]` and `image[3]`
- **McFeeters Normalized Difference Water Index (`NDWI`):** `(B3 - B8) / (B3 + B8 + ε)` using `image[2]` and `image[7]`
- **Burned Area Index for Sentinel-2 (`BAIS2`, Filipponi 2018 — Bounded):** `(1 - sqrt(max((B6 * B7 * B8A) / max(B4, ε), 0))) * ((B12 - B8A) / sqrt(max(B12 + B8A, ε)) + 1)` using `B4 = image[3]`, `B6 = image[5]`, `B7 = image[6]`, `B8A = image[8]`, `B12 = image[11]`; clip final `BAIS2` explicitly to **`[-10.0, 10.0]`** so dark `B4 ≈ 0` shadow pixels cannot explode `sqrt(...)`, while logging zero-denominator counts in Phase 1/3.
- **SWIR Thermal/Moisture Ratios (Bounded):** `SWIR_ratio_12_11 = B12 / max(B11, ε)` and `SWIR_NIR_ratio_12_8 = B12 / max(B8, ε)`, explicitly clipped to **`[0.0, 100.0]`**.
- **Blue–Red Smoke Haze Guard (`Haze_blue_red`):** `(B2 - B4) / (B2 + B4 + ε)` using `image[1]` and `image[3]`.
- **Mid-Infrared Burn Index (`MIRBI`, canonical Trigg & Flasse 2001 reflectance scale — Unclipped Upper Tail):** `10.0 * B12 - 9.8 * B11 + 2.0` computed directly on **unclipped non-negative physical reflectance `R >= 0.0`** using `image[11]` (`B12`) and `image[10]` (`B11`) — **never clip `R` to `[0, 1]`**, preserving intense active-fire `B12 > 1.0` radiances. *(Char Soil Index `CSI = B8 / B12` is omitted because it is the monotone reciprocal of `SWIR_NIR_ratio_12_8`.)*
- **Pixel-Grid (`512 × 512`) Spatial-Frequency Edge & Texture Energy:** Compute reflect-padded central-difference `3×3` gradient magnitude `sqrt((0.5*(u[y,x+1]-u[y,x-1]))^2 + (0.5*(u[y+1,x]-u[y-1,x]))^2)` on `B12` (`b12_grad_energy`) and `NBR` (`nbr_grad_energy`) plus discrete 4-neighbor Laplacian magnitude `|u[y-1,x] + u[y+1,x] + u[y,x-1] + u[y,x+1] - 4*u[y,x]|` on `B12` (`b12_laplacian_energy`) over the `512 × 512` `10 m` grid (noting accurately that `B12` is `20 m` native resampled to the `10 m` grid) prior to `16 × 16` cell averaging.
- **Stage-1 Predictive Uncertainty (`h_dl_entropy` & `dl_logit`):** Compute **pixel-level** binary Shannon entropy `-(p_clip * log(p_clip) + (1.0 - p_clip) * log(1.0 - p_clip))` (`∈ [0, ln(2)]`) from clipped optical Stage-1 `M2` pixel probabilities `p_clip = clip(p_pixel, ε, 1.0 - ε)`, then `16 × 16` block-average pixel entropies and raw pre-sigmoid `float32` pixel logits `dl_logit` into `cell_160m` rows (`scene_2fold` OOF on `train`, full-`train` `M2` on `val`/`test`).
- **Stage-2 Sentinel-5P Aerosol (`s5p_parquet_scale: raw_uvai`):** Store raw `B13` UVAI values in Parquet (`s5p_aerosol` cell mean, `s5p_patch_mean`, `s5p_patch_std` [`ddof=0`], `s5p_patch_max`, and **`s5p_local_contrast = s5p_aerosol - s5p_patch_mean`**) without dividing by `10000.` or z-scoring, so `normalization_stats['B13'].p50` / `p75` cutoffs align 1:1 with Parquet and mosaic audit grids.

---

## 3. Local Two-Tier Storage Architecture (`SQLite` + `Parquet`)

Do **not** store raw `512 × 512 × 13` arrays inside SQLite, and do **not** load all `2,466` patches simultaneously into host RAM.

### Tier A — Relational Metadata & Experiment Database (`data/sen2fire_registry.db`, SQLite)
Initialize with `PRAGMA foreign_keys = ON` and four normalized tables:

1. **`patches`** (`2,466` rows — one row per `.npz` file)
   - **Columns:** `patch_id` (text PK), `rel_path` (unique text), `scene_id` (`scene1`–`scene4`), `split` (`train`/`val`/`test`), `grid_row` (int), `grid_col` (int), `fire_pixels` (int), `total_pixels` (int = `262144`), `fire_fraction` (real), `has_nan` (int `0/1`), `has_inf` (int `0/1`), `optical_min` (real), `optical_max` (real), `aerosol_mean` (real), `aerosol_max` (real), `swir2_max` (real), `verified_at` (ISO-8601 timestamp).
   - **Integrity Rules:** Enforce `scene1`/`scene2` → `train`, `scene3` → `val`, `scene4` → `test`.

2. **`normalization_stats`** (computed **strictly from `split = 'train'`** via two-pass `float64` streaming)
   - **Columns:** `stat_profile` (PK part), `channel_name` (PK part), `mean`, `std` (`>= 1e-6`), `min_val`, `max_val`, `p01`, `p25`, `p50`, `p75`, `p99`, `computed_from_split` (SQL `CHECK (computed_from_split = 'train')`), `created_at`.
   - **Profiles:** `zscore_reflectance_plus_s5p` across `B1`–`B12` (`R >= 0.0`) and `B13` (`aerosol`, where `p50`/`p75` serve as fixed smoke-regime diagnostic thresholds).

3. **`experiment_runs`** (reproducible ledger for every `M0`, `B_DAFDM`, and `M1`–`M5` run)
   - **Columns:** `run_id` (text PK), `model_stage` (`CHECK (model_stage IN ('M0', 'B_DAFDM', 'M1', 'M2', 'M3', 'M4', 'M5'))`), `model_name`, `status` (`running`/`completed`/`failed`), `config_hash`, `seed`, `hardware_profile` (`gpu_t4_fp16` / `gpu_small_crop_fp16` / `cpu_tabular_uq`), `trainable_params` (int), `total_params` (int), `peak_memory_mb` (real), `train_time_sec` (real), `inference_ms_per_patch` (real), `galileo_scaling_source` (nullable text), `pca_artifact_path` (nullable text), `val_f1`, `val_pr_auc`, `val_threshold` (noting `tau*` comes from `train_oof` for `M1`/`M2`/`M3`/`M4`, while `M0`, `B_DAFDM`, and `M2@0.50` use fixed `0.50`), `test_patch_f1`, `test_patch_precision`, `test_patch_recall`, `test_patch_fire_iou`, `test_patch_nonfire_iou`, `test_patch_miou`, `test_patch_pr_auc`, `test_mosaic_f1`, `test_mosaic_precision`, `test_mosaic_recall`, `test_mosaic_fire_iou`, `test_mosaic_nonfire_iou`, `test_mosaic_miou`, `test_mosaic_pr_auc`, `artifact_path`, `notes`, `created_at`.

4. **`conformal_audit`** (records for `M5a` Conformal calibration on `scene3` and `scene4` shift diagnostics; **every** row populates `smoke_threshold_name`, `smoke_threshold_val`, and `test_low_smoke_*` / `test_high_smoke_*` shift audit columns, while `four_way_support_sufficient` gates strictly on deduplicated `scene3` `effective_blocks_1km = n_dedup_pixels / 10000.0 >= 30`)
   - **Columns:** `audit_id` (text PK), `run_id` (FK → `experiment_runs`), `cal_mode` (`CHECK (cal_mode IN ('marginal_lac', 'mondrian_class_conditional', 'smoke_regime_mondrian'))`), `cal_split` (SQL `CHECK (cal_split = 'val')`), `eval_level` (`'patch'` | `'mosaic'`), `eval_unit` (`'pixel_512'`), `alpha` (`0.05` / `0.10`), `smoke_threshold_name` (text nullable, `'train_p50'` / `'train_p75'`), `smoke_threshold_val` (real nullable, numeric UVAI cutoff), `cal_n_nonfire` (int nullable), `cal_n_fire` (int nullable), `cal_blocks_1km_nonfire` (real nullable), `cal_blocks_1km_fire` (real nullable), `cal_n_nonfire_low` (int nullable), `cal_n_nonfire_high` (int nullable), `cal_n_fire_low` (int nullable), `cal_n_fire_high` (int nullable), `cal_blocks_1km_nonfire_low` (real nullable), `cal_blocks_1km_nonfire_high` (real nullable), `cal_blocks_1km_fire_low` (real nullable), `cal_blocks_1km_fire_high` (real nullable), `four_way_support_sufficient` (int `0/1`), `q_hat_marginal` (real nullable), `q_hat_nonfire` (real nullable), `q_hat_fire` (real nullable), `q_hat_nonfire_low` (real nullable), `q_hat_nonfire_high` (real nullable), `q_hat_fire_low` (real nullable), `q_hat_fire_high` (real nullable), `val_empirical_coverage`, `val_fire_coverage`, `test_empirical_coverage`, `test_fire_coverage`, `test_nonfire_coverage`, `test_low_smoke_coverage` (real nullable), `test_low_smoke_fire_coverage` (real nullable), `test_high_smoke_coverage` (real nullable), `test_high_smoke_fire_coverage` (real nullable), `test_uncertain_fraction`, `test_low_smoke_uncertain_fraction` (real nullable), `test_high_smoke_uncertain_fraction` (real nullable), `test_empty_fraction`, `test_singleton_fire_precision`, `test_singleton_fire_recall`, `test_fire_recall_after_uq`, `notes`, `created_at`.

### Tier B — Tabular Feature Store (`data/features/`, Apache Parquet)
Store extracted Stage-2 tabular ML features as **three split-isolated Parquet files** (`train_samples.parquet`, `val_samples.parquet`, `test_samples.parquet`), keeping total disk footprint **`< 2 GB`**:

- **Standardized `cell_160m` Grid Mode (`16 × 16` exact pixel blocks → `32 × 32 = 1,024` cells per `512 × 512` patch):** Divides `512 × 512` evenly with zero border padding or cropping (`1,492,992` train / `516,096` val / `516,096` test rows; `2,525,184` total rows).
- **Multi-Scale Pooling Semantics (`3×3`, `15×15`, `51×51`):** Compute reflect-padded `3×3` (`30 m`), `15×15` (`150 m`), and `51×51` (`510 m`) neighborhood means/stds (`ddof=0`) **on the `512 × 512` pixel grid first**, then block-average each map (plus intra-cell `p_dl_cell_max` and `p_dl_cell_std` [`ddof=0`]) into the `16 × 16` cell rows.
- **Strict Evaluation Rule:** Upsample Stage-2 cell predictions (`32 × 32` → `512 × 512`) via exact `nearest_16x16` block expansion prior to patch and `8,192 × 9,344` mosaic scoring against native `512 × 512` ground-truth labels so all `M0`–`M5` metrics remain strictly apples-to-apples!
- **Anti-Leakage Rule for `spatial_dl`:** Rows in `train_samples.parquet` **must** use **`scene_2fold` OOF (`scene1 ↔ scene2`)** optical-only `M2` predictions (`in_channels: 12`, no `S5P`), while `val` and `test` use the final optical-only `M2` model trained on all `1,458` `train` patches.
- **Unified Disjoint 4-Group Column Schema (`37` Core Features / `53` Optional w/ `M3`):**
  1. **Keys & Geometry:** `patch_id`, `scene_id`, `cell_row`, `cell_col`, `y_start`, `y_end`, `x_start`, `x_end`, `label` (`int(fire_fraction_cell >= 0.5)`), `fire_fraction_cell`
  2. **`spatial_dl` (`11` core / `27` w/ optional `M3`):** `p_dl_unet`, `dl_logit`, `h_dl_entropy`, `p_dl_cell_max`, `p_dl_cell_std`, `p_dl_3x3_mean`, `p_dl_15x15_mean`, `p_dl_51x51_mean`, `p_dl_15x15_std`, `dl_logit_15x15_mean`, `dl_logit_51x51_mean` *(+ optional `galileo_0`..`galileo_15`)*
  3. **`swir_thermal` (`8`):** `b11_swir1`, `b12_swir2`, `swir_ratio_12_11`, `swir_nir_ratio_12_8`, `b12_15x15_mean`, `b12_51x51_mean`, `b12_grad_energy`, `b12_laplacian_energy`
  4. **`burn_interference` (`13`):** `nbr`, `nbr2`, `bais2`, `mirbi`, `nbr_15x15_mean`, `nbr_51x51_mean`, `nbr_grad_energy`, `ndvi`, `ndwi`, `haze_blue_red`, `b2_blue`, `b4_red`, `b8_nir`
  5. **`s5p_aerosol` (`5`, dropped exclusively in `M4_no_s5p`):** `s5p_aerosol`, `s5p_patch_mean`, `s5p_patch_std`, `s5p_patch_max`, `s5p_local_contrast`

---

## 4. Mandatory Data & Database Integrity Checks

1. Exact split counts: `train = 1,458` (`scene1: 864`, `scene2: 594`), `val = 504` (`scene3`), `test = 504` (`scene4`), total `2,466`.
2. Zero `has_nan = 1` or `has_inf = 1` rows in `patches`, and zero `NaN`/`Inf` in any Parquet column or tensor.
3. Zero geographic leakage (`4` distinct `scene_id` values, zero scene crossing splits).
4. Fire fractions match `SEN2FIRE` Fig. 4 (`~2.5%` train, `~3.6%` val, `~5.8%` test).
5. `normalization_stats.computed_from_split = 'train'` on every row.
6. Overlapping `128`-px borders in `scene3` and `scene4` agree cleanly on ground-truth `label` masks.
