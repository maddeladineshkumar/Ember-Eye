# Dataset Evaluation, Schema & Cluster-Disjoint Split Specification (`DATASET_AND_DATA_SPEC.md`)

---

## 1. Active-Fire Dataset Comparative Audit (`SEN2FIRE` Retired)

Per project scope rules, datasets were evaluated strictly on **ongoing active-fire segmentation** (excluding post-fire burned area datasets such as `CaBuAr`, `HLS Burn Scars`, and `FLOGA` and spread-forecasting suites such as `NDWS` and `PyroStack`), separating **independent wildfire scenes/events** from raw patch counts:

| Candidate Dataset (Venue) | Task Relevance | Spatial Res. & Spectral Bands | Label Origin & Quality | Independent Events & Geography | Archive Size & Live Access (`2026-12-03`) | Final Decision |
|---|---|---|---|---|---|---|
| **Fusioka Sentinel-2 Active-Fire + Seamlines** (*IEEE J-STARS* 2024 `10.1109/jstars.2024.3436811`; *IEEE GRSL* 2024 `10.1109/lgrs.2024.3443775`) | **True active-fire pixel segmentation** | Native **`20 m`** S2 L1C TOA: `6` bands `[B5, B6, B7, B8A, B11, B12]` in main scenes; `3` bands `(B12, B11, B8A)` in seamlines | **Dual supervision:** specialist manual `mask1` (`19,274` px across `387` patches) **+** `Kato`, `Liu`, `Murphy`, `Voting`, `Intersection` masks | **`26` global MGRS tiles** (`22` fire, `4` clean; Aug 2020; **`~18–20` spatial clusters** after `223 km` / swath grouping) + `441` OOD seamlines | **Main zip `14 GB`** (`HTTP 200`, `1IiROeFcxoLwSLZrDjstqN7nRxxMcgDa9`); **Seamlines `403 MB`** (`HTTP 200`, `1zp2tQ1jCSyw2B2hB5ZquliXGcRq9Sqf_`); CC-BY-4.0 | **PRIMARY BENCHMARK** |
| **`CalFire S2-25Fires`** (*Data in Brief* 2026 `10.1016/j.dib.2026.113357`; `arXiv:2609.16199`; Zenodo `22713948`) | Active fire | `20 m` **`8-bit RGB PNG`** `(B12, B11, B8A)` L2A (`2,148` chips, `512×512`) | Algorithmic SWIR-rule masks (`841` pos chips, `0.0766%`) + `233`-chip analyst audit | `25` California wildfires (`18/3/4` incident-disjoint) | `0.873 GiB` (`CC-BY-4.0`, open) | **Excluded from primary:** `8`-bit PNG clipping destroys true TOA/saturation radiometry (`> 1.0`) & circular SWIR-rule labels |
| **`Pereira ActiveFire (Pt 1 & Pt 2)`** (*ISPRS JPRS* 2021 `10.1016/j.isprsjprs.2021.06.002`) | Active fire (`Landsat-8`) | `30 m` OLI+TIRS (`10` bands incl. thermal) | Pt 1: `146,214` auto (`Schroeder/Murphy/Kumar-Roy`); Pt 2: `9,044` human patches | Pt 1: `8,194` global scenes; Pt 2: `13` gold scenes (incl. Milan/Sahara traps) | Pt 1 **`~192 GB`**; Pt 2 Drive folder `1M4GDDQuHYbbyjdIk9bqOxpUXHz-2nXtc` (`HTTP 200` folder) | **Pt 1 infeasible** on `RTX 4060` laptop; **Pt 2** L8 sensor differs from S2 |
| **`Land8Fire`** (*Remote Sensing* 2025 `10.3390/rs17162776`) | Active fire (`Landsat-8`) | `30 m` multi-band (`11` bands, `256×256` & `7k×7k`) | Human-refined masks (`20,000+` patches) | Multi-scene L8 global | `kfolds.zip` Drive ID `1g3IH83...` returned **`HTTP 404`** on `2026-12-03`; full scenes heavy | **Rejected** (`broken link / L8 only`) |
| **`SEN2FIRE`** (`Xu et al., IGARSS 2024`) | `1 km MODIS` hotspot proxy | `10/20/60 m` S2 + `1,113 m` S5P | Automated `MOD14A1` (`49.5%` uncorroborated test patches; `Karlsson 2025` rejected) | `4` NSW Australia scenes only (`2,466` overlapping patches) | `5.91 GiB` Zenodo `10881058` | **RETIRED / SET ASIDE** |

---

## 2. Exact Fusioka Sentinel-2 Inventory, Spatial Skew & Leakage Audit

Directly verified from `Minoro/transfer-learning-landsat8-sentinel2` (`resources/sentinel/masks_fire_pixel.csv`, `src/image/sentinel.py`, `src/active_fire/general.py`, `src/thresholding/generate_afi_masks.py`) and `Minoro/hybrid-fire-segmentation` (`sentinel_extracted_folds.csv`):

### 2.1 Corpus Statistics (`26` MGRS Tiles = `12,584` Patches)
- **Scene Grid Geometry:** Each complete tile is **`5,490 × 5,490` pixels** at **`20 m`** ground sampling distance (`109.8 km × 109.8 km` MGRS square), cropped into **`22 × 22 = 484` non-overlapping `256 × 256` patches** per scene → `26 × 484 = 12,584` total patches (`11,983` valid patches with `max(B8A, B11, B12) > 0`; `601` completely zero `NO_DATA` edge patches).
- **Extreme Spatial Concentration Across `22` Fire Tiles (`387` Fire Patches, `19,274` Fire Pixels):**
  - **Top 4 giant fire tiles hold `13,081 / 19,274 = 67.87%` of all fire pixels:** `T49WFM_20200825T035541` (`4,681` px, `10` patches), `T21LVK_20200802T141051` (`3,662` px, `12` patches), `T39TWN_20200823T072619` (`2,983` px, `2` patches), `T30SUG_20200821T105631` (`1,755` px, `60` patches).
  - **Medium fire tiles (`200–999` px, `10` tiles, `5,558` px combined):** `T37TEN` (`909`), `T36LWL` (`765`), `T52WES` (`753`), `T12TUQ` (`687`), `T52VFQ` (`648`), `T37MCM` (`505`), `T20JQR` (`401`), `T39UXT` (`363`), `T22MEA` (`291`), `T35ULR` (`236`).
  - **Small fire tiles (`1–199` px, `8` tiles, `635` px combined):** `T38SPA` (`193`), `T55HGV` (`167`), `T47RPJ` (`100`), `T16SCD` (`59`), `T43VED` (`59`), `T52LFL` (`42`), `T30UYC` (`8`), `T50TLK` (`7`) (`4 + 10 + 8 = 22` fire tiles totaling `19,274` px).
  - **Completely Fire-Free Negative Tiles (`4` tiles, `0` fire px):** `T30PYB_20200827T102559` (Sahel, `288` valid), `T21WXU_20200825T153911` (Greenland, `484` valid), `T19FDA_20200827T141049` (Patagonia, `470` valid), `T43TGH_20200825T053651` (Central Asia, `484` valid).
- **Verified Same-Tile Leakage in Published `Fusioka (2024b; 2026)` Splits:**  
  Direct inspection of `Minoro/hybrid-fire-segmentation/resources/folds/landsat-sentinel/sentinel_extracted_folds.csv` proves Fold 1 & Fold 2 draw train (`6,897`/`6,861`), validation (`2,314`/`2,291`), and test (`2,255`/`2,314`) patches from **all `26/26` Sentinel-2 tiles simultaneously**, while `Minoro/l8tos2-transf-seamlines/src/generate_folds.py` mixes the `441` seamline patches across train/val/test.

---

## 3. Spectral Band Schema & Radiometric/Data Hygiene Fixes

### 3.1 Exact Band Mapping
- **Main Scenes (`*_20m_stack.tif`, `src/image/sentinel.py` `STACK_20M_BANDS_MAP`):** `6` channels at native `20 m` Sentinel-2 L1C TOA digital numbers (`uint16`):
  - `Band 1` → `B5` (`0.705 µm`, Red-Edge 1)
  - `Band 2` → `B6` (`0.740 µm`, Red-Edge 2)
  - `Band 3` → `B7` (`0.783 µm`, Red-Edge 3)
  - `Band 4` → `B8A` (`0.865 µm`, Narrow NIR)
  - `Band 5` → `B11` (`1.610 µm`, SWIR-1)
  - `Band 6` → `B12` (`2.190 µm`, SWIR-2)
- **Seamline Stress Set (`seamline_patches.zip`, `seam_config.py` `SEAMLINE_IMAGE_MARKER = '_b12b11b8a_'`):** `3` channels only in `(256, 256, 3)` order **`[B12, B11, B8A]`**.
- **Standardized Primary Input Interface:** `(B12, B11, B8A)` (`rasterio` reads `(6, 5, 4)` from `*_20m_stack.tif` and `(1, 2, 3)` verified directly on `seamline_patches.zip` headers during Phase 1!). Supporting Ablation #2 tests full `(B5, B6, B7, B8A, B11, B12)` (`6`-band) across the `26` scenes.

### 3.2 Pre-Scaling Masks, Radiometry, and Bug Fixes
1. **`NO_DATA` Validity Mask (`dn == 0`):** Sentinel-2 L1C granules have triangular border fill (`0`). Mask invalid pixels **before** scaling via `valid_mask = np.all(dn > 0, axis=bands)`. Exclude `valid_mask == False` pixels from normalization stats, training losses, hard-negative quantiles, and test evaluation metrics.
2. **Pre-Scaling Saturation Mask Bugfix:** In Fusioka's `src/active_fire/general.py`, `MurphyAFI` receives `img = dn / 10000.0` (floats `<= 6.5535`) and then calls `make_saturated_mask(p7)` which checks `p7 == 65535` — silently returning all `False`! We compute **`sat_mask = (dn == 65535)` on raw `uint16` DNs BEFORE scaling**, and during **Phase 1 EDA** compare recomputed saturation-aware `Kato/Liu/Murphy` masks against the shipped `methods/` GeoTIFFs.
3. **Unclipped TOA Reflectance (`R >= 0.0`):** Compute `R = np.maximum(dn.astype(np.float32) / 10000.0, 0.0)` with **NO `[0, 1]` clipping**, retaining extreme combustion SWIR2 peaks (`B12 ∈ [1.0, 6.5535]`). Default normalized model input applies **`x_norm = (log1p(R) - mu_train) / max(sigma_train, 1e-6)`**, where `mu_train, sigma_train` are streamed in `float64` strictly over `valid_mask` pixels of each fold's **`train_clusters` only** (zero val/test leakage; linear `R` vs. `log1p(R)` explicitly ablated).

---

## 4. Strict 5-Fold Geographic & Swath-Cluster-Disjoint Splitting Protocol

To satisfy spatial independence (**Ploton et al., 2020**; **Song, 2026**) while mitigating extreme `67.87%` 4-tile fire-pixel skew:

1. **Spatial & Same-Swath Clustering (`26` Tiles → `24` Clusters):**
   - **Proximate Siberian cluster (`223.1 km` apart):** `{T52VFQ_20200821T023551, T52WES_20200812T025549}` (`1,401` fire px combined) kept strictly together in one cluster.
   - **Same-swath Caspian cluster (`509.8 km` apart on `20200823T072619`):** `{T39TWN_20200823T072619, T39UXT_20200823T072619}` (`3,346` fire px combined) kept strictly together in one cluster.
   - All remaining tiles are separated by `>= 1,650 km` and treated as distinct regional clusters.
2. **Stratified 5-Fold Cluster Assignment & Inner Validation Split:**
   - Assign one dominant fire cluster to each outer test fold across Folds 1–4 (`T49WFM`, `T21LVK`, `{T39TWN,T39UXT}`, `T30SUG`) and balance Fold 5 with `{T52VFQ,T52WES}` + medium fires (`T37TEN`), plus distribute the medium/small fire clusters (`18` remaining fire scenes) and the `4` fire-free tiles across folds so every outer test fold contains `4–5` unseen fire scenes + `0–1` unseen negative scenes.
   - Inside each outer fold (`k ∈ {1..5}`), partition the non-test clusters into **`train_clusters`** (~`17` tiles) and **`inner_val_clusters`** (~`4` tiles, always cluster-disjoint!) strictly for checkpoint selection (`or` fixed cosine schedule verification), threshold `τ*` selection, and temperature scaling `T*`.
   - **OOD Seamline Isolation:** `seamline_patches.zip` (`441` `(B12, B11, B8A)` fire-free patches) is **never** added to `train_clusters` or `inner_val_clusters`; it serves solely as a held-out zero-fire OOD false-positive stress benchmark (`seamline FPR` / `FP px` / `FP / 100 km²`).
3. **Acquisition & Phase 1 Verification Gate (`Local Storage`):**
   - Requires GeoTIFF reader (`rasterio` or `tifffile+imagecodecs`), deleting `14 GB + 403 MB` `.zip` archives immediately after checksum & read verification (`~28.4 GB` transient peak -> `~14 GB` steady-state, well under `120 GB` free disk). Mandatory **Phase 1 EDA Gate** verifies `masks_fire_pixel.csv` parity, `Kato/Liu/Murphy` precision–recall per scene size bin, saturation flag parity, and exact tile IDs inside `seamline_patches.zip`.
