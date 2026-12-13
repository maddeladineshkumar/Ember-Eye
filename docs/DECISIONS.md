# Protocol Decision Log

Use this log to close decisions required by [PRD.md](PRD.md) before model scoring. The implementation plan is not authorized to assume an unrecorded choice. Preserve old entries; append a new decision when a locked choice changes, and record which runs must be repeated.

## Decisions to close

| ID | Decision to record | Required evidence | Status |
|---|---|---|---|
| D-01 | Select pinned dataset releases/source locations and define inventory, checksum, label, and no-data checks; reconcile actual files/counts during Phase 1 | Phase 0 locks source/release and manifest fields; Phase 1 records checksum/observed values and reconciles them against the pinned release | Accepted |
| D-02 | Exact tile-to-cluster mapping, fold assignment algorithm, random seed, balancing objective, and macro-regional holdout definition | Versioned split manifest; zero-overlap and locked-pair audit | Accepted |
| D-03 | Negative sampling: total 20:1 interpretation, background/hard-clutter strata allocation, sampling seed, and fold isolation | Versioned sampling config and sampled-row provenance | Accepted |
| D-04 | Metric contract: micro and scene aggregation, PR-AUC aggregation, zero-positive handling, connected-component connectivity, object size attribution, threshold ties, and label-supported units | Metric contract version and hand-checkable examples before model scoring | Accepted |
| D-05 | Confirm the pinned CalFire v1.0.0 test incidents (Slater, Hopkins, Windy, CALDWELL; 432 chips), input mapping and Fusioka normalization profile, mask interpretation, review schema and denominators | Lock the intended evaluation design before scoring; verify it against the local archive manifest before evaluation; no CalFire fitting/tuning | Accepted |
| D-06 | Hardware and storage profile, free disk/RAM/VRAM, phase runtime plan, and required dependency installation | Successful Phase 0 preflight record and storage budget; isolated `.venv/` (Python 3.11.18) provisioned with `tifffile` and CUDA `torch`; `8/8` `pytest` passing | Accepted |

## Decision record template

Append one entry per decision using these fields:

- **ID and title:**
- **Status:** proposed / accepted / superseded
- **Decision and exact value:**
- **Evidence and rationale:**
- **Owner and date:**
- **Affected documents/configs:**
- **Affected runs and required reruns:**

All Phase 0 protocol decisions (`D-01`–`D-06`) were accepted on `2026-12-08` per project owner directive to close Phase 0 and authorize Phase 1 execution. Do not infer acceptance of future changes from a value appearing only in a config or older document.

---

## Accepted Decision Entries (Phase 0 Closed)

### D-01 — Dataset Source & Release Pins, Manifest Fields, and Checksum Method
- **ID and title:** D-01 — Dataset Source & Release Pins, Manifest Fields, and Checksum Method
- **Status:** accepted
- **Decision and exact value:**
  - **Track A (`fusioka_s2`, primary 5-fold CV):** Fusioka et al. (*IEEE J-STARS* 2024, DOI `10.1109/jstars.2024.3436811`, GitHub `https://github.com/Minoro/transfer-learning-landsat8-sentinel2`), local path `data/raw/fusioka_s2/`. Expected & verified counts: 26 MGRS tiles (22 fire + 4 zero-fire `T19FDA`, `T43TGH`, `T21WXU`, `T30PYB`), 12,584 `256×256` L1C `uint16` patches (`6`-band `20m_stack` ordered `[B05, B06, B07, B8A, B11, B12]` with core `(B12, B11, B8A)` at 0-based channel indices `[5, 4, 3]`, read via `tifffile`), **11,983** patches with `max(B12, B11, B8A) > 0` (`601` all-zero patches) and **11,978** jointly valid patches having `>= 1` pixel where `all((B12, B11, B8A) > 0)` (5 zero-fire edge patches have `B11 == 0` everywhere), 387 fire patches, 19,274 `mask1` (`annotations/*_maskf_*.tif`, `uint8`) fire pixels, plus `methods/{KatoNakamura,Liu,Murphy}/` binary `{0, 1}` (`uint16`) masks.
  - **Track B (`calfire_s2_25fires`, held-out external zero-shot evaluation only):** Mitra et al. (*Elsevier Data in Brief* 2026, DOI `10.1016/j.dib.2026.113357`, pinned Zenodo release **v1.0.0** DOI `10.5281/zenodo.22713948`), local path `data/raw/calfire_s2_25fires/`. Expected: 25 fires (`18 train / 3 val / 4 test`), 2,148 `512×512` `uint8` L2A stretched PNG chips (`1,470 / 246 / 432`), test incidents `Slater`, `Hopkins`, `Windy`, `CALDWELL` (`432` chips), mask values `{0, 1, 255}`, and `233` analyst masks under `analyst_review/hand_masks/` (`{0, 1}`).
  - **Track C (`fusioka_seamlines`, OOD false-alarm stress test only):** Fusioka et al. (*IEEE GRSL* 2024, DOI `10.1109/lgrs.2024.3443775`, GitHub `https://github.com/Minoro/l8tos2-transf-seamlines`), local path `data/raw/fusioka_seamlines/`. Folder names are `gdal_patches_441` and `gdal_algorithms_441` (3-band `uint16` `[B12, B11, B8A]`, read via `tifffile`), reconciled to **1,278** seamline patches (`+ 1,278 × 3` rule masks) matching Fusioka et al. *IEEE GRSL* 2024 Sec. II-C (`1278 image patches`) and the local extracted files (`503.4 MB` uncompressed patches -> `~403–422 MB` zipped). Reconciled in `configs/base.yaml`, `configs/m4_hybrid.yaml`, `configs/m5_uq_xai.yaml`, `tests/test_environment.py`, and active docs.
  - **Original `.zip` absence policy:** Datasets are pre-extracted under `data/raw/` and `data/downloads/` contains no `.zip` archives; record `archive_source_state = preextracted_original_zips_absent` rather than fabricating archive checksums.
  - **Checksum method:** Full-file streaming **SHA-256** (64-character lowercase hex, 1 MiB read chunks) for every non-hidden file under `data/raw/`, plus a deterministic aggregate SHA-256 over the sorted `(dataset, relative_path, size_bytes, sha256)` inventory rows.
  - **Manifest fields:** Dataset-level summary (`outputs/tables/dataset_manifest.csv` + `outputs/tables/ingestion_audit.csv`) storing `dataset_id`, `source_pin`, `archive_source_state`, `expected_unit_count`, `observed_unit_count`, `expected_valid_count`, `observed_valid_count`, `expected_jointly_valid_count`, `observed_jointly_valid_count`, `expected_fire_units`, `observed_fire_units`, `expected_fire_pixels`, `observed_fire_pixels`, `radiometry_dtype`, `label_dtype`, `band_order`, `valid_pixel_count`, `nodata_pixel_count`, `sat_swir_pixel_count`, `nan_inf_count`, `aggregate_sha256`, `verified_at`; and per-file inventory (`data/file_inventory_sha256.csv`, git-ignored) storing `dataset_id`, `relative_path`, `role`, `size_bytes`, `sha256`.
  - **Radiometric & label checks:** Compute `valid_mask` (`all(dn != 0)` across core `(B12, B11, B8A)`), `sat_swir` (`(dn_B11 == 65535) | (dn_B12 == 65535) | ((R_B11 >= 1.0) & (R_B12 >= 1.0))` on L1C; `(u8_B11 == 255) | (u8_B12 == 255)` on CalFire L2A) from raw DN before scaling; unclipped `R = max(float32(dn) / 10000.0, 0.0)` on L1C; strict domain checks (`{0, 1}` for Fusioka `mask1` and rules; `{0, 1, 255}` for CalFire `masks`; `{0, 1}` for CalFire `hand_masks`), and zero `NaN`/`Inf`.
- **Evidence and rationale:** Pre-Phase-1 full-corpus scan of `data/raw/` confirmed 26 Fusioka S2 tiles, 12,584 6-band `uint16` patches (`11,983` `max(core) > 0`; `11,978` `any(all(core > 0))` due to 5 `B11==0` zero-fire edge patches; `387` fire patches; `19,274` `mask1` fire pixels; Murphy unambiguous fire pixels matching indices `[5, 4, 3]` = `(B12, B11, B8A)`), 2,148 CalFire chips (`1,470 / 246 / 432`, `233` analyst masks), 1,278 Seamlines 3-band `uint16` patches matching *IEEE GRSL* 2024 Sec. II-C, `tifffile` necessity because Pillow raises `UnidentifiedImageError` on multi-band `uint16` TIFFs, and absence of `.zip` files in `data/downloads/`.
- **Owner and date:** Student project lead · accepted 2026-12-08
- **Affected documents/configs:** `configs/base.yaml`, `configs/m4_hybrid.yaml`, `configs/m5_uq_xai.yaml`, `docs/DATABASE_AND_DATA_SPEC.md`, `docs/exact_implementation.md`, `docs/CLEANUP_AND_MAINTENANCE.md`, `docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md`, `tests/test_environment.py`, `src/data/ingest.py`
- **Affected runs and required reruns:** All Phase 1–6 runs (locked prior to Phase 1 execution).

### D-02 — 24-Cluster 5-Fold Assignment, Seed, Balancing Objective, and Macro-Regional Holdout
- **ID and title:** D-02 — 24-Cluster 5-Fold Assignment, Seed, Balancing Objective, and Macro-Regional Holdout
- **Status:** accepted
- **Decision and exact value:**
  - **Cluster definition (`24` clusters across `26` tiles):** Lock `{T52WES, T52VFQ}` (`223.1 km`) as `C_SIBERIA_52` (`1,401` fire px, `14` fire patches, `968` patches) and `{T39TWN, T39UXT}` (`509.8 km`, shared swath `20200823T072619`) as `C_CASPIAN_39` (`3,346` fire px, `12` fire patches, `968` patches). Treat each of the remaining 22 MGRS tiles as a singleton cluster `C_<TILE_ID>`.
  - **Outer fold indexing:** `0, 1, 2, 3, 4` (`5` folds).
  - **Algorithm & seed (`seed = 42`):** Deterministic constrained optimization over the 24 clusters:
    1. Sort clusters deterministically by `(-fire_pixels, -fire_patches, cluster_id)` and initialize by constrained Longest Processing Time (LPT) greedy assignment across folds `0..4`, enforcing hard constraints: each fold receives `4` or `5` clusters (`n_clusters_f in {4, 5}`) and at most `1` zero-fire tile (`zero_fire_tiles_f <= 1`).
    2. Refine deterministically via exhaustive single-cluster move and two-cluster swap local search (iterated until convergence, tie-broken deterministically using `numpy.random.default_rng(42)` ordering) minimizing the normalized multi-objective imbalance score:
       `J = 1.0 * sum_f ((px_f - mean_px) / mean_px)^2 + 0.5 * sum_f ((fp_f - mean_fp) / mean_fp)^2 + 0.25 * sum_f (zf_f - 0.8)^2 + 0.25 * sum_f (nc_f - 4.8)^2`,
       where `px_f`, `fp_f`, `zf_f`, and `nc_f` are fold `f` totals of `mask1` fire pixels, fire patches, zero-fire tiles, and clusters, respectively.
  - **Inner 4-fold cluster splitting (`inner_cluster_4fold`):** Within each outer fold's `outer_train` (19–20 clusters), apply the exact same constrained greedy + swap optimizer over `outer_train` clusters only to partition them into 4 cluster-disjoint inner folds for M2 OOF, GBDT tuning, and M5a cross-conformal calibration.
  - **Macro-regional (`>= 1,000 km`) holdout sensitivity check:** Hold out **South America** (`{T19FDA, T20JQR, T21LVK, T22MEA}` — 4 tiles, `4,354` fire px [`22.6%`], `55` fire patches, `1` zero-fire tile `T19FDA`) as the held-out test region, training on the remaining `22` tiles (`14,920` fire px, `332` fire patches, `3` zero-fire tiles). Minimum haversine center-to-center separation between any holdout tile and any training tile is `5,873.5 km` (`>= 1,000 km` satisfied, with shared swath `20200827T141049` kept entirely inside holdout).
  - **Split manifest versioning:** `split_manifest_id = fusioka_24c_5f_seed42_v1`, persisted with cluster/tile map, fold assignments, per-fold fire/valid/zero-fire summary, macro-regional assignment, and an automated zero-overlap & locked-pair audit report.
- **Evidence and rationale:** GeoTIFF header coordinates across all 26 `scenes/stack_20m/*.tif` files confirm `T52WES–T52VFQ = 223.1 km`, `T39TWN–T39UXT = 509.8 km` (`20200823T072619`), extreme 4-tile fire-pixel skew (`67.87%` in top 4 clusters), and South America separation of `5,873.5 km` (`~22.6%` fire-pixel holdout fraction).
- **Owner and date:** Student project lead · accepted 2026-12-08
- **Affected documents/configs:** `configs/base.yaml`, `docs/DATABASE_AND_DATA_SPEC.md`, `docs/exact_implementation.md`, `src/data/ingest.py`, `src/data/registry.py`
- **Affected runs and required reruns:** All Phase 1 `B_RULES` and Phase 2–6 CV/sensitivity runs.

### D-03 — 20:1 Negative Sampling Allocation, Strata, Seed, and Fold Isolation
- **ID and title:** D-03 — 20:1 Negative Sampling Allocation, Strata, Seed, and Fold Isolation
- **Status:** accepted
- **Decision and exact value:**
  - **Positive retention:** Retain **100%** of valid `mask1 == 1` active-fire pixels inside each `outer_train` fold (`N_pos` pixels).
  - **`20:1` ratio interpretation:** Sample **`20 × N_pos`** total valid non-fire (`mask1 == 0`) pixels per `outer_train` fold (`background_ratio_per_pos = 20`).
  - **Strata definitions (over valid `mask1 == 0` pixels in `outer_train`):**
    1. `hard_swir_clutter`: `valid_mask & (mask1 == 0) & (R_B12 >= 0.25) & (R_B12 / (R_B8A + 1e-8) < 2.0)` (per `DATABASE_AND_DATA_SPEC.md` Section 3).
    2. `ordinary_background`: `valid_mask & (mask1 == 0) & ~hard_swir_clutter`.
  - **Strata allocation:** `50% / 50%` split of the `20×` negative budget: **`10 × N_pos`** sampled uniformly without replacement from `hard_swir_clutter` and **`10 × N_pos`** sampled uniformly without replacement from `ordinary_background`. If either stratum has fewer than `10 × N_pos` pixels in an `outer_train` fold, take 100% of that stratum and fill the remainder up to `20 × N_pos` uniformly from the complementary stratum.
  - **Seed & fold isolation:** Perform sampling independently per `outer_train` fold using deterministic `numpy.random.default_rng(seed + outer_fold)` (`seed = 42` from `configs/base.yaml`), streaming fold-train patches only (never touching `outer_test`, `Seamlines`, or `CalFire`). Record per-fold `N_pos`, `N_hard_clutter`, `N_ordinary_bg`, and `sampling_seed` in the Parquet metadata / registry.
- **Evidence and rationale:** Aligns `PRD.md` Section 7, `DATABASE_AND_DATA_SPEC.md` Section 3 Tier B, and `configs/m1_tabular.yaml` / `m4_hybrid.yaml`, yielding balanced representation of bright roof/soil/cloud SWIR false-alarm candidates while keeping per-fold training tables around `300k–380k` rows (`< 2 GB` total Parquet).
- **Owner and date:** Student project lead · accepted 2026-12-08
- **Affected documents/configs:** `configs/m1_tabular.yaml`, `configs/m4_hybrid.yaml`, `docs/DATABASE_AND_DATA_SPEC.md`, `src/features/build_parquet.py`
- **Affected runs and required reruns:** All Phase 3–6 `M1`, `M4`, `M5a`, `M5b` runs.

### D-04 — Metric Contract v1
- **ID and title:** D-04 — Metric Contract v1 (`metric_contract_version = "v1.0"`)
- **Status:** accepted
- **Decision and exact value:**
  - **Contract identifier & scope:** `metric_contract_version = "v1.0"`. This identifier versions **evaluation metric formulas, valid/ignore pixel masking, zero-positive tile handling, AP/PR-AUC averaging, 8-connected component size bins (`1–2 px`, `3–10 px`, `> 10 px`), FP component attribution, and CalFire evaluation units**. It does **not** freeze a single threshold search grid across stages or protocol revisions: threshold search policies (`B_RULES` deterministic rules; `M2` D-04 181-point grid `0.05..0.95`; `M1`/`M4` D-07 181-point grid `0.05..0.95` vs. `D-09` 1,900-point grid `0.05..0.9999`) are tracked separately via `DECISIONS.md`, `threshold_selection_method`, `threshold_policy` in comparison tables, and `config_hash` (`254305e72e6453fe`/`3d5cb5acb8cd3517` vs. `359f46fe4ef5c9cd`/`868103e4df50e0e0`). Never mix pre-D-09 and D-09 M1/M4 rows in a comparison without explicit provenance labeling.
  - **Valid-pixel mask:** Include only pixels satisfying `valid_mask` (`all(dn != 0)` across `(B12, B11, B8A)` on Fusioka S2 and Seamlines; `mask != 255` on CalFire rule-mask evaluation). Apply the exact same valid-pixel mask across `B_RULES`, `M1`, `M2`, `M4`, and `B_DAFDM`.
  - **Probabilities, binary predictions, and `B_RULES`:**
    - Continuous models (`M1`, `M2`, `M4`, optional `B_DAFDM`) output `p_hat` in `[0, 1]` on every valid native `20 m` pixel; binary mask is `p_hat >= tau*`.
    - `tau*` is tuned strictly inside `outer_train` (`inner_cluster_4fold_oof`) over the 181-point grid `linspace(0.05, 0.95, 181)` (step `0.005`) maximizing `scene_macro_f1`.
    - `B_RULES` deterministic binary masks: `Kato = (KatoNakamura > 0)`, `Liu = (Liu > 0)`, `Murphy = (Murphy > 0)`, `Voting = ((Kato + Liu + Murphy) >= 2)`, `Intersection = ((Kato + Liu + Murphy) == 3)`, with `threshold = NULL` and `threshold_selection_method = 'deterministic_rule'`.
  - **Threshold tie handling:** If multiple thresholds on the 181-point grid achieve the maximum `scene_macro_f1` (within `1e-12`), select the threshold closest to `0.50`; if still tied symmetrically around `0.50`, select the lower threshold (favoring active-fire recall).
  - **Micro aggregation:** Sum valid-pixel `TP`, `FP`, `FN`, `TN` across the entire evaluation split (`outer_test`): `micro_precision = TP / (TP + FP)` (`0.0` if `TP + FP == 0`), `micro_recall = TP / (TP + FN)` (`0.0` if `TP + FN == 0`), `micro_f1 = 2*TP / (2*TP + FP + FN)` (`1.0` if `TP == FP == FN == 0`, else `0.0` if `TP == 0`), `micro_iou = TP / (TP + FP + FN)` (`1.0` if `TP == FP == FN == 0`, else `0.0` if `TP == 0`).
  - **Scene-macro aggregation & zero-positive handling:** Group by MGRS `tile_id` on Fusioka S2. Compute `scene_macro_f1` and `scene_macro_iou` as the unweighted arithmetic mean of per-tile `F1` and `IoU` over **fire-bearing scenes only** (`GT_fire_pixels > 0` in that fold, i.e., `scene_macro_fire_f1`), with `F1 = 0.0` / `IoU = 0.0` when `TP == 0` on a positive tile. Handle zero-positive tiles (`T19FDA`, `T43TGH`, `T21WXU`, `T30PYB`) separately via `zero_fire_tile_fp_rate = FP_zero_tiles / valid_px_zero_tiles` and `zero_fire_tile_fp_pixels` so a 1-pixel FP does not cause a `1.0 -> 0.0` discontinuity inside the fire-segmentation macro mean. On zero-fire Seamlines, report `seamline_fp_rate = FP / valid_px` and `seamline_fp_pixels` (with F1/IoU/PR-AUC left `NULL`).
  - **PR-AUC aggregation:** Pooled micro `sklearn.metrics.average_precision_score(y_valid, p_valid)` over all valid `20 m` pixels in the evaluation split (`outer_test`). Set to `NULL` when the split has zero positives (`Seamlines`) or when a model produces only binary rule masks without continuous scores (`B_RULES`).
  - **Connected-component connectivity, size bins, and FP attribution:**
    - Use **8-connectivity** (`3×3` all-ones structuring element) per `256×256` valid patch (or `512×512` chip), masked to `valid_mask`.
    - Size bins: `tiny_1_2px` (`1 <= area <= 2`), `small_3_10px` (`3 <= area <= 10`), `large_gt_10px` (`area > 10`).
    - **Size-stratified `IoU_b`:** For each patch, assign every `TP` pixel in GT component `G_j` to `bin(G_j)` and every `FN` pixel in `G_j` to `bin(G_j)`. For each predicted component `P_k`: (a) if `P_k` overlaps one or more GT components, assign all `FP` pixels of `P_k` to the bin of the GT component with the largest overlap area (tie-broken by largest GT component area, then smallest bin); (b) if `P_k` overlaps zero GT components, assign all `FP` pixels of `P_k` to `bin(P_k)` (predicted component's own size bin). Accumulate `(TP_b, FP_b, FN_b)` across the evaluation fold so `sum_b TP_b == micro_TP`, `sum_b FP_b == micro_FP`, `sum_b FN_b == micro_FN`, and compute `IoU_b = TP_b / (TP_b + FP_b + FN_b)` (plus companion `Recall_b = TP_b / (TP_b + FN_b)`).
  - **CalFire units (cross-referenced with D-05):** Evaluate distributed SWIR-rule masks (`0/1` over `mask != 255` across `432` test chips) as `calfire_rule_mask_f1` and `calfire_rule_mask_iou` (labeled rule-mask agreement). Evaluate the separate `233`-chip `analyst_review/hand_masks` subset only at chip presence (`calfire_review_chip_agreement`) and 8-connected object-overlap F1 (`calfire_review_component_agreement`).
- **Evidence and rationale:** Resolves every open metric definition required by `IMPLEMENTATION_PLAN.md` Section 4 and `PRD.md` Section 7 before Phase 1 `B_RULES` evaluation, eliminates 0-positive scene F1 discontinuity, and ensures exact pixel conservation across size-stratified IoU bins.
- **Owner and date:** Student project lead · accepted 2026-12-08
- **Affected documents/configs:** `configs/m1_tabular.yaml`, `configs/m2_unet.yaml`, `configs/m4_hybrid.yaml`, `docs/PIPELINE_AND_EXPERIMENTS.md`, `src/eval/metrics.py`, `src/data/ingest.py`
- **Affected runs and required reruns:** All Phase 1–6 model evaluations (`B_RULES`, `B_DAFDM`, `M1`, `M2`, `M4`).

### D-05 — CalFire S2-25Fires v1.0.0 Test Incidents, Input Mapping, Normalization Profile, and Review Schema
- **ID and title:** D-05 — CalFire S2-25Fires v1.0.0 Test Incidents, Input Mapping, Normalization Profile, and Review Schema
- **Status:** accepted
- **Decision and exact value:**
  - **Release pin & held-out test incidents:** Pinned Zenodo release **v1.0.0** (`10.5281/zenodo.22713948`, companion *Elsevier Data in Brief* 2026 DOI `10.1016/j.dib.2026.113357`). Published `partitions.csv` divides `25` fires (`2,148` chips) into `18` train (`1,470` chips), `3` val (`246` chips), and **`4` test incidents (`432` chips, `156` rule-fire chips, `71,451` rule-fire pixels)**: `CALDWELL` (`126` chips / `26` fire / `6,954` px), `Hopkins` (`72` / `35` / `19,599`), `Slater` (`108` / `63` / `26,769`), and `Windy` (`126` / `32` / `18,129`). Evaluate **strictly zero-shot on the 4 test incidents (`432` chips)**; never use any CalFire `train`, `val`, or `test` chip for training, normalization, threshold selection, or model selection.
  - **Input mapping & Fusioka normalization profile:** `images/*.png` are `(512, 512, 3) uint8` ordered `(R=B12, G=B11, B=B8A)`. Before normalization, compute `sat_swir = (u8_B11 == 255) | (u8_B12 == 255)` and map to reflectance via `R = float32(u8) / 255.0 * [0.60, 0.50, 0.45]`. Apply only the matching Fusioka `outer_train` normalization statistics (`mean`, `std` with `min_std_floor = 1e-6`, `computed_from_split = 'outer_train'`) when running fold-level zero-shot inference.
  - **Mask interpretation & dual evaluation units:**
    1. **Distributed SWIR-rule masks (`masks/*.png`, `{0, 1, 255}`):** Exclude `mask == 255` (`ignore`) from loss/metrics; report pixel-level `calfire_rule_mask_f1` and `calfire_rule_mask_iou` across valid pixels of the `432` test chips (`rule_mask_agreement` denominator = valid test pixels), explicitly labeled as SWIR-rule agreement and never independent human ground truth.
    2. **Analyst review masks (`analyst_review/hand_masks/*.png`, `233` chips = `54%` of test split: `caldwell: 76`, `hopkins: 22`, `slater: 58`, `windy: 77`, values `{0, 1}`, `55` non-empty masks):** Evaluate strictly at **chip presence** (`calfire_review_chip_agreement`, `N = 233` reviewed test chips) and **8-connected component overlap F1** (`calfire_review_component_agreement`, >= 1 px overlap matching across the `233` reviewed chips), never pixel IoU per `analyst_review/README.md`.
- **Evidence and rationale:** Verified directly against `data/raw/calfire_s2_25fires/{README.md,DATASHEET.md,partitions.csv,summary.csv,analyst_review/README.md}` and pixel-level scan of all `2,148` image-mask pairs and `233` analyst PNGs.
- **Owner and date:** Student project lead · accepted 2026-12-08
- **Affected documents/configs:** `configs/base.yaml`, `configs/m4_hybrid.yaml`, `configs/m5_uq_xai.yaml`, `docs/DATABASE_AND_DATA_SPEC.md`, `src/data/datasets.py`, `src/eval/metrics.py`
- **Affected runs and required reruns:** All Phase 4–6 CalFire zero-shot evaluations (`M1`, `M2`, `M4`, `M5a`, `M5b`).

### D-06 — Hardware Profile, Storage Budget, Runtime Plan, and Provisioned Dependencies
- **ID and title:** D-06 — Hardware Profile, Storage Budget, Runtime Plan, and Provisioned Dependencies
- **Status:** accepted
- **Decision and exact value:**
  - **Isolated Python environment:** `.venv/` provisioned on **CPython `3.11.18`** via `uv sync --locked` from `uv.lock`, `pyproject.toml`, and `requirements.txt`. Verifies all `23` required runtime packages including **`tifffile==2026.3.3`** (needed for 6-band and 3-band `uint16` Fusioka GeoTIFFs; `osgeo`, `gdal`, `rasterio`, and `ee` remain absent).
  - **Measured host hardware (`outputs/logs/phase0_preflight.json`):** `Linux 7.0.0-44-generic`, `16` logical CPUs, RAM `14.85 GB` total / `9.16 GB` available, Free disk `87.0 GB` (satisfies `min_disk_free_ingestion_gb = 25.0` and `min_disk_free_steady_gb = 10.0`), GPU **`NVIDIA GeForce RTX 4060 Laptop GPU`**, VRAM `7.67 GB` total / `7.57 GB` free, CUDA `true` (`torch 2.15.0+cu132`, `torchvision 0.29.2+cu132`), resolved `hardware_profile = "gpu_small_crop_fp16"` (`4.0 <= 7.57 < 12.0`).
  - **Phase runtime & storage plan:** Local CPU handles Phase 1 ingestion/splits/`B_RULES`, Phase 3 Parquet + `M1`/`M4` GBDTs, Phase 4 Seamlines/CalFire zero-shot scoring, Phase 5 `M5a` Conformal Triage, and Phase 6 `M5b` `TreeSHAP` + reporting (`max_host_ram_gb = 10.0`). Stage-1 DL (`M2`, optional `B_DAFDM`) runs either locally under `gpu_small_crop_fp16` (`batch_size_small_gpu = 8`, `fp16` AMP on `256×256` patches) or on Google Colab T4 (`gpu_t4_fp16`, `batch_size_t4 = 16`), streaming full-resolution maps through feature extraction without persisting full scene arrays and enforcing `< 200 MB` combined retained checkpoints + `outputs/`, `< 5 MB` `outputs/logs/`, and `< 2 GB` `data/features/*.parquet`.
- **Evidence and rationale:** Verified via `.venv/bin/python -m src.utils.preflight` (exit `0`), `uv lock --check`, and `.venv/bin/pytest -v` (`8 passed` in `6.91s`).
- **Owner and date:** Student project lead · accepted 2026-12-08
- **Affected documents/configs:** `pyproject.toml`, `requirements.txt`, `uv.lock`, `src/utils/preflight.py`, `tests/test_environment.py`, `configs/base.yaml`, `docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md`
- **Affected runs and required reruns:** Baseline runtime environment for all Phases 1–6.

### D-07 — Stage-2 GBDT Warmup Guard, Uniform-Horizon OOF, and Horvitz–Thompson Threshold Objective
- **ID and title:** D-07 — Stage-2 GBDT Warmup Guard, Uniform-Horizon OOF, and Horvitz–Thompson Threshold Objective
- **Status:** accepted
- **Decision and exact value:**
  - **Early-stopping warmup guard (`min_early_stopping_warmup_rounds = 100`):** Retain `metric: average_precision` (`LightGBM`), `eval_metric: aucpr` (`XGBoost`), and `early_stopping_rounds: 50` from `configs/m1_tabular.yaml` and `configs/m4_hybrid.yaml`, and enforce a minimum warmup of `100` boosting rounds (`best_iter in [100..1000]`) before applying the 50-round patience stopping check on each inner fold. Set the outer-train refit tree count to `N_trees = max(1, round(mean(best_iter_0..3)))` and record both raw unguarded and warmup-guarded inner iterations in provenance.
  - **Uniform-horizon inner OOF predictions (`oof_tree_count_refit = true`):** Generate the `inner_cluster_4fold_oof` probability predictions used for `tau*` tuning (and downstream `M5a` calibration) by fitting each inner fold `k in 0..3` strictly on `inner_fold != k` for `N_trees` rounds and predicting held-out on `inner_fold == k`, ensuring every OOF score shares the refitted outer-train model's boosting horizon and probability scale.
  - **Horvitz–Thompson stratum-weighted `scene_macro_fire_f1` (`oof_stratum_weighting = "horvitz_thompson_outer_train"`):** When sweeping the 181-point grid `linspace(0.05, 0.95, 181)` on `D-03`-sampled `inner_cluster_4fold_oof` rows inside `outer_train`, compute per-tile `F1 = 2*TP / (2*TP + FP_HT + FN)` over positive-fire tiles using that outer fold's `outer_train` Horvitz–Thompson inverse inclusion weights (`w_pos = 1.0`, `w_hard = N_hard_avail / n_hard_sampled`, `w_ord = N_ord_avail / n_ord_sampled`), preserving exact `D-04` tie-breaking (`1e-12` tolerance, closest to `0.50`, then lowest threshold).
- **Evidence and rationale:** Verified strictly on `outer_train` inner-CV curves (without touching any `outer_test` data): (1) under `lr = 0.03`, `average_precision`/`aucpr` on `20:1` sampled `inner_val` saturates near `0.998–0.9999` within `7–16` trees while binary log-loss (`~0.11–0.18`) and probabilities (`p_hat <= 0.15`) remain unconverged, causing raw patience-50 stopping to halt individual inner folds prematurely (`7–29` trees) and dragging pooled OOF `tau*` down to `0.135–0.310`; `100` rounds (`lr * 100 = 3.0`) prevents premature collapse across all 20 fold/model combinations; (2) because Phase 2 discarded full-resolution `outer_train` `M2` probability maps under the `< 200 MB` budget (`exact_implementation.md`), `M4` `outer_train` OOF exists only on `D-03` sampled rows (`w_hard ~ 803–1129`, `w_ord ~ 2672–3099`), and `HT` weighting directly restores unbiased full-scene false-positive scaling (verified inside Fold 0 `outer_train` full-pixel inner-2 diagnostic: `+0.198` `scene_macro_f1` over unweighted `tau*`).
- **Owner and date:** Phase 3 engineering & protocol audit · accepted 2026-12-09
- **Affected documents/configs:** `configs/m1_tabular.yaml`, `configs/m4_hybrid.yaml`, `src/models/tabular_gbdt.py`
- **Affected runs and required reruns:** All Phase 3–6 `M1`, `M4`, `M5a`, `M5b` runs (`B_RULES` Phase 1 and `M2` Phase 2 are unaffected).

### D-08 — Exact Finite-Sample Conformal Rank for M5a
- **ID and title:** D-08 — Exact Finite-Sample Conformal Rank for M5a
- **Status:** accepted
- **Decision and exact value:** For calibration sample size `n` and alpha `α`, compute `k = min(ceil((n + 1) * (1 - α)), n)` and select the `k`th smallest score, counting from 1. The streaming implementation uses the equivalent zero-based index `k - 1`. Keep `quantile_method: "higher"` as a record of higher order-statistic selection; do not obtain the value by applying NumPy's interpolated “higher” quantile to `k/n`.
- **Evidence and rationale:** The previous calculation selected NumPy's next higher order statistic for cases where `k < n`; the existing test used the same calculation as the implementation and therefore did not independently verify the rank. Hand-ranked examples and independent sorted-score expectations now define the intended behavior.
- **Owner and date:** Student project lead · accepted 2026-12-11 under authorization to execute the improvement plan
- **Affected documents/configs:** `src/uq_xai/conformal.py`, `configs/m5_uq_xai.yaml`, `docs/exact_implementation.md`, `docs/PIPELINE_AND_EXPERIMENTS.md`, `tests/test_conformal.py`, `tests/test_environment.py`
- **Affected runs and required reruns:** All Phase 5 M5a calibration, conformal audit, pixel/patch/scene summary, Seamlines, and CalFire results must be regenerated with the corrected rank. M1/M2/M4 fitting and M5b are unchanged unless the final model package changes.

### D-09 — Expanded Inner-Fold Threshold Search for M1 and M4
- **ID and title:** D-09 — Expanded Inner-Fold Threshold Search for M1 and M4
- **Status:** accepted
- **Decision and exact value:** For M1 and M4, sweep `1,900` evenly spaced cutoffs from `0.05` through `0.9999` inside each outer-training split. Keep the D-04 tie-breaking rule and D-07 Horvitz–Thompson weighted scene-macro fire F1 objective. Use the same search range for both GBDT stages and both libraries.
- **Evidence and rationale:** Re-running the saved `inner_cluster_4fold_oof` probabilities reproduced every old M4 threshold exactly on the accepted `0.05–0.95`/`181`-point grid. A training-only diagnostic on the wider grid selected M4 thresholds from `0.9459–0.9994` for LightGBM and `0.9639–0.9979` for XGBoost, with mean inner objective increases of about `0.091` and `0.108`, respectively. These are inner selection scores, not held-out performance claims. The diagnostic used no outer-test, Seamlines, or CalFire results.
- **Owner and date:** Student project lead · accepted 2026-12-11 under authorization to execute the improvement plan
- **Affected documents/configs:** `configs/m1_tabular.yaml`, `configs/m4_hybrid.yaml`, `src/models/tabular_gbdt.py`, `docs/DECISIONS.md`
- **Affected runs and required reruns:** Re-run all five outer folds for M1/M4 LightGBM/XGBoost, regenerate same-fold Phase 3 comparisons and tables, and rescore Seamlines and CalFire with the newly selected thresholds. Regenerate Phase 6 threshold-stratified sample manifests and reports if M1/M4 thresholds change. M2 is unaffected. M5a will be recalculated with D-08 on the finally selected model package.

---

## Proposed Pre-Registered Experiments (Phases B & C — Not Accepted Protocol Changes)

These entries pre-register candidate experiments under [FINAL_RESULTS_IMPROVEMENT_PLAN.md](FINAL_RESULTS_IMPROVEMENT_PLAN.md) before execution. Marking an entry `proposed` authorizes controlled inner-fold evaluation and paired reporting only; it does **not** alter the accepted `D-01`–`D-09` baseline protocol or baseline config hashes unless separately approved in Phase D.

### Proposed Screening & Acceptance Rule (Phases B & C)
- **Inner-only selection requirement:** All checkpoint epochs, thresholds, loss variants, sampling adjustments, tree counts, sample weights, hyperparameters, and calibration choices are selected strictly from `outer_train` inner-cluster evidence (`inner_4fold_splits` / `inner_cluster_4fold_oof`). Outer-test folds are evaluated once per frozen candidate for paired reporting only (development CV estimates; prior outer-fold scores were previously inspected) and never rank or retune candidates. Seamlines and CalFire remain post-selection descriptive checks only.
- **Proposed adoption bar (relative to paired baseline):**
  - **Primary gain:** `>= +0.020` absolute mean inner `oof_scene_macro_f1` (Phase B full-population M2 OOF; Phase C HT-weighted M1/M4 OOF) across the 5 outer folds.
  - **Guardrails:** mean inner `micro_f1 >= baseline - 0.010`, pooled inner `tiny_1_2px` IoU `>= baseline - 0.020` (for M2 full-pop OOF; inner AP `>= baseline - 0.005` for Phase C), and zero-fire tile FP rate `<= max(2.0 * baseline_zf_fpr, 2.0e-5)`. Any candidate failing a hard operational/integrity constraint (non-finite output, cluster leakage, >200 MB outputs, >2 GB features) is rejected immediately.

### D-10 (Proposed) — Phase B1 Threshold Sensitivity & B2 M2 Checkpoint Objective
- **ID and title:** D-10 — Phase B1 M2 Threshold Sensitivity Audit & B2 M2 Checkpoint Selection Objective
- **Status:** completed (screening rejected; `D-09` retained — see `D-17`)
- **B1 Hypothesis & single change:** Verify saved M2 (`834683611a2a081d`) inner-cluster OOF provenance and investigate Fold 1 hitting the `0.95` grid ceiling without retraining. Determine whether saved D-03 sampled OOF Parquets (`m2_oof_dl_spatial_fold*.parquet`) resolve full-population threshold behavior above `0.95`, and add full-curve inner sweep persistence (`[0.05, 0.95]` and diagnostic `[0.05, 0.9999]`) to future M2 runs.
- **B2 Hypothesis & single change:** Baseline `train_single_inner_model` selects `best_epoch` by validation `micro_f1@0.50` (causing 4/20 inner folds to peak early at epoch 12 even though `tau*` sits at `0.74–0.95`). Replacing `val_f1_05` with a threshold-independent objective (`val_ap` via bounded-RAM `float16`-logit AP) or a scene-macro-aligned objective (`val_scene_macro_f1_best` on `inner_val` over `[0.05, 0.95]`) is hypothesized to improve inner-cluster `oof_scene_macro_f1`.
- **Fixed factors:** `ResNet18-UNet`, 3 bands `(B12, B11, B8A)`, ImageNet init, `FocalTverskyLoss`, `AdamW(lr=3e-4, wd=1e-4)`, CosineAnnealingLR (`40` epochs), `bs=8`, `D4` augmentations, `balanced_1pos_to_3bg_clutter`, `seed=42`, identical batch draws within one deterministic run per fold, `fusioka_24c_5f_seed42_v1`.
- **Candidates:** `val_f1_05` (baseline reference), `val_ap`, `val_scene_macro_f1_best`.
- **Inner selection rule & budget:** Select winner on 5-fold mean inner `oof_scene_macro_f1` + guardrails (`D-04` `[0.05, 0.95]` primary; also log diagnostic `[0.05, 0.9999]` inner curve). Estimated GPU time ~2.5 h, extra retained `outputs/` `< 25 MB` (temporary `.pth` deleted per fold; `export_handoff=False` during screening so `data/features/` stays `< 2 GB`).
- **Owner and date:** Student project lead · proposed 2026-12-11
- **Affected documents/configs:** `src/eval/metrics.py`, `src/models/m2_unet.py`, `configs/m2_unet.yaml` (unchanged until Phase D freeze)
- **Affected runs and required reruns:** Isolated experimental B2 runs (`outputs/tables/experiments/`); only if an M2 candidate is selected in Phase D will M2 OOF/handoff and downstream M4/Phase 4–6 be rebuilt.

### D-11 (Proposed) — Phase B3 M2 Loss Ablation (`focal_tversky` vs `bce_plus_dice`)
- **ID and title:** D-11 — Phase B3 M2 Loss Ablation (`bce_plus_dice` vs `focal_tversky`)
- **Status:** completed (screening rejected; `D-09` retained — see `D-17`)
- **Hypothesis & single change:** Compare configured `bce_plus_dice` (`0.5 * BCE + 0.5 * Dice`) against baseline `focal_tversky` (`tversky_alpha=0.3, beta=0.7, gamma=0.75`). Test whether balanced BCE+Dice improves probability calibration, tiny-fire IoU, or scene-macro F1 under identical folds and training settings.
- **Fixed factors:** Identical architecture, folds, seed `42`, optimizer, schedule, `40` epochs, `bs=8`, `D4` augmentations, patch sampler, `D-04` threshold tuning, checkpoint rule (matching B2 baseline `val_f1_05` for isolated single-factor comparison, while also recording `val_ap` and `val_scene_macro_f1` epoch curves).
- **Inner selection rule & budget:** Evaluate full-population `outer_train` OOF `scene_macro_f1`, `micro_f1`, `AP`, `tiny/small/large` IoU, and `zero_fire_tile_fp_rate`. Estimated GPU time ~2 h, extra `outputs/` `~22 MB`.
- **Owner and date:** Student project lead · proposed 2026-12-11
- **Affected documents/configs:** `configs/m2_unet.yaml` (`ablations.bce_plus_dice`), `src/models/m2_unet.py`
- **Affected runs and required reruns:** Isolated `m2_bce_plus_dice_*` artifacts under `outputs/tables/experiments/` and `outputs/predictions/experiments/`.

### D-12 (Proposed) — Phase B4/B5 M2 Training Settings & Size-Aware Sampling
- **ID and title:** D-12 — Phase B4 Training Schedule / HParams & B5 Size-Aware Patch Sampling
- **Status:** completed (B4 curve-saturated; B5 screening rejected; `D-09` retained — see `D-17`)
- **Hypothesis & single change:**
  - **B4 (conditioned on B2/B3 epoch curves):** Only if the full 40-epoch curves demonstrate systematic underfitting, LR instability, or late-epoch overfitting, pre-register and test a small candidate set for ONE training factor (e.g., `lr` or `weight_decay`).
  - **B5 (conditioned on component-size audit):** Because `77/387` (`19.9%`) fire patches contain only `1–2 px` tiny components (`136` fire px = `0.71%` of `19,274` fire px) and batch Tversky/Dice loss weights pixels linearly, test `2x` training-only oversampling of tiny-containing fire patches (`neg_ratio=3` preserved, validation/test strictly natural).
- **Fixed factors:** Architecture, folds, seed, loss, optimizer, `D-04` threshold sweep, `D-03` M1/M4 sampling untouched.
- **Inner selection rule & budget:** 5-fold inner `oof_scene_macro_f1` + tiny-fire IoU + guardrails (~2 h GPU per run, `~22 MB` OOF if retained).
- **Owner and date:** Student project lead · proposed 2026-12-11
- **Affected documents/configs:** `src/data/datasets.py`, `src/models/m2_unet.py`
- **Affected runs and required reruns:** Isolated experimental artifacts only.

### D-13 (Proposed) — Phase C1 LightGBM Row Bagging Activation (`subsample_freq`)
- **ID and title:** D-13 — Phase C1 LightGBM Row Bagging (`subsample_freq` with `subsample: 0.8`)
- **Status:** completed under corrected inner recomputation (`eval_outer_test=False`; screening rejected; `D-09` retained; pre-fix Stage B preserved exploratory-only — see `D-17`)
- **Hypothesis & single change:** Both `configs/m1_tabular.yaml` and `configs/m4_hybrid.yaml` set LightGBM `subsample: 0.8` (`bagging_fraction: 0.8`), but saved `.txt` boosters confirm `bagging_freq: 0` (row bagging disabled in LightGBM 4.7.0). Enabling nonzero `subsample_freq` in `{1, 5}` (vs `0` baseline) may reduce variance across spatially clustered training pixels.
- **Fixed factors:** `subsample: 0.8`, all other LightGBM parameters, XGBoost completely unchanged, D-03 sampled Parquet tables (`359f46fe4ef5c9cd` / `868103e4df50e0e0` feature stores), D-07 warmup/refit & HT objective, D-09 1,900-pt grid.
- **Candidates:** `subsample_freq in {0 (baseline), 1, 5}` evaluated across M1 and M4 LightGBM.
- **Inner selection rule & budget:** Select `subsample_freq` per stage by 5-fold mean inner `oof_ht_scene_macro_f1` (tie-break inner HT `AP` then HT `log_loss`), then evaluate the frozen candidate across all 5 outer folds (~20 min CPU).
- **Owner and date:** Student project lead · proposed 2026-12-11
- **Affected documents/configs:** `src/models/tabular_gbdt.py` (logging effective parameters & isolated candidate runner); `configs/m1_tabular.yaml` & `configs/m4_hybrid.yaml` unchanged until Phase D.
- **Affected runs and required reruns:** Isolated experimental LightGBM M1/M4 runs.

### D-14 (Proposed) — Phase C2 Population-Aware GBDT Fitting & Weighted Tree Selection
- **ID and title:** D-14 — Phase C2 Inverse-Inclusion Training Weights & Weighted Inner-Validation Tree Selection
- **Status:** completed under corrected inner recomputation (`eval_outer_test=False`; C2a & C2b screening rejected; `D-09` retained; pre-fix Stage B preserved exploratory-only — see `D-17`)
- **Hypothesis & single change:**
  - **C2a (Population-weighted training fit):** Unweighted `20:1` fits treat `hard_swir_clutter` (`w_hard ~ 803–1129`) and `ordinary_background` (`w_ord ~ 2672–3099`) equally against positives (`w_pos = 1.0`). Test `sample_weight` using actual per-stratum D-03 inverse inclusion weights (normalized/scaled cleanly if needed to preserve Hessian splitting stability with `min_child_weight`, keeping exact stratum ratios `1 : w_hard : w_ord`).
  - **C2b (Weighted validation tree selection):** Keeping unweighted training fixed, test `eval_sample_weight` with actual HT stratum weights on `inner_val` monitoring `average_precision`/`aucpr` vs `binary_logloss`/`logloss` for `N_trees` selection.
- **Fixed factors:** Feature schema (`13`/`18`), D-03 sampling, D-07 uniform-horizon OOF & HT `scene_macro_f1` threshold objective, D-09 1,900-pt grid.
- **Inner selection rule & budget:** Inner HT `oof_ht_scene_macro_f1`, inner HT `AP`, inner HT `logloss`, and inner HT zero-fire FPR; ~15–20 min CPU per candidate.
- **Owner and date:** Student project lead · proposed 2026-12-11
- **Affected documents/configs:** `src/models/tabular_gbdt.py`
- **Affected runs and required reruns:** Isolated Phase C2 experimental tables/checkpoints.

### D-15 (Proposed) — Phase C3 Bounded Tuning, C4 Calibration & C5 Feature-Mismatch Audit
- **ID and title:** D-15 — Phase C3 Bounded GBDT Tuning, C4 Inner Calibration/Error Audit & C5 M2 OOF-vs-Ensemble Mismatch
- **Status:** completed under corrected evidence gates (`C4` corrected inner recomputation completed, screening rejected; `C5` bounded strictly to Fold 0 / inner-fold 0 pilot; `C3` executed per `D-16` — see `D-17`)
- **Hypothesis & single change:**
  - **C3:** Using inner-cluster curves from C1/C2, test one parameter family at a time with a small predeclared candidate set (e.g., regularization/complexity `min_child_samples`/`min_child_weight` or `num_leaves`/`max_depth` or `reg_lambda`).
  - **C4:** Inspect inner-OOF reliability, PR, and stratified errors (`hard_swir_clutter`, `ordinary_background`, `sat_swir`, component size). Test inner-cluster post-hoc calibration (Platt/isotonic fitted on inner OOF only) as a separate candidate on HT `logloss`/`Brier`/`scene_macro_f1`.
  - **C5:** Quantify the shift between single held-out inner-model M2 features vs 3/4-model-mean ensemble M2 features strictly on cluster-held-out rows (using blind pairwise `M2_{f,-{k,j}}` models on `inner_fold == k` inside `outer_train`) and estimate compute/storage cost of cross-fitted ensemble M2 features before deciding on any Phase D rebuild.
- **Fixed factors:** Locked 18-feature M4 formulation (no residual/new feature schema), 24-cluster splits, D-03/D-07/D-09 rules.
- **Owner and date:** Student project lead · proposed 2026-12-11
- **Affected documents/configs:** `src/models/tabular_gbdt.py`, diagnostic scripts/outputs under `outputs/tables/experiments/`.

### D-16 (Proposed) — Phase C3 Bounded L2 Leaf Regularization Sweep (`reg_lambda`)
- **ID and title:** D-16 — Phase C3 Bounded L2 Regularization (`reg_lambda in {1.0, 10.0, 50.0}`) Across M1 and M4
- **Status:** completed under corrected inner recomputation (`eval_outer_test=False`; screening rejected; `D-09` retained; pre-fix Stage B preserved exploratory-only — see `D-17`)
- **Hypothesis & single change:** Inner-fold curves from C1, C2b, and C4 show that unbagged GBDTs overfit clustered training backgrounds (C1 bagging gain), stop early well below `n_estimators = 1000` (`231–298` trees under `val_unw_ap`, `354–491` under `val_ht_logloss`), and produce sharp tail predictions on `hard_swir_clutter`. Increasing leaf L2 regularization (`reg_lambda` in `{1.0 (baseline), 10.0, 50.0}` mapped identically to LightGBM `reg_lambda` and XGBoost `reg_lambda`) may damp extreme leaf weights and improve inner HT `scene_macro_f1` / `AP` / `logloss`.
- **Fixed factors:** Config baselines (`configs/m1_tabular.yaml`, `configs/m4_hybrid.yaml`) including `subsample_freq: 0`, `num_leaves: 63`, `max_depth: 6`, `min_child_samples: 30`, `min_child_weight: 5.0`, `learning_rate: 0.03`, `n_estimators: 1000`, `D-03` sampling, `D-07` warmup/refit & HT objective, and `D-09` 1,900-pt grid.
- **Candidates:** `reg_lambda_1_baseline` (`reg_lambda=1.0`), `reg_lambda_10` (`reg_lambda=10.0`), `reg_lambda_50` (`reg_lambda=50.0`) across M1 & M4 (`lightgbm`, `xgboost`).
- **Inner selection rule & budget:** Run Stage A (inner 4-fold OOF only, ~18 min CPU, `< 2 GB` RSS); advance any candidate beating `reg_lambda_1_baseline` on 5-fold mean inner `oof_ht_scene_macro_f1` (tie-break inner HT `AP`, then HT `logloss`) to frozen Stage B outer evaluation (~30–60 min CPU depending on advancing subset).
- **Owner and date:** Student project lead · proposed 2026-12-12
- **Affected documents/configs:** `src/eval/phase_c_experiments.py` (`configs/*.yaml` unchanged until Phase D).
- **Affected runs and required reruns:** Isolated `phase_c3_reg_lambda*` tables/logs only.

### D-17 — `sweep_weighted_threshold_grid` Metric-Contract Fix & Phase B/C Inner-Only Adoption Outcome (`D-09` Retained)
- **ID and title:** D-17 — Weighted Threshold Sweep Metric-Contract Remediation & Phase B/C Corrected Inner Audit (`D-09` Retained)
- **Status:** accepted (metric-contract bugfix & audit closeout; no change to locked `D-09` model protocol)
- **Decision & fix:** Fixed `src/eval/phase_bc_experiments.py::sweep_weighted_threshold_grid`, which previously set zero-fire tile F1 to `1.0` or `0.0` and averaged it into `weighted_scene_macro_f1`. Updated it to compute HT-weighted F1 over fire-bearing tiles (`y_arr > 0`) only, exclude zero-fire tiles from `weighted_scene_macro_f1`, continue reporting zero-fire false alarms separately (`weighted_zf_fp_rate`, `weighted_zf_fp_weight`, `zero_fire_tile_fp_pixels`, `zero_fire_tile_fp_rate`, `n_pos_tiles`, `n_zero_tiles`), preserve the D-04 tie rule (`1e-12`, closest to `0.50`, min), match `select_threshold_oof_weighted` on `D-09` (`[0.05, 0.9999]` / `1,900` points), and explicitly raise `ValueError` on evaluation sets with zero positive-fire tiles. Audited sibling utilities (`src/eval/metrics.py::sweep_threshold_grid`, `StreamingThresholdSweep`, `TileMetricsAccumulator`, and `src/models/tabular_gbdt.py::select_threshold_oof_weighted`): all already averaged positive-fire tiles only and raised `ValueError` when none existed. Added regression test `test_sweep_weighted_threshold_grid_excludes_zero_fire_tiles_and_matches_d09` in `tests/test_metrics_and_b_rules.py`.
- **Corrected Phase B audit (`B1` rerun; `B2`–`B5` positive-tile verified):**
  - **B1 (`audit_saved_m2_oof_threshold_sensitivity`):** Rerun under fixed sweep (`outputs/tables/experiments/phase_b1_m2_threshold_{summary.csv,curves.csv,provenance.json}`). Saved full-population D-04 thresholds remain `[0.74, 0.95, 0.945, 0.905, 0.82]` (`oof_scene_macro_f1` `[0.6862, 0.6904, 0.6988, 0.6660, 0.6597]`); corrected sampled HT `d04_ht_sampled_smf1` is `[0.902423, 0.906326, 0.814914, 0.783897, 0.815290]`. Does not alter M2 probability features; no M2/M4 retraining required.
  - **B2 (`val_f1_05` vs `val_ap` vs `val_scene_macro_f1_best`):** 5-fold mean inner `oof_scene_macro_f1`: `0.6792` vs `0.6754` vs `0.6824` (`+0.0032 < +0.020`). Paired outer CV: `0.7903`/`0.6717`/`0.8494`, `0.7961`/`0.6784`/`0.8546`, `0.7991`/`0.6798`/`0.8465` (micro F1 / scene-macro F1 / AP).
  - **B3 (`bce_plus_dice`, hash `8abde764c98def20`):** Inner `0.6819` (`+0.0027 < +0.020`); outer CV `0.7989` micro F1 / `0.6736` scene-macro F1 / `0.8557` AP, `iou_tiny=0.1860`.
  - **B4 (40-epoch curves):** Epochs 36–40 delta `-0.0004` (B2) and `-0.0001` (B3) scene-macro F1; saturation confirmed, no B4 hyperparameter sweep justified.
  - **B5 (`2x` tiny oversampling):** Inner `0.6896` (`+0.0103 < +0.020`); outer CV `0.8011` micro F1 / `0.6814` scene-macro F1 / `0.8598` AP / `0.2136` `iou_tiny` (`0.8274` pooled F1).
- **Corrected Phase C inner-only recomputation (`eval_outer_test=False`, `outputs/tables/experiments/phase_c{1,2a,2b,3,4}_corrected_inner_*` & `outputs/tables/phase_bc_experiment_log.json`):**
  - Note on viewed Stage B outputs: Earlier pre-fix Stage B artifacts (`phase_c1_row_bagging_outer_*`, `phase_c2a_stage_b_*`, `phase_c2b_stage_b_*`, `phase_c3_stage_b_*`) are preserved unmodified and labeled exploratory under the pre-fix sweep in `outputs/tables/experiments/EXPLORATORY_STAGE_B_NOTICE.md` and `outputs/tables/phase_bc_experiment_log.json`; they were excluded from candidate selection and no new Stage B outer runs were launched. Runtime-capped Phase C `max_n_jobs=4` hashes during recomputation were `M1` `84c4704e315aecdb` and `M4` `5f5195c25354a743`.
  - **C1 (`subsample_freq in {0, 1, 5}`):** `M1 LGBM` `0.8477 -> 0.8530` (`+0.0053` at `freq=1`), `M4 LGBM` `0.8391 -> 0.8446` (`+0.0056` at `freq=1`). `passes_screening_adoption_bar == False`.
  - **C2a (`fit_unweighted`, `fit_ht_raw`, `fit_ht_mean1`):** Baseline won `M1 LGBM` (`0.8477`), `M1 XGB` (`0.8494`; weighted XGB `0.1412` / `0.0`), and `M4 XGB` (`0.8362`; weighted XGB `0.1715` / `0.0`, with corrected `wide_oof_ht_scene_macro_f1=0.0` on `fit_ht_mean1`); `M4 LGBM` `fit_ht_mean1` (`0.8479`, `+0.0088`) failed the AP guardrail (`0.8021`, `-0.0061`). `passes_screening_adoption_bar == False`.
  - **C2b (`val_unw_ap`, `val_ht_ap`, `val_ht_logloss`):** `M1 XGB` baseline won (`0.8494`); `M1 LGBM` `val_ht_ap` (`0.8529`, `+0.0052`), `M4 LGBM` `val_ht_ap` (`0.8417`, `+0.0027`), and `M4 XGB` `val_ht_logloss` (`0.8475`, `+0.0113`) all failed the AP guardrail (`-0.0184` to `-0.0297`). `passes_screening_adoption_bar == False`.
  - **C3 (`reg_lambda in {1.0, 10.0, 50.0}`):** Baseline `1.0` won `M1 LGBM` (`0.8477`) and `M1 XGB` (`0.8494`); `M4 LGBM` (`0.8392` at `10`, `0.8415` at `50` [failed AP guardrail]) and `M4 XGB` (`0.8395` at `10` [failed AP guardrail], `0.8364` at `50`) never exceeded `+0.0033`. `passes_screening_adoption_bar == False`.
  - **C4 (`cal_none` vs `platt_unw`, `platt_ht`, `isotonic_ht`):** `cal_none_baseline` won all 4 families (`0.8477`, `0.8494`, `0.8391`, `0.8362`); all post-hoc calibrators scored lower (`0.7054–0.8339`) and failed guardrails. `passes_screening_adoption_bar == False`.
  - **C5 (`C5_M2_FEATURE_MISMATCH`):** Explicitly bounded as a **Fold 0 / inner-fold 0 pilot only** (`69,828` held-out pixels, `4,307` `fire_pos` px); not a 5-fold general result. On `fire_pos`, mean `p_dl` shifted `0.9134 -> 0.9481` (`dl_logit` `10.404 -> 16.255`, `+5.851`, `rmse=10.394`), while downstream M4 prediction shift remained small (`LGBM mae_p=9.84e-5, flip@0.5=7.16e-5`; `XGB mae_p=6.88e-5, flip@0.5=8.59e-5`); estimated full 5-fold 30-model pairwise cost `~2.18 GPU hours`, `0 MB` extra retained OOF disk.
- **Outcome & remaining gaps:** Retain the **locked `D-09` baseline** (`base` `d213602c8df6458c`, `M1` `359f46fe4ef5c9cd`, `M2` `834683611a2a081d`, `M4` `868103e4df50e0e0`); keep `configs/*.yaml` unchanged. **Phases B and C are closed under corrected evidence gates; Phase D remains outstanding** (final package freeze, single execution of the `>= 1,000 km` macro-regional holdout, fresh `D-08` `M5a` conformal triage + `M5b` grouped TreeSHAP refresh on final `D-09` hashes, and final update of `Finished/FINAL_PROJECT_REPORT.md`).
- **Owner and date:** Student project lead · accepted 2026-12-12
- **Affected documents/configs:** `src/eval/phase_bc_experiments.py`, `src/eval/phase_c_experiments.py`, `tests/test_metrics_and_b_rules.py`, `outputs/tables/phase_bc_experiment_log.json`, `outputs/tables/experiments/EXPLORATORY_STAGE_B_NOTICE.md`, `outputs/tables/experiments/phase_b1_*`, `outputs/tables/experiments/phase_c*_corrected_inner_*`, `docs/DECISIONS.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/PHASE_ROADMAP.md`, `docs/README.md`, `docs/FINAL_RESULTS_IMPROVEMENT_PLAN.md` (`configs/*.yaml` unchanged).

---

### D-18 — Phase D Frozen Package Verification, Macro-Regional Sensitivity Check, `M5a`/`M5b` Refresh & Final Closeout
- **ID and title:** D-18 — Phase D Frozen `D-09` Package Verification, Macro-Regional Holdout, `M5a`/`M5b` Refresh & Closeout
- **Status:** accepted (Phase D closeout complete; zero model/config/protocol modifications to frozen `D-09`)
- **Decision and exact value:**
  - **Frozen package verified without changes:** `base = d213602c8df6458c`, `M1 = 359f46fe4ef5c9cd`, `M2 = 834683611a2a081d`, `M4 = 868103e4df50e0e0`, `M5 = 6ff30bfae6e2380c` (`split_manifest_id = fusioka_24c_5f_seed42_v1`, `metric_contract_version = "v1.0"`).
  - **Macro-regional `>= 1,000 km` sensitivity check (executed once via `src.eval.macro_regional`):** Confined normalization, inner-4-fold `M2` OOF, `20:1` sampling, tree tuning, and threshold search strictly within the `22` non-South-America training tiles (`20` clusters, `10,287` valid patches, `14,920` fire px) and evaluated once zero-shot on the `4` South America holdout tiles (`{T19FDA, T20JQR, T21LVK, T22MEA}`, `min_haversine_km = 5,873.47 km >= 1,000.0 km`, `104,912,780` valid px, `4,354` fire px). Outcomes (`M2` `0.9009` F1 / `0.9507` AP / `0` T19FDA FP; `M4` LGBM `0.8514` F1 / `0.2842` tiny IoU / `0` FP; `M1` XGB `0.8317` F1 / `0.9057` AP) recorded in `outputs/tables/macro_regional_*` and `outputs/figures/phase_d_macro_regional_comparison.png`, with single-region and shared-swath (`20200827T141049` on `T19FDA`/`T20JQR`) limitations reported and zero post-hoc retuning.
  - **External Phase 4 verification:** Verified exact frozen `D-09` hashes and thresholds (`phase4_external --dry-run-provenance`: `status = provenance_verified`, `0.00` threshold diff across 25 active runs) and reused exact `Seamlines` (`1,278` patches) and separated `CalFire` rule-mask (`432` chips) vs. analyst-review (`233` chips, `1,008` components) artifacts.
  - **Refreshed `M5a` (`D-08` rank on `nested_v2` `D-09`):** Rebuilt clean Folds `0–4` (`src.uq_xai.clean_rebuild`, `audit_clean_nested_provenance` `can_proceed = true`) and finalized `120` `conformal_audit` rows under `quantile_method = "higher"` (`empty_fraction == 0.0` across all `pixel_20m`/`patch_256`/`cluster_scene_macro`/external tracks, `claim_finite_sample_coverage = False`, `claim_out_of_region_guarantee = False`), retaining `nested_v2` distinction disclosure (`outputs/tables/m5_clean_v2/nested_v2_vs_baseline_comparison.csv`). Historical pre-`D-08`/`D-09` M5a summaries preserved compactly in `outputs/tables/historical_pre_d09/`.
  - **Refreshed `M5b` (matched `D-09` `M1`/`M4` checkpoints):** Evaluated `src.uq_xai.grouped_shap` on exact frozen `phase3_gbdt` checkpoints (`16,853`/`17,131`/`16,725`/`16,616` pixels), passing all `80` `<= 1e-4` raw log-odds additivity checks (`max residual = 9.800e-6`), preserving `dl_spatial = N/A` for `M1`, and logging `70` M5b runs (`20` TreeSHAP + `50` LOGO ΔAP). Historical pre-`D-09` M5b summaries preserved compactly in `outputs/tables/historical_pre_d09/`.
  - **Final closeout:** Rebuilt `Finished/FINAL_PROJECT_REPORT.md` + `44` tables + `8` figures cleanly from verified artifacts (disclosing development CV status and calling `pr_auc` **AP** in prose); passed Parquet finiteness (`31` files, `0` NaN/Inf), SQLite integrity (`210` completed, `0` stale `running`), storage budgets (`122.96 MB < 200 MB` outputs, `0.123 MB < 5 MB` logs, `1,269.96 MB < 2,048 MB` features), `94/94` `pytest`, and clean `git diff --check`.
- **Owner and date:** Student project lead · accepted 2026-12-13
- **Affected documents/configs:** `src/eval/macro_regional.py`, `tests/test_macro_regional.py`, `outputs/tables/macro_regional_*`, `outputs/figures/phase_d_macro_regional_comparison.png`, `outputs/tables/phase5_m5a_*`, `outputs/tables/m5_clean_v2/`, `outputs/tables/phase6_m5b_*`, `outputs/figures/phase5_m5a_triage_diagnostics.png`, `outputs/figures/phase6_m5b_*.png`, `outputs/tables/historical_pre_d09/`, `Finished/*`, `README.md`, `docs/*.md` (`configs/*.yaml` unchanged).

---

**Docs Navigation (03/13 · Track 1: Plan & Scope):** ← [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) · [Docs Hub](README.md) · **Next:** [PHASE_ROADMAP.md](PHASE_ROADMAP.md) →
