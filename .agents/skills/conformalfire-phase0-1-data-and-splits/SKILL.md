---
name: conformalfire-phase0-1-data-and-splits
description: >-
  Run Phase 0 environment/protocol readiness and Phase 1 dataset ingestion, radiometric
  validation, 24-cluster 5-fold split construction, SQLite registry initialization, and
  B_RULES evaluation for ConformalFire-MLDL. Use when setting up the Python environment,
  running preflight checks, locking DECISIONS.md entries, auditing data/raw/, building
  leakage-free splits, or verifying Phase 0/1 exit gates.
---

# ConformalFire Phase 0–1: Readiness, Data Intake & Cluster Splits

Execute Phase 0 and Phase 1 strictly in gated order per [IMPLEMENTATION_PLAN.md](../../../docs/IMPLEMENTATION_PLAN.md) and [DATABASE_AND_DATA_SPEC.md](../../../docs/DATABASE_AND_DATA_SPEC.md).

## Phase 0: Environment & Protocol Lock

1. **Provision isolated Python 3.11 environment** (Python 3.10/3.11 recommended; 3.12 emits a warning; `<3.10` or `>=3.13` fails):
   - Sync from `uv.lock` / `requirements.txt` into `.venv/` (never install `osgeo`, `gdal`, `rasterio`, or `earthengine-api`—`tests/test_environment.py` asserts they are absent).
2. **Run preflight and smoke tests**:
   - `python -m src.utils.preflight`
   - `pytest -v`
   - Record measured OS, Python version, CPU, RAM, free disk, CUDA/VRAM, and `hardware_profile` (`gpu_t4_fp16` if `vram_free_gb >= 12.0`, `gpu_small_crop_fp16` if `4.0 <= vram_free_gb < 12.0`, else `cpu_tabular_uq`).
3. **Lock open protocol choices (`D-01`–`D-06`) in [DECISIONS.md](../../../docs/DECISIONS.md)** before any model scoring:
   - Define dataset release pins & manifest schema (`D-01`).
   - Freeze cluster-to-fold algorithm, seed, balancing objective, and macro-regional `>= 1,000 km` holdout (`D-02`).
   - Freeze `20×` negative sampling stratum split (ordinary background vs. hard SWIR clutter) and seed (`D-03`).
   - Publish a versioned Metric Contract covering micro/scene-macro aggregation, zero-positive handling, PR-AUC averaging, connected-component connectivity & size bins, and CalFire review unit (`D-04`).
   - Confirm pinned CalFire v1.0.0 test incidents (`Slater`, `Hopkins`, `Windy`, `CALDWELL`; `432` chips) and `233`-chip review schema (`D-05`), plus local runtime profile (`D-06`).

## Phase 1: Data Audit, Radiometry & Split Construction

1. **Audit raw sources cleanly**:
   - Check `data/raw/fusioka_s2/`, `data/raw/fusioka_seamlines/`, and `data/raw/calfire_s2_25fires/` (and record archive URLs, versions, sizes, and SHA-256 checksums before deleting any `data/downloads/*.zip`, or log `preextracted_original_zips_absent` if pre-extracted).
   - Reconcile observed counts against expected counts (`12,584` Fusioka patches / `11,983` `max > 0` / `11,978` jointly valid across `26` tiles, `1,278` Seamlines patches in `gdal_patches_441/`, `2,148` CalFire chips across `25` fires). Stop and investigate any discrepancy—never weaken assertions.
2. **Enforce anti-leakage split rules**:
   - **NEVER** load `hybrid/sentinel_extracted_folds.csv` or `seamlines/generate_folds.py`.
   - Build `5` outer folds across `24` tile clusters locking `{T52WES, T52VFQ}` and `{T39TWN, T39UXT}` together, balancing fire pixels, fire patches (`T36LWL`, `T30SUG`), and the `4` zero-fire tiles (`T19FDA`, `T43TGH`, `T21WXU`, `T30PYB`).
   - Keep `Fusioka Seamlines` and all `CalFire` partitions strictly out of training, normalization, and tuning.
3. **Enforce pre-scaling radiometric masks**:
   - Fusioka L1C `uint16`: compute `valid_mask = ∧(dn != 0)` and `sat_swir = ((dn_B11 == 65535) | (dn_B12 == 65535)) | ((R_B11 >= 1.0) & (R_B12 >= 1.0))` **before** normalization; compute `R = max(float32(dn) / 10000.0, 0.0)` with **no `[0, 1]` upper clipping**.
   - CalFire L2A `uint8`: map `R = float32(u8) / 255.0 * [0.60, 0.50, 0.45]`, flag `sat_swir = (u8_B11 == 255) | (u8_B12 == 255)`, and mask `ignore == 255` out of applicable metrics.
4. **Initialize SQLite registry (`data/active_fire_registry.db`)**:
   - Enforce `PRAGMA foreign_keys = ON;` and `normalization_stats.computed_from_split = 'outer_train'`.
   - Populate `patches` and run `B_RULES` (`Kato`, `Liu`, `Murphy`, `Voting`, `Intersection`) with `NO_DATA == 0` masked out under the frozen metric contract.

## Exit Verification Gate

- `pytest -v` passes with zero failures/skips in the target environment.
- Split audit verifies `0` tile/cluster intersection across outer folds and confirms both locked pairs stay together.
- Registry `patches` contains zero `has_nan` / `has_inf` rows; `B_RULES` runs are logged as `status = 'completed'`.
