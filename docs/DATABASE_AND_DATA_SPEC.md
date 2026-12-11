# Database, Data Ingestion & Feature Store Specification

This document specifies how to acquire, verify, index, normalize, and manage data for **`ConformalFire-MLDL`** (`Fusioka Sentinel-2 Active-Fire` + `Fusioka Seamlines` + `CalFire S2-25Fires`) without memory blowups, saturation bugs, or train/test spatial leakage. Counts in the benchmark table are expected/source-reported values. The current checkout's observed counts and reconciliation are recorded in [the Phase 1 ingestion audit](../outputs/tables/ingestion_audit.csv) and [dataset manifest](../outputs/tables/dataset_manifest.csv); rerun Phase 1 after changing the source files or pinned protocol.

---

## 1. Benchmark Suite & Download Integrity

| Track | Dataset & Citation | Scale & Acquisition | Radiometry & Labels | Storage & Split Protocol |
|---|---|---|---|---|
| **Track A (Primary CV)** | **Fusioka Sentinel-2 Active-Fire** (`Fusioka et al., IEEE J-STARS 2024`, [paper DOI](https://doi.org/10.1109/jstars.2024.3436811), [author dataset repository](https://github.com/Minoro/transfer-learning-landsat8-sentinel2)) | `26` MGRS tiles (`22` fire + `4` zero-fire), `12,584` `256×256` patches (`11,983` with `max(core) > 0`; `11,978` with `>=1` jointly valid `∧(dn != 0)` pixel across `(B12, B11, B8A)`), `387` fire patches, `19,274` `mask1` fire px (`19,274 / 741,372,707` valid pixels ≈ `0.00260%`, `1 in 38,465`) | Sentinel-2 **L1C `uint16`** (`20 m` core `(B12, B11, B8A)` + `mask1`, `Kato`, `Liu`, `Murphy`) | Source-reported archive size `~14.76 GB`. **5-Fold Tile-Cluster-Disjoint (`24` clusters) + `>= 1,000 km` macro-regional holdout check** |
| **Track B (Held-Out External Evaluation)** | **CalFire `S2-25Fires`** (`Mitra et al., Elsevier Data in Brief 2026`, [paper DOI](https://doi.org/10.1016/j.dib.2026.113357), [pinned Zenodo v1.0.0](https://doi.org/10.5281/zenodo.22713948)) | `25` California wildfires, `2,148` `512×512` chips (`841` rule-fire chips); published split is `18/3/4` incidents and `1,470/246/432` chips. Test incidents: **Slater, Hopkins, Windy, CALDWELL**. Analyst review covers `233` of the `432` test chips. | Sentinel-2 **L2A** fixed-stretch **`uint8`** (`[B12, B11, B8A]` maxima `[0.60, 0.50, 0.45]`); mask values `0/1/255` = background/rule-fire/invalid | Source archive is about `937.1 MB` (source pages may report rounded MiB). Use test incidents only for zero-shot evaluation. Rule-mask pixel metrics and analyst-review chip/component agreement are separate. |
| **Track C (OOD Parallax)** | **Fusioka Seamlines** (`Fusioka et al., IEEE GRSL 2024`, [paper DOI](https://doi.org/10.1109/lgrs.2024.3443775), [author dataset repository](https://github.com/Minoro/l8tos2-transf-seamlines)) | `1,278` `256×256` Sentinel-2 granule seamline patches (extracted folder named `gdal_patches_441/`, matching *IEEE GRSL* 2024 Sec. II-C) | Sentinel-2 **L1C** radiometry along detector overlap boundaries; released manual fire masks are black/no-fire per the authors' visual inspection | Source-reported archive size about `422 MB` (`~980 MB` extracted with algorithm masks). Zero-fine-tuning OOD false-alarm & uncertainty test |

### Ingestion & Leakage-Prevention Rules
1. Download archives into `data/downloads/` (or audit pre-extracted corpora under `data/raw/` if original `.zip`s are absent); record source URL/version, sizes, and SHA-256 checksums, plus file inventory, patch/chip counts, label/radiometry dtypes, and `NO_DATA` statistics. Reconcile discrepancies before sign-off; delete any temporary `.zip` files only after verification per [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md).
2. **Prohibited Upstream Splits (`Song, ISPRS JPRS 2026`):** Never load Fusioka's `hybrid/sentinel_extracted_folds.csv` (splits patches from all `26/26` tiles across train/val/test) or `seamlines/generate_folds.py` (`KFold(shuffle=True)`).
3. **24-Cluster 5-Fold CV Construction:** Lock nearby tile pairs `{T52WES, T52VFQ}` (`223.1 km`) and `{T39TWN, T39UXT}` (`509.8 km`, shared swath `20200823T072619`) into shared clusters (`24` clusters total across `26` tiles), and assign clusters into `5` folds balancing total `mask1` fire pixels, fire-patch count (`T36LWL` has `107` patches / `765` px; top `4` tiles hold `67.87%` of fire px), and the `4` zero-fire tiles (`T19FDA`, `T43TGH`, `T21WXU`, `T30PYB`). The exact assignment is not uniquely determined by these constraints: freeze the assignment algorithm, seed, balancing objective, and resulting manifest before training; every fold must be audited for zero cluster overlap.
4. The CalFire release's published partition must be inventoried, but this project uses only its test incidents (`Slater`, `Hopkins`, `Windy`, `CALDWELL`; `432` chips) for external evaluation. Do not fit, tune, normalize, or choose models using any CalFire partition. Confirm these IDs and the 233-chip analyst-review annotation schema against the pinned archive manifest before scoring.

---

## 2. Radiometric Processing, Saturation & `18`-Feature Schema

### 2.1 Core `3`-Band Alignment & Saturation Handling (`B12, B11, B8A`)
- **Fusioka L1C (`uint16`):** Prior to scaling, compute `valid_mask = ∧(dn != 0)` and **`sat_swir = ((dn_B11 == 65535) | (dn_B12 == 65535)) | ((R_B11 >= 1.0) & (R_B12 >= 1.0))`**. Then compute unclipped non-negative physical reflectance `R = max(float32(dn) / 10000.0, 0.0)` (**never clip `R > 1.0`**).
- **CalFire L2A (`uint8`):** Map `R = float32(u8) / 255.0 * stretch_max` (`[0.60, 0.50, 0.45]`) and flag a pixel as saturated if either SWIR input is at the uint8 ceiling: `sat_swir = (u8_B11 == 255) | (u8_B12 == 255)`; exclude `mask == 255` (`ignore`) from applicable metrics. This operational definition follows the repository-level saturation rule and must be applied consistently.
- **Dedicated Held-Out Zero-Shot Transfer:** Convert CalFire `uint8` channels to reflectance using its documented maxima `[0.60, 0.50, 0.45]`, then apply only the relevant Fusioka outer-training normalization profile. Never estimate or adapt a transform on CalFire. No CalFire partition may be used for training, threshold selection, model selection, or tuning.

### 2.2 Disjoint `3`-Group Feature Schema at Native `20 m` Pixels (`18` Features)
All denominators use `eps = 1e-8`; ratios are clipped to `[0.0, 100.0]`; zero `NaN`/`Inf` allowed:

1. **`dl_spatial` (`5` features — `M4` only; excluded in `M1`):** `p_dl` (Stage-1 `ResNet18-UNet` probability from the held-out inner-fold model for outer-train OOF rows; mean of four inner-fold model probabilities for outer-test/OOD), `dl_logit` (single-model raw logit for OOF; logit of clipped mean probability for ensemble inference), `h_dl_entropy` (entropy of `p_dl`), `p_dl_3x3_mean` (`3×3` reflect-padded mean), `p_dl_9x9_max` (`9×9` reflect-padded max).
2. **`swir_physics` (`8` features — `M1` & `M4`):** `b12_swir2`, `b11_swir1`, `b8a_nir`, `swir_ratio_12_11`, `swir_nir_ratio_12_8a`, `swir_diff_12_11`, `swir_nir_diff_12_8a`, `sat_swir`.
3. **`local_contrast_texture` (`5` features — `M1` & `M4`):** `b12_local_contrast_15x15` (`R_B12 - median_15x15(R_B12)`), `ratio_12_8a_local_contrast_15x15`, `b12_3x3_max`, `b12_grad_energy` (reflect-padded `3×3` central-difference gradient magnitude of `R_B12`), `b12_laplacian_energy` (4-neighbor discrete Laplacian magnitude of `R_B12`).

---

## 3. Local Two-Tier Storage (`SQLite` + `Parquet`)

### Tier A — Relational Registry (`data/active_fire_registry.db`, SQLite)
Initialize with `PRAGMA foreign_keys = ON` and four normalized tables:
1. **`patches`:** `patch_id`, `dataset` (`fusioka_s2` / `fusioka_seamlines` / `calfire`), `tile_id`, `cluster_id`, `outer_fold`, `fire_pixels`, `valid_pixels`, `sat_pixels`, `has_nan`, `has_inf`, `verified_at`.
2. **`normalization_stats`:** `fold_id`, `stat_profile`, `band_name`, `mean`, `std` (`>= 1e-6`), `min_val`, `max_val`, `computed_from_split` (`CHECK (computed_from_split = 'outer_train')`).
3. **`experiment_runs`:** `run_id`, `model_stage` (`B_RULES` / `B_DAFDM` / `M1` / `M2` / `M4` / `M5`), `model_name`, `outer_fold`, `status`, `config_hash`, `seed`, `hardware_profile`, `split_manifest_id`, `metric_contract_version`, `threshold`, `threshold_selection_method`, `tuning_split`, `micro_precision`, `micro_recall`, `micro_f1`, `micro_iou`, `scene_macro_f1`, `scene_macro_iou`, `pr_auc`, `iou_tiny_1_2px`, `iou_small_3_10px`, `iou_large_gt_10px`, `seamline_fp_rate`, `calfire_rule_mask_f1`, `calfire_rule_mask_iou`, `calfire_review_chip_agreement`, `calfire_review_component_agreement`, `artifact_path`, `created_at`. Store external fields as null when not applicable or unsupported by the available annotation unit; retain the evaluation denominator/unit in the linked result artifact.
4. **`conformal_audit`:** `audit_id`, `run_id` (FK), `cal_mode` (`marginal_nonempty_triage` / `mondrian_class_conditional_nonempty`), `eval_unit` (`pixel_20m` / `patch_256` / `cluster_scene_macro`), `alpha`, `q_hat_0`, `q_hat_1`, `empirical_coverage`, `empirical_fire_coverage`, `empirical_nonfire_coverage`, `uncertain_fraction`, `empty_fraction` (`== 0.0` by construction), `raw_empty_rate`, `seamline_uncertain_fraction`, `calfire_uncertain_fraction`, `coverage_claim` (`empirical_only_spatial_dependence`), `created_at`.

### Tier B — Tabular Feature Store (`data/features/`, Apache Parquet, `< 2 GB`)
Store training/evaluation rows at native `20 m` resolution keeping **100% of valid fire pixels** plus `20×` stratified background & hard high-SWIR clutter pixels (`B12 >= 0.25 & B12/B8A < 2.0`), strictly fold-isolated and verified for zero `NaN`/`Inf`.

---

**Docs Navigation (10/13 · Track 3: Engineering & Data):** ← [exact_implementation.md](exact_implementation.md) · [Docs Hub](README.md) · **Next:** [PIPELINE_AND_EXPERIMENTS.md](PIPELINE_AND_EXPERIMENTS.md) →
