# Agent Instructions (`AGENTS.md`)

This file defines the mandatory operating contract for any AI coding or research agent working in this repository on **`ConformalFire-MLDL`** (`Fusioka Sentinel-2` Active-Fire Segmentation, `DL + ML` track). Follow every rule strictly before creating, modifying, or running code or data pipelines.

---

## 1. Project Identity & Scope

- **Project Title:** *ConformalFire-MLDL: Two-Stage Spatial Deep Learning and Native `20 m` SWIR Physics Stacking with Non-Empty Conformal Triage and Disentangled TreeSHAP for Sentinel-2 Active-Fire Segmentation*
- **Track Lock:** Stay strictly on the **`DL + ML`** hybrid track (**Stage-1 Spatial DL `ResNet18-UNet` → Stage-2 Tabular ML `LightGBM`/`XGBoost` at native `20 m` pixels + Non-Empty 3-Way Conformal Triage + Disentangled 3-Group `TreeSHAP`**). Do **not** pivot back to `Sen2Fire` (`MOD14A1` labels retired) and do **not** add bloated neural complexity.
- **Authoritative Specifications:** Read [docs/novelty.md](docs/novelty.md), [docs/IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](docs/IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md), [docs/exact_implementation.md](docs/exact_implementation.md), and the remaining guides in `docs/*.md` before implementing any stage.

---

## 2. Authoritative Documentation Map

| Task Area | Authoritative Document |
|---|---|
| Core scientific novelty, hypotheses & `2020–2026` IEEE/Elsevier journal gaps | [docs/novelty.md](docs/novelty.md) · [docs/IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](docs/IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md) |
| End-to-end engineering spec (`ResNet18-UNet` → `20 m` GBDT → `M5a`/`M5b`), dual-hardware & `< 200 MB` cap | [docs/exact_implementation.md](docs/exact_implementation.md) |
| Dataset ingestion, `24`-cluster 5-fold CV, `sat_swir` physics, SQLite & Parquet schema | [docs/DATABASE_AND_DATA_SPEC.md](docs/DATABASE_AND_DATA_SPEC.md) |
| Model ladder (`B_RULES`, `B_DAFDM`, `M1`, `M2`, `M4`, `M5`), OOF stacking, Conformal Triage & `TreeSHAP` | [docs/PIPELINE_AND_EXPERIMENTS.md](docs/PIPELINE_AND_EXPERIMENTS.md) |
| Software stack, `src/` / `configs/` / `tests/` layout, YAML contract & Phases `1–6` gates | [docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md](docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md) |
| Temporary `.zip` cleanup, compressed `float16` outputs, disk caps & `.gitignore` policy | [docs/CLEANUP_AND_MAINTENANCE.md](docs/CLEANUP_AND_MAINTENANCE.md) |
| Phase `0–6` milestone roadmap & journal reading list | [docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md) · [docs/READING_GUIDE.md](docs/READING_GUIDE.md) · [docs/RESEARCH_MODEL_MAP_2021_2026.md](docs/RESEARCH_MODEL_MAP_2021_2026.md) |

---

## 3. Non-Negotiable Integrity & Anti-Leakage Rules

1. **Strict Tile-Cluster-Disjoint Splits & Zero Upstream Mixed CSVs (`Song, ISPRS JPRS 2026`):**
   - **Never** load Fusioka's upstream `hybrid/sentinel_extracted_folds.csv` (mixes `26/26` tiles across train/val/test) or `seamlines/generate_folds.py` (`KFold(shuffle=True)`).
   - Build **`5` tile-cluster-disjoint outer folds** across `24` clusters (`{T52WES, T52VFQ}` locked together at `223.1 km`; `{T39TWN, T39UXT}` locked together at `509.8 km` + shared swath `20200823T072619`), plus a `>= 1,000 km` macro-regional holdout sensitivity check.
   - **Never** mix `Fusioka S2` (`uint16` L1C) and `CalFire S2-25Fires` (`uint8` stretched L2A) batches during training. Keep `Fusioka Seamlines` (`1,278` patches in `gdal_patches_441/` per *IEEE GRSL* 2024 Sec. II-C) and `CalFire` (`25` fires; `233` analyst-reviewed test chips) strictly as held-out evaluation tests (applying `[0..0.60, 0..0.50, 0..0.45]` stretch matching on the Fusioka→CalFire zero-shot transfer track, and reporting distributed SWIR rule-mask pixel agreement separately from the `233`-chip analyst review).
   - **Never** feed in-sample `M2` training predictions into `M4` GBDTs or leak `outer_test` into `M5a` calibration: always generate Stage-1 `M2` `dl_spatial` features via **`inner_cluster_4fold` OOF** strictly inside `outer_train`, tune GBDT `n_estimators` and `τ*` strictly inside `outer_train`, and calibrate `M5a` strictly via **`inner_cluster_cross_conformal`** inside `outer_train`.
2. **Core `3`-Band Alignment `(B12, B11, B8A)` & Native `20 m` Pixel Resolution:**
   - Keep the primary `DL + ML` pipeline on **`(B12, B11, B8A)` at native `20 m` pixel resolution** (zero `160 m` block coarsening!) so tiny `1–2 px` active fires (`T36LWL`) remain sharp and models transfer cleanly across `Fusioka S2`, `Seamlines`, and `CalFire S2-25Fires`.
   - Use **discrete `D4` dihedral augmentations only** (`0°/90°/180°/270°` + H/V flips); never apply bilinear rotations, MixUp, or CutMix that smear single-pixel fire cores.
3. **Radiometric Safety & Dual-SWIR Saturation (`Mitra et al., 2026`; `Liu et al., 2021`):**
   - Extract `valid_mask = ∧(dn != 0)` and **`sat_swir`** (`dn_B11 == 65535 | dn_B12 == 65535 | (R_B11 >= 1.0 & R_B12 >= 1.0)` on L1C; `uint8 == 255` on CalFire) **before** scaling.
   - Compute `R = max(float32(dn) / 10000.0, 0.0)` **with NO `[0, 1]` upper clipping** so intense burning cores (`R_B12 > 1.0`) stay unsaturated.
   - Guard all denominators with `eps = 1e-8`, clip ratios to `[0.0, 100.0]`, mask `NO_DATA == 0` (and CalFire `ignore == 255`) in losses and metrics, and assert zero `NaN`/`Inf`.
4. **Honest Baseline Discipline & Non-Empty Conformal / TreeSHAP Standards:**
   - Evaluate `M1` (pure `20 m` physics GBDT), `M2` (`ResNet18-UNet`), classical rules (`Kato`, `Liu`, `Murphy`, `Voting`, `Intersection`), and the optional secondary DAFDM-inspired adaptation `B_DAFDM` (`Gao et al., IEEE J-STARS 2025`; label as an adaptation unless the published topology and protocol are matched) fairly on the exact same 5 cluster-disjoint folds. Report **micro F1/IoU, scene-macro F1/IoU, PR-AUC, and size-stratified IoU (`1–2 px`, `3–10 px`, `> 10 px`)**.
   - In `M5a`, route empty boundary sets (`∅`) to `{0, 1}` (`Review`) so `empty_fraction == 0.0` ALWAYS (logging `raw_empty_rate`), report both `pixel_20m` and `patch_256` summaries, and **never** claim finite-sample coverage guarantees under `Seamlines` or `CalFire` distribution shift.
   - In `M5b`, verify `TreeSHAP` log-odds additivity at **`additivity_atol = 1e-4`**, compare **`M1` vs. `M4`**, and verify group impact via **Leave-One-Group-Out `ΔPR-AUC`**.
5. **Literature & Documentation Preservation:**
   - Never modify, delete, or overwrite files inside `papers/`, `EXTRA_RESEARCH/`, `Selected_13_Research_Papers/*.pdf`, or `metadata/papers_catalog.json` / `metadata/papers_summary.csv`. Keep operational `docs/` strictly code-free.

---

## 4. Target Workspace Layout

- `papers/` (`32` PDFs), `EXTRA_RESEARCH/` (`218` PDFs), `Selected_13_Research_Papers/` (`00_PAPER_INDEX_AND_ROLES.md` + `13` local PDFs), `metadata/` — Read-only literature corpus *(see `output/pdf/ConformalFire_13_Paper_Guide.pdf` for the rebuilt implementation-aligned 13-paper companion)*
- `archive/` — Legacy `Sen2Fire` specs/audits and abandoned `amdr_hn` drafts (kept out of active pipeline)
- `docs/` — Active project specifications (`novelty.md`, `IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md`, `exact_implementation.md`, and operational guides)
- `output/pdf/` — Generated PDF briefs (`ConformalFire_Model_Architecture_Brief.pdf`, `ConformalFire_13_Paper_Guide.pdf`) & `.tex` sources (synced with `Fourth-Sem-OS-Documents`)
- `configs/` — YAML experiment configs (`base`, `b_dafdm`, `m1_tabular`, `m2_unet`, `m4_hybrid`, `m5_uq_xai`)
- `src/` & `tests/` — Clean modular Python implementation (`data/`, `features/`, `models/`, `uq_xai/`, `eval/`, `utils/`) and `pytest` verification suite
- `data/` & `outputs/` — Git-ignored raw/processed datasets, `active_fire_registry.db`, compact `< 200 MB` compressed `float16` artifacts, plus commit-ready `outputs/tables/` and `outputs/figures/`

---

## 5. Mandatory Verification Gate Before Completing Any Milestone

1. Exact verified dataset counts (`Fusioka S2`: `12,584` patches / `11,983` `max > 0` [`11,978` jointly valid across all 3 core bands] across `26` tiles; `Seamlines`: `1,278` patches; `CalFire`: `2,148` chips / `233` analyst test chips) and zero tile/cluster leakage across folds.
2. Zero `NaN`/`Inf` values in normalized tensors and `20 m` Parquet feature tables (`13` `M1` features / `18` `M4` features).
3. `M5a` outputs `empty_fraction == 0.0`; `M5b` passes log-odds additivity (`atol = 1e-4`).
4. Experiment row logged to `experiment_runs` in `data/active_fire_registry.db` with `status = 'completed'`, seed, `config_hash`, `hardware_profile`, and all micro/macro/size-stratified/OOD metrics.
5. Full `pytest` suite passes and [docs/CLEANUP_AND_MAINTENANCE.md](docs/CLEANUP_AND_MAINTENANCE.md) cleanup gates pass (`< 200 MB` active checkpoints/outputs, `.gitignore` compliance, `.zip` archives removed).
