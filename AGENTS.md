# Agent Instructions (`AGENTS.md`)

This file defines the mandatory operating contract for any AI coding or research agent working in this repository on the **`SEN2FIRE` Hybrid ML + DL Wildfire Detection** project. Follow every rule below strictly before creating, modifying, or running code or data pipelines.

---

## 1. Project Identity & Scope

- **Project Title:** Unconfounded Optical–Tabular Hybrid Learning with Support-Aware Split Conformal Uncertainty and Grouped TreeSHAP for Multi-Sensor Satellite Wildfire Detection
- **Hierarchy:** Artificial Intelligence → Environmental Intelligence → Earth Observation Wildfire Monitoring
- **Technical Requirement:** Integrate **Deep Learning** (optical-only `12`-band spatial-spectral segmentation + optional controlled `Galileo-Tiny` ablation) with **Classical Machine Learning** (`LightGBM` / `XGBoost` tabular fusion over `160 m` multi-scale context and spectral/aerosol physics), wrapped in **Uncontaminated Split/Class-Mondrian Conformal Uncertainty Quantification** and **4-Group TreeSHAP**.
- **Reference Literature & Plans:** Read [novelty.md](novelty.md), [exact_implementation.md](exact_implementation.md), [PROJECT_PROPOSAL_SEN2FIRE.md](PROJECT_PROPOSAL_SEN2FIRE.md), [docs/READING_GUIDE.md](docs/READING_GUIDE.md), and [DOWNLOADED_PAPERS.md](DOWNLOADED_PAPERS.md).

---

## 2. Authoritative Documentation Map

Read the relevant specification document **before** acting in that area:

| Task Area | Authoritative Document |
|---|---|
| Core scientific novelty, hypotheses & accurate literature boundaries | [novelty.md](novelty.md) · [IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md) |
| End-to-end engineering blueprint, Colab T4 vs CPU split & `< 200 MB` workflow | [exact_implementation.md](exact_implementation.md) |
| Dataset download, `.npz` schema, band mapping, spectral/frequency formulas, SQLite & `160 m` Parquet | [docs/DATABASE_AND_DATA_SPEC.md](docs/DATABASE_AND_DATA_SPEC.md) |
| Model variants (`M0`, `B_DAFDM`, `M1`–`M5`), optical-only `M2`, OOF stacking, Conformal UQ & TreeSHAP | [docs/PIPELINE_AND_EXPERIMENTS.md](docs/PIPELINE_AND_EXPERIMENTS.md) |
| Software stack, `src/` / `configs/` / `tests/` layout, YAML contract & Phase 1–9 (`Week 1–9`) execution gates | [docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md](docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md) |
| Temporary file removal, compressed `float16` mosaics, disk caps & `.gitignore` policy | [docs/CLEANUP_AND_MAINTENANCE.md](docs/CLEANUP_AND_MAINTENANCE.md) |
| Phase 0–9 operational milestone table & standalone phase prompts | [docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md) · [PROJECT_PHASE_PROMPTS.md](PROJECT_PHASE_PROMPTS.md) |

---

## 3. Non-Negotiable Integrity & Anti-Leakage Rules

1. **Strict Geographic Split Isolation (`Ploton et al., 2020`), `scene_2fold` OOF & Uncontaminated `scene3`:**
   - **Train (`train.txt`):** `scene1` (`864`) + `scene2` (`594`) = `1,458` patches **only**.
   - **Validation & Conformal Calibration (`val.txt`):** `scene3` = `504` patches **only**.
   - **Held-Out Test (`test.txt`):** `scene4` = `504` patches **only**.
   - **Never** pool `train + val + test` (or `train + test`) to compute band means, standard deviations, quantiles, feature scaling, PCA components, feature selection, or optimal probability thresholds.
   - **Never** feed in-sample Stage-1 `M2` predictions on `train` into Stage-2 `M4` GBDTs; always generate `train` `p_dl_unet` / `dl_logit` / `h_dl_entropy` features via **`scene_2fold` OOF (`scene1 ↔ scene2`)**.
   - **Never overload `scene3`:** Do **not** use `scene3` simultaneously for `M2`/`M4` early stopping, hyperparameter sweeps, `τ*`, and conformal `q̂`. Tune `M1`/`M4` `n_estimators` and `τ*` strictly via `train` `scene_2fold` OOF (using fixed YAML hyperparameters and a fixed cosine schedule for `M2`), reserving `scene3` exclusively for validation reporting and `M5a` conformal calibration.
2. **Stage-1 Modality Decoupling (`Optical-Only M2`) & Custom `EFPM_ECA`:**
   - `M2` **must be optical-only (`in_channels: 12`, Sentinel-2 `B1–B12` only, strictly excluding `S5P` aerosol)** so `M4` vs. `M4_no_s5p` and **4-Group TreeSHAP** never leak `S5P` through Stage-1 DL features.
   - `segmentation-models-pytorch 0.6.0` raises `ValueError: Attention efpm_eca is not implemented` in `smp.Unet`; implement `EFPM_ECA` as a **custom PyTorch decoder module** (`src/models/efpm_eca.py`, preserving all `5` `VGG16` stages `features[:5]` `[H..H/16]` for `B_DAFDM` and supporting `use_eca=False` for `M2` `without_eca`).
3. **Verify Exact `SEN2FIRE` Band Indexing (`Xu et al., 2024`) & Optional `Galileo-Tiny` Preprocessing:**
   - `.npz` arrays separate `image` (`(12, 512, 512)`) from `aerosol` (`(512, 512)`) and `label` (`(512, 512)`).
   - `0.865 µm` (`20 m`, ESA `B8A`) is labeled `B9` at `image[8]`; `0.945 µm` (`60 m`, ESA `B9`) is labeled `B10` at `image[9]`. Always wire `image[8]` to `BAIS2`, and keep optional `M3` (`Galileo-Tiny`, controlled ablation `M4 w/ vs w/o Galileo`) strictly on the `10`-band raw-DN subset `image[[1, 2, 3, 4, 5, 6, 7, 8, 10, 11]]` using `single_file_galileo.py` and `config/normalization.json` from GitHub `nasaharvest/galileo`, `P = 4` on `64×64` sub-tiles (optical S2 segmentation regime; `P = 8` was never tested for segmentation in Galileo).
4. **Numerical Safety:**
   - Floor physical reflectance at `R = max(float32(image) / 10000.0, 0.0)` **with NO `[0, 1]` upper clipping** (so active-fire `B12 > 1.0` stays intact for `MIRBI` and SWIR features!).
   - Guard all denominators with `eps = 1e-8`, clip `SWIR` ratios to `[0.0, 100.0]`, clip `BAIS2` to `[-10.0, 10.0]`, clip `h_dl_entropy` inputs to `[eps, 1 - eps]`, standardize `aerosol` strictly via `train`-only stats (never mixing unstandardized `S5P` with `/10000.` optical bands), and assert zero `NaN`/`Inf`.
5. **Correct Metric Calculation, Mosaic Evaluation, Conformal Support & TreeSHAP Diagnostics:**
   - Fix `Train.py` (`mIoU = np.mean(F1)` and `UnboundLocalError`) and `Test.py` (`1`-indexed `64`-px border/overlap bugs and `--mode 10` default). Report independent `Precision`, `Recall`, `F1`, `Fire IoU`, `Non-Fire IoU`, `mIoU`, and `PR-AUC` at both patch level and overlap-averaged `8,192 × 9,344` `scene4` mosaic level.
   - For `M5a`, use vectorized NumPy calibration directly on `pixel_512` grids (`MAPIE` omitted as mandatory dependency). Keep **`Marginal LAC`** + **`Class-Mondrian`** as primary calibration (deduplicated `5,504 × 13,952` `scene3` mosaic for mosaic level) with **`1 km` `MOD14A1` block support accounting** (`>= 30` independent `100×100`-px blocks; never `min_stratum_samples: 250`!), run `Low vs. High S5P` as a mandatory `scene4` shift diagnostic (4-way calibration only if all `scene3` strata have `>= 30` `1 km` blocks), and never claim out-of-region finite-sample guarantees.
   - For `M5b`, verify `TreeSHAP` log-odds additivity at **`additivity_atol = 1e-4`** (`XGBoost` `float32` margin drift at `400+` trees), report **prevalence-weighted global + per-stratum (`TP/FP/FN/TN`)** 4-Group SHAP, and disclose cross-group monotone collinearity (`B12/B8` vs. `NBR`).
6. **Honest Baseline Discipline & Dual-Hardware Execution:**
   - Benchmark `B_DAFDM` (`Gao et al., 2025`) **without handicapping it**: include canonical 3-band `(B12, B11, B2)` alongside `+S5P` (plus optional `+NDVI/NBR`).
   - Execute Stage-1 DL (`M0`, `B_DAFDM`, optical `M2` + 2-fold OOF, optional `M3`) on **Google Colab T4 GPU (`gpu_t4_fp16`)** (preserving Colab's preinstalled CUDA `torch` and installing only lightweight missing wheels) exporting compact `float16` `.npz` / `.parquet` bundles (`< 200 MB` active outputs); execute ingestion, `M1`, `M4`/`M4_no_s5p`, `M5a`, `M5b`, evaluation, and `pytest` locally on CPU (`cpu_tabular_uq`, checking `vram_free_gb` in `preflight.py`).
7. **Literature & Documentation Preservation:**
   - Never modify, delete, or overwrite files inside `papers/`, `EXTRA_RESEARCH/`, `Selected_11_Research_Papers/*.pdf`, or `metadata/papers_catalog.json` / `metadata/papers_summary.csv`. Keep all operational documentation strictly code-free.

---

## 4. Target Workspace Layout for Implementation

- `papers/` — Read-only project-required PDFs (`32` PDFs)
- `EXTRA_RESEARCH/` — Read-only archive (`218` supplementary PDFs)
- `Selected_11_Research_Papers/` — Working curated set (`00_PAPER_INDEX_AND_ROLES.md` tracked + `11` local PDF copies gitignored and untouched)
- `metadata/` — Read-only corpus metadata (`350` curated entries)
- `novelty.md` & `exact_implementation.md` — Authoritative novelty defense & dual-hardware engineering blueprint
- `docs/` — Operational specifications for database, pipeline, environment/execution, cleanup, roadmap, and reading
- `src/` — Clean modular source code (`data/`, `features/`, `models/`, `uq_xai/`, `eval/`, `utils/`)
- `configs/` — YAML experiment configs (`base`, `m0`, `b_dafdm`, `m1`–`m5`)
- `tests/` — Automated `pytest` verification suite
- `data/` — Git-ignored raw `.npz` patches, `reference_baseline/`, SQLite registry (`sen2fire_registry.db`), and `160 m` Parquet feature store
- `outputs/` — Git-ignored checkpoints & compressed `float16` mosaics (`< 200 MB` active), plus commit-ready summary tables (`outputs/tables/`) and figures (`outputs/figures/`)

---

## 5. Mandatory Verification Gate Before Completing Any Milestone

1. Exact raw/processed counts match (`864 + 594 = 1,458` train / `504` val / `504` test = `2,466` patches).
2. Zero `NaN`/`Inf` values in normalized tensors and `160 m` Parquet feature tables.
3. Zero scene overlap between `train`, `val`, and `test` (`normalization_stats.computed_from_split = 'train'`), optical-only `M2`, and uncontaminated `scene3` calibration.
4. Experiment row logged to `experiment_runs` in `sen2fire_registry.db` with `status = 'completed'`, seed, config hash, accurate `hardware_profile`, peak memory, valid `artifact_path`, and both patch-level and `scene4` mosaic test metrics.
5. Automated `pytest` suite passes and [docs/CLEANUP_AND_MAINTENANCE.md](docs/CLEANUP_AND_MAINTENANCE.md) cleanup gates pass (`< 200 MB` active checkpoints/outputs, `.gitignore` compliance, `Sen2Fire.zip` removed).
