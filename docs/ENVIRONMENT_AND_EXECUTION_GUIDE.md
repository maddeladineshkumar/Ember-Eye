# Environment, Repository Contract & Execution Runbook

This guide specifies the software dependency stack, modular `src/` / `configs/` / `tests/` / `outputs/` layout, YAML contract, automated verification expectations, and execution environment. All primary pipeline modules (`data/`, `features/`, `models/`, `eval/`, `uq_xai/`, `utils/`) are implemented in this checkout (the optional `B_DAFDM` module remains unimplemented). Note the distinction between **historical completion under the earlier `D-07` / pre-`D-08` protocol** (`254305e72e6453fe` / `3d5cb5acb8cd3517`, `nested_v2`) and **current-package readiness under `D-08`/`D-09`**: Phase 3 and zero-shot Phase 4 are refreshed for `D-09` (`359f46fe4ef5c9cd` / `868103e4df50e0e0`), whereas saved `M5a` is stale (predates `D-08` and uses `nested_v2`), saved `M5b` is bound to historical pre-`D-09` hashes, and the `>= 1,000 km` macro-regional holdout awaits Phase D. For current phase status and evidence, use [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). A test or config alone is not evidence that a phase has passed.

*(Constraint: Keep all operational documentation code-free; implement all Python code inside `src/` and `tests/`.)*

---

## 1. Software Stack & Environment Setup

Use **Python 3.10 or 3.11** locally (provisioned in `.venv/` on `3.11.18` via `uv.lock`; `preflight.py` accepts `3.10–3.12` with a warning on `3.12`). On **Google Colab T4**, keep Colab's preinstalled CUDA `torch` / `torchvision` wheels and install only missing lightweight wheels (`segmentation-models-pytorch==0.6.0`, `tifffile`, `pyyaml`, `pyarrow`, `tqdm`). Heavy compiled GIS wheels (`GDAL`, `rasterio`, `earthengine-api`) are omitted (`tifffile` reads 6-band and 3-band `uint16` Fusioka GeoTIFFs cleanly without GDAL build dependencies, while `pillow` reads PNG/uint8 masks).

| Layer | Packages | Role in Pipeline |
|---|---|---|
| **Core Array & I/O** | `numpy`, `scipy`, `pandas`, `pyarrow`, `pillow`, `tifffile`, `pyyaml`, `tqdm`, `psutil`, `requests` | Raster loading (including multi-band `uint16` GeoTIFFs via `tifffile`), fold-only `float64` stats, `ε`-safe `20 m` features, Parquet cache, streamed inference, sampled `float16` feature transfers |
| **Database & Logging** | `sqlite3` (stdlib) | `data/active_fire_registry.db` (`patches`, `normalization_stats`, `experiment_runs`, `conformal_audit`) |
| **Stage-1 DL (`B_DAFDM`, `M2`)** | `torch`, `torchvision`, `timm`, `segmentation-models-pytorch` (`0.6.0`), `einops` | `ResNet18-UNet` (`M2`) and `VGG16 + EFPM_ECA` (`B_DAFDM`) under `fp16` AMP |
| **Stage-2 Tabular ML (`M1`, `M4`)** | `lightgbm`, `xgboost`, `scikit-learn` | Pure-physics `M1` (`13` feats), hybrid `M4` (`18` feats) at native `20 m` pixels, `PR-AUC` |
| **UQ & Explainability (`M5`)** | `numpy`, `scipy`, `shap` | Vectorized NumPy 3-way Class-Mondrian Conformal Triage (`M5a`) and `M1 vs M4` 3-Group `TreeSHAP` (`M5b`) |
| **Figures & Testing** | `matplotlib`, `pytest` | Result tables (`outputs/tables/`), figures (`outputs/figures/`), automated verification |

---

## 2. Configuration Contract (`configs/*.yaml`)

- `configs/base.yaml`: relative paths, `seed: 42`, `datasets` (`fusioka_s2`, `fusioka_seamlines`, `calfire_s2_25fires`), `24`-cluster 5-fold `splits` (locked pairs `{T52WES, T52VFQ}` and `{T39TWN, T39UXT}`), `core_bands: [B12, B11, B8A]`, `reflectance_floor: 0.0`, `l1c_saturation_dn: 65535`, `calfire_saturation_uint8: 255`, `eps: 1e-8`, `max_active_outputs_mb: 200.0`.
- `configs/b_dafdm.yaml`: DAFDM-inspired `VGG16` + custom module baseline, `BCE`, `0.50` fixed cutoff on `(B12, B11, B8A)`. Label as an adaptation unless the published module topology and protocol are verified and matched.
- `configs/m1_tabular.yaml`: `native_20m_pixel` (`cell_size_px: 1`), `13` features (`swir_physics` + `local_contrast_texture`), `inner_cluster_4fold_oof` CV.
- `configs/m2_unet.yaml`: `resnet18`, `imagenet`, `in_channels: 3`, `focal_tversky` (+ `bce_plus_dice` ablation), `D4` dihedral augmentations only, `inner_cluster_4fold` OOF export.
- `configs/m4_hybrid.yaml`: `native_20m_pixel`, `18` disjoint features across `dl_spatial` (`5`), `swir_physics` (`8`), and `local_contrast_texture` (`5`), with Fusioka CV, held-out CalFire zero-shot, and Seamlines OOD evaluation only.
- `configs/m5_uq_xai.yaml`: cluster-held-out calibration diagnostics, non-empty 3-way triage (`route_empty_to_review`, `use_mapie: false`), empirical coverage summaries only (no finite-sample guarantee claim under spatial dependence), and `M1 vs M4` 3-group `TreeSHAP` (`additivity_atol: 1e-4`, `leave_one_group_out_ablation: true`).

---

## 3. Phases `1–6` Execution Gates

Each phase follows the relevant validation gates in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Run the required verification suite at the milestone gates specified by [AGENTS.md](../AGENTS.md), record completed runs in `active_fire_registry.db`, and apply the cleanup policy in [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md). Do not mark a phase passed solely because its config or tests exist.

| Phase | Compute Tier | Exit Gate |
|---:|---|---|
| **1** | Local CPU | Ingest `Fusioka S2`, `Seamlines`, & `CalFire S2-25Fires`; verify counts (`12,584` / `1,278` / `2,148`) and checksums, and build leakage-free 24-cluster 5-fold splits. |
| **2** | Colab T4 | Train M2 inner-fold models across the five clean outer folds; stream full-resolution maps into feature extraction and export sampled OOF features plus metadata within the `< 200 MB` retained-artifact cap. B_DAFDM remains an optional secondary baseline. |
| **3** | Local CPU | Compute `20 m` feature Parquet (`13` / `18` cols, zero `NaN`/`Inf`); train `M1` and `M4` (`LightGBM`/`XGBoost`); score micro, scene-macro, `PR-AUC`, and size-stratified IoU. |
| **4** | Local CPU | Run zero-fine-tuning Seamlines evaluation and CalFire zero-shot transfer. Report rule-mask pixel metrics separately from the 233-chip analyst-review agreement at supported units; do not train or tune on CalFire. |
| **5** | Local CPU | Calibrate `M5a` non-empty 3-way Class-Mondrian Conformal Triage (`empty_fraction == 0.0`) inside `outer_train`; evaluate Folds, `Seamlines`, and `CalFire`. |
| **6** | Local CPU | Run `M5b` `M1 vs M4` 3-Group `TreeSHAP` (`atol=1e-4`) + Leave-One-Group-Out `ΔPR-AUC`; generate CSVs/figures, pass full `pytest`, verify `< 200 MB` budget. |

---

**Docs Navigation (12/13 · Track 4: Environment & Hygiene):** ← [PIPELINE_AND_EXPERIMENTS.md](PIPELINE_AND_EXPERIMENTS.md) · [Docs Hub](README.md) · **Next:** [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md) →
