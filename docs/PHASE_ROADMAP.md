# Project Execution Roadmap (Phase 0 – Phase 9)

Unified **`Phase 0`–`Phase 9`** (`Weeks 1–9`) execution roadmap matching [novelty.md](../novelty.md), [exact_implementation.md](../exact_implementation.md), [PROJECT_PHASE_PROMPTS.md](../PROJECT_PHASE_PROMPTS.md), and `configs/*.yaml` **1-to-1**.

---

## End-to-End Architecture Flow

```
SEN2FIRE .npz (12 S2 bands + S5P aerosol + 1 km MOD14A1 label)
   │
   ├──► M0 [Colab T4]: Bug-Fixed Dataset Baseline U-Net (mode=0 Vanilla & mode=5 SWIR+S5P)
   ├──► B_DAFDM [Colab T4]: Unhandicapped Journal Baseline (3-Band B12/B11/B2 & +S5P, Custom EFPM_ECA, BCE 0.50)
   ├──► M1 [Local CPU]: Pure Tabular GBDT (26 physics+S5P feats at 160m, train 2-fold CV)
   ├──► M2 [Colab T4]: Optical-Only 12-Band MobileNetV2-UNet + Custom EFPM_ECA + Focal-Tversky + scene_2fold OOF
   ├──► M3 [Colab T4, Opt.]: Frozen Galileo-Tiny (10 raw-DN bands, P=4 on 64×64 -> 32×32, fixed_month=0, train-PCA-16)
   │
   ▼
M4 [Local CPU]: Hybrid Stage-2 Meta-Learner (37 core feats at 160m: OOF M2 + Unclipped MIRBI/Bounded BAIS2 + SWIR/Freq + S5P)
   │  (+ unconfounded M4_no_s5p [32 feats] + optional M4_with_galileo [53 feats])
   ▼
M5 [Local CPU]: Uncontaminated scene3 Conformal UQ (LAC + Class-Mondrian + 1km Support + S5P Shift Audit) + 4-Group TreeSHAP
```

---

## Phase Overview Table (`Phase 0–9`)

| Phase / Week | Title | Compute Tier | Status |
|---|---|---|---|
| **Phase 0** | Environment & Repository Foundation | Local CPU | **Completed** (`8/8` `pytest`, `vram_free_gb` `preflight.py`, configs synchronized) |
| **Phase 1 (Wk 1)** | Data Ingestion, Audit & SQLite Registry | Local CPU | Pending |
| **Phase 2 (Wk 2)** | Evaluation Harness, `M0` & `B_DAFDM` Baselines | Colab T4 (`gpu_t4_fp16`) | Pending |
| **Phase 3 (Wk 3)** | `160 m` Physics/Frequency Parquet & `M1` | Local CPU (`cpu_tabular_uq`) | Pending |
| **Phase 4 (Wk 4)** | Optical-Only `M2` (`Custom EFPM_ECA`) + `scene_2fold` OOF | Colab T4 (`gpu_t4_fp16`) | Pending |
| **Phase 5 (Wk 5)** | Optional Frozen `Galileo-Tiny` Ablation (`M3`) | Colab T4 *(Optional)* | Pending |
| **Phase 6 (Wk 6)** | Stage-2 Hybrid (`M4_core`, `M4_no_s5p`, opt. `M4_with_galileo`) | Local CPU (`cpu_tabular_uq`) | Pending |
| **Phase 7 (Wk 7)** | Uncontaminated `M5a` Conformal UQ + `1 km` Support + `S5P` Shift Audit | Local CPU (`cpu_tabular_uq`) | Pending |
| **Phase 8 (Wk 8)** | Unconfounded 4-Group `TreeSHAP` (`M5b`, `atol = 1e-4`) | Local CPU (`cpu_tabular_uq`) | Pending |
| **Phase 9 (Wk 9)** | Final Audit (`< 200 MB`), Tables/Figures & Thesis | Local CPU (`cpu_tabular_uq`) | Pending |

---

## Detailed Phase Summary

- **Phase 1 (Local CPU):** Acquire & checksum-verify `Sen2Fire.zip` & `Baseline_code.zip`, verify `1,458 / 504 / 504 = 2,466` `.npz` files, delete `.zip` archives, populate `patches` & `train`-only `normalization_stats` (`p25/p50/p75`) in `sen2fire_registry.db`.
- **Phase 2 (Colab T4):** Implement `src/eval/metrics.py`, `src/eval/mosaic.py`, and custom PyTorch `src/models/efpm_eca.py`. Run `M0` (`mode=0, 5`) & unhandicapped `B_DAFDM` (`VGG16` `features[:5]` `[H..H/16]`, `canonical_3band` `[B12, B11, B2]` & `canonical_3band_plus_s5p`, opt. `+NDVI/NBR`). Save compressed `float16` `.npz` mosaics; prune heavy checkpoints.
- **Phase 3 (Local CPU):** Engineer `cell_160m` Parquet (`R >= 0.0` unclipped `MIRBI`, `BAIS2 ∈ [-10, 10]` via `B8A = image[8]`, `SWIR` ratios `[0, 100]`, pixel-grid central-diff gradient/Laplacian energy, raw-UVAI S5P stats + `s5p_local_contrast`). Train `M1` (`LightGBM`/`XGBoost`) via `train` `scene_2fold` CV for `n_estimators` and `τ*` (leaving `scene3` pure).
- **Phase 4 (Colab T4):** Train optical-only `12`-band `M2` (`MobileNetV2-UNet + Custom EFPM_ECA + Focal-Tversky`, fixed `30`-ep cosine schedule) + `scene1 ↔ scene2` OOF + `without_eca` (`use_eca=False`) / `bce_only` ablations. Export compact `m2_cell160m_*.parquet`, active `M2` `best_model.pth`, and compressed `float16` `scene3`/`scene4` mosaics (`< 100 MB`).
- **Phase 5 (Colab T4, Optional):** Fetch `single_file_galileo.py` & `config/normalization.json` from GitHub `nasaharvest/galileo` (`branch=main`) + `models/tiny/{config.json, encoder.pt}`. Extract `10`-band raw DN (`8×8` `64×64` tiles, `P=4` → `32×32`, `fixed_month=0`), fit `train`-only PCA-16, benchmark `M3` probes.
- **Phase 6 (Local CPU):** Train `M4_core` (`37` feats), paired `M4_no_s5p` (`32` feats), and optional `M4_with_galileo` (`53` feats) via `train` `scene_2fold` CV; score `nearest_16x16`-upsampled `512×512` patches & compressed `float16` `scene4` mosaics.
- **Phase 7 (Local CPU):** Run pure NumPy `float32` + `bool`-mask `Marginal LAC` + `Class-Mondrian` on untouched `scene3` (deduplicated `5,504 × 13,952` mosaic for mosaic level) with deduplicated `1 km` block support accounting (`>= 30` blocks), plus mandatory `Low vs. High S5P` `scene4` shift diagnostics (and conditional 4-way calibration if `scene3` strata pass `>= 30` `1 km` blocks).
- **Phase 8 (Local CPU):** Compute exact `TreeSHAP` (`LightGBM` & `XGBoost`, `atol = 1e-4`, `N >= 10,000` stratified `TP/FP/FN/TN`), exporting prevalence-weighted global (`w_s = N_s / N_total`) + per-stratum 4-group summaries & collinearity disclosure.
- **Phase 9 (Local CPU):** Freeze `configs/`, export `outputs/tables/*.csv` + `outputs/figures/*`, verify `< 200 MB` active outputs & DB integrity, pass full `pytest`, and write final B.Tech thesis report.
