# ConformalFire-MLDL — Finished Project Handoff

This folder is the final verified handoff for **ConformalFire-MLDL** under **Phase D closeout (`13 December 2026`)**, anchored to the locked **`D-09` baseline** (`base = d213602c8df6458c`, `M1 = 359f46fe4ef5c9cd`, `M2 = 834683611a2a081d`, `M4 = 868103e4df50e0e0`, `M5 = 6ff30bfae6e2380c`). Phases B and C completed under corrected inner-selection gates (`D-17`) with no candidate passing the screening adoption bar, so the frozen `D-09` model package is retained unchanged.

## Start here

- [Final project report](FINAL_PROJECT_REPORT.md) — frozen provenance, development CV estimates, `>= 1,000 km` macro-regional holdout, external tracks, refreshed `M5a`/`M5b`, and limitations.
- [Result tables](tables/README.md) — curated verified CSV/JSON tables copied from `../outputs/tables/`.
- [Result figures](figures/README.md) — phase-by-phase and macro-regional plots copied from `../outputs/figures/`.

## Main findings

1. **Primary benchmark (`Fusioka S2`, development 5-fold CV):** **M2 (`ResNet18-UNet`)** remains the strongest thresholded segmenter (`fold-mean micro F1 = 0.7868 ± 0.1250`, `scene-macro F1 = 0.6691 ± 0.0302`, `pooled F1 = 0.8144`). Under `D-09`, **M4 XGBoost** leads on ranking AP (`0.8571 ± 0.0773`) and tiny `1–2 px` IoU (`0.1827`), while **M1 LightGBM** reaches `0.6898 ± 0.1468` F1 and `0.6361 ± 0.1038` scene-macro F1. Because outer folds were inspected prior to `D-09`, these 5-fold CV results are labeled as development CV estimates.
2. **Macro-regional sensitivity (`22-vs-4` South America holdout, `5,873.47 km`):** Single-pass sensitivity evaluation confirms the same hierarchy (`M2` `0.9009` micro F1 / `0.9507` AP, `M4 LightGBM` `0.8514` micro F1 / `0.2842` tiny IoU, `M1 XGBoost` `0.8317` micro F1 / `0.9057` AP), with explicit single-region/shared-swath limitations.
3. **External, triage, and explainability closeout:** Zero-shot **Seamlines** (`1.06 × 10⁻⁶` FP rate for `M2`) and separated **CalFire** rule-mask vs. `233`-chip analyst tracks pass `D-09` parity; refreshed **M5a** (`D-08` rank on `nested_v2` `D-09` M4) satisfies `empty_fraction = 0.0` empirically without coverage guarantees; refreshed **M5b** (`D-09` matched M1/M4) satisfies `TreeSHAP` log-odds additivity (`max residual = 9.80 × 10⁻⁶ <= 1e-4`).

The original source tables, figures, checkpoints, and registry live under `../outputs/` and `../data/`. Historical pre-`D-09` summaries are preserved separately in `../outputs/tables/historical_pre_d09/`.
