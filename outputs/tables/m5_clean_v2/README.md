# M5 Clean Rebuild (`nested_v2`) — Refreshed Under `D-08` & `D-09`

- **Status:** **Verified (`D-08` `higher` conformal rank on frozen `D-09` hashes)** as of Phase D (`2026-12-13`).
- **Provenance:**
  1. Rebuilt cleanly across Folds `0–4` (`src.uq_xai.clean_rebuild`, `audit_clean_nested_provenance` passed `can_proceed = true`) with `cfg_m2_hash = 834683611a2a081d`, `cfg_m4_hash = 868103e4df50e0e0`, and `cfg_m5_hash = 6ff30bfae6e2380c`, replacing the superseded pre-`D-08`/`D-09` `2026-12-10` snapshots (preserved compactly under `outputs/tables/historical_pre_d09/`).
  2. Calibrated full valid `outer_train` pixels (`576.6M–607.2M` per fold) using **D-08** `higher` finite-sample order statistics (`quantile_method = "higher"`), routing empty boundary sets to `{0, 1}` Review so `empty_fraction == 0.0` across all `120` SQLite `conformal_audit` rows.
  3. Uses the separate fixed-40-epoch `nested_v2` `M4` rebuild (`outputs/checkpoints/m5_clean_v2/`) rather than the early-stopped `phase3_gbdt` checkpoints used in Phases 3, 4, and 6 (`outputs/tables/m5_clean_v2/nested_v2_vs_baseline_comparison.csv`). Report explicitly with `coverage_claim = "empirical_only_spatial_dependence"` and zero finite-sample or OOD guarantee claims.
