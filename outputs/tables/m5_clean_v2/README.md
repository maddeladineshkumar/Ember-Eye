# M5 Clean Rebuild (`nested_v2`) — Stale Pending Model Selection

- **Status:** **Stale (pre-D-08, non-final M4 package)** as of Phase A (`2026-12-11`).
- **Reason:**
  1. Generated on `2026-12-10T16:02:48Z` using the pre-D-09 M4 config (`3d5cb5acb8cd3517`), which now mismatches the active D-09 M4 config (`868103e4df50e0e0`, confirmed by `src.uq_xai.conformal --audit-only --source clean_nested_v2`).
  2. Computed prior to acceptance of **D-08** (`2026-12-11`), which corrected the finite-sample conformal order-statistic rank `k = min(ceil((n + 1) * (1 - alpha)), n)` in `src/uq_xai/conformal.py`.
  3. Uses a separate fixed 40-epoch `nested_v2` M4 rebuild (`outputs/checkpoints/m5_clean_v2/`) and does not represent the final selected model package (to be frozen in Phase D after Phases B and C).
- **Policy:** Preserved for historical provenance only; do not cite `phase5_m5a_*.csv` or `m5_clean_v2/` as current D-08/D-09 evidence.
