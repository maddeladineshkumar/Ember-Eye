# Storage, Cleanup & Repository Maintenance Policy

This document governs disk budgets, temporary archive deletion, `.gitignore` compliance, and asset protection for the **Active-Wildfire Segmentation (`AMDR-HN`)** workspace on the local host (`1 TB` NVMe SSD with `120 GB` free on the active NTFS partition, `16 GB` RAM / `14 Gi` usable Linux RAM, `RTX 4060 Laptop 6 GB`).

---

## 1. Protected Workspace Assets (Read-Only)

- **Literature Corpus (`250` Local PDFs + `350` Metadata Entries):**
  - `papers/` (`32` PDFs) — **strictly read-only**.
  - `EXTRA_RESEARCH/` (`218` archived PDFs) — **strictly read-only**.
  - `Selected_11_Research_Papers/*.pdf` (`11` gitignored PDFs) — **strictly read-only**. (`00_PAPER_INDEX_AND_ROLES.md` may be updated cleanly in place.)
  - `metadata/papers_catalog.json` & `metadata/papers_summary.csv` (`350` curated entries) — **strictly read-only**.
- **Retired Design Audit Archive:**
  - `docs/../docs/archive_sen2fire_legacy/` (archived `SEN2FIRE` proposals, `novelty_check.md`, `exact_implementation.md`, `ConformalFire_Project_Brief_and_Novelty.{tex,pdf}`, and `old_docs/`) — preserved untouched for audit traceability.

---

## 2. Dataset & Artifact Storage Caps

| Asset Category | Lifecycle Rule | Disk Cap |
|---|---|---|
| Raw Fusioka S2 `.zip` (`14 GB`) & `seamline_patches.zip` (`403 MB`) | Verify SHA/integrity & extract `.tif` + `.csv` files, then **delete `.zip` archives immediately** | `0 B` after extraction |
| Extracted Fusioka S2 `20 m` GeoTIFFs (`12,584` patches) + seamlines (`441` patches) | Keep uncompressed only while building compact `float16` / `uint16` filtered caches or `.tar` shards; never duplicate full copies | `<= 15.0 GB` steady-state (or `< 4.0 GB` filtered valid-patch cache) |
| Active model checkpoints, OOF fold predictions & logs (`outputs/`) | Prune optimizer states and non-best epoch checkpoints immediately per fold; retain best fold weights & lightweight `float16` probability maps | `< 200 MB` active outputs after cleanup |
| Publication figures & summary CSV/LaTeX tables | Keep under `outputs/tables/` and `outputs/figures/` | `< 25 MB` |

- **Legacy Download Hygiene:** If any partial `Sen2Fire.zip` (`~5.91 GiB`) or `SEN2FIRE` extracted `.npz` cache exists on external or local drives, remove it prior to downloading Fusioka (`14 GB` + `403 MB`) so free NTFS space never drops below `80 GB` during extraction.

---

## 3. Git Tracking & `.gitignore` Policy

1. **Never commit** heavy geospatial rasters (`*.tif`, `*.tiff`), archives (`*.zip`, `*.tar*`), Python caches (`__pycache__/`, `.pytest_cache/`), virtualenvs (`.venv/`), model weights (`*.pth`, `*.pt`, `*.ckpt`), or dataset directories (`data/`, `outputs/checkpoints/`, `outputs/predictions/`).
2. **Do commit** active documentation (`README.md`, `AGENTS.md`, `docs/*.md`), `Selected_11_Research_Papers/00_PAPER_INDEX_AND_ROLES.md`, refactored `src/`, `configs/*.yaml`, `tests/`, and compact reproducible metric tables/figures (`outputs/tables/`, `outputs/figures/`).

---

## 4. End-of-Phase Cleanup Verification Gate

Before marking any phase (`Phase 1` through `Phase 4`) complete:
1. Verify `df -h .` maintains `>= 75 GB` free space on the workspace partition.
2. Confirm no raw `.zip` archives remain in `data/`.
3. Confirm active `outputs/` size (excluding archived lightweight reports) remains `< 200 MB`.
4. Confirm `git status --short papers/ EXTRA_RESEARCH/ metadata/ docs/../docs/archive_sen2fire_legacy/` shows zero unauthorized modifications to read-only archives, and no `Selected_11_Research_Papers/*.pdf` files were altered.
