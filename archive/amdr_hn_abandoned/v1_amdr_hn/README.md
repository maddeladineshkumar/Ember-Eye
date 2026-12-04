# Satellite Active-Wildfire Segmentation — Asymmetric Multi-Mask Disagreement & Hard-Negative Learning (`AMDR-HN`)

> **Project Status:** **Phase 0.5 Design Audit & Documentation Rebuild Complete (Pre-Implementation).**  
> Full dataset download (`14 GB` + `403 MB`), environment migration (`Phase 0.5`), code modification (`src/`, `configs/`, `tests/`), and model training are **intentionally deferred** until the redesigned active-fire architecture passes alignment review.  
> All retired `SEN2FIRE` / `ConformalFire-MLDL` plans are preserved untouched for audit traceability under [`docs/archive_sen2fire_legacy/`](../docs/archive_sen2fire_legacy/).

---

## 1. Scientific Scope & Core Redesign Summary

This repository targets **pixel-level satellite active-wildfire detection and segmentation** from **Sentinel-2 `20 m` multispectral imagery** (explicitly distinct from post-fire burned-area mapping, pre-ignition fire-risk prediction, and fire-spread forecasting).

- **Primary Dataset:** **Fusioka Sentinel-2 Active-Fire Dataset** (`de Almeida Pereira et al., 2024`; `12,584` `256 × 256` patches across `26` MGRS tiles = `11,983` valid patches, `387` fire patches, `19,274` high-confidence `mask1` active-fire pixels), paired with the held-out **`441`-patch Fusioka seamline OOD evaluation set** (`seamline_patches.zip`, `403 MB`).
- **Retired Dataset:** `SEN2FIRE` (`Xu et al., 2024`; `2,466` patches from only `4` regions) is **set aside** as a retired benchmark due to severe scene-count starvation and burned-area/aerosol label confounding.
- **Primary Research Direction (`AMDR-HN`):**
  1. **Cluster-Disjoint Cross-Validation & Pre-Scaling Sensor Masking (`C0` Audit Fix):** Fixes patch-level data leakage in Fusioka's distributed CSVs (`hyb_s2_folds.csv` splits all `26/26` tiles across train/val/test) using strict `5`-fold cluster-disjoint grouping (merging proximate tile pairs `T52VFQ/T52WES` at `223.1 km` and `T39TWN/T39UXT` at `509.8 km` sharing swath `20200823T072619`) plus exact pre-scaling `dn == 0` no-data and `dn == 65535` saturation masks.
  2. **Asymmetric Multi-Mask Disagreement & Cool-Fire Fallback (`C1`):** Replaces symmetric `Intersection` / `Voting` / `Union` label fusion with asymmetric target/reliability construction across `KatoNakamura`, `Liu`, and `Murphy`, pairing high-confidence core anchors `C` (`Kato` / `V=3`) and geodesic connected fringes (`F_conn`) with a spectral-consistency fallback (`C_sec`: `Murphy ∩ Liu ∧ (B12 > B11 > B8A)`) for cool/small fires missed by `KatoNakamura`, parallax violation rejection (`S_viol`), and reliability weighting `w(x)`.
  3. **Targeted Hard-Negative Focal Learning & Reliability-Weighted Loss (`C2`):** Penalizes false alarms on near-fire halos (`H_halo`), parallax violators (`S_viol`), and high-`SWIR` clear-sky clutter (`H_swir`) via targeted hard-negative focal modulation (`λ_HN = 2.0 > 1.0`, `γ_HN = 1.5 <= γ_- = 2.0`) alongside `6`-band vs. `3`-band `(B12, B11, B8A)` evaluation (`with canonical DAFDM evaluated on S2 SWIR/NIR`), `D4`-only augmentations, and inner-validation temperature scaling (`AURC`).

---

## 2. Authoritative Documentation Map

| Document | Purpose |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Mandatory operating rules, anti-leakage contract, hardware limits & read-only protections |
| [`docs/PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) | Audited problem statement, `SEN2FIRE` retirement rationale, scope boundaries & `AMDR-HN` thesis |
| [`docs/LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) | Critical `2016–2026` peer-reviewed synthesis (`IEEE TGRS`, `JSTARS`, `GRSL`, `RSE`, `ISPRS`, `JAG`) & benchmark comparison |
| [`docs/NOVELTY_AND_CONTRIBUTIONS.md`](NOVELTY_AND_CONTRIBUTIONS.md) | Verified prior-art boundary audit, `5`-direction scorecard & falsifiable novelty claims (`C1`, `C2`, `C0`) |
| [`docs/DATASET_AND_DATA_SPEC.md`](DATASET_AND_DATA_SPEC.md) | Fusioka S2 (`14 GB`) & seamlines (`403 MB`) URL/size audit, band specs, leakage proof & `5`-fold cluster splits |
| [`docs/METHODOLOGY.md`](METHODOLOGY.md) | Mathematical formulation of `C`/`C_sec`, `F_conn`, `w(x)`, hard-negative focal loss & calibration |
| [`docs/MODEL_AND_TRAINING_DESIGN.md`](MODEL_AND_TRAINING_DESIGN.md) | Backbones (`UNet` / `DAFDM` fairness), `(B12,B11,B8A)` vs `6`-band inputs, `D4` augs & `RTX 4060 6 GB` budget |
| [`docs/EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) | Baselines, ablations, seamline OOD evaluation, false-positive/small-fire slices & statistical testing |
| [`docs/IMPLEMENTATION_ROADMAP.md`](IMPLEMENTATION_ROADMAP.md) | `Phase 0.5` blocker remediation (`CUDA`/`nouveau`, `tests/test_environment.py`, `rasterio`) through `Phase 4` gates |
| [`docs/RISKS_AND_LIMITATIONS.md`](RISKS_AND_LIMITATIONS.md) | Verified hardware, label-circularity, scene-concentration (`67.87%` in top 4 tiles), and scope limitations |
| [`docs/REFERENCES.md`](REFERENCES.md) | Verified `48`-entry bibliography separated by Journals, Conferences, Preprints & Repositories |
| [`docs/CLEANUP_AND_MAINTENANCE.md`](CLEANUP_AND_MAINTENANCE.md) | `.zip` deletion, `< 15 GB` raw `.tif` / `< 200 MB` active output caps & `.gitignore` discipline |
| [`docs/DOCUMENTATION_CHANGELOG.md`](DOCUMENTATION_CHANGELOG.md) | Audit trail of all corrections, archived files, and contradictions resolved |

---

## 3. Target Hardware & Pre-Implementation Status (`Phase 0.5` Gate)

- **Target Compute:** Local **`NVIDIA GeForce RTX 4060 Laptop (6 GB VRAM)`**, **`16 GB` system RAM (`14 Gi` usable Linux RAM)**, and **`1 TB` NVMe SSD** (`120 GB` free on the active NTFS workspace partition).
- **Current Host Blockers Flagged Before Phase 1:**
  1. Linux currently loads `nouveau` (`torch.cuda.is_available() == False` in `.venv` with `torch 2.15.0+cu132`), requiring NVIDIA driver activation or verified GPU runtime before DL training.
  2. Existing legacy `src/`, `configs/*.yaml`, `requirements.txt`, `pyproject.toml`, and `tests/test_environment.py` (which currently enforces `SEN2FIRE` constraints and `ModuleNotFoundError` for `rasterio`) have **not** been modified yet and must be updated in **Phase 0.5** before downloading Fusioka (`14 GB` + `403 MB`).

---

## 4. Literature & Metadata Corpus (Strictly Read-Only)

Do **not** modify, rename, move, or delete files inside the archival literature directories or metadata catalog:

| Directory / File | Contents | Policy |
|---|---|---|
| [`papers/`](../papers/) | `32` archived PDFs | **Read-only** |
| [`EXTRA_RESEARCH/`](../EXTRA_RESEARCH/) | `218` archived PDFs | **Read-only** |
| [`Selected_11_Research_Papers/`](../Selected_11_Research_Papers/) | `11` local working PDFs (gitignored) + [`00_PAPER_INDEX_AND_ROLES.md`](00_PAPER_INDEX_AND_ROLES.md) | **PDFs strictly read-only**; index Markdown updated for `AMDR-HN` |
| [`metadata/`](../metadata/) | [`papers_catalog.json`](../metadata/papers_catalog.json) & [`papers_summary.csv`](../metadata/papers_summary.csv) (`350` curated entries) | **Read-only** |
| [`docs/archive_sen2fire_legacy/`](../docs/archive_sen2fire_legacy/) | Archived legacy `SEN2FIRE` briefs, proposals, audits, `.tex`/`.pdf`, and `old_docs/` | **Historical audit archive** |
