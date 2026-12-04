# Documentation Rebuild Changelog (`DOCUMENTATION_CHANGELOG.md`)

**Date:** `2026-12-03`  
**Audit Scope:** Full project scientific audit, dataset pivot, methodology redesign, hardware realignment (`RTX 4060 Laptop 6 GB VRAM / 16 GB RAM / 1 TB SSD`), and full documentation rebuild prior to Phase 1 ingestion.

---

## 1. Summary of Strategic Pivot & Root Causes

| Area | Legacy Design (`Archived`) | New Grounded Design (`Active`) | Scientific / Technical Justification |
|---|---|---|---|
| **Primary Dataset** | `SEN2FIRE` (`Xu et al., 2024`, `5.91 GiB`) | **Fusioka Sentinel-2 Active-Fire (`14 GB`, `26` MGRS tiles) + `403 MB` OOD Seamlines** | `SEN2FIRE` has `49.5%` uncorroborated `MOD14A1` test patches (`Jang 2026`), `0` *RSE/ISPRS/JAG/GRSL* empirical papers, and `MOD14` rejection by its own creators (`Karlsson 2025`). Fusioka S2 gives `20 m` active-fire pixel human masks + `Kato/Liu/Murphy` masks + `441` OOD seamline patches. |
| **Core Research Question** | Optical-DL -> `160 m` GBDTs + `S5P` + Split Conformal + `TreeSHAP` | **`AMDR-HN`:** Asymmetric Multi-Detector Disagreement Reliability (`Kato` anchor + geodesic fringe + `B12>B11>B8A` parallax screening + EMA arbitration) & Near-Fire/SWIR/Parallax Hard-Negative Suppression | Removes `Fusioka 2026 TGRS` (`DAFDM+ThermalAnomalyBranchPP`) collision, avoids `cell_160m` perimeter erasure, avoids `n=4–5`-scene invalid Conformal UQ, and addresses genuine unsupervised/low-label active-fire asymmetry under cluster-disjoint splits. |
| **Evaluation Splits** | `SEN2FIRE` 4-scene split (`1` test scene) | **5-Fold Geographic & Swath-Cluster-Disjoint CV + Held-Out OOD Seamlines** | Eliminates `Fusioka (2024b GRSL; 2026 TGRS)` verified **`26/26`-tile patch leakage** (`sentinel_extracted_folds.csv`) and groups `T52VFQ/T52WES` (`223.1 km`) + `T39TWN/T39UXT` (`509.8 km`). |
| **Hardware Target** | `Colab T4 (15 GB)` + Local CPU | **Local `NVIDIA RTX 4060 Laptop (6 GB VRAM)`, `16 GB RAM`, `1 TB SSD`** | `ResNet18-UNet` (`256×256`, `BS=16`, `AMP FP16`) uses `~1.5 GB` VRAM and `2–4 min/fold`, running end-to-end locally once CUDA driver is enabled. |
| **Uncertainty Quantification** | Pixel-pooled Split/Class-Mondrian Conformal on `scene3` | **Inner-Val Temperature Scaling (`T*`) + `ECE` + Brier + `AURC` Risk-Coverage** | Eliminates non-exchangeable `76.8M` pixel pooling & `n=4` calibration sample-size breakdown (`1/(n+1) >= 0.167`). |
| **Explainability** | 4-Group `TreeSHAP` (`interventional/path`) | **Controlled Causal Ablations (`3-band vs. 6-band`, `AMDR vs. HN vs. Voting`)** | Multispectral band SHAP suffers instability under high spectral correlation (`arXiv:2611.19889`); direct mechanistic ablations isolate causal gains cleanly. |

---

## 2. File Action Ledger (`Created`, `Updated`, `Archived`)

### Archived Verbatim (No Data Loss) → `docs/../docs/archive_sen2fire_legacy/`
- Root files moved verbatim: `novelty.md`, `novelty_check.md`, `exact_implementation.md`, `PROJECT_PROPOSAL_SEN2FIRE.md`, `IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md`, `RESEARCH_SYNTHESIS_AND_PROPOSALS.md`, `SEN2FIRE_DATASET_AUDIT_AND_ALTERNATIVES.md`, `NOVELTY_DEEP_AUDIT_AND_LITERATURE_VERIFICATION.md`, `PROJECT_PHASE_PROMPTS.md`, `ConformalFire_Project_Brief_and_Novelty.tex`, `ConformalFire_Project_Brief_and_Novelty.pdf`.
- Old `docs/` moved verbatim → `docs/../docs/archive_sen2fire_legacy/old_docs/`: `DATABASE_AND_DATA_SPEC.md`, `PIPELINE_AND_EXPERIMENTS.md`, `ENVIRONMENT_AND_EXECUTION_GUIDE.md`, `PHASE_ROADMAP.md`, `READING_GUIDE.md`.

### Created / Rebuilt Active Documentation (`docs/`)
1. [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) *(New)*
2. [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) *(New)*
3. [NOVELTY_AND_CONTRIBUTIONS.md](NOVELTY_AND_CONTRIBUTIONS.md) *(New)*
4. [DATASET_AND_DATA_SPEC.md](DATASET_AND_DATA_SPEC.md) *(Rebuilt for Fusioka S2 + Seamlines)*
5. [METHODOLOGY.md](METHODOLOGY.md) *(New `AMDR-HN` math spec)*
6. [MODEL_AND_TRAINING_DESIGN.md](MODEL_AND_TRAINING_DESIGN.md) *(New `ResNet18-UNet` + `RTX 4060 6GB` spec)*
7. [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) *(Rebuilt experiment/stats protocol)*
8. [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) *(Rebuilt Phase 0.5–4 plan)*
9. [RISKS_AND_LIMITATIONS.md](RISKS_AND_LIMITATIONS.md) *(New)*
10. [REFERENCES.md](REFERENCES.md) *(New verified 48-entry bibliography)*
11. [DOCUMENTATION_CHANGELOG.md](DOCUMENTATION_CHANGELOG.md) *(This ledger)*
12. [../docs/archive_sen2fire_legacy/README_DEPRECATED.md](../docs/archive_sen2fire_legacy/README_DEPRECATED.md) *(Clear archive marker)*

### Updated Root / Operational Anchors
- [../README.md](README.md) — Updated navigation index and project summary to `AMDR-HN`.
- [../AGENTS.md](AGENTS.md) — Updated repository contract, anti-leakage rules, hardware specs (`RTX 4060 6 GB`), and pre-Phase 1 gates.
- [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md) — Updated archive deletion rules for `14 GB + 403 MB` Fusioka zips while keeping `< 200 MB` active output limits and `.gitignore` protections.
- [../Selected_11_Research_Papers/00_PAPER_INDEX_AND_ROLES.md](00_PAPER_INDEX_AND_ROLES.md) — Updated role table cleanly without modifying any local PDF files.

### Protected Unmodified Assets (`Untouched`)
- `papers/` (`32` PDFs), `EXTRA_RESEARCH/` (`218` PDFs), `Selected_11_Research_Papers/*.pdf`, `metadata/papers_catalog.json`, and `metadata/papers_summary.csv` were **never modified, moved, or deleted**.
- Legacy Phase 0 code (`src/utils/*.py`, `configs/*.yaml`, `tests/test_environment.py`, `requirements.txt`, `pyproject.toml`) remains untouched pending Phase 0.5 code alignment (`per pre-implementation restriction`).
