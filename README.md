# Earth Observation Wildfire Intelligence (`SEN2FIRE` ML + DL) & 2016–2026 Literature Corpus

Research workspace for a solo 4th-Semester B.Tech project combining **Deep Learning** and **Machine Learning** in **Environmental Intelligence & Earth Observation** (`Artificial Intelligence → Environmental Intelligence → Earth Observation Wildfire Monitoring`).

---

## Navigation Index

### Core Novelty, Exact Implementation & Agent Specifications
- **[novelty.md](novelty.md)** — Crisp defense of our 4 interlocking novelty pillars, verified gap analysis, falsifiable hypotheses, and grounded literature roles.
- **[exact_implementation.md](exact_implementation.md)** — Complete dual-hardware (`Colab T4` + `Local CPU`) execution specification, package/formula fixes, `src/` module map, and `< 200 MB` artifact workflow.
- **[AGENTS.md](AGENTS.md)** — Mandatory operating rules, anti-leakage guardrails, band-index warnings, and verification gates for coding agents.
- **[docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md)** & **[PROJECT_PHASE_PROMPTS.md](PROJECT_PHASE_PROMPTS.md)** — Unified `Phase 0–9` (`Week 1–9`) execution roadmap and standalone phase prompts.
- **[docs/DATABASE_AND_DATA_SPEC.md](docs/DATABASE_AND_DATA_SPEC.md)** — `SEN2FIRE` Zenodo ingestion (`10881058`), verified `.npz` & band dictionary (`B1`–`B13`), exact spectral/frequency formulas, SQLite registry (`sen2fire_registry.db`), and split-isolated 4-group Parquet schema.
- **[docs/PIPELINE_AND_EXPERIMENTS.md](docs/PIPELINE_AND_EXPERIMENTS.md)** — Dual-hardware execution (`gpu_t4_fp16` + `cpu_tabular_uq`), `M0` + unhandicapped `B_DAFDM` + `M1`–`M5` ablation ladder, `train`-OOF stacking, uncontaminated `scene3` Conformal UQ + `1 km` block support, and 4-Group `TreeSHAP`.
- **[docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md](docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md)** — Software dependency stack, `src/` / `configs/` / `tests/` / `outputs/` directory contract, YAML schema, automated `pytest` checks, and Phase 1–9 execution gates.
- **[docs/CLEANUP_AND_MAINTENANCE.md](docs/CLEANUP_AND_MAINTENANCE.md)** — Disk-budget rules, compressed `float16` mosaic storage (`< 200 MB` active outputs), archive deletion (`Sen2Fire.zip`), checkpoint pruning, and `.gitignore` policy.
- **[docs/READING_GUIDE.md](docs/READING_GUIDE.md)** — Beginner-friendly core reading guide (+ optional skims) mapped directly to this project.

### Research Proposal, Base-Paper Framing & 2016–2026 Literature Corpus
- **[PROJECT_PROPOSAL_SEN2FIRE.md](PROJECT_PROPOSAL_SEN2FIRE.md)** — Complete academic project proposal, grounded literature gaps, and 9-week execution plan.
- **[IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md)** & **[Selected_11_Research_Papers/00_PAPER_INDEX_AND_ROLES.md](Selected_11_Research_Papers/00_PAPER_INDEX_AND_ROLES.md)** — Primary IEEE Journal (`DAFDM`, *IEEE JSTARS* 2025) & supporting literature roles with verified methodological boundaries.
- **[ConformalFire_Project_Brief_and_Novelty.tex](ConformalFire_Project_Brief_and_Novelty.tex)** & **[ConformalFire_Project_Brief_and_Novelty.pdf](ConformalFire_Project_Brief_and_Novelty.pdf)** — Faculty/thesis overview brief (`.tex` and `.pdf` both synchronized 1-to-1 with active configs; `.pdf` regenerated cleanly via LibreOffice Writer/Web export to match `.tex` because `pdflatex` is not installed locally).
- **[RESEARCH_SYNTHESIS_AND_PROPOSALS.md](RESEARCH_SYNTHESIS_AND_PROPOSALS.md)** — Full synthesis across all 10 Earth Observation categories (`01`–`10`) and 350 curated papers.
- **[DOWNLOADED_PAPERS.md](DOWNLOADED_PAPERS.md)** — Complete index of **250** downloaded full-text PDFs (`5,064` pages, `2,270.37 MiB` / `2.22 GiB` / `2.38 GB`): **`32`** required project PDFs in `papers/` and **`218`** supplementary EO PDFs archived in `EXTRA_RESEARCH/`.
- **[UNAVAILABLE_OR_READ_ONLY_PAPERS.md](UNAVAILABLE_OR_READ_ONLY_PAPERS.md)** — **100** read-only/publisher-gated papers with direct DOI links for university browser access.
- **[metadata/papers_summary.csv](metadata/papers_summary.csv)** & **[metadata/papers_catalog.json](metadata/papers_catalog.json)** — Machine-readable metadata and abstracts for all 350 curated papers.

> **Workspace Status:** **Phase 0 is verified complete** (`.venv`, `.gitignore`, `configs/` synchronized, `src/utils/preflight.py` using `vram_free_gb` + `cpu_tabular_uq`, and `tests/test_environment.py` passing `8/8`). Stage-1 DL (`M0`, `B_DAFDM`, optical-only `M2` + 2-fold OOF, optional `M3`) executes on **Google Colab T4 GPU (`gpu_t4_fp16`)**, while ingestion, tabular `M1`/`M4`/`M4_no_s5p`, `M5a` Conformal UQ, `M5b` 4-Group `TreeSHAP`, evaluation, and `pytest` run locally on CPU (`cpu_tabular_uq`).

---

## Corpus Summary (2016–2026)

- **Total Curated Papers:** 350 (`32` active PDFs in `papers/` + `218` archived PDFs in `EXTRA_RESEARCH/` + `100` read-only entries)
- **Thematic Subdirectories (`papers/` & `EXTRA_RESEARCH/`):**

| Category | Active Folder (`papers/`) | Extra Folder (`EXTRA_RESEARCH/`) | Read-Only | Total |
|---|---|---|---:|---:|
| 01. Surveys & Comprehensive Reviews (2016–2026) | `3` (`papers/01_Surveys_and_Reviews/`) | `19` (`EXTRA_RESEARCH/01_Surveys_and_Reviews/`) | 13 | 35 |
| 02. Earth Observation Foundation Models, SSL & VLMs | `4` (`papers/02_EO_Foundation_Models_and_SSL/`) | `31` (`EXTRA_RESEARCH/02_EO_Foundation_Models_and_SSL/`) | 0 | 35 |
| 03. Land Use / Land Cover (LULC), Segmentation & Benchmarks | `0` — | `32` (`EXTRA_RESEARCH/03_LULC_Segmentation_and_Benchmarks/`) | 3 | 35 |
| 04. Forest Monitoring, Deforestation, Canopy Height & Carbon/Biomass | `1` (`papers/04_Forest_Carbon_Biomass_and_Deforestation/`) | `21` (`EXTRA_RESEARCH/04_Forest_Carbon_Biomass_and_Deforestation/`) | 13 | 35 |
| 05. Wildfire Detection, Burned Area & Disaster Damage Assessment | `18` (`papers/05_Wildfire_Disaster_and_Damage_Monitoring/`) | `8` (`EXTRA_RESEARCH/05_Wildfire_Disaster_and_Damage_Monitoring/`) | 9 | 35 |
| 06. Flood Mapping, Water Quality, Drought & Cryosphere | `0` — | `19` (`EXTRA_RESEARCH/06_Water_Flood_Drought_and_Cryosphere/`) | 16 | 35 |
| 07. Air Quality, Methane/GHG Plumes & Urban Heat/Climate | `0` — | `23` (`EXTRA_RESEARCH/07_Air_Quality_GHG_Methane_and_Urban_Climate/`) | 12 | 35 |
| 08. Agriculture, Crop Yield, Soil Carbon & Biodiversity | `0` — | `21` (`EXTRA_RESEARCH/08_Agriculture_Soil_and_Biodiversity/`) | 14 | 35 |
| 09. SAR-Optical Fusion, Change Detection, Cloud Removal & Super-Resolution | `0` — | `23` (`EXTRA_RESEARCH/09_Multimodal_Fusion_Change_Detection_and_Cloud_Removal/`) | 12 | 35 |
| 10. Explainable AI (XAI), Physics-Informed ML/DL & Domain Adaptation | `6` (`papers/10_XAI_Physics_Informed_and_Domain_Adaptation/`) | `21` (`EXTRA_RESEARCH/10_XAI_Physics_Informed_and_Domain_Adaptation/`) | 8 | 35 |
