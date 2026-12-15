# Ember-Eye (`ConformalFire-MLDL`): Sentinel-2 Active-Fire Segmentation (`DL + ML`)

Research workspace for a solo B.Tech project combining **Deep Learning (`ResNet18-UNet`)** and **Machine Learning (`LightGBM` / `XGBoost`)** with **Conformal Uncertainty Triage** and **Grouped `TreeSHAP`** for **Sentinel-2 `20 m` Active-Fire Segmentation** (`Artificial Intelligence → Environmental Intelligence → Earth Observation Wildfire Monitoring`).

---

## Planned Benchmarks (`Sen2Fire` Retired)

The source-reported counts were reconciled against the local datasets during Phase 1. See [the ingestion audit](outputs/tables/ingestion_audit.csv), [dataset manifest](outputs/tables/dataset_manifest.csv), and [split audit](outputs/tables/split_audit_fusioka_24c_5f_seed42_v1.json) for observed evidence.

| Benchmark | Venue & DOI | Role |
|---|---|---|
| **Fusioka Sentinel-2 Active-Fire** (source reports 26 MGRS tiles, 12,584 patches, 19,274 `mask1` fire pixels) | *IEEE J-STARS* (2024), [`10.1109/jstars.2024.3436811`](https://doi.org/10.1109/jstars.2024.3436811) | Planned primary 5-fold tile-cluster-disjoint evaluation across 24 clusters |
| **Fusioka Seamlines** (`1,278` detector-edge patches in `gdal_patches_441/`, matching *IEEE GRSL* 2024 Sec. II-C) | *IEEE GRSL* (2024), [`10.1109/lgrs.2024.3443775`](https://doi.org/10.1109/lgrs.2024.3443775) | Planned zero-fine-tuning OOD false-alarm stress test |
| **CalFire `S2-25Fires`** (source reports 25 fires and 233 analyst-reviewed test chips) | *Elsevier Data in Brief* (2026), [`10.1016/j.dib.2026.113357`](https://doi.org/10.1016/j.dib.2026.113357) | Planned held-out cross-region and `L1C → L2A` transfer evaluation |

---

## Start here

Browse the full reading order and ownership map in **[docs/README.md](docs/README.md)**, starting with:

1. [Product Requirements Document](docs/PRD.md) — intended users, scope, acceptance criteria, constraints, and decisions to lock.
2. [Implementation Plan](docs/IMPLEMENTATION_PLAN.md) — gated execution sequence, outputs, exit checks, and recovery actions.
3. [Protocol Decision Log](docs/DECISIONS.md) — choices to lock before scoring and their evidence.
4. [Phase Roadmap](docs/PHASE_ROADMAP.md) — compact phase/status index.

## Active Specifications

### Core Novelty, Implementation & Agent Rules
- **[docs/novelty.md](docs/novelty.md)** — Research positioning, proposed `DL + ML` contributions, and falsifiable hypotheses.
- **[docs/IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](docs/IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md)** — Strict `2020–2026` peer-reviewed IEEE & Elsevier journal comparison matrix (`B_DAFDM`, `Fusioka 2024/2026`, `DualSight-Fire 2026`, conformal UQ, and XAI).
- **[docs/exact_implementation.md](docs/exact_implementation.md)** — End-to-end engineering blueprint (`ResNet18-UNet` OOF → native `20 m` `LightGBM`/`XGBoost` → empirical non-empty triage → `M1 vs M4` `TreeSHAP`), held-out zero-shot transfer, and sampled-feature artifact plan.
- **[AGENTS.md](AGENTS.md)** — Mandatory coding, anti-leakage, radiometric safety, and verification gates.

### Operational Specifications (`docs/`)
- **[docs/DATABASE_AND_DATA_SPEC.md](docs/DATABASE_AND_DATA_SPEC.md)** — `Fusioka S2`, `Seamlines`, and `CalFire` schemas, `24`-cluster 5-fold splits, `sat_swir` saturation handling, `active_fire_registry.db`, and `20 m` Parquet schema.
- **[docs/PIPELINE_AND_EXPERIMENTS.md](docs/PIPELINE_AND_EXPERIMENTS.md)** — `B_RULES`, `B_DAFDM`, `M1`, `M2`, `M4`, `M5a` (non-empty 3-way Conformal Triage), and `M5b` (`M1 vs M4` 3-group `TreeSHAP` + drop-group ablation).
- **[docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md](docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md)** — Dependency stack, YAML contract (`configs/*.yaml`), `pytest` verification, and Phases 1–6 execution gates.
- **[docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md)** — End-to-end Phases `0–6` milestone summary.
- **[docs/CLEANUP_AND_MAINTENANCE.md](docs/CLEANUP_AND_MAINTENANCE.md)** — Retained/transfer artifact budget (`< 200 MB`), archive cleanup, and `.gitignore` policy.
- **[docs/READING_GUIDE.md](docs/READING_GUIDE.md)** — Focused reading order across the key IEEE & Elsevier journal papers.
- **[docs/RESEARCH_MODEL_MAP_2021_2026.md](docs/RESEARCH_MODEL_MAP_2021_2026.md)** — `2021–2026` literature comparison map spanning journals, proceedings, and selected preprints for active-fire, hybrid `DL + ML`, and conformal/XAI.

### Literature References (`2016–2026`)
- **[output/pdf/ConformalFire_Model_Architecture_Brief.pdf](output/pdf/ConformalFire_Model_Architecture_Brief.pdf)** — Concise 4-page technical brief on `ResNet18-UNet`, `LightGBM`, and `XGBoost` aligned 1-to-1 with `configs/*.yaml` (mirrored to `Fourth-Sem-OS-Documents`).
- **[output/pdf/ConformalFire_13_Paper_Guide.pdf](output/pdf/ConformalFire_13_Paper_Guide.pdf)** — Implementation-aligned companion guide to the 13 curated papers (`01` Base Paper, `02–10` IEEE/Elsevier pillars, `11–13` Dataset-Thread papers in `Fourth-Sem-OS-Documents`).
- **[satellite_fire_detection_research_map_2021_2026_vs_conformalfire_mldl.html](satellite_fire_detection_research_map_2021_2026_vs_conformalfire_mldl.html)** — Interactive browser view of [docs/RESEARCH_MODEL_MAP_2021_2026.md](docs/RESEARCH_MODEL_MAP_2021_2026.md).
- **[Selected_13_Research_Papers/00_PAPER_INDEX_AND_ROLES.md](Selected_13_Research_Papers/00_PAPER_INDEX_AND_ROLES.md)** — Index of the local `13`-PDF folder; see [output/pdf/ConformalFire_13_Paper_Guide.pdf](output/pdf/ConformalFire_13_Paper_Guide.pdf) for the implementation-aligned paper set.
- **[RESEARCH_SYNTHESIS_AND_PROPOSALS.md](RESEARCH_SYNTHESIS_AND_PROPOSALS.md)** — Cross-category synthesis across Earth Observation research domains; its `papers/` and `EXTRA_RESEARCH/` PDF folders are not present in this checkout.
- **[DOWNLOADED_PAPERS.md](DOWNLOADED_PAPERS.md)** and **[UNAVAILABLE_OR_READ_ONLY_PAPERS.md](UNAVAILABLE_OR_READ_ONLY_PAPERS.md)** — Literature inventories. The ignored `papers/` and `EXTRA_RESEARCH/` folders they reference are absent here; the curated 13-paper set and [paper catalog](metadata/papers_catalog.json) / [summary](metadata/papers_summary.csv) are present.
- Legacy `Sen2Fire` proposals/audits and abandoned drafts are cleanly archived under `archive/`.

> **Workspace Status:** All phases (**Phases 0–6** and **Phases A–D**) are complete and verified under the frozen **`D-09` baseline** (`base` `d213602c8df6458c`, `M1` `359f46fe4ef5c9cd`, `M2` `834683611a2a081d`, `M4` `868103e4df50e0e0`, `M5` `6ff30bfae6e2380c`; `D-08`, `D-17`, `D-18`). Phase D verified the `>= 1,000 km` South America macro-regional holdout (`5,873.47 km`), audited Phase 4 Seamlines & CalFire provenance, refreshed `M5a` (`D-08` on `nested_v2` `D-09`, `empty_fraction == 0.0`) and `M5b` (`TreeSHAP` additivity `max residual 9.80e-6 <= 1e-4`), and rebuilt [Finished/FINAL_PROJECT_REPORT.md](Finished/FINAL_PROJECT_REPORT.md) with all closeout gates passing. Historical pre-`D-09` outputs remain preserved under `outputs/tables/historical_pre_d09/`.

---
---
## Readiness.   

Python 3.10/3.11 is the reference environment; preflight accepts Python 3.12 with a warning. Check the full requirements in [ENVIRONMENT_AND_EXECUTION_GUIDE.md](docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md). A test definition or installed configuration is not evidence that the environment or data is verified.
