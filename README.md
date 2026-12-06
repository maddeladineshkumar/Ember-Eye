# Ember-Eye (`ConformalFire-MLDL`): Sentinel-2 Active-Fire Segmentation (`DL + ML`)

Research workspace for a solo B.Tech project combining **Deep Learning (`ResNet18-UNet`)** and **Machine Learning (`LightGBM` / `XGBoost`)** with **Conformal Uncertainty Triage** and **Grouped `TreeSHAP`** for **Sentinel-2 `20 m` Active-Fire Segmentation** (`Artificial Intelligence → Environmental Intelligence → Earth Observation Wildfire Monitoring`).

---

## Benchmarks Used (`Sen2Fire` Retired)

| Benchmark | Venue & DOI | Role |
|---|---|---|
| **Fusioka Sentinel-2 Active-Fire** (`26` MGRS tiles, `12,584` patches, `19,274` `mask1` fire px) | *IEEE J-STARS* (2024), [`10.1109/jstars.2024.3436811`](https://doi.org/10.1109/jstars.2024.3436811) | **Primary 5-Fold Tile-Cluster-Disjoint CV** (`24` clusters, zero tile overlap) |
| **Fusioka Seamlines** (`441` detector-edge patches) | *IEEE GRSL* (2024), [`10.1109/lgrs.2024.3443775`](https://doi.org/10.1109/lgrs.2024.3443775) | **Zero-Fine-Tuning OOD False-Alarm Stress Test** |
| **CalFire `S2-25Fires`** (`25` CA fires, `233` analyst-reviewed test chips) | *Elsevier Data in Brief* (2026), [`10.1016/j.dib.2026.113357`](https://doi.org/10.1016/j.dib.2026.113357) | **External Cross-Region & `L1C → L2A` Generalization Test** |

---

## Navigation Index

### Core Novelty, Implementation & Agent Rules
- **[docs/novelty.md](docs/novelty.md)** — Verified `2020–2026` IEEE/Elsevier journal gaps, 3 clean `DL + ML` novelty pillars, and falsifiable hypotheses.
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
- **[docs/RESEARCH_MODEL_MAP_2021_2026.md](docs/RESEARCH_MODEL_MAP_2021_2026.md)** — `2021–2026` peer-reviewed active-fire, hybrid `DL + ML`, and conformal/XAI model comparison map.

### Literature Corpus (`2016–2026`, Read-Only)
- **[output/pdf/ConformalFire_Model_Architecture_Brief.pdf](output/pdf/ConformalFire_Model_Architecture_Brief.pdf)** — Concise 4-page technical brief on `ResNet18-UNet`, `LightGBM`, and `XGBoost` aligned 1-to-1 with `configs/*.yaml` (mirrored to `Fourth-Sem-OS-Documents`).
- **[output/pdf/ConformalFire_13_Paper_Guide.pdf](output/pdf/ConformalFire_13_Paper_Guide.pdf)** — Implementation-aligned companion guide to the 13 curated papers (`01` Base Paper, `02–10` IEEE/Elsevier pillars, `11–13` Dataset-Thread papers in `Fourth-Sem-OS-Documents`).
- **[satellite_fire_detection_research_map_2021_2026_vs_conformalfire_mldl.html](satellite_fire_detection_research_map_2021_2026_vs_conformalfire_mldl.html)** — Interactive browser view of [docs/RESEARCH_MODEL_MAP_2021_2026.md](docs/RESEARCH_MODEL_MAP_2021_2026.md).
- **[Selected_13_Research_Papers/00_PAPER_INDEX_AND_ROLES.md](Selected_13_Research_Papers/00_PAPER_INDEX_AND_ROLES.md)** — Index of the preserved local `13`-PDF folder (`01–13`, untouched per read-only corpus rules); see [output/pdf/ConformalFire_13_Paper_Guide.pdf](output/pdf/ConformalFire_13_Paper_Guide.pdf) for the rebuilt `02–10` implementation-aligned paper set.
- **[RESEARCH_SYNTHESIS_AND_PROPOSALS.md](RESEARCH_SYNTHESIS_AND_PROPOSALS.md)** — Cross-category synthesis across all `10` Earth Observation research domains (`350` curated papers).
- **[DOWNLOADED_PAPERS.md](DOWNLOADED_PAPERS.md)** (`250` local PDFs in `papers/` + `EXTRA_RESEARCH/`), **[UNAVAILABLE_OR_READ_ONLY_PAPERS.md](UNAVAILABLE_OR_READ_ONLY_PAPERS.md)** (`100` read-only DOI entries), **[metadata/papers_catalog.json](metadata/papers_catalog.json)**, and **[metadata/papers_summary.csv](metadata/papers_summary.csv)**.
- Legacy `Sen2Fire` proposals/audits and abandoned drafts are cleanly archived under `archive/`.

> **Workspace Status:** Phase 0 environment (`src/utils/config.py`, `src/utils/preflight.py`, `tests/test_environment.py`) and synchronized `configs/*.yaml` are ready for **Phase 1 (`Fusioka S2` + `Seamlines` + `CalFire` ingestion & 24-cluster splitting)**.

---

## Quick Verification (Phase 0)

Run environment pre-flight diagnostics and the automated smoke-test suite (`Python 3.10–3.11` recommended, dependencies pinned in `requirements.txt` and `uv.lock`):

```bash
python -m src.utils.preflight
pytest -v
```
