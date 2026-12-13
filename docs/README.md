# `ConformalFire-MLDL` Documentation Hub

This folder holds all **13 active specifications, plans, research blueprints, and operational policies** for **`ConformalFire-MLDL`** (*Two-Stage Spatial Deep Learning and Native `20 m` SWIR Physics Stacking with Non-Empty Conformal Triage and Disentangled TreeSHAP for Sentinel-2 Active-Fire Segmentation*).

> **Checkout & Readiness Note:** All pipeline phases (**Phases 0–6**) and improvement-audit tracks (**Phases A–D**) are complete and verified under the frozen **`D-09` baseline** (`base` `d213602c8df6458c`, `M1` `359f46fe4ef5c9cd`, `M2` `834683611a2a081d`, `M4` `868103e4df50e0e0`, `M5` `6ff30bfae6e2380c`; `D-08`, `D-17`, `D-18`). Five-fold CV (`Phase 3`), zero-shot external checks (`Phase 4`), the once-executed `>= 1,000 km` South America macro-regional sensitivity check (`5,873.47 km`), refreshed full-population `M5a` (`D-08` on `nested_v2`), refreshed `M5b` (`TreeSHAP` + LOGO ΔAP on matched `D-09` `M1`/`M4`), and [../Finished/FINAL_PROJECT_REPORT.md](../Finished/FINAL_PROJECT_REPORT.md) are reconciled and verified. Historical pre-`D-09` (`254305e72e6453fe` / `3d5cb5acb8cd3517`) snapshots remain preserved under `outputs/tables/historical_pre_d09/`. See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), [DECISIONS.md](DECISIONS.md), and [PHASE_ROADMAP.md](PHASE_ROADMAP.md).

---

## Guided Reading Order (`1 → 13`)

Read the documentation in this sequence—from **scope & plan** → **research novelty** → **engineering & data contracts** → **environment & cleanup**.

### Track 1 — Start Here: Governance, Scope & Execution Plan (`01–04`)

| # | Document | Purpose & Key Contents |
|---:|---|---|
| **01** | **[PRD.md](PRD.md)** | Product scope, intended users, objectives, included/excluded boundaries, acceptance criteria (`PR-01`–`PR-10`), open protocol gates, risks, and document precedence. |
| **02** | **[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)** | Gated execution order (**Phases 0–6**), phase-specific deliverables, exit gates, stop/recovery rules, cross-phase metric & logging contract, and current readiness statement. |
| **03** | **[DECISIONS.md](DECISIONS.md)** | Protocol Decision Log tracking locked and completed protocol/audit decisions (`D-01`–`D-18`: source pins, cluster split algorithm, `20×` sampling allocation, metric contract scope, CalFire schema, runtime profile, `D-07` GBDT warmup/HT objective, `D-08` conformal rank, `D-09` expanded M1/M4 threshold grid, `D-10`–`D-17` Phase B/C experiments retaining `D-09`, and `D-18` Phase D closeout verification). |
| **04** | **[PHASE_ROADMAP.md](PHASE_ROADMAP.md)** | One-page status index showing phase dependencies (`0 → 6`), model flow (`M2 → M4 → M5`), and shared acceptance gates. |

### Track 2 — Scientific Novelty & Literature Positioning (`05–08`)

| # | Document | Purpose & Key Contents |
|---:|---|---|
| **05** | **[novelty.md](novelty.md)** | Why `Sen2Fire` was retired, four `2020–2026` IEEE/Elsevier journal gaps, the three novelty pillars (`M2 → M4` stacking, non-empty 3-way conformal triage `M5a`, `M1 vs. M4` grouped `TreeSHAP` `M5b`), and falsifiable hypotheses `H1–H4`. |
| **06** | **[IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md](IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md)** | Strict `2020–2026` peer-reviewed IEEE & Elsevier journal comparison tables across active-fire segmentation, hybrid `DL + ML`, conformal UQ, spatial validation, and EO XAI, plus end-to-end architecture flowchart. |
| **07** | **[READING_GUIDE.md](READING_GUIDE.md)** | Focused reading order across the core journal papers (`Fusioka 2024a/b/2026`, `Gao 2025`, `Hu/Kato/Pereira/Rashkovetsky 2021`, `Mitra 2026`, `Schweden/Li/Donha & Vignatti 2026`, `Song 2026`, `Xu 2025`, `Kakogeorgiou 2021`). |
| **08** | **[RESEARCH_MODEL_MAP_2021_2026.md](RESEARCH_MODEL_MAP_2021_2026.md)** | Comprehensive `2021–2026` comparison matrix (journals, proceedings, and selected preprints) mapped 1-to-1 against `B_RULES`, `B_DAFDM`, `M1`, `M2`, `M4`, `M5a`, and `M5b` in `configs/*.yaml`. |

### Track 3 — Technical, Data & Experiment Specifications (`09–11`)

| # | Document | Purpose & Key Contents |
|---:|---|---|
| **09** | **[exact_implementation.md](exact_implementation.md)** | Detailed engineering spec: dual-hardware split (`gpu_t4_fp16` vs. `cpu_tabular_uq` / `gpu_small_crop_fp16`), `< 200 MB` active output budget, exact `18`-feature contract (`dl_spatial`, `swir_physics`, `local_contrast_texture`), `Focal-Tversky` (`fp16 → fp32`), `M5a` quantile & empty-set routing math, `M5b` `TreeSHAP` (`atol = 1e-4`), and target `src/` module map. |
| **10** | **[DATABASE_AND_DATA_SPEC.md](DATABASE_AND_DATA_SPEC.md)** | `Fusioka S2`, `CalFire S2-25Fires`, and `Fusioka Seamlines` acquisition & label semantics; prohibited upstream splits; `24`-cluster 5-fold CV rules (`{T52WES, T52VFQ}` & `{T39TWN, T39UXT}`); pre-scaling `valid_mask` & `sat_swir`; SQLite schema (`active_fire_registry.db`) and `< 2 GB` Parquet store. |
| **11** | **[PIPELINE_AND_EXPERIMENTS.md](PIPELINE_AND_EXPERIMENTS.md)** | Hardware execution modes, complete model ablation ladder (`B_RULES`, optional `B_DAFDM`, `M1`, `M2`, `M4`, `M5`), OOF vs. four-model ensemble rules, metric suite, marginal vs. Class-Mondrian `M5a` triage, and `M1 vs. M4` `M5b` `TreeSHAP` + Leave-One-Group-Out `ΔPR-AUC`. |

### Track 4 — Environment, Operations & Storage Hygiene (`12–13`)

| # | Document | Purpose & Key Contents |
|---:|---|---|
| **12** | **[ENVIRONMENT_AND_EXECUTION_GUIDE.md](ENVIRONMENT_AND_EXECUTION_GUIDE.md)** | Python `3.10–3.12` (`3.10/3.11` recommended) & dependency stack (intentionally omitting heavy GDAL/`rasterio`/`ee` wheels), `configs/*.yaml` contract summary, and Phases `1–6` execution gates. |
| **13** | **[CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md)** | Read-only corpus protection (`papers/`, `EXTRA_RESEARCH/`, `Selected_13_Research_Papers/*.pdf`, `metadata/`), combined `< 200 MB` active output/checkpoint limit, `.zip` deletion rules after verification, `.gitignore` policy, and milestone audit checklist. |

---

## Quick Reading Paths by Goal

- **15-Minute Project Overview:** `PRD.md` → `PHASE_ROADMAP.md` → `novelty.md`
- **Before Executing Phase 0 or Phase 1:** `IMPLEMENTATION_PLAN.md` → `DECISIONS.md` → `DATABASE_AND_DATA_SPEC.md` → `ENVIRONMENT_AND_EXECUTION_GUIDE.md`
- **Before Coding Stage-1 / Stage-2 / UQ-XAI (`src/`):** `exact_implementation.md` → `PIPELINE_AND_EXPERIMENTS.md` → `CLEANUP_AND_MAINTENANCE.md`
- **Thesis / Paper Literature Review:** `novelty.md` → `IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md` → `READING_GUIDE.md` → `RESEARCH_MODEL_MAP_2021_2026.md`

---

## Document Ownership & Precedence

Per [PRD.md](PRD.md#9-document-precedence), if any two documents disagree, resolve the conflict in the owning specification and log protocol changes in [DECISIONS.md](DECISIONS.md):

| Domain | Authoritative Owner |
|---|---|
| Product scope, users & acceptance criteria | [PRD.md](PRD.md) |
| Phase order, exit gates & stop/recovery rules | [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) |
| Locked protocol decisions & versioned choices | [DECISIONS.md](DECISIONS.md) |
| Data schemas, masks, splits & SQLite/Parquet store | [DATABASE_AND_DATA_SPEC.md](DATABASE_AND_DATA_SPEC.md) |
| Model ladder, OOF/ensemble rules, UQ & XAI protocol | [PIPELINE_AND_EXPERIMENTS.md](PIPELINE_AND_EXPERIMENTS.md) |
| Exact formulas, 18 features & target `src/` layout | [exact_implementation.md](exact_implementation.md) |
| Software stack, YAML contract & storage cleanup | [ENVIRONMENT_AND_EXECUTION_GUIDE.md](ENVIRONMENT_AND_EXECUTION_GUIDE.md) · [CLEANUP_AND_MAINTENANCE.md](CLEANUP_AND_MAINTENANCE.md) |
| Agent operating contract & mandatory gate checks | [../AGENTS.md](../AGENTS.md) |

---

## Companion Docs & Assets Outside `docs/`

These files live outside `docs/` by design (for tool discovery, compiled PDF packaging, or historical provenance) and complement the 13 guides above:

### Required / Active Companions
- **[../AGENTS.md](../AGENTS.md)** — Mandatory AI agent coding, anti-leakage, radiometric safety, and verification contract (kept at repo root for automatic rule discovery).
- **[../README.md](../README.md)** — Repository front-page overview and quick start.
- **[../output/pdf/ConformalFire_Model_Architecture_Brief.pdf](../output/pdf/ConformalFire_Model_Architecture_Brief.pdf)** — 4-page PDF brief summarizing `ResNet18-UNet`, `LightGBM`, and `XGBoost` aligned with `configs/*.yaml` ([LaTeX source](../output/pdf/ConformalFire_Model_Architecture_Brief.tex)).
- **[../output/pdf/ConformalFire_13_Paper_Guide.pdf](../output/pdf/ConformalFire_13_Paper_Guide.pdf)** — Formatted PDF companion guide to the 13 curated papers ([LaTeX source](../output/pdf/ConformalFire_13_Paper_Guide.tex)).
- **[../Selected_13_Research_Papers/00_PAPER_INDEX_AND_ROLES.md](../Selected_13_Research_Papers/00_PAPER_INDEX_AND_ROLES.md)** — Index of the 13 read-only local PDFs (`01–13`).
- **[../satellite_fire_detection_research_map_2021_2026_vs_conformalfire_mldl.html](../satellite_fire_detection_research_map_2021_2026_vs_conformalfire_mldl.html)** — Interactive HTML view of [RESEARCH_MODEL_MAP_2021_2026.md](RESEARCH_MODEL_MAP_2021_2026.md).
- **Project Agent Skills (`.agents/skills/`):** Modular project runbooks discovered automatically by Antigravity:
  - [`conformalfire-phase0-1-data-and-splits`](../.agents/skills/conformalfire-phase0-1-data-and-splits/SKILL.md) — Phase 0 readiness & `DECISIONS.md` lock; Phase 1 ingestion, `24`-cluster splits & `B_RULES`.
  - [`conformalfire-stage1-dl-oof`](../.agents/skills/conformalfire-stage1-dl-oof/SKILL.md) — Phase 2 Stage-1 `M2` (`ResNet18-UNet`) & optional `B_DAFDM`, `D4`-only augmentations, inner-4-fold OOF vs. 4-model ensemble, and `< 200 MB` streaming hygiene.
  - [`conformalfire-stage2-gbdt-and-transfer`](../.agents/skills/conformalfire-stage2-gbdt-and-transfer/SKILL.md) — Phases 3–4 native `20 m` `18`-feature Parquet store, `M1`/`M4` GBDTs, `Seamlines` OOD & zero-shot `CalFire` evaluation.
  - [`conformalfire-uq-xai-and-closeout`](../.agents/skills/conformalfire-uq-xai-and-closeout/SKILL.md) — Phases 5–6 non-empty 3-way Conformal Triage (`M5a`), `M1 vs. M4` 3-Group `TreeSHAP` (`M5b`), SQLite audit, and cleanup gate.

### Historical Background Only (Not Active Specs)
- **[../RESEARCH_SYNTHESIS_AND_PROPOSALS.md](../RESEARCH_SYNTHESIS_AND_PROPOSALS.md)** — Prior 350-paper exploration across multiple EO domains (includes retired proposals such as `Sen2Fire` and alternatives like `EuroCropsML`); **not** the active `ConformalFire-MLDL` specification.
- **[../DOWNLOADED_PAPERS.md](../DOWNLOADED_PAPERS.md)** & **[../UNAVAILABLE_OR_READ_ONLY_PAPERS.md](../UNAVAILABLE_OR_READ_ONLY_PAPERS.md)** — Historical 350-paper literature manifests (associated `papers/` and `EXTRA_RESEARCH/` folders are absent in this checkout; see [../metadata/papers_catalog.json](../metadata/papers_catalog.json)).
- **`../archive/`** — Retired `Sen2Fire` specs/configs (`archive/sen2fire_legacy/`) and abandoned `amdr_hn` drafts (`archive/amdr_hn_abandoned/`).
