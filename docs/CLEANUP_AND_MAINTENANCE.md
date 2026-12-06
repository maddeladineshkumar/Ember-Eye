# Workspace Cleanup, Storage Hygiene & Maintenance Policy

This document enforces disk-budget, compressed `float16` output, `.gitignore`, and database integrity rules so the workspace stays clean and lightweight.

---

## 1. Protected Workspace Assets (Read-Only)

- **Literature Corpus:** `papers/` (`32` PDFs), `EXTRA_RESEARCH/` (`218` archived PDFs), `Selected_13_Research_Papers/` (`00_PAPER_INDEX_AND_ROLES.md` + `13` curated PDFs), and `metadata/papers_catalog.json` + `metadata/papers_summary.csv` (`350` entries). Never modify or delete files inside those paths.
- **Archived Provenance:** `archive/sen2fire_legacy/` and `archive/amdr_hn_abandoned/` hold retired drafts for historical audit only—keep out of active imports and configs.

---

## 2. Disk-Budget & Artifact Lifecycle Rules (`< 200 MB` Active Outputs)

Total raw benchmarks (`Fusioka S2` `14.76 GB` + `Seamlines` `422 MB` + `CalFire` `894 MiB` = `~16.1 GB`) sit comfortably inside local disk (`119 GB` free). Keep derived outputs compact:

| Artifact / Folder | Lifecycle Rule | Cleanup Requirement |
|---|---|---|
| `data/downloads/*.zip` | **Temporary only** | Delete `.zip` files immediately after extracting and verifying patch counts (`12,584`, `441`, `2,148`). |
| `data/raw/*` | **Immutable source** | Never modify extracted GeoTIFF/PNG inputs in place; keep inside git-ignored `data/`. |
| `data/features/*.parquet` | **Regenerable cache (`< 2 GB`)** | Store compact `float32` sampled training/eval Parquet files; delete temporary staging files. |
| `outputs/checkpoints/` & `outputs/predictions/` | **Strict `< 200 MB` transfer/retained-artifact cap** | Stream full-resolution predictions through feature extraction; do not persist full scene probability/logit maps. Retain only sampled OOF feature rows and compact metadata needed by M4. Keep fold checkpoints temporary on the training runtime and exclude them from the transfer bundle; export fold metrics and config/run metadata instead. |
| `outputs/logs/` | **Cap size (`< 5 MB`)** | Plain-text run summaries only. |
| `__pycache__/`, `.pytest_cache/`, `*.tmp` | **Always purge** | Clean before milestone commits. |

---

## 3. Git Version-Control & `.gitignore` Policy

- **Excluded from Git:** `.venv/`, `.licenses/`, `data/`, `papers/`, `EXTRA_RESEARCH/`, `Selected_13_Research_Papers/*.pdf`, `archive/sen2fire_legacy/11_DATASET_PAPER_*.pdf`, `outputs/checkpoints/`, `outputs/predictions/`, `outputs/logs/`, binary weights/arrays/DBs (`*.pth`, `*.pt`, `*.npz`, `*.npy`, `*.parquet`, `*.db*`, `*.zip`).
- **Tracked:** `README.md`, `AGENTS.md`, `docs/` (including `novelty.md`, `IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md`, `exact_implementation.md`), `output/pdf/` (companion PDFs & `.tex` sources), `satellite_fire_detection_research_map_2021_2026_vs_conformalfire_mldl.html`, `archive/` (text/YAML/TeX historical provenance), `src/`, `configs/`, `tests/`, `requirements.txt`, `pyproject.toml`, `uv.lock`, `.gitignore`, `outputs/tables/*.csv`, and `outputs/figures/*`.

---

## 4. End-of-Milestone Audit Checklist

1. Confirm `data/downloads/*.zip` archives, `last.pth`, and `*.tmp` files are deleted and the retained/transfer contents of `outputs/` stay `< 200 MB`. Regenerable feature Parquet is governed by its separate `< 2 GB` cap.
2. Audit `data/active_fire_registry.db`: zero `status = 'running'` stale rows; every `completed` row links to valid metrics and existing artifacts.
3. Run `pytest` and verify `git status` shows no large untracked binaries.
