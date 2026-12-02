# Workspace Cleanup, Storage Hygiene & Maintenance Policy

This document gives strict cleanup, disk-budget, compressed `float16` mosaic storage, `.gitignore`, and database integrity rules so the workspace remains tidy, under budget, and leak-free.

---

## 1. Protected Workspace Assets (Read-Only)

- **Literature Corpus:** `papers/` (`32` PDFs), `EXTRA_RESEARCH/` (`218` archived PDFs), totaling `250` local PDFs (`2,270.37 MiB`), plus `Selected_11_Research_Papers/*.pdf` (`~90 MiB`) and `metadata/papers_catalog.json` + `metadata/papers_summary.csv` (`350` curated entries). Never modify or delete files inside `papers/`, `EXTRA_RESEARCH/`, `Selected_11_Research_Papers/*.pdf`, or `metadata/`.
- **Documentation Suite:** `README.md`, `AGENTS.md`, `novelty.md`, `exact_implementation.md`, `DOWNLOADED_PAPERS.md`, `UNAVAILABLE_OR_READ_ONLY_PAPERS.md`, `RESEARCH_SYNTHESIS_AND_PROPOSALS.md`, `PROJECT_PROPOSAL_SEN2FIRE.md`, `IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md`, `PROJECT_PHASE_PROMPTS.md`, `ConformalFire_Project_Brief_and_Novelty.*`, `Selected_11_Research_Papers/00_PAPER_INDEX_AND_ROLES.md`, and all files under `docs/`.

---

## 2. Disk-Budget & Artifact Lifecycle Rules (`< 200 MB` Active Outputs)

Maintain a steady-state workspace footprint under **`~10 GB`** (`~2.22 GiB` literature, `~4–6 GiB` unpacked `.npz`, `< 2 GB` Parquet, **`< 200 MB` active checkpoints & compact outputs**):

| Artifact / Folder | Lifecycle Rule | When Agent Must Clean Up |
|---|---|---|
| `data/downloads/Sen2Fire.zip` (`5.91 GiB`) & `Baseline_code.zip` | **Temporary only** | **Delete immediately** in Week 1 after verifying `2,466` readable `.npz` files (`1,458 / 504 / 504`) and MD5s. |
| `data/raw/sen2fire/` & `data/reference_baseline/` | **Immutable source** | Never edit `.npz` files in place; keep inside git-ignored `data/`. |
| `data/pretrained/galileo_tiny/` (`~23 MB`, Optional `M3`) | **Optional pretrained** | Download only `single_file_galileo.py` and `config/normalization.json` from **GitHub `nasaharvest/galileo`** plus `models/tiny/{config.json, encoder.pt}` from HF/GitHub; omit unused `decoder.pt`/`target_encoder.pt`/`base` (`> 1 GB`). |
| `data/features/*.parquet` (`cell_160m`) | **Regenerable cache (`< 2 GB`)** | Retain only active `train_samples.parquet`, `val_samples.parquet`, and `test_samples.parquet`; delete superseded intermediate dumps. |
| `data/dl_feature_maps/` (`512 × 512 × C` cubes) | **Forbidden bloat** | **Never** materialize dense `(2466, 512, 512, C)` arrays (`~496 GB` for Galileo). Stream stage-1 cell features directly into `cell_160m` Parquet rows. |
| `outputs/checkpoints/` & `outputs/predictions/` | **Strict `< 200 MB` cap via compressed `float16`** | **Never** dump `504` raw `512×512` `float32` patch predictions (`504 MB`/model) or uncompressed `float32` mosaics (`293 MB`/mosaic). Store final `scene3` (`5,504 × 13,952`) & `scene4` (`8,192 × 9,344`) mosaics as **zlib-compressed `float16` `.npz`** (`~15–40 MB` each). Prune `last.pth`, OOF fold weights, and superseded `M0`/`B_DAFDM` checkpoints once compressed mosaics + metrics log cleanly in `sen2fire_registry.db`. |
| `outputs/logs/` | **Cap size (`< 5 MB`)** | Keep concise plain-text run summaries only. |
| `__pycache__/`, `.ipynb_checkpoints/`, `.pytest_cache/`, `*.tmp` | **Always purge** | Remove before every milestone handoff or Git commit. |

---

## 3. Git Version-Control & `.gitignore` Policy

- **Required `.gitignore` Exclusions:** `.venv/`, `data/`, `papers/`, `EXTRA_RESEARCH/`, `Selected_11_Research_Papers/*.pdf`, `outputs/checkpoints/`, `outputs/predictions/`, `outputs/logs/`, binary arrays/weights (`*.pth`, `*.pt`, `*.ckpt`, `*.npz`, `*.npy`, `*.parquet`, `*.db*`, `*.ubj`, `*.cbm`, `*.zip`), and Python/LaTeX caches.
- **Tracked Source & Deliverables:** `README.md`, `AGENTS.md`, `novelty.md`, `exact_implementation.md`, `docs/`, root Markdown/LaTeX specs, `src/`, `configs/`, `tests/`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `outputs/tables/*.csv`, and `outputs/figures/*`.

---

## 4. End-of-Milestone Agent Cleanup & Audit Checklist

1. Measure disk usage of `data/` and `outputs/` to verify `< 10 GB` total workspace and **`< 200 MB` active checkpoints/outputs**.
2. Confirm `Sen2Fire.zip`, `last.pth`, temporary OOF fold checkpoints, raw `512×512` prediction dumps, `__pycache__/`, and `*.tmp` files are removed.
3. Audit `data/sen2fire_registry.db`: zero orphaned `run_id` rows, zero `status = 'running'` stale rows, and every `status = 'completed'` run points to a valid non-empty `artifact_path` with complete patch + mosaic metrics.
4. Run `pytest` and check `.gitignore` compliance.
