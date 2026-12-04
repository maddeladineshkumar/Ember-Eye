# Agent Instructions (`AGENTS.md`)

This file defines the mandatory operating contract for any AI coding or research agent working on the **Satellite Active-Wildfire Segmentation (`AMDR-HN`)** project. Read and obey every rule below strictly before creating, modifying, or executing code, configs, or data pipelines.

---

## 1. Project Identity & Scope

- **Active Method:** **Asymmetric Multi-Mask Disagreement & Hard-Negative Learning (`AMDR-HN`)** for pixel-level **active-wildfire segmentation** from **Sentinel-2 `20 m` multispectral imagery**.
- **Scope Boundary:** This project strictly addresses **pixel-level active-fire detection** (currently burning hot pixels). It is **not** post-fire burned-area mapping, pre-ignition fire-risk modeling, or fire-spread forecasting.
- **Primary Dataset:** **Fusioka Sentinel-2 Active-Fire Dataset** (`de Almeida Pereira et al., 2024`; `26` MGRS tiles, `12,584` patches, `11,983` valid patches, `387` fire patches, `19,274` `mask1` fire pixels) + held-out **`441`-patch Fusioka seamline OOD set** (`seamline_patches.zip`).
- **Retired Design (Do Not Revive Without Explicit Redesign Approval):** `SEN2FIRE` (`Xu et al., 2024`), `160 m` tabular LightGBM/XGBoost stacking, `Colab T4` dual-hardware pipelines, `ConformalFire-MLDL`, and `AFENet` frequency analogies are retired and archived under [`docs/archive_sen2fire_legacy/`](../docs/archive_sen2fire_legacy/).

---

## 2. Authoritative Documentation Map

Read the relevant specification document **before** acting in that domain:

| Task Area | Authoritative Document |
|---|---|
| Scope, problem formulation & `SEN2FIRE` retirement rationale | [`docs/PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) |
| Peer-reviewed `2016–2026` literature & prior-art bounds | [`docs/LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) |
| Novelty defense, `5`-direction scorecard & contributions (`C0`–`C2`) | [`docs/NOVELTY_AND_CONTRIBUTIONS.md`](NOVELTY_AND_CONTRIBUTIONS.md) |
| Fusioka S2 (`14 GB`) & seamlines (`403 MB`), leakage audit & splits | [`docs/DATASET_AND_DATA_SPEC.md`](DATASET_AND_DATA_SPEC.md) |
| Label construction (`C`, `C_sec`, `F_conn`), `w(x)`, focal math & calibration | [`docs/METHODOLOGY.md`](METHODOLOGY.md) |
| Backbones (`UNet`, `DAFDM`), inputs (`3`- vs `6`-band), `D4` augs & `6 GB` budget | [`docs/MODEL_AND_TRAINING_DESIGN.md`](MODEL_AND_TRAINING_DESIGN.md) |
| Baselines, ablations, OOD seamline & false-positive evaluation | [`docs/EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) |
| `Phase 0.5` blocker remediation (`CUDA`/`rasterio`) through `Phase 4` gates | [`docs/IMPLEMENTATION_ROADMAP.md`](IMPLEMENTATION_ROADMAP.md) |
| Label circularity, top-4 tile skew (`67.87%`) & hardware limits | [`docs/RISKS_AND_LIMITATIONS.md`](RISKS_AND_LIMITATIONS.md) |
| Verified `48`-entry bibliography (`Journals`, `Conferences`, `Preprints`, `Repos`) | [`docs/REFERENCES.md`](REFERENCES.md) |
| Storage caps (`< 15 GB` raw, `< 200 MB` outputs) & `.gitignore` discipline | [`docs/CLEANUP_AND_MAINTENANCE.md`](CLEANUP_AND_MAINTENANCE.md) |
| Full audit change log & contradiction resolution record | [`docs/DOCUMENTATION_CHANGELOG.md`](DOCUMENTATION_CHANGELOG.md) |

---

## 3. Non-Negotiable Scientific & Anti-Leakage Rules

1. **Cluster-Disjoint Cross-Validation & Held-Out Seamline Isolation:**
   - **Never** use Fusioka's distributed `hyb_s2_folds.csv` or patch-level `KFold(shuffle=True)` (which splits all `26/26` Sentinel-2 tiles across train, validation, and test).
   - **Always** assign patches at the **spatial cluster level** across `5` folds, grouping proximate MGRS tile pairs together: (`T52VFQ` + `T52WES`, `223.1 km` apart) and (`T39TWN` + `T39UXT`, `509.8 km` apart on shared swath `20200823T072619`). Keep inner validation strictly inside the outer training folds; never tune hyperparameters, early stopping, or temperature `T` on the outer test fold.
   - Reserve `seamline_patches` (`441` patches) strictly as a **held-out OOD test evaluation** (`re-evaluated` cleanly without mixing into training or `seam_generate_folds.py` patch folds).
2. **Pre-Scaling Sensor Validity & SWIR Dynamic Range:**
   - Compute `valid_mask = (dn != 0)` and `sat_mask = (dn == 65535)` **strictly on raw `uint16` DN values before dividing by `10000.0`** (avoiding Fusioka's `tl_general.py` post-scaling `== 65535` bug).
   - Scale physical reflectance as `float32(dn) / 10000.0` **with NO `[0, 1]` upper clipping** so high-intensity `B12`/`B11` fire radiance remains intact. Exclude `valid_mask == False` border/fill pixels from loss and evaluation metrics, and assert zero `NaN`/`Inf`.
3. **Asymmetric Label Construction (`C`, `C_sec`) & Hard-Negative Integrity:**
   - Keep core anchors `C` (`(Kato = 1 ∨ V = 3) ∧ (B12 > B11 > B8A)`), `C_sec` (`Murphy ∩ Liu ∧ (B12 > B11 > B8A)`), geodesic fringes `F_conn`, reliability weights `w(x)`, and hard-negative focal parameters (`λ_HN = 2.0 > 1.0`, `γ_HN = 1.5 <= γ_- = 2.0`) faithful to [`docs/METHODOLOGY.md`](METHODOLOGY.md).
   - Never apply `C_sec`, `w(x)`, or oracle multi-mask voting to **test-time inference** or ground-truth targets outside training supervision; test evaluation must compare cleanly against both consensus `mask1` and `Voting` / independent subsets.
4. **Honest Baseline Fairness & Controlled Band Comparisons:**
   - Separate **`3`-band** `(B12, B11, B8A)` (`standard Fusioka S2 cross-compatible interface for U-Net, DAFDM, and AMDR-HN`) vs. **`6`-band** `[B5, B6, B7, B8A, B11, B12]` ablations on full scenes explicitly so architecture gains are never confounded by extra input channels.
   - Augment training patches exclusively using the discrete **`D4` symmetry group** (`90°` rotations + axis flips); avoid bilinear arbitrary-angle rotations that smear crisp `20 m` fire-edge pixels.
5. **Valid Uncertainty Calibration (`Temperature Scaling + AURC`):**
   - Report inner-validation **Temperature Scaling (`T`)**, **ECE / NLL**, and selective risk–coverage (**`AURC`**). Do **not** assert finite-sample split-conformal coverage guarantees unless genuinely exchangeable incident/scene calibration sample sizes exist.
6. **Hardware Discipline & Pre-Implementation `Phase 0.5` Gate:**
   - Target runtime is local **`RTX 4060 Laptop (6 GB VRAM)`**, **`16 GB` RAM (`14 Gi` usable Linux RAM)**, and **`1 TB` NVMe SSD** (`120 GB` free NTFS partition). Use `fp16` mixed precision (`AMP`), batch size `8–16` (`effective 32` via gradient accumulation), and `num_workers <= 4` to stay strictly within `6 GB` VRAM / `14 Gi` RAM.
   - **Pre-Phase-1 Rule:** Legacy `src/`, `configs/*.yaml`, `requirements.txt`, `pyproject.toml`, and `tests/test_environment.py` (which enforces `SEN2FIRE` settings and `ModuleNotFoundError` for `rasterio`) remain untouched until **Phase 0.5** remediation activates NVIDIA CUDA (replacing `nouveau`) and aligns code/tests before downloading the `14 GB + 403 MB` dataset.
7. **Protected Literature & Metadata Integrity:**
   - Never modify, move, rename, or delete files inside `papers/`, `EXTRA_RESEARCH/`, `Selected_11_Research_Papers/*.pdf`, `metadata/papers_catalog.json`, `metadata/papers_summary.csv`, or `docs/archive_sen2fire_legacy/` (except updating `docs/archive_sen2fire_legacy/README_DEPRECATED.md` if needed for navigation).
